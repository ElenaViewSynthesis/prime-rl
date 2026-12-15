"""fp32 CPU stand-ins for the FA2, FA3 and FA4 libraries, for checking wiring on a machine with no GPU.

install(src) registers fake `flash_attn`, `flash_attn_interface` and `flash_attn.cute` modules before prime-rl is
imported, skips prime-rl's heavy package __init__s, and makes `.cuda()` a no-op. The stand-ins keep the contract of
the real entry points: forward returns (out, lse); backward recomputes the probabilities from q, k, the saved lse and
whatever scale it is handed, so a scale that differs between forward and backward gives wrong gradients here too.

They are not the real kernels: timings mean nothing and rounding is only modelled (see FAULTS).
"""

import importlib.machinery
import math
import os
import sys
import types

import torch

# "private_bwd_ignores_scale": the private backward entry points use head_dim**-0.5 whatever they are handed, which
# is what a wrapper that failed to carry the scale from forward to backward would produce.
# "bf16_intermediates": round the probabilities and dS to bf16 before the matmuls that consume them, as a kernel
# running its second GEMM on bf16 operands does.
FAULTS = {"private_bwd_ignores_scale": False, "bf16_intermediates": False}


def _operand(t):
    return t.to(torch.bfloat16).float() if FAULTS["bf16_intermediates"] else t


def _documents(cu_seqlens):
    bounds = cu_seqlens.tolist()
    return list(zip(bounds, bounds[1:]))


def _expand(t, start, end, groups):
    return t[start:end].float().transpose(0, 1).repeat_interleave(groups, dim=0)


def _scores(q, k, scale, causal, window_left=None):
    scores = scale * q @ k.transpose(-1, -2)
    length = scores.shape[-1]
    if causal:
        scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))
    if window_left is not None and window_left >= 0:
        scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).tril(-window_left - 1), float("-inf"))
    return scores


def kernel_forward(q, k, v, cu_seqlens, scale, causal, window_left=None):
    heads, groups = q.shape[1], q.shape[1] // k.shape[1]
    out = torch.empty(q.shape[0], heads, v.shape[-1])
    lse = torch.empty(heads, q.shape[0])
    for start, end in _documents(cu_seqlens):
        doc_q, doc_k, doc_v = _expand(q, start, end, 1), _expand(k, start, end, groups), _expand(v, start, end, groups)
        scores = _scores(doc_q, doc_k, scale, causal, window_left)
        doc_lse = torch.logsumexp(scores, dim=-1)
        out[start:end] = (_operand((scores - doc_lse[..., None]).exp()) @ doc_v).transpose(0, 1)
        lse[:, start:end] = doc_lse
    return out.to(q.dtype), lse


def kernel_backward(dout, q, k, v, out, lse, cu_seqlens, scale, causal, window_left=None):
    heads, kv_heads = q.shape[1], k.shape[1]
    groups = heads // kv_heads
    dq, dk, dv = (torch.zeros(t.shape) for t in (q, k, v))
    for start, end in _documents(cu_seqlens):
        length = end - start
        doc_q, doc_k, doc_v = _expand(q, start, end, 1), _expand(k, start, end, groups), _expand(v, start, end, groups)
        doc_dout, doc_out = _expand(dout, start, end, 1), _expand(out, start, end, 1)
        probs = (_scores(doc_q, doc_k, scale, causal, window_left) - lse[:, start:end, None]).exp()
        dscores = probs * (doc_dout @ doc_v.transpose(-1, -2) - (doc_dout * doc_out).sum(-1, keepdim=True))
        dscores, probs = _operand(dscores), _operand(probs)
        dq[start:end] = (scale * dscores @ doc_k).transpose(0, 1)
        dk_expanded = scale * dscores.transpose(-1, -2) @ doc_q
        dv_expanded = probs.transpose(-1, -2) @ doc_dout
        dk[start:end] = dk_expanded.view(kv_heads, groups, length, -1).sum(1).transpose(0, 1)
        dv[start:end] = dv_expanded.view(kv_heads, groups, length, -1).sum(1).transpose(0, 1)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def _private_bwd_scale(q, scale):
    return q.shape[-1] ** -0.5 if FAULTS["private_bwd_ignores_scale"] else scale


def _left(window_size_left):
    return None if window_size_left in (None, -1) else window_size_left


# --- private entry points, with the signatures prime-rl's custom ops call them with ---------------------------------
def fa4_fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal,
            window_size_left, window_size_right, learnable_sink, return_lse):  # fmt: skip
    assert learnable_sink is None, "the stand-in has no learnable sinks"
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale
    return (*kernel_forward(q, k, v, cu_seqlens_q, scale, causal, _left(window_size_left)), None, None)


def fa4_bwd(q, k, v, out, dout, lse, *, softmax_scale, causal, window_size_left, window_size_right, cu_seqlens_q,
            cu_seqlens_k, max_seqlen_q, max_seqlen_k, learnable_sink):  # fmt: skip
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale
    scale = _private_bwd_scale(q, scale)
    return kernel_backward(dout, q, k, v, out, lse, cu_seqlens_q, scale, causal, _left(window_size_left))


def fa3_fwd(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal,
            window_size_left, window_size_right):  # fmt: skip
    return (*kernel_forward(q, k, v, cu_seqlens_q, softmax_scale, causal, _left(window_size_left)), None, None)


def fa3_bwd(dout, q, k, v, out, lse, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dq, dk, dv,
            softmax_scale, is_causal, window_size_left, window_size_right):  # fmt: skip
    scale = _private_bwd_scale(q, softmax_scale)
    grads = kernel_backward(dout, q, k, v, out, lse, cu_seqlens_q, scale, is_causal, _left(window_size_left))
    for target, grad in zip((dq, dk, dv), grads):
        target.copy_(grad)


def fa2_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, *, causal,
            window_size_left, window_size_right):  # fmt: skip
    return (*kernel_forward(q, k, v, cu_seqlens_q, softmax_scale, causal, _left(window_size_left)), None, None)


def fa2_bwd(dout, q, k, v, out, lse, dq, dk, dv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p,
            softmax_scale, causal, window_size_left, window_size_right, softcap, rng_state, deterministic):  # fmt: skip
    scale = _private_bwd_scale(q, softmax_scale)
    grads = kernel_backward(dout, q, k, v, out, lse, cu_seqlens_q, scale, causal, _left(window_size_left))
    for target, grad in zip((dq, dk, dv), grads):
        target.copy_(grad)


# --- public entry points: each library's own autograd function, which keeps the scale on its ctx ---------------------
class LibraryVarlen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, scale, causal):
        out, lse = kernel_forward(q, k, v, cu_seqlens, scale, causal)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
        ctx.scale, ctx.causal = scale, causal
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        return (*kernel_backward(dout, q, k, v, out, lse, cu_seqlens, ctx.scale, ctx.causal), None, None, None)


def fa2_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                    softmax_scale=None, causal=False):  # fmt: skip
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    return LibraryVarlen.apply(q, k, v, cu_seqlens_q, scale, causal)


def fa3_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, seqused_q=None, seqused_k=None,
                    softmax_scale=None, causal=False):  # fmt: skip
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    return LibraryVarlen.apply(q, k, v, cu_seqlens_q, scale, causal)


def fa4_varlen_func(q, k, v, qv=None, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None,
                    softmax_scale=None, causal=False):  # fmt: skip
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale
    return LibraryVarlen.apply(q, k, v, cu_seqlens_q, scale, causal), None


def _register(name, is_package=False, **attributes):
    module = types.ModuleType(name)
    # transformers probes for flash_attn with importlib.util.find_spec, which needs a spec on the module.
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_package)
    if is_package:
        module.__path__ = []
    vars(module).update(attributes)
    sys.modules[name] = module


def install(src: str) -> None:
    """Call before importing anything from prime_rl. `src` is <prime-rl checkout>/src."""
    _register("flash_attn", is_package=True)
    _register(
        "flash_attn.flash_attn_interface",
        _flash_attn_varlen_forward=fa2_fwd,
        _flash_attn_varlen_backward=fa2_bwd,
        flash_attn_varlen_func=fa2_varlen_func,
    )
    _register(
        "flash_attn_interface",
        _flash_attn_forward=fa3_fwd,
        _flash_attn_backward=fa3_bwd,
        flash_attn_varlen_func=fa3_varlen_func,
    )
    # compile_cache mirrors the attribute the real FA4 entry points carry; it stays empty here.
    fa4_fwd.compile_cache, fa4_bwd.compile_cache = {}, {}
    _register("flash_attn.cute", is_package=True, flash_attn_varlen_func=fa4_varlen_func)
    _register("flash_attn.cute.interface", _flash_attn_fwd=fa4_fwd, _flash_attn_bwd=fa4_bwd)

    sys.path.insert(0, src)
    # These package __init__s import every model family; only a few files are needed.
    for name in ("prime_rl.trainer.models", "prime_rl.trainer.distributed"):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(src, *name.split("."))]
        sys.modules[name] = package

    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    # SM90 is the one architecture on which the tests run every backend (FA3 needs it, FA4 accepts it).
    torch.cuda.get_device_capability = lambda device=None: (9, 0)
