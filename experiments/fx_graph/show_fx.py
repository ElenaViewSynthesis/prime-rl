"""Print the torch.compile FX graphs of prime-rl's FlashAttention layer, and show when Dynamo recompiles.

    python experiments/fx_graph/show_fx.py                    # CPU, stand-in kernels, default scale
    python experiments/fx_graph/show_fx.py --scale 0.234      # a non-default softmax scale
    python experiments/fx_graph/show_fx.py --recompile-demo   # two same-kind layers with different scales
    python experiments/fx_graph/show_fx.py --recompile-demo --specialize-float   # the same, floats kept constant
    python experiments/fx_graph/show_fx.py --cuda             # real FA4 kernels on a GPU (SM90/SM100)
    python experiments/fx_graph/show_fx.py --checkout PATH    # another prime-rl checkout, e.g. main

Graph capture runs on fake tensors (each custom op's `register_fake`), so it needs no GPU. On CPU the stand-in FA
libraries in standin_flash_attn.py only let the captured graph execute afterwards.
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkout", type=Path, default=HERE.parents[1], help="prime-rl checkout (default: this one)")
parser.add_argument("--scale", type=float, help="set the layer's `scaling` (default: head_dim**-0.5)")
parser.add_argument("--recompile-demo", action="store_true", help="two layers, different scales, same compiled code")
parser.add_argument(
    "--specialize-float", action="store_true", help="torch._dynamo.config.specialize_float = True for the demo"
)
parser.add_argument("--cuda", action="store_true", help="real FA4 kernels on a GPU instead of CPU stand-ins")
args = parser.parse_args()

if args.cuda:
    sys.path.insert(0, str(args.checkout / "src"))
else:
    sys.path.insert(0, str(HERE))
    import standin_flash_attn as standin

    standin.install(str(args.checkout / "src"))

import torch  # noqa: E402
from functorch.compile import make_boxed_func  # noqa: E402
from torch._dynamo.backends.common import aot_autograd  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402

from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention  # noqa: E402

DEVICE, DTYPE = ("cuda", torch.bfloat16) if args.cuda else ("cpu", torch.float32)


def print_graph(title: str):
    """An AOTAutograd forward or backward compiler that prints the ATen graph it is handed and runs it unchanged."""

    def compiler(gm: torch.fx.GraphModule, example_inputs):
        print(f"\n========== {title} ==========")
        gm.print_readable()
        return make_boxed_func(gm.forward)

    return compiler


def dynamo_backend(gm: torch.fx.GraphModule, example_inputs):
    """What torch.compile hands a backend: the FX graph Dynamo traced. Print it, then let AOTAutograd split it into
    forward and backward graphs of ATen ops and print those too."""
    print("\n========== Dynamo FX graph (forward, as traced from Python) ==========")
    gm.print_readable()
    return aot_autograd(
        fw_compiler=print_graph("AOTAutograd forward graph (ATen ops)"),
        bw_compiler=print_graph("AOTAutograd backward graph (ATen ops)"),
    )(gm, example_inputs)


def build_layer(scale: float | None) -> FlashAttention:
    config = AttentionConfig(
        hidden_size=256,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        is_causal=True,
        attention_bias=False,
        use_qk_norm=False,
        rms_norm_eps=1e-6,
    )
    layer = FlashAttention(config, flash_attn_version=4).to(DEVICE, DTYPE)
    if scale is not None:
        layer.scaling = scale
    return layer


def inputs():
    """Eight tokens packed as two documents (5 + 3), with identity RoPE (cos 1, sin 0) to keep the numbers simple."""
    tokens = 8
    hidden = torch.randn(1, tokens, 256, device=DEVICE, dtype=DTYPE, requires_grad=True)
    cos = torch.ones(1, tokens, 64, device=DEVICE, dtype=DTYPE)
    sin = torch.zeros(1, tokens, 64, device=DEVICE, dtype=DTYPE)
    cu_seqlens = torch.tensor([0, 5, 8], dtype=torch.int32, device=DEVICE)
    return hidden, (cos, sin), cu_seqlens, 5


torch.manual_seed(0)
counters.clear()

if not args.recompile_demo:
    layer = build_layer(args.scale)
    print(f"layer.scaling = {layer.scaling}")
    compiled = torch.compile(layer, backend=dynamo_backend, fullgraph=True)
    out, _ = compiled(*inputs())
    out.float().sum().backward()
else:
    # Both layers run the same `forward` code object. Dynamo bakes `self.scaling` into the graph as a constant and
    # guards on its value, so the second layer fails the guard and is traced again: a recompile.
    #
    # With Dynamo's defaults (specialize_float=False, automatic_dynamic_shapes=True) that recompile makes the float
    # dynamic instead: it becomes a SymFloat, which the custom op's `float?` schema rejects, so compilation fails.
    # specialize_float=True keeps every float a constant, so the third layer just compiles a second graph.
    torch._dynamo.config.specialize_float = args.specialize_float
    torch._logging.set_logs(recompiles=True)
    for scale in (64**-0.5, 64**-0.5, 0.25):
        layer = build_layer(scale)
        print(f"\n---------- layer with scaling = {scale} ----------", flush=True)
        try:
            out, _ = torch.compile(layer, backend="eager", fullgraph=True)(*inputs())
        except torch._dynamo.exc.TorchRuntimeError as error:  # the demo's point: show why compilation failed
            found = re.search(
                r"Expected a value of type '[^']+' for argument '\w+' but instead found type '\w+'", str(error)
            )
            print(f"compilation failed: {found.group(0) if found else str(error)[:300]}")

print("\n========== Dynamo counters ==========")
print("unique graphs compiled:", counters["stats"]["unique_graphs"])
print("graph breaks:          ", sum(counters["graph_break"].values()))
