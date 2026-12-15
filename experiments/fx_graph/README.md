# torch.compile FX graphs of prime-rl's FlashAttention layer

Personal notes and scripts; this branch (`exp/fx-graph-inspection`) is not meant to be merged. It sits on top of
`fix/flash-attention-softmax-scale` (PR #5204), which makes `FlashAttention` pass `self.scaling` to the kernel.

## Files

| File | What it is |
|---|---|
| `show_fx.py` | Compiles prime-rl's `FlashAttention` (FA4) layer and prints every graph `torch.compile` builds for it. |
| `standin_flash_attn.py` | fp32 CPU stand-ins for the FA2/FA3/FA4 libraries, so the captured graph can run on a machine without a GPU. |
| `captures/fx_fix_branch.txt` | The captured graphs on the fix branch. |
| `captures/fx_main_8718eba82.txt` | The same capture on upstream `main` at `8718eba82`, before the fix. |
| `render_assets.py` | Renders the captures and the recompile demos as PNG screenshots into `assets/dynamo_graphs/`. |
| `assets/dynamo_graphs/*.png` | The screenshots; see [Screenshots](#screenshots). |

```bash
python experiments/fx_graph/show_fx.py                                     # CPU, stand-in kernels
python experiments/fx_graph/show_fx.py --scale 0.234                       # non-default softmax scale
python experiments/fx_graph/show_fx.py --recompile-demo                    # guards and the SymFloat failure
python experiments/fx_graph/show_fx.py --recompile-demo --specialize-float # the same, floats kept constant
python experiments/fx_graph/show_fx.py --cuda                              # real FA4 on an SM90/SM100 GPU
python experiments/fx_graph/show_fx.py --checkout /path/to/other/prime-rl  # e.g. main, to compare
python experiments/fx_graph/render_assets.py                               # regenerate the screenshots
```

On CPU `show_fx.py` needs only torch (plus transformers and jaxtyping, which prime-rl's imports pull in).
`render_assets.py` also needs Pygments and Pillow.

## Screenshots

`render_assets.py` makes these from `captures/` and from live runs of `show_fx.py --recompile-demo`. For
readability it drops FX's `; a = b = None` deletion markers and its `# File:` source comments, wraps long lines, and
makes every path repo-relative. Highlighted lines are the attention nodes, the failed guard, and the result each demo
turns on.

**1. Dynamo FX graph, fix branch.** The whole `FlashAttention` layer as one graph: q/k/v projections, head split,
inlined RoPE, the attention custom op with `softmax_scale = 0.125`, head merge, `o_proj`.

![Dynamo FX graph, fix branch](assets/dynamo_graphs/01_dynamo_fx_graph_fix_branch.png)

**2. Dynamo FX graph, upstream `main`.** Identical except for the attention node, which passes `None` as the scale.

![Dynamo FX graph, main](assets/dynamo_graphs/02_dynamo_fx_graph_main.png)

**3. AOTAutograd forward graph.** The same layer lowered to ATen ops; the attention op keeps `0.125`.

![AOTAutograd forward graph](assets/dynamo_graphs/03_aot_forward_graph_fix_branch.png)

**4. AOTAutograd backward graph.** The generated backward. The attention backward op gets the same `0.125`, so the
kernel recomputes the probabilities at the scale the forward used.

![AOTAutograd backward graph](assets/dynamo_graphs/04_aot_backward_graph_fix_branch.png)

**5. `main` vs the fix branch.** Every code line that differs across the three graphs: only the scale argument.

![Attention nodes, main vs fix](assets/dynamo_graphs/05_attention_nodes_main_vs_fix.png)

**6. Recompile demo, Dynamo defaults.** Layer 2 reuses layer 1's graph. Layer 3 fails the guard `self.scaling ==
0.125`, and the recompile turns the float into a `SymFloat`, which the custom op rejects.

![Recompile demo, SymFloat failure](assets/dynamo_graphs/06_recompile_demo_symfloat_failure.png)

**7. Recompile demo, `specialize_float=True`.** The same guard failure now compiles a second graph: 2 graphs, 0 breaks.

![Recompile demo, specialize_float](assets/dynamo_graphs/07_recompile_demo_specialize_float.png)

## The pipeline: Dynamo, AOTAutograd, Inductor

1. **TorchDynamo.** On the first call of a compiled function, Dynamo hooks Python's frame evaluation (PEP 523) and
   reads `forward`'s bytecode. It records every tensor op into an **FX graph**: a flat list of ops plus the data flow
   between them. Tracing runs on **fake tensors**, which carry shapes and dtypes but no data, so custom ops only need
   their `register_fake` shape function. That is why capture works without a GPU.
2. **Guards.** Dynamo caches the graph together with guards: conditions on input shapes and dtypes, and on the values
   of Python constants it baked in. Later calls check the guards and reuse the graph. A failed guard means a
   **recompile**.
3. **AOTAutograd.** Lowers the graph to ATen ops and traces autograd ahead of time, splitting it into a **forward
   graph** and a **backward graph**.
4. **TorchInductor**, the default backend, turns those graphs into fused Triton or C++ kernels. A custom backend can
   replace it; `show_fx.py` uses one that prints the graphs and runs them unchanged.

A **graph break** happens when Dynamo cannot trace something: an unsupported Python construct, data-dependent control
flow, or an opaque `autograd.Function` such as FA4's own wrapper. Dynamo then splits the code, compiling the part
before the break and running the rest eagerly. With `fullgraph=True` a break is an error instead. prime-rl wraps every
FlashAttention version in a `torch.library.custom_op` (`prime_rl_attn::flash_attn_*`, PR #3754) so that Dynamo sees
one opaque node instead of breaking on it.

## Triggering Dynamo

```python
compiled = torch.compile(module, fullgraph=True)  # or module.compile(fullgraph=True), in place
compiled(x)  # first call: trace, compile, store guards
compiled(x)  # later calls: check guards, run the cached code
```

In prime-rl compilation is on by default. The trainer's `model.compile` defaults to `CompileConfig()`; setting it to
`None` runs eagerly. `setup_model` compiles each decoder layer separately, in place, in
`src/prime_rl/trainer/model.py`:

```python
layer.compile(fullgraph=compile_config.fullgraph, mode=compile_config.mode)
```

`fullgraph` defaults to `false`. To make any graph break an error, set it in the trainer config:

```toml
[model.compile]
fullgraph = true
```

## Viewing the graphs

| How | What you get |
|---|---|
| A custom backend: `torch.compile(m, backend=fn)`, where `fn(gm, inputs)` calls `gm.print_readable()` | The Dynamo FX graph as Python code, with shapes. `show_fx.py` does this. |
| `aot_autograd(fw_compiler=..., bw_compiler=...)` inside that backend | The ATen forward and backward graphs. `show_fx.py` does this too. |
| `TORCH_LOGS="graph_code"` / `"graph"` / `"aot_graphs"` / `"output_code"` | Dynamo graph as code / as a table / AOT forward and backward / Inductor's generated kernels |
| `TORCH_LOGS="graph_breaks,recompiles"` | Each graph break and each recompile, with its reason |
| `torch._dynamo.explain(m)(x)` | `graph_count`, `graph_break_count`, `break_reasons`, `graphs` |
| `TORCH_COMPILE_DEBUG=1` | Every graph and generated kernel dumped to `torch_compile_debug/` |
| `TORCH_TRACE=/tmp/trace` then `tlparse /tmp/trace` | An HTML report of frames, graphs, guards, breaks and recompiles |
| `torch._dynamo.utils.counters` | `counters["stats"]["unique_graphs"]` and `counters["graph_break"]`, which `test_compile.py` checks |

## What the graphs show for PR #5204

The whole layer traces to one graph with no breaks: the q/k/v projections, the head split, RoPE inlined
(slice, negate, concat, `q*cos + rotate_half(q)*sin`), then the attention node, the head merge and `o_proj`. The
attention node's arguments are `(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal,
window_left, window_right, softmax_scale, learnable_sink)`.

On the fix branch, from `captures/fx_fix_branch.txt`:

```python
torch.ops.prime_rl_attn.flash_attn_4_varlen.default(q, k, v, cu, cu, None, None, True, None, None, 0.125, None)
torch.ops.prime_rl_attn.flash_attn_4_varlen_backward.default(dout, q, k, v, out, lse, cu, cu, None, None, True, None, None, 0.125, None)
```

On `main`, from `captures/fx_main_8718eba82.txt`, the same two nodes carry `None` where the branch has `0.125`. FA4
then falls back to its own `1/sqrt(head_dim)`, whatever `layer.scaling` says. Those two nodes and the AOT forward copy
of the first are the only code lines that differ between the two captures. The backward node gets the same scale as
the forward, so the kernel recomputes the attention probabilities at the scale the forward used.

## Guards and recompiles: `--recompile-demo`

The demo compiles three `FlashAttention` layers with scales 0.125, 0.125 and 0.25. All three run the same `forward`
code object, so they share one cache entry.

- **Layer 2** passes the guard `self.scaling == 0.125` and reuses layer 1's graph.
- **Layer 3** fails it:

  ```
  Recompiling function forward ... triggered by the following guard failure(s):
  - 0/0: self.scaling == 0.125
  ```

- **With Dynamo's defaults** (`specialize_float=False`, `automatic_dynamic_shapes=True`), that recompile stops baking
  the float in and makes it dynamic, a `SymFloat`. The custom op's schema declares `float?`, so compilation fails:

  ```
  Expected a value of type 'Optional[float]' for argument 'softmax_scale' but instead found type 'SymFloat'
  ```

- **With `torch._dynamo.config.specialize_float = True`**, layer 3 compiles a second graph instead: 2 graphs, 0 breaks.

What this means for prime-rl: every in-repo model uses one scale for all layers of a kind, so no model hits this and
`test_compile.py` passes with one graph per decoder-layer kind. A model whose same-kind layers had different scales
would fail to compile at the second distinct scale. The same applies to GPT-OSS, which already passed
`softmax_scale=self.scaling` before #5204.

## Related terms

- **Ulysses context parallelism.** Each GPU holds a slice of the sequence. An all-to-all gives each GPU the full
  sequence for a subset of heads, attention runs as usual, and a second all-to-all returns the outputs to sequence
  slices. In prime-rl, `substitute_ulysses_attn` installs a closure that does this around the FA call; #5204 made that
  closure pass the scale too.
- **MLA (Multi-head Latent Attention)** and **sparse MLA.** DeepSeek-V3 and GLM-5 compress keys and values into a
  small latent vector, and their sparse variant attends only to the top-k tokens an indexer picks. prime-rl runs these
  through its own sparse kernels (`sparse_mla`, `dsv4_sparse_attn`), not FlashAttention. The GLM-5 YaRN scale gap there
  is issue #5205.
