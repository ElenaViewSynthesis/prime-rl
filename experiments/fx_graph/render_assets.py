"""Render the FX graphs and the recompile demos as PNG screenshots in assets/dynamo_graphs/.

    python experiments/fx_graph/render_assets.py

Needs Pygments and Pillow. Graphs come from the saved captures/; the recompile demos are run live with show_fx.py.
For readability the images drop FX's `; x = None` deletion markers and its `# File:` source comments, wrap long
lines, and replace absolute paths with repo-relative ones.
"""

import difflib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import DiffLexer, PythonLexer, TextLexer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "assets" / "dynamo_graphs"
WIDTH = 150
FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"


def sections(capture: Path) -> dict[str, str]:
    """Split a show_fx.py capture into {section title: body} at its `========== title ==========` headers."""
    parts = re.split(r"^=+ (.+?) =+$", capture.read_text(encoding="utf-8"), flags=re.M)
    return {title: body.strip("\n") for title, body in zip(parts[1::2], parts[2::2])}


def wrap(line: str, prefix: str = "") -> list[str]:
    """Wrap at a word boundary; continuation lines are indented past the first and repeat `prefix` (a diff marker)."""
    body = line[len(prefix) :]
    indent = len(body) - len(body.lstrip())
    pieces = textwrap.wrap(body, WIDTH, subsequent_indent=" " * (indent + 8), break_long_words=False) or [""]
    pieces[0] = " " * indent + pieces[0].lstrip() if not pieces[0].startswith(" " * indent) else pieces[0]
    return [prefix + piece for piece in pieces]


def clean(code: str, wrapped: bool = True) -> str:
    """Drop FX's `; a = b = None` deletion markers and its source comments, optionally wrapping long lines."""
    lines = []
    for line in code.splitlines():
        if line.strip().startswith("#") or not line.strip():
            continue
        line = re.sub(r";\s+[\w =]+= None$", "", line)
        lines += wrap(line) if wrapped else [line]
    return "\n".join(lines)


def scrub_paths(text: str) -> str:
    """Repo-relative paths, so no machine-specific directory ends up in an image."""
    text = text.replace(str(REPO) + "\\", "").replace(str(REPO) + "/", "")
    text = re.sub(r"[A-Za-z]:\\[^\s\"']*?\\(site-packages)\\", r"\1/", text)
    text = re.sub(r"/[^\s\"']*?/(site-packages)/", r"\1/", text)
    return text.replace("\\", "/")


def render(name: str, title: str, body: str, lexer, highlight_pattern: str | None = None) -> None:
    """One PNG: a title comment, then the body, with matching lines highlighted."""
    text = f"# {title}\n\n{body}\n"
    hl_lines = []
    if highlight_pattern:
        lines = text.splitlines()
        indent = [len(line) - len(line.lstrip()) for line in lines]
        for n, line in enumerate(lines):
            if re.search(highlight_pattern, line):
                hl_lines.append(n + 1)
                follower = n + 1
                while follower < len(lines) and indent[follower] > indent[n] + 4:  # wrapped continuation lines
                    hl_lines.append(follower + 1)
                    follower += 1
    formatter = ImageFormatter(
        font_name=FONT,
        font_size=15,
        style="monokai",
        line_numbers=True,
        line_number_bg="#1e1f1c",
        line_number_fg="#75715e",
        hl_lines=hl_lines,
        hl_color="#49483e",
        image_pad=16,
    )
    path = OUT / f"{name}.png"
    path.write_bytes(highlight(text, lexer, formatter))
    print(f"wrote {path.relative_to(REPO)}")


def recompile_demo(*flags: str) -> str:
    """show_fx.py --recompile-demo, keeping the layer headers, recompile log lines, failure and counters."""
    result = subprocess.run(
        [sys.executable, "-I", "-u", str(HERE / "show_fx.py"), "--recompile-demo", *flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # one stream, so the log lines keep their place between the prints
        text=True,
        encoding="utf-8",
    )
    keep = []
    for line in result.stdout.splitlines():
        line = re.sub(r"^[VWI]\d{4} [\d:.]+ \d+ \S+\] \[\d+/\d+\] ", "", line)  # torch logging prefix
        line = re.sub(r"\s+# return self\._opoverload.*$", "", line)
        if re.match(r"(-{10}|\[__recompiles\]|compilation failed|unique graphs|graph breaks)", line):
            keep.append(scrub_paths(line))
    order = [line for line in keep if not line.startswith(("unique", "graph breaks"))]
    counters = [line for line in keep if line.startswith(("unique", "graph breaks"))]
    return "\n".join(order + [""] + counters)


OUT.mkdir(parents=True, exist_ok=True)
fix = sections(HERE / "captures" / "fx_fix_branch.txt")
main = sections(HERE / "captures" / "fx_main_8718eba82.txt")
dynamo, forward, backward = (
    "Dynamo FX graph (forward, as traced)",
    "AOTAutograd forward graph (ATen ops)",
    "AOTAutograd backward graph (ATen ops)",
)
attention = r"prime_rl_attn"

render("01_dynamo_fx_graph_fix_branch", "Dynamo FX graph: FlashAttention (FA4) layer, fix branch (PR #5204)",
       clean(fix[dynamo]), PythonLexer(), attention)  # fmt: skip
render("02_dynamo_fx_graph_main", "Dynamo FX graph: FlashAttention (FA4) layer, upstream main 8718eba82",
       clean(main[dynamo]), PythonLexer(), attention)  # fmt: skip
render("03_aot_forward_graph_fix_branch", "AOTAutograd forward graph (ATen ops), fix branch",
       clean(fix[forward]), PythonLexer(), attention)  # fmt: skip
render("04_aot_backward_graph_fix_branch", "AOTAutograd backward graph (ATen ops), fix branch",
       clean(fix[backward]), PythonLexer(), attention)  # fmt: skip

diff_lines = ["--- upstream main 8718eba82", "+++ fix branch (PR #5204)"]
for title in (dynamo, forward, backward):
    main_code, fix_code = (clean(graphs[title], wrapped=False).splitlines() for graphs in (main, fix))
    changed = [line for line in difflib.unified_diff(main_code, fix_code, n=0, lineterm="") if line[:1] in "+-"]
    diff_lines.append(f"@@ {title} @@")
    for line in changed[2:]:  # skip difflib's own ---/+++ header
        diff_lines += wrap(line, prefix=line[0])
diff = "\n".join(diff_lines)
render("05_attention_nodes_main_vs_fix", "Every code line that differs between main and the fix branch: softmax_scale",
       diff, DiffLexer())  # fmt: skip

render("06_recompile_demo_symfloat_failure",
       "show_fx.py --recompile-demo (Dynamo defaults: specialize_float=False, automatic dynamic)",
       recompile_demo(), TextLexer(), r"self\.scaling ==|compilation failed")  # fmt: skip
render("07_recompile_demo_specialize_float", "show_fx.py --recompile-demo --specialize-float",
       recompile_demo("--specialize-float"), TextLexer(), r"self\.scaling ==|unique graphs")  # fmt: skip
