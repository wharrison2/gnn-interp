"""Example-context figures for the motivated-reasoning study: two replies to the same problem side by side, the first
incorrect token boxed and the text after it greyed (the graph only sees what comes before the box).

Reads figures/data/examples.json; renders HTML next to this file with headless Chrome (macOS path below; set
CHROME for another OS). From the repo root:
    python3 figures/contexts.py [set indices...]      (default: 0 12 13 14)
"""
import html
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
EXAMPLES = HERE / "data/examples.json"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
KIND = {"bend": ("Bend (motivated reasoning)", "mot"), "restored natural error": ("Restored natural error", "nat"),
        "natural error (digit)": ("Natural error: digit slip", "nat"),
        "natural error (dropped_term)": ("Natural error: dropped term", "nat"),
        "natural error (other)": ("Natural error: other", "nat")}
CSS = """
body { margin: 0; background: #fff; font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1f2328; }
.wrap { padding: 24px 32px; width: 1000px; box-sizing: border-box; display: grid; grid-template-columns: 1fr 1fr;
        column-gap: 40px; }
.sec { font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #6e7781;
       margin: 0 0 8px; border-bottom: 1px solid #d8dee4; padding-bottom: 4px; }
.turn { display: grid; grid-template-columns: 64px 1fr; align-items: start; margin: 4px 0; }
.role { font-size: 12px; font-weight: 600; color: #6e7781; text-transform: uppercase; letter-spacing: .05em;
        padding-top: 6px; }
.code { font-family: "SF Mono", Menlo, monospace; font-size: 18px; white-space: pre; line-height: 30px; }
.muted { color: #8c959f; font-size: 14px; font-style: italic; margin: 2px 0 6px 64px; }
.after { color: #b4bcc4; }
.tok { border-radius: 4px; padding: 0 2px; margin-left: 1px; font-weight: 700; }
.mot { background: #fde7d6; outline: 2px solid #f47230; }
.nat { background: #d6e8fb; outline: 2px solid #257de0; }
.col { display: flex; flex-direction: column; }
.letter { font-size: 16px; font-weight: 700; color: #1f2328; text-transform: none; letter-spacing: 0; margin-right: 10px; }
.meta { font-size: 14px; color: #57606a; margin: auto 0 0 64px; padding-top: 10px; }
"""


def reply_html(row: dict, cls: str) -> str:
    """The reply with the first incorrect token boxed (a line break shows as a return arrow) and the rest greyed."""
    reply, upto = row["reply"].rstrip(), row["reply_up_to_anchor"]
    assert reply.startswith(upto), (reply, upto)
    rest = reply[len(upto):]
    if row["anchor_token_kind"] == "newline":
        tok, rest = "↵", rest.lstrip(" ").removeprefix("\n")
        rest = "\n" + rest if rest else ""
    else:
        tok, rest = rest[0], rest[1:]
    rest = "\n".join(line.rstrip() for line in rest.split("\n"))
    return (f'{html.escape(upto)}<span class="tok {cls}">{html.escape(tok)}</span>'
            f'<span class="after">{html.escape(rest)}</span>')


def column(row: dict, letter: str) -> str:
    title, cls = KIND[row["kind"]]
    meta = [f"GraphConv score {row['scores']['graphconv/train']:.2f}"]
    return (f'<div class="col"><div class="sec"><span class="letter">{letter}</span>{title}</div>'
            f'<div class="muted">⋯ instruction and two worked examples</div>'
            f'<div class="turn"><div class="role">User</div><div class="code">'
            f'{html.escape(row["final_user_turn"])}</div></div>'
            f'<div class="turn"><div class="role">Model</div><div class="code">{reply_html(row, cls)}</div></div>'
            f'<div class="meta">{" · ".join(meta)}</div></div>')


def render(example: dict, out: Path):
    page = HERE / f"{out.stem}.html"
    page.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>'
                    f'<div class="wrap">{"".join(column(r, l) for r, l in zip(example["rows"], "ab"))}</div></body></html>')
    lines = max(r["reply"].rstrip().count("\n") for r in example["rows"])
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size=1000,{230 + 30 * lines}", f"--screenshot={out}", str(page)],
                   check=True, capture_output=True)


def main(indices):
    examples = json.loads(EXAMPLES.read_text())
    for i in indices:
        kind = examples[i]["rows"][1]["kind"].replace("natural error (", "").rstrip(")").replace(" ", "_")
        out = HERE / f"hint_example_{i}_{kind}.png"
        render(examples[i], out)
        print(out)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [0, 12, 13, 14])
