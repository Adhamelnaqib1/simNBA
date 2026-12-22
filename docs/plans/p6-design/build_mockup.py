"""Build the throwaway Phase 6 design mockup from saved outputs (not app code)."""
import json
import sys
from pathlib import Path

nets = [float(x) for x in Path(sys.argv[1]).read_text().split(",")]
W, H, LO, HI = 640, 246, -16, 14
BIN, R = 0.5, 3.4


def x(v: float) -> float:
    return round((v - LO) / (HI - LO) * W, 1)


stack: dict[int, int] = {}
dots = []
for n in nets:
    b = round(n / BIN)
    k = stack.get(b, 0)
    stack[b] = k + 1
    inside = 0.0 <= n <= 13.9
    dots.append(
        f'<circle class="{"in" if inside else "out"}" cx="{x(b * BIN)}" cy="{H - 8 - k * 7.8:.1f}" r="{R}"/>'
    )

def widen(lo: float, hi: float) -> tuple[float, float]:
    mid, half = (lo + hi) / 2, 1.96 * (((hi - lo) / 3.92) ** 2 + 1.88**2) ** 0.5
    return round(mid - half, 1), round(mid + half, 1)


PLAYERS = [
    ("G", "Gilgeous-Alexander", 27.5, 3.9, 2.2, 5.7),
    ("G", "Wallace", 24.8, 0.5, -2.6, 3.3),
    ("C-F", "Holmgren", 23.9, 6.0, 3.3, 8.9),
    ("G", "Dort", 22.1, 3.1, 0.4, 5.2),
    ("G", "Joe", 18.3, 2.7, 0.1, 5.6),
    ("G", "Mitchell", 17.9, None, None, None),
    ("G", "Wiggins", 17.1, 1.6, -1.1, 4.4),
    ("F", "Ja. Williams", 15.6, -0.7, -3.4, 2.5),
    ("C-F", "Hartenstein", 13.7, 4.9, 2.6, 7.6),
    ("G", "Caruso", 12.4, 6.3, 4.0, 8.4),
    ("G-F", "J. Williams", 11.2, 2.3, -0.3, 5.3),
    ("G-F", "K. Williams", 10.2, 5.1, 2.9, 7.3),
]
# widen each player's range by the learned miss for one full share (plan M7)
PLAYERS = [
    (p, n, m, v, *((None, None) if v is None else widen(lo, hi)))
    for p, n, m, v, lo, hi in PLAYERS
]
SPOTS = [(250, 318), (392, 262), (292, 108), (88, 176), (438, 92)]


def px(v: float) -> float:
    return round((v + 6) / 18 * 120, 1)


def signed(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}{abs(v):.1f}"


mags = "".join(
    f'<li style="--x:{sx / 5:.2f}%;--y:{sy / 3.8:.2f}%"><button type="button" class="mag" aria-label="{name}, position {pos}, {mins} minutes. Move or replace">'
    f'<span class="disc{" two" if "-" in pos else ""}">{pos}</span><span class="tag">{name}</span></button></li>'
    for (pos, name, mins, *_), (sx, sy) in zip(PLAYERS[:5], SPOTS)
)
bench = "".join(
    f'<li><button type="button" class="mag small{" none" if net is None else ""}" aria-label="{name}, position {pos}"><span class="disc{" two" if "-" in pos else ""}">{pos}</span><span class="tag">{name}</span></button></li>'
    for pos, name, _, net, *_ in PLAYERS[5:]
)
rows = ""
for pos, name, mins, net, lo, hi in PLAYERS:
    if net is None:
        mark = '<span class="unrated">No rating yet, counted as 0</span>'
        val = "none"
    else:
        mark = (
            f'<svg class="rng" viewBox="0 0 120 16" width="120" height="16" role="img" aria-label="Range {signed(lo)} to {signed(hi)}">'
            f'<line class="zero" x1="{px(0)}" x2="{px(0)}" y1="0" y2="16"/>'
            f'<line class="bar" x1="{px(lo)}" x2="{px(hi)}" y1="8" y2="8"/><circle class="pt" cx="{px(net)}" cy="8" r="4"/></svg>'
            f'<span class="ends">{signed(lo)} to {signed(hi)}</span>'
        )
        val = signed(net)
    rows += f'<tr><td class="no">{pos}</td><th scope="row">{name}</th><td class="num">{mins:.1f}</td><td class="num {"strong" if net is not None else "nil"}">{val}</td><td class="range">{mark}</td></tr>'

planks = "".join(f'<line x1="{i * 12.5}" x2="{i * 12.5}" y1="0" y2="380"/>' for i in range(1, 40))
# half court, 10 units to the foot, baseline at the top; rim centre 5.25 ft in
court = f"""<svg viewBox="0 0 500 380" aria-hidden="true" preserveAspectRatio="none">
<rect class="wood" width="500" height="380"/><g class="planks">{planks}</g>
<rect class="paint" x="170" y="0" width="160" height="190"/>
<g class="lines"><rect x="170" y="0" width="160" height="190"/><circle cx="250" cy="190" r="60"/>
<path d="M30 0V140A237.5 237.5 0 0 0 470 140V0"/><path d="M210 40V52.5A40 40 0 0 0 290 52.5V40"/>
<line x1="220" x2="280" y1="40" y2="40"/><circle class="rim" cx="250" cy="52.5" r="7.5"/>
<path d="M170 70h-7M170 80h-7M170 110h-7M170 140h-7M330 70h7M330 80h7M330 110h7M330 140h7"/></g></svg>"""

axis = "".join(
    f'<text x="{x(v)}" y="{H + 14}" text-anchor="middle">{signed(v) if v else "0"}</text>'
    for v in (-15, -10, -5, 0, 5, 10)
).replace(".0", "")
chart = f"""<svg class="field" viewBox="0 0 {W} {H + 20}" role="img" aria-label="570 real team seasons by net rating. This team is projected at plus 7.4, range plus 2.9 to plus 11.0.">
<rect class="band" x="{x(2.9)}" y="0" width="{x(11.0) - x(2.9):.1f}" height="{H}"/>{"".join(dots)}
<line class="here" x1="{x(7.35)}" x2="{x(7.35)}" y1="0" y2="{H}"/><g class="axis">{axis}</g></svg>"""

tpl = (Path(__file__).parent / "mockup.template.html").read_text()
for key, val in {"MAGS": mags, "BENCH": bench, "ROWS": rows, "COURT": court, "CHART": chart}.items():
    tpl = tpl.replace("{{" + key + "}}", val)
(Path(__file__).parent / "mockup.html").write_text(tpl)
print(json.dumps({"dots": len(dots), "tallest": max(stack.values())}))
