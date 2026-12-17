"""Render the fairgov banner (1280x640 GitHub social-preview size, saved at 2x).

    python docs/assets/make_banner.py   # needs: pip install cairosvg

Numbers in the chart are from the committed lending case study (examples/lending/report).
"""

from pathlib import Path

import cairosvg

W, H = 1280, 640
BG, INK, MUTED, GRID, CARD = "#0B111F", "#E9EDF5", "#8B95AA", "#19212F", "#111A2C"
RED, AMBER, TEAL, GREEN = "#F87171", "#F5B942", "#2DD4BF", "#4ADE80"
OUT = Path(__file__).parent
MONO, SANS = "DejaVu Sans Mono", "Inter"

# true positive rate by region: baseline vs selected mitigation (drop proxy + reweigh)
BASE = {"metro": 0.856, "regional": 0.784, "remote": 0.588}
FIXED = {"metro": 0.827, "regional": 0.811, "remote": 0.761}

s: list[str] = []
a = s.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a('<defs><radialGradient id="g" cx="74%" cy="46%" r="62%"><stop offset="0" stop-color="#16263B"/>'
  f'<stop offset="1" stop-color="{BG}"/></radialGradient></defs>')
a(f'<rect width="{W}" height="{H}" fill="url(#g)"/>')
for x in range(20, W, 32):
    for y in range(20, H, 32):
        a(f'<circle cx="{x}" cy="{y}" r="1" fill="{GRID}"/>')

# ---- mark: balance scale inside a shield outline
mx, my = 80, 150
a(f'<g transform="translate({mx},{my})" fill="none" stroke-linecap="round" stroke-linejoin="round">'
  f'<path d="M40 0 L78 12 V40 C78 62 62 76 40 84 C18 76 2 62 2 40 V12 Z" stroke="{INK}" stroke-width="5"/>'
  f'<line x1="40" y1="18" x2="40" y2="64" stroke="{TEAL}" stroke-width="4"/>'
  f'<line x1="20" y1="28" x2="60" y2="28" stroke="{TEAL}" stroke-width="4"/>'
  f'<path d="M14 46 L20 30 L26 46 Z" stroke="{TEAL}" stroke-width="3"/>'
  f'<path d="M54 46 L60 30 L66 46 Z" stroke="{TEAL}" stroke-width="3"/>'
  f'<line x1="30" y1="64" x2="50" y2="64" stroke="{TEAL}" stroke-width="4"/></g>')
a(f'<text x="80" y="{my + 162}" font-family="Inter Display" font-weight="800" font-size="84" fill="{INK}" '
  f'letter-spacing="-2">fairgov</text>')
a(f'<text x="80" y="{my + 210}" font-family="{SANS}" font-weight="500" font-size="27" fill="{MUTED}">'
  f'Fairness you can measure.</text>')
a(f'<text x="80" y="{my + 244}" font-family="{SANS}" font-weight="500" font-size="27" fill="{MUTED}">'
  f'Governance you can evidence.</text>')
chips = ["Bootstrap CIs", "Intersectional", "Policy-as-code gate", "EU AI Act · AU · NIST"]
x, y = 80, my + 306
for c in chips:
    w = len(c) * 8.6 + 32
    if x + w > 600:
        x, y = 80, y + 46
    a(f'<rect x="{x}" y="{y - 24}" width="{w}" height="34" rx="17" fill="{CARD}" stroke="#27324A"/>')
    a(f'<text x="{x + 15}" y="{y - 1}" font-family="{SANS}" font-weight="600" font-size="16" fill="#C9D1E3">{c}</text>')
    x += w + 10

# ---- right: before/after chart + gate
cx, cy, cw = 680, 70, 540
a(f'<rect x="{cx}" y="{cy}" width="{cw}" height="500" rx="16" fill="{CARD}" stroke="#25304A"/>')
a(f'<text x="{cx + 26}" y="{cy + 36}" font-family="{MONO}" font-size="14" fill="{MUTED}">'
  f'Approval rate of applicants who repay · by region</text>')

px, py, pw, ph = cx + 60, cy + 70, cw - 100, 250
lo, hi = 0.5, 0.9


def ypos(v: float) -> float:
    return py + ph - (v - lo) / (hi - lo) * ph


for t in (0.5, 0.6, 0.7, 0.8, 0.9):
    yy = ypos(t)
    a(f'<line x1="{px}" y1="{yy}" x2="{px + pw}" y2="{yy}" stroke="#222C40" stroke-width="1"/>')
    a(f'<text x="{px - 10}" y="{yy + 5}" text-anchor="end" font-family="{MONO}" font-size="12" '
      f'fill="{MUTED}">{int(t * 100)}%</text>')
groups = list(BASE)
slot = pw / len(groups)
bw = 46
for i, g in enumerate(groups):
    gx = px + slot * i + slot / 2
    for j, (vals, col) in enumerate(((BASE, "#4B5873"), (FIXED, TEAL))):
        bx = gx - bw - 4 + j * (bw + 8)
        v = vals[g]
        a(f'<rect x="{bx}" y="{ypos(v)}" width="{bw}" height="{py + ph - ypos(v)}" rx="5" fill="{col}"/>')
        a(f'<text x="{bx + bw / 2}" y="{ypos(v) - 8}" text-anchor="middle" font-family="{MONO}" font-size="12" '
          f'fill="{INK if j else MUTED}">{v:.0%}</text>')
    a(f'<text x="{gx}" y="{py + ph + 24}" text-anchor="middle" font-family="{SANS}" font-weight="600" '
      f'font-size="15" fill="#C9D1E3">{g}</text>')
lx, ly = px, py + ph + 52
a(f'<rect x="{lx}" y="{ly - 11}" width="14" height="14" rx="3" fill="#4B5873"/>')
a(f'<text x="{lx + 22}" y="{ly + 1}" font-family="{SANS}" font-size="14" fill="{MUTED}">trained on biased labels</text>')
a(f'<rect x="{lx + 210}" y="{ly - 11}" width="14" height="14" rx="3" fill="{TEAL}"/>')
a(f'<text x="{lx + 232}" y="{ly + 1}" font-family="{SANS}" font-size="14" fill="{MUTED}">proxy removed + reweighed</text>')

# gate rows
gy = cy + 410
rows = [
    ("FG-01  TPR gap, region   ≤ 0.08", "0.268", "BLOCK", RED, "0.066", "PASS", GREEN),
    ("FG-02  calibration, region ≤ 0.08", "0.154", "BLOCK", RED, "0.058", "PASS", GREEN),
]
for k, (label, v0, s0, c0, v1, s1, c1) in enumerate(rows):
    yy = gy + k * 34
    a(f'<text x="{cx + 26}" y="{yy}" font-family="{MONO}" font-size="13" fill="#C9D1E3">{label}</text>')
    a(f'<text x="{cx + 300}" y="{yy}" font-family="{MONO}" font-size="13" fill="{c0}">{v0} {s0}</text>')
    a(f'<text x="{cx + 405}" y="{yy}" font-family="{MONO}" font-size="13" fill="{MUTED}">→</text>')
    a(f'<text x="{cx + 430}" y="{yy}" font-family="{MONO}" font-size="13" fill="{c1}">{v1} {s1}</text>')
a("</svg>")

svg = "\n".join(s)
(OUT / "fairgov-banner.svg").write_text(svg)
cairosvg.svg2png(bytestring=svg.encode(), write_to=str(OUT / "fairgov-banner.png"), output_width=W * 2,
                 output_height=H * 2)
print("wrote", OUT / "fairgov-banner.png")
