"""Small drawings of what each track teaches, for the home cover's strip and the track cards.

Each drawing is an SVG in a viewBox `stops * 12` wide and 100 high. Shapes use currentColor (the
track's area hue, set by CSS) at different opacities, and one shape per drawing is in the accent
(class "art-hot": fill, or "art-hot-line": stroke), which CSS colours with --ember. Nothing here
animates, and every drawing is the same in both languages.
"""
import math

H = 100


def _ink(op):
    return f'fill="currentColor" fill-opacity="{op:.2f}"'


def _line(op, width=1.4):
    return f'fill="none" stroke="currentColor" stroke-opacity="{op:.2f}" stroke-width="{width}"'


HOT = 'class="art-hot"'
HOT_LINE = 'class="art-hot-line" fill="none"'


def _reads(w):        # a causal attention matrix, the diagonal lit
    n = 7
    s = min(w, H) / (n + 1)
    x0, y0 = (w - n * s) / 2, (H - n * s) / 2
    out = []
    for i in range(n):
        for j in range(i + 1):
            look = HOT if i == j else _ink(.35 + .55 * ((i * 3 + j * 5) % 7) / 7)
            out.append(f'<rect x="{x0 + j * s:.1f}" y="{y0 + i * s:.1f}" width="{s - 1.4:.1f}" height="{s - 1.4:.1f}" {look}/>')
    return out


def _learns(w):       # a loss curve going down
    pts = [(w * .08 + w * .84 * k / 9, H * .16 + H * .66 * (1 - math.exp(-k / 2.6)) + (k % 3) * 1.6) for k in range(10)]
    out = [f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" {_line(.95, 2.2)}/>']
    for k, (x, y) in enumerate(pts):
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 if k == 9 else 1.8}" {HOT if k == 9 else _ink(.75)}/>')
    return out


def _taught(w):       # chosen and rejected answers, pair by pair
    out = []
    for k in range(5):
        x = w * .08 + k * w * .18
        chosen, rejected = .38 + .1 * (k % 3), .2 + .07 * ((k + 1) % 3)
        out.append(f'<rect x="{x:.1f}" y="{H * (1 - chosen) - 8:.1f}" width="{w * .07:.1f}" height="{H * chosen:.1f}" {HOT if k == 2 else _ink(.9)}/>')
        out.append(f'<rect x="{x + w * .08:.1f}" y="{H * (1 - rejected) - 8:.1f}" width="{w * .07:.1f}" height="{H * rejected:.1f}" {_ink(.45)}/>')
    return out


def _check(w):        # scores as box plots
    out = []
    for k in range(5):
        x = w * .1 + k * w * .17
        mid, q = H * (.38 + .1 * ((k * 2) % 4)), H * .12
        out.append(f'<line x1="{x + 5:.1f}" x2="{x + 5:.1f}" y1="{mid - q * 2:.1f}" y2="{mid + q * 2:.1f}" {_line(.6)}/>')
        out.append(f'<rect x="{x:.1f}" y="{mid - q:.1f}" width="10" height="{q * 2:.1f}" {HOT_LINE if k == 2 else _line(.85)}/>')
        out.append(f'<line x1="{x:.1f}" x2="{x + 10:.1f}" y1="{mid:.1f}" y2="{mid:.1f}" {_line(1)}/>')
    return out


def _runs(w):         # the KV cache, one more block per token
    s = H / 9
    out = []
    for i in range(7):
        for j in range(i + 1):
            out.append(f'<rect x="{w * .1 + j * s * 1.1:.1f}" y="{H * .1 + i * s * 1.08:.1f}" width="{s:.1f}" height="{s * .8:.1f}" '
                       f'{HOT if j == i else _ink(.45 + .07 * j)}/>')
    return out


def _chips(w):        # a die of compute units, some busy
    cols, rows = 6, 5
    s = min(w / (cols + 1), H / (rows + 1))
    out = []
    for i in range(rows):
        for j in range(cols):
            busy = (i * 7 + j * 3) % 5 < 2
            out.append(f'<rect x="{(w - cols * s) / 2 + j * s:.1f}" y="{(H - rows * s) / 2 + i * s:.1f}" width="{s - 2:.1f}" height="{s - 2:.1f}" '
                       f'{HOT if (i, j) == (2, 3) else _ink(.8 if busy else .32)}/>')
    return out


def _runtime(w):      # prefill, then one decode step after another
    out = []
    for lane in range(4):
        y = H * .18 + lane * H * .18
        out.append(f'<rect x="{w * .06:.1f}" y="{y:.1f}" width="{w * (.24 + .08 * lane):.1f}" height="{H * .08:.1f}" {_ink(.75)}/>')
        for k in range(6 - lane):
            out.append(f'<rect x="{w * (.36 + .08 * lane) + k * w * .085:.1f}" y="{y:.1f}" width="{w * .05:.1f}" height="{H * .08:.1f}" '
                       f'{HOT if (lane, k) == (1, 2) else _ink(.45)}/>')
    return out


def _search(w):       # points, a query, its nearest neighbours
    pts = [(w * (.12 + .76 * ((k * 37) % 23) / 23), H * (.12 + .76 * ((k * 53) % 19) / 19)) for k in range(26)]
    qx, qy = w * .55, H * .46
    near = sorted(pts, key=lambda p: (p[0] - qx) ** 2 + (p[1] - qy) ** 2)[:3]
    out = [f'<line x1="{qx:.1f}" y1="{qy:.1f}" x2="{x:.1f}" y2="{y:.1f}" {HOT_LINE}/>' for x, y in near]
    out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" {_ink(.7)}/>' for x, y in pts]
    out.append(f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4" {HOT}/>')
    return out


def _agents(w):       # a loop of steps, one of them a tool call
    cx, cy, r = w / 2, H / 2, min(w, H) * .32
    nodes = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in (math.pi * 2 * k / 5 - math.pi / 2 for k in range(5))]
    out = [f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in nodes)}" {_line(.55)}/>']
    for k, (x, y) in enumerate(nodes):
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5 if k == 2 else 4}" {HOT if k == 2 else _ink(.85)}/>')
    tx, ty = nodes[2]
    out.append(f'<rect x="{tx + 7:.1f}" y="{ty - 5:.1f}" width="10" height="10" {HOT_LINE}/>')
    return out


def _vision(w):       # an image cut into patches, then a row of tokens
    s = min(w, H) * .17
    out = []
    for i in range(4):
        for j in range(4):
            out.append(f'<rect x="{w * .08 + j * s:.1f}" y="{H * .16 + i * s:.1f}" width="{s - 2:.1f}" height="{s - 2:.1f}" '
                       f'{HOT if (i, j) == (1, 2) else _ink(.3 + .55 * ((i + j) % 4) / 4)}/>')
    for k in range(6):
        out.append(f'<rect x="{w * .78:.1f}" y="{H * .12 + k * H * .13:.1f}" width="{w * .1:.1f}" height="{H * .07:.1f}" {_ink(.7)}/>')
    return out


def _embodied(w):     # a path ahead of a camera
    out = [f'<path d="M{w * .1:.1f},{H * .86:.1f} C{w * .35:.1f},{H * .8:.1f} {w * .45:.1f},{H * .3:.1f} {w * .9:.1f},{H * .18:.1f}" {_line(.75)} stroke-dasharray="3 3"/>',
           f'<path d="M{w * .1:.1f},{H * .86:.1f} l{w * .3:.1f},-{H * .22:.1f} l-{w * .05:.1f},{H * .3:.1f} z" {HOT_LINE}/>']
    out += [f'<circle cx="{w * (.3 + .17 * k):.1f}" cy="{H * (.66 - .14 * k):.1f}" r="2.6" {_ink(.9)}/>' for k in range(4)]
    return out


def _code(w):         # lines of code, one of them current
    out = []
    for k in range(8):
        indent = (0, 1, 1, 2, 2, 1, 0, 1)[k]
        out.append(f'<rect x="{w * .08 + indent * 8:.1f}" y="{H * .12 + k * H * .1:.1f}" width="{w * (.3 + .07 * ((k * 5) % 6)):.1f}" height="{H * .05:.1f}" '
                   f'{HOT if k == 4 else _ink(.65)}/>')
    return out


def _production(w):   # data, model, serving, and what comes back
    out = [f'<rect x="{w * (.05 + .33 * k):.1f}" y="{H * .34:.1f}" width="{w * .24:.1f}" height="{H * .22:.1f}" {HOT_LINE if k == 2 else _line(.8)}/>' for k in range(3)]
    out.append(f'<path d="M{w * .82:.1f},{H * .6:.1f} C{w * .8:.1f},{H * .9:.1f} {w * .2:.1f},{H * .9:.1f} {w * .17:.1f},{H * .6:.1f}" {_line(.6)} stroke-dasharray="3 3"/>')
    return out


def _design(w):       # a system in three tiers
    out = []
    for row, count in enumerate((1, 3, 2)):
        width = w * .76 / count
        for k in range(count):
            look = HOT_LINE if (row, k) == (1, 1) else _line(.8)
            out.append(f'<rect x="{w * .12 + k * width + 2:.1f}" y="{H * (.12 + .29 * row):.1f}" width="{width - 4:.1f}" height="{H * .16:.1f}" {look}/>')
    return out


def _bars(w):         # any other track: its stops as bars
    return [f'<rect x="{w * (.08 + .84 * k / 8):.1f}" y="{H * (.3 + .2 * (k % 3)):.1f}" width="{w * .06:.1f}" height="{H * (.5 - .2 * (k % 3)):.1f}" '
            f'{HOT if k == 4 else _ink(.6)}/>' for k in range(9)]


DRAW = {"reads": _reads, "learns": _learns, "taught": _taught, "check": _check, "runs": _runs, "hardware": _chips,
        "runtime": _runtime, "search": _search, "agents": _agents, "vision": _vision, "embodied": _embodied,
        "code": _code, "production": _production, "design": _design}


def svg(zone_id: str, stops: int) -> str:
    """The drawing for one track, `stops * 12` wide; it scales to its box and keeps its shape."""
    width = max(stops, 3) * 12
    shapes = DRAW.get(zone_id, _bars)(width)
    return (f'<svg class="art" viewBox="0 0 {width} {H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true" focusable="false">'
            + "".join(shapes) + "</svg>")
