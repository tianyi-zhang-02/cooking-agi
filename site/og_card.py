#!/usr/bin/env python3
"""Render the cards chat apps and social sites show when a page of this site is
shared: static/og.png for Chinese pages and static/og.en.png for English pages.
Run it by hand after changing the site title or tagline:

    python3 site/og_card.py

The PNGs are committed, so the CI build needs neither Pillow nor a CJK font. Each
card repeats the site's own look: a white page, the slate-blue brand tile from the
top bar, the title in near-black and the tagline in grey. The Chinese card leads with
the Chinese title; the English card with the English one.
"""
from __future__ import annotations

import glob
import tomllib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parent
OUT = SITE / "static" / "og.png"        # Chinese pages
OUT_EN = SITE / "static" / "og.en.png"  # English pages
W, H = 1200, 630

PAPER = (255, 255, 255)      # --paper
INK = (29, 29, 31)           # --ink
MUTED = (110, 110, 115)      # --faint
BLUE = (53, 95, 123)         # the brand tile: the slate blue the top bar renders (#355F7B)

FONT_PATHS = (
    glob.glob("/System/Library/AssetsV2/**/PingFang.ttc", recursive=True)
    + ["/System/Library/Fonts/PingFang.ttc",
       "/System/Library/Fonts/Hiragino Sans GB.ttc",
       "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
       "/System/Library/Fonts/Helvetica.ttc",
       "/System/Library/Fonts/Supplemental/Arial.ttf",
       "/System/Library/Fonts/Menlo.ttc"]
)


def font(size: int, families: tuple[str, ...], styles: tuple[str, ...]) -> ImageFont.FreeTypeFont:
    """The first installed face whose family and style match, probing every face of each collection."""
    for path in FONT_PATHS:
        if not Path(path).exists():
            continue
        for style in styles:
            for index in range(48):
                try:
                    face = ImageFont.truetype(path, size, index=index)
                except (OSError, IndexError, ValueError):
                    break
                family, face_style = face.getname()
                if any(f in family for f in families) and face_style == style:
                    return face
    return ImageFont.load_default(size)


def brand(draw, x, y, size):
    """The top bar's mark: an open book in white on a slate-blue rounded tile."""
    draw.rounded_rectangle([x, y, x + size, y + size], radius=size * .28, fill=BLUE)
    k = size / 28 * .8
    ox, oy = x + size * .1, y + size * .1
    point = lambda px, py: (ox + px * k, oy + py * k)
    width = max(2, round(size / 15))
    for side in (1, -1):                      # two pages meeting at the spine
        outer = 14 - side * 9.5
        draw.line([point(outer, 6.5), point(outer, 18.8), point(14 - side * 2.7, 18.8), point(14, 21.5)], fill="white", width=width, joint="curve")
        draw.line([point(outer, 6.5), point(14 - side * 2.7, 6.5), point(14, 9.2), point(14, 21.5)], fill="white", width=width, joint="curve")


def card(out: Path, name, headline, lines) -> None:
    """One card: the brand row (tile and the other language's name), the headline, the taglines.
    Each text is (text, font)."""
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    x0 = 96
    brand(d, x0, 96, 64)
    d.text((x0 + 84, 110), name[0], font=name[1], fill=INK)
    d.text((x0 - 6, 238), headline[0], font=headline[1], fill=INK)
    for (text, face), y in zip(lines, (404, 468)):
        d.text((x0, y), text, font=face, fill=MUTED)
    img.save(out, optimize=True)
    print(f"wrote {out.relative_to(SITE.parent)} ({out.stat().st_size // 1024} KB)")


def main() -> None:
    site = tomllib.loads((SITE / "nav.toml").read_text(encoding="utf-8"))["site"]
    name = font(34, ("Helvetica Neue", "Helvetica", "Arial"), ("Medium", "Bold", "Regular"))
    cjk_name = font(34, ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK"), ("Semibold", "Medium", "Bold", "Regular"))
    cjk_bold = font(112, ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK"), ("Semibold", "Medium", "Bold", "Regular"))
    cjk = font(40, ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK"), ("Regular", "Light"))
    latin = font(30, ("Helvetica Neue", "Helvetica", "Arial"), ("Regular",))
    latin_line = font(40, ("Helvetica Neue", "Helvetica", "Arial"), ("Regular",))

    card(OUT, (site["title_en"], name), (site["title_zh"], cjk_bold),
         [(site["tagline_zh"], cjk), (site["tagline_en"], latin)])
    # the same headline face as the Chinese card, so "AGI" looks the same on both
    card(OUT_EN, (site["title_zh"], cjk_name), (site["title_en"], cjk_bold),
         [(site["tagline_en"], latin_line)])


if __name__ == "__main__":
    main()
