"""The word "astilbe" as letter outlines, as SVG.

The letters are drawn, not set in a font, so the wordmark looks the same wherever it is rendered. They stand on
a baseline at y = 100 with an x-height of 74, ascenders reaching y = 0 and stems 14 wide. ``a``, ``s`` and ``i``
are the outlines of the wordmark of muscari, a sibling project; ``t``, ``l``, ``b`` and ``e`` are drawn to match
(``b`` and ``e`` with strokes 13.6 wide, as muscari's ``s`` and ``c``). Imported by ``make_wordmark.py``.
"""

from __future__ import annotations

STROKE = 13.6
A_PATH = (  # the bowl's counter is a second contour, cut out with the even-odd rule
    "M3 39 C13 27 23 24 36 24 Q68 24 68 54 V100 H55 V89 Q47 102 27 102 C-8 102 -11 56 29 56 H54 V54 "
    "C54 34 28 30 13 48 Z M54 67 H30 C8 67 10 90 29 90 Q54 90 54 67 Z"
)
S_PATH = (
    "M46 45 C44 36 36 31 26 31 C14 31 7 37 7 46 C7 55 15 59 27 62 C39 65 47 70 47 79 C47 89 38 95 26 95 "
    "C14 95 6 89 4 80"
)
T_PATH = "M8 8 H22 V26 H38 V39 H22 V80 Q22 88 30 88 H38 V100 H28 Q8 100 8 82 V39 H0 V26 H8 Z"
I_PATH = "M0 26 H14 V100 H0 Z M-2 8 a9 9 0 1 0 18 0 a9 9 0 1 0 -18 0 Z"
L_PATH = "M0 0 H14 V100 H0 Z"
B_STEM = "M0 0 H14 V100 H0 Z"
B_BOWL = "M13.4 63 A25 32.2 0 1 0 63.4 63 A25 32.2 0 1 0 13.4 63 Z"
E_PATH = "M6.8 63 H56.4 A25 32.2 0 1 0 51 83"

# Each letter: its path, how it is painted, a transform within its own box, and the advance to the next letter.
FILL, CUT, LINE = "nonzero", "evenodd", "line"
LETTERS = (
    (A_PATH, CUT, "", 68 + 16),
    (S_PATH, LINE, "", 53 + 11),
    (T_PATH, FILL, "", 38 + 12),
    (I_PATH, FILL, "", 14 + 16),
    (L_PATH, FILL, "", 14 + 16),
    (B_STEM, FILL, "", 0),
    (B_BOWL, LINE, "", 70 + 13),
    (E_PATH, LINE, "", 63),
)
WIDTH = sum(advance for *_, advance in LETTERS)
OVERHANG = 0  # the last letter, e, ends inside its advance


def letter(path: str, paint: str, transform: str, x: float, ink: str) -> str:
    """One letter as an SVG path.

    Args:
        path: The path data, in the letter's own box.
        paint: ``LINE`` for a stroke ``STROKE`` wide, otherwise the fill rule of a filled outline.
        transform: A transform within the letter's box, or an empty string.
        x: Where the letter's box starts.
        ink: The colour.
    """
    place = " ".join(part for part in (f"translate({x:g} 0)" if x else "", transform) if part)
    moved = f' transform="{place}"' if place else ""

    if paint == LINE:
        return f'<path fill="none" stroke="{ink}" stroke-width="{STROKE}"{moved} d="{path}"/>'

    return f'<path fill="{ink}" fill-rule="{paint}"{moved} d="{path}"/>'


def word(x0: float, y0: float, scale: float, ink: str) -> str:
    """The word as an SVG group.

    Args:
        x0: The left of the letters' box.
        y0: The top of the letters' box; the baseline is ``100 * scale`` below it.
        scale: The size of one unit of the letters.
        ink: The colour.
    """
    parts, x = [f'<g transform="translate({x0:g} {y0:g}) scale({scale:g})">'], 0.0

    for path, paint, transform, advance in LETTERS:
        parts.append(letter(path, paint, transform, x, ink))
        x += advance

    parts.append("</g>")
    return "\n".join(parts)
