"""The astilbe mark, as SVG.

A plume of small round flowers on a stem between a pair of strap leaves, in two flat tones, so that it reads on
light and dark grounds. The plume is drawn in tiers that widen downwards, and the flower at the tip is pale, as the
plume opens from below. Each flower stands for one vector of a multi-vector model: one per token of a text. The
outline holds at 24 pixels. Imported by ``make_logo.py``,
``make_wordmark.py`` and ``make_social_preview.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SIZE = 160
ROWS = (1, 2, 3, 2, 3, 4, 3, 4, 5)  # flowers per row, from the tip down: three tiers
TIP = (0, 0)  # (row, index) of the pale flower
RADIUS, GAP, TOP = 5.4, 2.0, 4.0
ROW_STEP = 0.8  # the rows' spacing as a share of the flowers' spacing within a row
STEM_WIDTH, STEM_BOTTOM = 6.0, 154.0
LEAF = ((24.0, 104.0), (72.0, 128.0), (72.0, 150.0), (24.0, 124.0))  # the left leaf; the right one mirrors it
CORNER = 4.0


@dataclass(frozen=True)
class Palette:
    """The two tones of the mark: the flowers and leaves, and the flower at the tip."""

    deep: str
    tip: str


COLOUR = Palette(deep="#c2306e", tip="#f7a8c8")
ON_COLOUR = Palette(deep="#ffffff", tip="#ffd3e4")  # on a coloured ground
ON_DARK = Palette(deep="#ff9ec5", tip="#ffffff")  # on a dark ground


def number(value: float) -> str:
    """A coordinate with at most one decimal and no trailing zero."""
    return f"{round(value, 1):g}"


def rounded(points: tuple[tuple[float, float], ...], radius: float) -> str:
    """The path of a polygon whose corners are rounded by quadratic curves of about ``radius``."""
    parts = []

    for index, (x, y) in enumerate(points):
        (before_x, before_y), (after_x, after_y) = points[index - 1], points[(index + 1) % len(points)]
        to_before, to_after = math.hypot(before_x - x, before_y - y), math.hypot(after_x - x, after_y - y)
        cut = min(radius, to_before / 2, to_after / 2)

        start = f"{number(x + (before_x - x) * cut / to_before)} {number(y + (before_y - y) * cut / to_before)}"
        end = f"{number(x + (after_x - x) * cut / to_after)} {number(y + (after_y - y) * cut / to_after)}"
        move = "M" if index == 0 else "L"
        parts.append(f"{move}{start} Q{number(x)} {number(y)} {end}")

    return " ".join(parts) + " Z"


def circle(x: float, y: float, radius: float) -> str:
    """The path of a full circle, as two arcs."""
    arc = f"a{number(radius)} {number(radius)} 0 1 0"
    return f"M{number(x - radius)} {number(y)} {arc} {number(2 * radius)} 0 {arc} {number(-2 * radius)} 0 Z"


def centre(row: int, index: int) -> tuple[float, float]:
    """The centre of one flower: rows centred on the stem, each row ``ROW_STEP`` of a flower's spacing lower."""
    step = 2 * RADIUS + GAP
    return SIZE / 2 + (index - (ROWS[row] - 1) / 2) * step, TOP + RADIUS + row * step * ROW_STEP


def stem() -> str:
    """The stem, from the centre of the lowest row down, drawn counterclockwise like the circles.

    The circles' arcs run counterclockwise; a stem drawn the other way would cancel where it overlaps a flower
    under the nonzero fill rule and leave a hole.
    """
    _, top = centre(len(ROWS) - 1, 0)
    left, right = SIZE / 2 - STEM_WIDTH / 2, SIZE / 2 + STEM_WIDTH / 2
    return f"M{number(left)} {number(top)} V{number(STEM_BOTTOM)} H{number(right)} V{number(top)} Z"


def flower(row: int, index: int) -> str:
    """One flower as a path: a disc of the plume."""
    return circle(*centre(row, index), RADIUS)


def mark(palette: Palette = COLOUR) -> str:
    """The mark as SVG elements in a ``SIZE`` x ``SIZE`` box.

    The elements carry the classes ``deep`` and ``tip``, which ``dark_scheme`` restyles.
    """
    mirrored = tuple((SIZE - x, y) for x, y in reversed(LEAF))
    deep = [flower(row, index) for row, count in enumerate(ROWS) for index in range(count) if (row, index) != TIP]
    deep += [stem(), rounded(LEAF, CORNER), rounded(mirrored, CORNER)]

    return "\n".join(
        [
            f'<path class="tip" fill="{palette.tip}" d="{flower(*TIP)}"/>',
            f'<path class="deep" fill="{palette.deep}" d="{" ".join(deep)}"/>',
        ]
    )


def dark_scheme() -> str:
    """A style element that switches the mark to the tones for a dark ground under a dark colour scheme.

    Browsers differ in whether such an image follows the colour scheme of the system or that of the page around
    it, so this is for a favicon, which sits in the browser's own tab strip, and not for images in a page.
    """
    rules = f".deep{{fill:{ON_DARK.deep}}}.tip{{fill:{ON_DARK.tip}}}"
    return f"<style>@media (prefers-color-scheme:dark){{{rules}}}</style>"
