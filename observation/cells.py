"""
Classify a single 24x24 BGRA cell crop into a Minesweeper cell value.

The classifier relies on how 1000mines.com renders cells, measured
from real captures:

* Unrevealed cells are fully transparent. A flag is an icon drawn on
  a transparent cell.
* Revealed cells are gray (153, 153, 153). The background *alpha*
  encodes whether the cell has a number: 128 for a blank (0) cell,
  153 for a numbered cell. This holds even when the digit itself is
  hidden under a landmark sprite.
* Each digit is drawn in its own solid color. Glyph shapes and
  anti-aliasing differ between machines/browsers, so the digit is
  identified by color, never by shape.
* The browser adds +/-2 noise to some pixels, so every comparison
  uses a tolerance.
"""

import numpy as np


# Cell values. Non-negative values are revealed numbers (0 = blank).
UNKNOWN = -1    # Unrevealed; may be clicked.
FLAG = -2       # Unrevealed with a flag on it.
MINE = -3       # Exploded mine.
OCCLUDED = -4   # Revealed, but its value can't be read: a numbered cell
                # whose digit is hidden, or a cell entirely under a sprite.

NAMES = {
    UNKNOWN: "unknown",
    FLAG: "flag",
    MINE: "mine",
    OCCLUDED: "occluded",
}


def value_name(value):
    return NAMES.get(value, str(value))


# Colors are RGB.
BACKGROUND_RGB = np.array([153, 153, 153])
BLANK_ALPHA = 128
NUMBER_ALPHA = 153

# Only digits actually observed on the site are listed. A digit whose
# color is missing here reads as OCCLUDED rather than being guessed.
DIGIT_RGB = {
    1: (0, 0, 153),
    2: (0, 102, 0),
    3: (170, 0, 0),
    4: (153, 0, 153),
    5: (102, 0, 0),
    6: (0, 153, 153),
    # Black, like sprite outlines; the background-alpha check and the
    # foreign-pixel check in _read_digit keep outlines from reading as 7.
    7: (0, 0, 0),
}

FLAG_CLOTH_RGB = (204, 88, 72)
FLAG_POLE_RGB = (41, 78, 93)

# Digits are drawn inside this region of the 24x24 crop
# (measured core bounds rows 4-17, cols 7-16, padded by one pixel).
DIGIT_ROWS = slice(3, 19)
DIGIT_COLS = slice(6, 18)

COLOR_TOLERANCE = 24   # Max per-channel distance to count as a color.
GRAY_TOLERANCE = 4     # Background noise tolerance.
ALPHA_TOLERANCE = 4
TRANSPARENT_ALPHA = 16

MIN_DIGIT_PIXELS = 12        # Core pixels needed to accept a digit.
MIN_BACKGROUND_PIXELS = 12   # Background pixels needed to trust alpha.
MIN_FLAG_PIXELS = 5

# An explosion has a saturated yellow body and a white-hot center.
# Across 352 real explosions the minimums were 42 and 52 pixels; pale
# yellow landmarks (e.g. an obelisk at RGB 255,215,130) have neither.
MIN_EXPLOSION_YELLOW = 20
MIN_EXPLOSION_WHITE = 25


def _near(rgb, color, tolerance=COLOR_TOLERANCE):
    """Boolean mask of pixels within `tolerance` of `color`."""

    return np.abs(rgb - np.asarray(color)).max(axis=2) <= tolerance


def _explained_by_digit_blend(rgb):
    """
    Mask of pixels lying on a blend between the background gray and
    some known digit color, i.e. digit cores and their anti-aliasing.
    """

    offset = (rgb - BACKGROUND_RGB).astype(np.float32)
    explained = np.zeros(rgb.shape[:2], dtype=bool)

    for color in DIGIT_RGB.values():
        direction = (np.asarray(color) - BACKGROUND_RGB).astype(np.float32)
        t = np.clip(
            (offset @ direction) / float(direction @ direction),
            0.0, 1.0
        )
        projected = t[..., None] * direction
        residual = np.abs(offset - projected).max(axis=2)
        explained |= residual <= COLOR_TOLERANCE

    return explained


def _background_alpha(rgb, alpha):
    """
    Return BLANK_ALPHA or NUMBER_ALPHA depending on which background
    is visible, or None if too little background is visible to tell.
    """

    gray = np.abs(rgb - BACKGROUND_RGB).max(axis=2) <= GRAY_TOLERANCE

    blank = (gray & (np.abs(alpha - BLANK_ALPHA) <= ALPHA_TOLERANCE)).sum()
    number = (gray & (np.abs(alpha - NUMBER_ALPHA) <= ALPHA_TOLERANCE)).sum()

    if max(blank, number) < MIN_BACKGROUND_PIXELS:
        return None

    return BLANK_ALPHA if blank > number else NUMBER_ALPHA


def _is_explosion(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yellow = (r >= 250) & (g >= 225) & (b <= 60)
    white_hot = (r >= 250) & (g >= 250) & (b >= 200)

    return (yellow.sum() >= MIN_EXPLOSION_YELLOW
            and white_hot.sum() >= MIN_EXPLOSION_WHITE)


def _is_flag(rgb):
    cloth = _near(rgb, FLAG_CLOTH_RGB, 12).sum()
    pole = _near(rgb, FLAG_POLE_RGB, 12).sum()
    return cloth >= MIN_FLAG_PIXELS and pole >= MIN_FLAG_PIXELS


def _read_digit(rgb, opaque):
    """
    Identify the digit by its color, or return None if no digit can be
    read confidently (hidden, ambiguous, or an unseen digit color).
    """

    box_rgb = rgb[DIGIT_ROWS, DIGIT_COLS]
    box_opaque = opaque[DIGIT_ROWS, DIGIT_COLS]

    counts = {
        digit: int((_near(box_rgb, color) & box_opaque).sum())
        for digit, color in DIGIT_RGB.items()
    }

    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    best_digit, best = ranked[0]
    runner_up = ranked[1][1]

    if best < MIN_DIGIT_PIXELS or runner_up > 0.2 * best:
        return None

    # Pixels in the digit region that are neither background nor any
    # digit color mean something is drawn over the digit.
    gray = np.abs(box_rgb - BACKGROUND_RGB).max(axis=2) <= COLOR_TOLERANCE
    foreign = box_opaque & ~gray & ~_explained_by_digit_blend(box_rgb)

    if foreign.sum() > 0.5 * best:
        return None

    return best_digit


def classify_tile(tile):
    """
    Classify one cell interior.

    Args:
        tile: BGRA uint8 array of shape (24, 24, 4).

    Returns:
        An int: 0-8 for revealed numbers, or one of UNKNOWN, FLAG,
        MINE, OCCLUDED.
    """

    alpha = tile[..., 3].astype(np.int16)
    rgb = tile[..., 2::-1].astype(np.int16)

    transparent = alpha < TRANSPARENT_ALPHA

    if transparent.all():
        return UNKNOWN

    # Revealed cells are opaque gray throughout, so a substantially
    # transparent cell is unrevealed with something drawn on it.
    if transparent.mean() > 0.4:
        return FLAG if _is_flag(rgb) else UNKNOWN

    if _is_explosion(rgb):
        return MINE

    background = _background_alpha(rgb, alpha)

    if background == BLANK_ALPHA:
        return 0

    if background == NUMBER_ALPHA:
        digit = _read_digit(rgb, alpha >= 100)
        return OCCLUDED if digit is None else digit

    return OCCLUDED
