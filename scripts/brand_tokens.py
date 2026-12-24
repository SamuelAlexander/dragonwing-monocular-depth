"""Brand colors and fonts for the Pillow and OpenCV renderers (v4, petrol and copper; fonts
in assets/fonts). The same values as the brand kit's tokens.py, copied so the renderers run
without the kit; with the kit (--brand or BRAND_DIR) the cards and charts also get its
grounds (scripts/brand_mark.py ground()).

Surface: ink, petrol, hairlines, bone text, and copper on the one thing an image is about.
Footage colors (azure for ground truth) are never the accent. Red and green only mean a
failure and an all-clear.
"""
import os

# the brand surface
INK = (13, 23, 21)            # darkest: label plates, the gaps between tiles
PETROL = (23, 40, 37)         # where most of a card sits
PETROL_LIT = (29, 51, 46)
LINE = (49, 74, 69)           # hairlines
HAZE = (111, 144, 138)        # connectors, baseline bars, the float-to-w8a8 links
TEXT = (242, 244, 238)        # bone
TEXT_2 = (172, 190, 185)      # secondary
ACCENT = (236, 138, 70)       # copper: a key word, the key number, the leading series
SERIES = (ACCENT, TEXT, (103, 192, 213), (165, 211, 155), (184, 126, 153))   # copper, bone, lagoon, sage, mauve

# on footage (never the accent)
AZURE = (30, 158, 255)        # ground truth outline

# states
OK = (78, 214, 140)           # holds, all clear
WARN = (250, 202, 52)
ALERT = (240, 52, 58)         # fails (Bold, 24 px and up)
ALERT_FILL = (178, 24, 32)

BG = INK
PANEL = PETROL                # a tile's label bar

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb
