"""Original, softly textured landscape artwork for the local model manager."""

import math

from PIL import Image, ImageDraw

_THEMES = {
    "jade": ((248, 242, 220), (211, 232, 222), (96, 151, 139), (35, 91, 78), (225, 157, 105)),
    "indigo": ((244, 239, 226), (211, 216, 239), (112, 124, 174), (44, 53, 105), (231, 163, 113)),
    "blue": ((247, 244, 226), (202, 225, 239), (91, 146, 177), (31, 82, 116), (230, 157, 102)),
    "amber": ((250, 239, 215), (236, 218, 185), (174, 139, 93), (91, 78, 54), (224, 143, 91)),
    "rose": ((250, 238, 225), (237, 213, 220), (176, 126, 143), (101, 67, 93), (228, 148, 112)),
}


def landscape(width, height, theme="jade"):
    """Return an original woodblock-inspired landscape as an RGB Pillow image."""
    width, height = max(1, int(width)), max(1, int(height))
    sky, haze, mid, dark, sun = _THEMES.get(str(theme).lower(), _THEMES["jade"])
    sx, sy = width / 570, height / 172
    im = Image.new("RGB", (width, height))
    d = ImageDraw.Draw(im)

    def xy(x, y):
        return round(x * sx), round(y * sy)

    def poly(points, fill):
        d.polygon([xy(x, y) for x, y in points], fill=fill)

    def line(points, fill, w=1):
        d.line([xy(x, y) for x, y in points], fill=fill, width=max(1, round(w * min(sx, sy))))

    def blend(a, b, t):
        return tuple(round(x * (1 - t) + y * t) for x, y in zip(a, b))

    # Dawn sky: inexpensive horizontal bands, no full-image pixel loops.
    for y in range(height):
        t = min(1, y / max(1, int(height * 0.78)))
        t = t * t * (3 - 2 * t)
        d.line((0, y, width, y), fill=tuple(round(a * (1 - t) + b * t) for a, b in zip(sky, haze)))

    # Warm sun and fine engraved lower edge.
    cx, cy = xy(445, 48)
    r = max(2, round(20 * min(sx, sy)))
    for extra, strength in ((7, 0.22), (4, 0.34)):
        rr = r + extra
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=blend(haze, sun, strength))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=sun)
    for k in range(8):
        yy = 77 + k * 2
        line([(424, yy), (466, yy)], blend(haze, sun, 0.23), 1)

    # Broad Gaussian peaks make continuous, irregular but gently sculpted contours.
    def ridge(x, base, slope, peaks, phase):
        y = base - slope * x / 570
        for center, height_, spread in peaks:
            y -= height_ * math.exp(-(((x - center) / spread) ** 2))
        return y + 1.25 * math.sin(x * 0.071 + phase) + 0.55 * math.sin(x * 0.19 + phase * 2)

    def mountain(base, slope, peaks, phase, color):
        edge = [(x, ridge(x, base, slope, peaks, phase)) for x in range(0, 571, 3)]
        poly(edge + [(570, 172), (0, 172)], color)

    far_peaks = [(498, 39, 112), (374, 13, 75), (228, 9, 65)]
    middle_peaks = [(515, 48, 96), (416, 20, 58), (300, 11, 53)]
    main_peaks = [(524, 71, 40), (480, 30, 27), (430, 24, 28), (376, 20, 25), (326, 15, 26), (270, 12, 31)]
    front_peaks = [(528, 54, 55), (474, 25, 35), (419, 17, 30), (360, 11, 36), (300, 8, 42)]
    mountain(158, 43, far_peaks, 0.4, blend(haze, mid, 0.22))

    # Soft, broken mist tucked behind the nearer ridges.
    for i, (start, end, level) in enumerate(((260, 570, 128), (326, 570, 114))):
        pts = [
            (x, level + 4 * math.sin(x * 0.027 + i) + 1.5 * math.sin(x * 0.083))
            for x in range(start, end + 1, 4)
        ]
        line(pts, blend(haze, (248, 244, 226), 0.22), 2)

    mountain(167, 54, middle_peaks, 1.8, blend(haze, mid, 0.43))
    mountain(168, 60, main_peaks, 2.7, blend(mid, dark, 0.62))
    mountain(175, 52, front_peaks, 0.8, dark)

    # Fine conifer strokes along the near ridge, with varied heights and spacing.
    forest_ink = blend(dark, haze, 0.40)

    def pine(x, base, size):
        top = base - size
        line([(x, top), (x, base)], forest_ink, 0.8)
        for j in range(4):
            yy = top + size * (0.25 + j * 0.19)
            half = size * (0.12 + j * 0.018)
            line(
                [(x, yy - size * 0.08), (x - half, yy + size * 0.08), (x - half * 0.72, yy + size * 0.045)],
                forest_ink,
                0.75,
            )
            line(
                [(x, yy - size * 0.08), (x + half, yy + size * 0.08), (x + half * 0.72, yy + size * 0.045)],
                forest_ink,
                0.75,
            )

    for x, size in (
        (336, 8),
        (348, 12),
        (362, 9),
        (375, 14),
        (389, 10),
        (403, 16),
        (418, 11),
        (433, 18),
        (449, 13),
        (465, 21),
        (481, 15),
        (498, 24),
        (516, 18),
        (535, 27),
        (554, 20),
        (568, 26),
    ):
        pine(x, ridge(x, 175, 52, front_peaks, 0.8) - 1, size)

    # Slender contour cuts echo the slope and suggest carved rock strata.
    for x in range(300, 558, 13):
        y = ridge(x, 168, 60, main_peaks, 2.7) + 10
        line([(x, y), (x + 7, y - 2), (x + 15, y - 1)], blend(dark, haze, 0.19), 0.7)

    # Distant birds drawn as small, airy V marks.
    for bx, by, s in ((307, 39, 1), (326, 31, 0.8), (343, 42, 0.7), (366, 35, 0.9), (386, 45, 0.65)):
        line(
            [
                (bx - 4 * s, by + 2 * s),
                (bx - 2 * s, by),
                (bx, by + 2 * s),
                (bx + 2 * s, by),
                (bx + 4 * s, by + 2 * s),
            ],
            blend(mid, dark, 0.58),
            0.8,
        )
    return im
