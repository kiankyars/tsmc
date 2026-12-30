"""Colour of the yellow world and a soft window of light on the hero, on the linear picture before grading (nothing is drawn here).

The lamps of a lithography bay hold no blue at all. A camera records that as pale honey with warm brown shadows: its blue pixels also see a little
of the yellow, and the dark tones, lit by light that has bounced from many surfaces, lose green. Lamps, white light and the violet light stay as they are."""
import numpy as np

from . import cleanroom_plan as P

LEAK, DARK, PIVOT, MID = 0.095, 0.62, 0.13, -0.17


def yellow(f):
    """0 = white world, 1 = yellow world."""
    return float(P.smooth(f, 97, 133))


def inside(f):
    """0 = our own look, 1 = the look of the next shot, once nothing but the inside of the vessel is in the picture."""
    return float(P.smooth(f, P.F1 - 24, P.F1 - 6))


def exposure(f):
    y = yellow(f); hall = 0.50 * float(P.smooth(f, 12, 28)) + 0.30 * float(P.smooth(f, 16, 44)) * (1 - 0.5 * float(P.smooth(f, 48, 75)))
    return 0.88 - hall * (1 - y) + 0.30 * y + 0.13 * float(P.smooth(f, 141, 183)) + 0.33 * inside(f)         # the eye closes a little in the white hall; it is darker down by the ports


def only(f):
    return False


def width_nm(f):
    return 0.0


def width_m(f, w):
    return w


def window(f, shape, size, crop):
    """While the aisle is busy the picture falls off a little away from the hero, like a lens that is darker towards the edge."""
    a = .50 * float(P.smooth(f, 44, 64)) * (1 - float(P.smooth(f, 99, 125)))
    if a <= 0:
        return None
    c = P.camera(f); x, y, _ = P.project(P.hero_target(f), c)[0]; u0, v0 = np.clip(x / 2560 * 2 - 1, -1, 1), (1 - y / 1080 * 2) * 1080 / 2560
    W, H = size or (shape[1], shape[0]); ox, oy = (crop[0] * W, crop[1] * H) if crop else (0, 0)
    u = (np.arange(shape[1]) + ox + .5) / W * 2 - 1; v = (1 - (np.arange(shape[0]) + oy + .5) / H * 2) * 1080 / 2560
    g = np.exp(-.5 * ((u - u0) / .42) ** 2)[None] * np.exp(-.5 * ((v - v0) / .42) ** 2)[:, None]
    return (2 ** (a * (1.25 * g - 1)))[..., None].astype(np.float32)


def apply(f, rgb, size=None, crop=None):
    x = np.maximum(rgb, 0).astype(np.float32); w = window(f, x.shape, size, crop)
    if w is not None:
        x = x * w
    y = yellow(f); r, g, b = x[..., 0], x[..., 1], x[..., 2]
    L = (.35 * r + .60 * g + .05 * b) * 2 ** exposure(f)
    amber = np.clip(1 - 3 * b / np.maximum(.5 * (r + g), 1e-6), 0, 1)                      # how much of the light lacks blue
    s = np.clip((L - 2.5) / 4.5, 0, 1); amber = amber * (1 - s * s * (3 - 2 * s)); k = amber      # not the lamps
    d, e = 1 / (1 + L / PIVOT), 1 / (1 + L / .2)
    return np.stack([r, g * (1 - (MID + DARK * d) * k), b * (1 - .2 * y * (1 - amber) * (1 - inside(f))) + LEAK * (.5 * r + .5 * g) * k * (1 + 1.6 * e)], -1).astype(np.float32)
