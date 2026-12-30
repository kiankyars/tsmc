"""Plenum: the camera move and the site plan. Pure numbers, no scene objects.

World: metres, +Y is up in the picture at both ends, Z up. z = 0 is the face of the cleanroom ceiling (underside of the filters).
The unit we fall into sits at the origin. We come down a shaft 22 m behind it, level off a good metre above the housings, glide towards it over the field of lit inlets,
lift a little, tip over and fall into it. The soundtrack reads cam(), Z_TOPCH, Z_BOT, Z_WALK, Z_SEC and Z_FILTER.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline

F0, F1 = 1, 90

# ------------------------------------------------------------------ levels (m)
PITCH = 1.2                                  # ceiling grid
Z_LEDGE = 0.105                              # top of the filter frames
Z_TOP = 0.455                                # top sheet of the fan housings: 350 mm on a 105 mm filter
Z_GUARD = Z_TOP + .017
Z_CAP = Z_TOP - .075                         # printed cap of the fan motor
Z_FILTER = 0.074                             # top of the pleats
Z_WHEEL = 0.350                              # the ring of light between the blades
Z_SEC = 5.20                                 # service level: cable ladder, outriggers under the big duct
Z_WALK = 6.60                                # walkway grating
Z_STRUT = 8.30                               # strut channels that carry the long hangers of the ceiling grid
TRUSS_X = (-3.6, 6.0, -13.2, 15.6, -22.8, 25.2, -32.4, 34.8)      # the 9.6 m building grid; we fly between the first two
Z_BOT, Z_TOPCH = 8.7, 13.6                   # truss chord centre lines
PANEL = 4.8                                  # truss panel length
Z_DECK = 14.45                               # lower end of the shaft
Z_SLAB = 19.0                                # upper end


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def _spl(keys, bc="natural"):
    ks = sorted(keys)
    return CubicSpline(np.array(ks, float), np.array([float(keys[k]) for k in ks]), bc_type=bc)


# ------------------------------------------------------------------ the flight
_z = _spl({-1: 18.80, 1: 17.95, 4: 16.52, 8: 14.45, 11: 12.60, 14: 10.35, 17: 7.95, 20: 5.75, 23: 3.98, 26: 2.80, 29: 2.20, 32: 1.94, 36: 1.82, 42: 1.750, 48: 1.750, 54: 1.86, 60: 2.05, 64: 2.10, 68: 1.97, 72: 1.665, 76: 1.300, 80: .945, 82: .785, 83: .712, 84: .645, 85: .583, 86: .524, 87: .464, 88: .396, 89: .312, 90: .216, 91: .135, 92: .090})
_y = _spl({-1: -21.6, 5: -21.6, 8: -21.52, 11: -20.95, 14: -19.62, 18: -17.35, 22: -15.18, 26: -13.36, 30: -11.86, 36: -10.02, 42: -8.27, 48: -6.52, 54: -4.76, 60: -2.98, 64: -1.89, 68: -.98, 72: -.40, 76: -.105, 80: .030, 83.5: .090, 86: .1112, 89: .1115, 92: .1115})
_x = _spl({-1: -1.15, 6: -1.15, 14: -1.02, 26: -.50, 40: -.16, 54: -.02, 66: 0, 92: 0})
# angle up from straight down (deg)
_tilt = _spl({-1: 0, 4: 0, 6: .4, 8: 2.4, 11: 11.5, 14: 26.0, 17: 42.5, 20: 57.5, 23: 69.0, 26: 76.6, 29: 80.2, 32: 81.4, 38: 81.7, 44: 81.6, 50: 80.7, 54: 78.8, 58: 74.0, 62: 64.4, 66: 50.2, 70: 34.0, 74: 18.8, 78: 7.8, 82: 1.8, 85: .1, 88: 0, 92: 0})
_S = lambda f, a, b: float(smooth(f, a, b))
_roll = lambda f: -2.7 * _S(f, 7, 18) * (1 - _S(f, 20, 52)) + .5 * _S(f, 46, 58) * (1 - _S(f, 60, 78))
_yaw = lambda f: 3.1 * _S(f, 7, 18) * (1 - _S(f, 20, 56))
_lens = lambda f: 24 - 4 * _S(f, 9, 27) + 6 * _S(f, 48, 94)


def cam(f):
    f = float(f)
    t, yw, r = math.radians(float(_tilt(f))), math.radians(float(_yaw(f))), math.radians(float(_roll(f)))
    fw = np.array([math.sin(t) * math.sin(yw), math.sin(t) * math.cos(yw), -math.cos(t)])
    up = np.array([math.cos(t) * math.sin(yw), math.cos(t) * math.cos(yw), math.sin(t)])
    rt = np.cross(fw, up)
    rt, up = rt * math.cos(r) + up * math.sin(r), up * math.cos(r) - rt * math.sin(r)
    loc = np.array([float(_x(f)) if f > 6 else -1.15, float(_y(f)) if f > 5 else -21.6, float(_z(f))])
    return dict(loc=loc, fw=fw, up=up, rt=rt, lens=float(_lens(f)))


def project(p, f, w=2560, h=1080):
    """World points to pixels, and depth along the view axis."""
    c = cam(f); q = np.asarray(p, float).reshape(-1, 3) - c["loc"]; z = q @ c["fw"]; k = c["lens"] / 36 * w; zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([w / 2 + q @ c["rt"] / zz * k, h / 2 - q @ c["up"] / zz * k, z], 1)


HERO = np.array([0, 0, Z_TOP])


def fstop(f):
    """Wide open over the field: only what lies near the edges and right below goes soft."""
    return float(np.interp(f, [10, 24, 58, 72], [4.0, 1.25, 1.25, 4.0]))


def focus(f):
    """Focus distance: the deck in the wide, then our fan, the wheel, and past it the paper."""
    loc = cam(f)["loc"]; far = lambda k: float(np.linalg.norm(HERO - cam(k)["loc"]))
    d = far(f) if f > 30 else float(np.interp(f, [1, 10, 22, 30], [13, 12, 11, far(30)]))
    h = float(np.interp(f, [72, 80, 83.5, 86.5], [Z_TOP, Z_CAP, Z_WHEEL, Z_FILTER])); w = float(smooth(f, 62, 76))
    return max(d * (1 - w) + (float(loc[2]) - h) * w, .035)


def subject(f):
    """Distance along the view axis to the deck, for the scale bar. Near the end it shrinks evenly, without hopping from part to part."""
    f = float(f); e = 76.0
    c = cam(min(f, e))
    d = min(float((c["loc"][2] - Z_TOP) / max(.18, -c["fw"][2])), 60.0) + .02
    if f > e:
        d *= math.exp(np.interp(f, [e, 78, 80, 82, 84, 86, 88, 90], np.log([1, .72, .50, .345, .24, .168, .118, .095])))
    return d


if __name__ == "__main__":
    print(" f     x      y      z    v(m/f)  tilt  lens   dtilt  hero(x,y) ring px  horizon  rate")
    for f in range(F0, F1 + 1):
        a, b = cam(f - .5), cam(f + .5)
        c = cam(f)
        v = np.linalg.norm(b["loc"] - a["loc"]); k = c["lens"] / 36 * 2560
        p = project([HERO], f)[0]; D = np.linalg.norm(HERO - c["loc"])
        hz = 540 - k * math.tan(math.radians(90 - float(_tilt(f)))) if _tilt(f) > 45 else float("nan")
        print(f"{f:2d} {c['loc'][0]:6.2f} {c['loc'][1]:7.2f} {c['loc'][2]:7.3f} {v:6.3f} {float(_tilt(f)):6.1f} {c['lens']:5.1f} {float(_tilt(f + .5) - _tilt(f - .5)):6.2f}  {p[0]:6.0f},{p[1]:6.0f} {k * .444 / D:6.0f}  {hz:6.0f}  {v / D:6.3f}")
