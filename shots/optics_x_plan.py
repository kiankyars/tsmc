"""Shot 'optics': where everything stands and how the camera flies. Plain numbers, 1 unit = 1 mm.

Origin = centre of the light slit on the wafer, +x towards the light source, z up, the light path folds in the plane y = 0.
Order of the light: intermediate focus, field facets, pupil facets, reticle, six projection mirrors, wafer.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

V = lambda *a: np.array(a, float)
P = dict(IF=V(1088, 0, 298), FF=V(759, 0, 1189), PF=V(384, 0, 300), RET=V(95, 0, 1425),
         M1=V(-96, 0, 838), M2=V(-316, 0, 1050), M3=V(-296, 0, 652), M4=V(-570, 0, 1046), M5=V(-204, 0, 318), M6=V(-3, 0, 572), W=V(0, 0, 0))
ORDER = ["IF", "FF", "PF", "RET", "M1", "M2", "M3", "M4", "M5", "M6", "W"]
HALF = dict(FF=(195, 195), PF=(150, 150), RET=(76, 76), M1=(90, 156), M2=(92, 122), M3=(44, 128), M4=(64, 178), M5=(52, 92), M6=(172, 196))


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def normal(k):
    """Mirror normal: halfway between the directions to the previous and the next element."""
    i = ORDER.index(k); return unit(unit(P[ORDER[i - 1]] - P[k]) + unit(P[ORDER[i + 1]] - P[k]))


def basis(n, y=(0, 1, 0)):
    n = unit(n); y = np.asarray(y, float); y = unit(y - n * np.dot(y, n)); return np.stack([np.cross(y, n), y, n], 1)


def tri(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * t * (t * (t * 6 - 15) + 10)


# ------------------------------------------------------------------ field facets
FAC_W, FAC_L, FAC_PITCH, FAC_R, DISH_R = 3.3, 60.0, 4.15, 64.0, 900.0


def facets():
    r = np.random.default_rng(5); x, y, c, j = [], [], [], []
    for ci, (yc, h) in enumerate(((-109, 128), (-44, 182), (44, 182), (109, 128))):
        n = int(2 * h / FAC_PITCH); jog = np.cumsum(r.normal(0, .9, n)); jog -= np.linspace(jog[0], jog[-1], n)
        for i in range(n):
            x.append(-h + (i + .5) * 2 * h / n); y.append(yc + np.clip(jog[i], -1.6, 1.6)); c.append(ci); j.append(i)
    x, y, c, j = map(np.array, (x, y, c, j)); n = len(x)
    a, t = r.uniform(0, 2 * np.pi, n), .072 * np.sqrt(r.uniform(0, 1, n))
    tilt = np.stack([t * np.cos(a), t * np.sin(a)], 1)
    b, d = r.uniform(0, 2 * np.pi, n), r.uniform(.022, .055, n)
    tilt2 = tilt + np.stack([d * np.cos(b), d * np.sin(b)], 1); m = np.linalg.norm(tilt2, axis=1); tilt2 *= np.minimum(1, .077 / m)[:, None]
    return dict(x=x, y=y, col=c, row=j, tilt=tilt, tilt2=tilt2, n=n)


# ---------------------------------------------------------------------- camera
F_END = 156
# frame: lens position, yaw, pitch, roll, focal length. Solved by least squares: field mirrors, reticle, projection mirrors and pupil mirror framed one
# after the other; the view never turns faster than 1.2 degrees a frame, the rows of mirrors do not slide by more than a third of their spacing while we
# look at them, and the last frames close in on the slit by 3 percent each.
KEYS = {
    1: (906.7, -0.1, 932.2, 180.00, 57.80, 0.00, 23.66), 6: (920.5, -0.6, 918.4, 180.00, 55.96, -0.00, 25.40), 11: (937.7, -1.3, 900.2, 180.00, 54.26, -0.00, 27.54), 15: (956.7, -2.3, 881.1, 180.00, 52.86, -0.00, 29.86),
    18: (977.3, -3.2, 864.3, 180.01, 51.01, 0.01, 32.17), 21: (995.0, -5.2, 843.8, 180.04, 47.83, 0.01, 34.64), 24: (996.9, -9.5, 824.4, 179.93, 44.27, 0.02, 37.83), 27: (975.0, -17.2, 814.9, 178.87, 40.96, -0.00, 42.54),
    30: (934.8, -23.2, 818.8, 178.07, 38.72, -0.01, 49.43), 33: (888.1, -26.0, 829.4, 177.83, 37.75, 0.03, 57.43), 36: (840.5, -31.5, 840.4, 177.23, 37.34, 0.08, 61.98), 39: (795.4, -39.1, 852.7, 176.39, 36.83, 0.04, 61.09),
    42: (753.4, -43.5, 866.1, 175.85, 36.25, 0.03, 58.23), 45: (720.3, -49.6, 887.2, 175.20, 34.82, -0.01, 55.58), 48: (712.8, -60.8, 924.8, 174.27, 31.67, -0.12, 53.27), 51: (721.2, -71.9, 964.0, 173.25, 28.18, -0.05, 48.87),
    57: (722.3, -89.6, 1029.1, 171.30, 21.19, -0.01, 38.48), 63: (688.7, -102.4, 1058.8, 169.54, 14.18, 0.00, 34.42), 69: (642.4, -123.2, 1069.5, 167.89, 7.15, -0.01, 32.75), 75: (595.0, -152.6, 1081.6, 166.27, 0.12, 0.00, 31.87),
    81: (542.8, -181.0, 1098.3, 164.66, -6.91, 0.01, 31.49), 87: (496.9, -203.1, 1124.5, 163.03, -13.94, -0.02, 31.21), 93: (494.6, -230.1, 1169.7, 160.99, -20.86, -0.14, 31.21), 99: (520.7, -292.2, 1209.8, 157.17, -27.09, -0.16, 31.74),
    105: (518.4, -365.2, 1220.4, 151.88, -32.55, 0.20, 31.13), 111: (555.0, -409.4, 1135.9, 147.94, -38.93, 0.23, 29.77), 117: (609.9, -428.2, 1026.2, 144.72, -45.70, -0.71, 28.58), 123: (590.6, -413.9, 933.3, 140.83, -52.02, 0.11, 26.75),
    128: (521.6, -372.0, 890.0, 137.61, -56.56, 6.06, 26.24), 132: (449.3, -319.1, 815.0, 135.66, -60.40, 13.40, 26.72), 136: (326.3, -226.6, 657.0, 136.91, -59.77, 18.36, 27.02), 140: (202.9, -128.9, 433.1, 141.74, -60.61, 20.24, 27.38),
    144: (107.1, -57.3, 238.1, 149.41, -62.83, 19.53, 28.02), 148: (49.5, -19.3, 115.0, 158.09, -65.68, 17.65, 29.14), 151: (30.0, -8.3, 73.9, 164.17, -68.05, 14.97, 29.78), 154: (22.5, -4.4, 59.3, 168.49, -70.06, 10.84, 29.78),
    156: (20.5, -2.9, 56.5, 171.67, -71.12, 8.00, 29.82)}
SCAN = {1: 160, 22: 104, 30: 66, 46: -62, 56: -108, 78: -136, 156: -150}                          # plate centre relative to the slit: it runs away from us, the light crosses it once
SLIT = 60.0                                                         # distance lens to slit at the last frame


def _spline(d):
    return CubicSpline(sorted(d), np.array([d[k] for k in sorted(d)], float), bc_type="natural")


_scan = _spline(SCAN)


def RET_X(f):
    """Reticle scan offset (mm) relative to the slit; the plate travels in -x."""
    return float(_scan(f))


def cam_rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    f = V(math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)); right = V(math.sin(y), -math.cos(y), 0); up = np.cross(right, f)
    c, s = math.cos(r), math.sin(r); right, up = right * c + up * s, up * c - right * s
    return Rotation.from_matrix(np.stack([right, up, -f], 1))


def camera_path(keys=None):
    k = keys or KEYS; t = sorted(k); way = CubicSpline(t, [[*k[i][:6], math.log(k[i][6])] for i in t], bc_type="natural"); a, b = t[0], t[-1]

    def path(f):
        g = min(max(f, a), b); q = way(g) + (f - g) * way(g, 1); return q[:3], cam_rot(*q[3:6]), math.exp(q[6])
    return path
