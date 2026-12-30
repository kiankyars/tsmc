"""Exterior: site plan and camera move. Pure numbers, no scene objects.

World: metres, +Y runs up the boulevard (campus grid), +X to its right, Z up, ground at 0.
The pond is the origin. Everything else is placed around it, following the reference aerial.
"""
import math
import numpy as np

# ------------------------------------------------------------------ blocks: x0, x1, y0, y1, height of the roof deck (parapet about 1.2 m higher)
GRID = 9.6                                                          # structural bay: columns, shafts and cooling cells all snap to it
M = dict(name="M", x=(-14, 236), y=(208, 394), z=36.5)              # the fab we fall into
FABS = dict(
    M=M,
    E1=dict(name="E1", x=(174, 360), y=(-92, 158), z=36.0),
    E2=dict(name="E2", x=(174, 360), y=(-392, -142), z=36.0),
    E3=dict(name="E3", x=(408, 594), y=(-92, 158), z=36.5),
    E4=dict(name="E4", x=(408, 594), y=(-392, -142), z=35.5),
    W1=dict(name="W1", x=(-392, -206), y=(-196, 54), z=36.0),
    N2=dict(name="N2", x=(-14, 236), y=(466, 652), z=37.0),
    N3=dict(name="N3", x=(300, 550), y=(466, 652), z=36.5),
    P1=dict(name="P1", x=(-424, -174), y=(476, 662), z=36.0),      # another maker's fab, patchwork facade
    P2=dict(name="P2", x=(-424, -174), y=(712, 898), z=36.0),
)
# utility buildings: two rows of cooling cells on the roof. cells = (columns across, rows along), steam = which cells are venting
CUPS = dict(
    A=dict(name="A", x=(-98, -36), y=(214, 331), z=24.5, steam=((1, 1), (1, 2), (0, 2), (1, 4))),
    B=dict(name="B", x=(300, 362), y=(226, 343), z=24.5, steam=((0, 3), (1, 3), (1, 4))),
    C=dict(name="C", x=(402, 464), y=(226, 343), z=24.5, steam=((0, 1), (0, 2), (1, 5))),
)
CUB = dict(x=(300, 464), y=(226, 343), z=24.5)
GASYARD = dict(x=(366, 398), y=(222, 347))
SLAB = dict(x=(-66, 72), y=(-206, -160), z=25.6)                    # teal-glazed office slab, north face follows the pond

YARDS = [(246, 262, 214, 400), (372, 380, -380, -122), (148.2, 157.2, -78, -36), (148.2, 157.2, 48, 122), (-420, -410, -190, 90), (240, 262, 470, 640)]      # hardstanding with containers, trailers, generators

BLVD_X = -142.0                                                     # boulevard centre line
CROSS1_Y, CROSS2_Y = 112.0, 428.0                                     # cross streets going west (1) and both ways (2)

POND_R = 58.0
LAKE_AX, LAKE_C, LAKE_ROT = (62.0, 48.5), (11.0, 5.0), 113.0          # wafer lake: semi axes, centre, angle of the long axis
ROOF = M["z"]
LAND = np.array([92.4, 260.0, ROOF])                                 # centre of the open hatch we fall through
RIM = ROOF + .598                                                   # top edge of its kerb; the shaft of the next shot (shots/plenum_shaft.py) hangs below it. That shot sees the same rim at height 19.0
HATCH = (1.30, .84)                                                 # clear opening: along X, along Y


def shore_r(a):
    """Distance from the plan origin to the water's edge in direction a (rad): an offset ellipse, slightly hand-drawn."""
    a = np.asarray(a, float); (A, B), (cx, cy), t = LAKE_AX, LAKE_C, math.radians(LAKE_ROT); ct, st = math.cos(t), math.sin(t)
    dx, dy = np.cos(a) * ct + np.sin(a) * st, -np.cos(a) * st + np.sin(a) * ct; ex, ey = -(cx * ct + cy * st), -(-cx * st + cy * ct)       # ray origin in the ellipse frame
    qa = (dx / A) ** 2 + (dy / B) ** 2; qb = 2 * (ex * dx / A ** 2 + ey * dy / B ** 2); qc = (ex / A) ** 2 + (ey / B) ** 2 - 1
    r = (-qb + np.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)
    return r + .45 * np.sin(3 * a + 2.1) + .30 * np.sin(5 * a) + .16 * np.sin(11 * a + 1) + .10 * np.sin(23 * a)


# --------------------------------------------------------------------------------------------- camera
F0, F1 = 1, 240
PRE = 36                                                            # the glide also exists for frames -35..0, for the loop
LENS = 24.0
DIVE = 45                                                           # the calm glide ends here
STOPS = 1.4                                                         # exposure at the end of the shot; the shaft's lamps are set against it so that the next shot can take over


def smooth(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def _curve(keys, ease=0.0):
    """Smooth curve through (frame, value) keys without overshoot; ease = extra softening in frames."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    k = np.array(keys, float); x = np.linspace(-60, F1 + 12, 5441); y = PchipInterpolator(k[:, 0], k[:, 1])(np.clip(x, k[0, 0], k[-1, 0]))
    if ease: y = gaussian_filter1d(y, ease / (x[1] - x[0]), mode="nearest")
    return lambda f: float(np.interp(f, x, y))


# the way through the air: over the lake, over the front edge of the fab, then steeper and steeper into the hatch
WAY = [[92, -545, 270.5], [68, -424, 254.5], [44, -292, 235.5], [29, -165, 214.5], [25, -45, 190.5], [30, 60, 166.0], [51.56, 155.37, 138.3], [61.49, 183.94, 129.91], [70.11, 207.59, 122.03], [77.13, 225.55, 112.88], [82.96, 239.5, 101.26], [87.16, 248.98, 88.63], [90.11, 255.32, 74.89], [91.7, 258.59, 62.15], [92.27, 259.75, 52.29], [92.39, 259.98, 45.85], [92.4, 260.0, 41.6]]
# share of the remaining distance covered per frame. It only ever grows: calm, then a dive, then a fall that brakes like a docking (always the same 19 %), then an even .45 m a frame through the rim
RATE = [(DIVE, .00073), (56, .0014), (68, .0034), (82, .0075), (98, .0125), (120, .0168), (145, .0200), (168, .0250), (185, .0340), (198, .0520), (208, .0850), (216, .1350), (222, .19), (252, .19)]
SLOW = [(-60, .42), (F1 - 3, .420), (F1 - 1, .4460), (F1, .470), (F1 + 12, .50)]                                            # m per frame at the very end: the pace of the next shot
# where the hatch stands in the picture, pixels from the middle at 2560 wide (+ right, + up): beside the lake at first, then it draws into the centre
AIM_X = [(DIVE, 258), (75, 262), (100, 238), (125, 182), (150, 118), (175, 60), (200, 14), (212, 0), (252, 0)]
AIM_Y = [(DIVE, -82), (75, -92), (100, -52), (125, 38), (150, 96), (175, 106), (195, 70), (209, 18), (217, 0), (252, 0)]
BANK = [(DIVE, 0), (80, .2), (105, 2.2), (130, 5.6), (155, 6.6), (178, 4.4), (200, 1.2), (212, 0), (252, 0)]                 # degrees, right wing down
TURN = [(-60, 22), (F1 - 21, 22), (F1 - 5, 0), (F1 + 12, 0)]                                                               # picture up over the hatch, degrees right of the long axis of the building: unwinds in the last 20 frames
GLIDE = (-9.86, -12.53)                                                                                                     # heading and pitch of the glide


class Move:
    """Path = a fixed curve in space. Speed and aim follow from the hatch: how fast it comes nearer, and where it stands in the picture. Frames after F1 continue down the shaft."""

    def __init__(self):
        from scipy.interpolate import CubicSpline
        L = LAND; P0 = np.array([112, -664, 280.0]); P1 = np.array([104, -616, 277.0]); self.top = np.array([L[0], L[1], RIM])
        P = np.array([P0 - (P1 - P0) * 1.9, P0 - (P1 - P0) * .9, P0, P1, *WAY, [L[0], L[1], RIM], [L[0], L[1], RIM - 12]], float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        q = CubicSpline(d, P, bc_type="natural")(np.linspace(0, d[-1], 12000)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        k = np.argmin(np.abs(q[:, 2] - RIM)); s1 = np.interp(-RIM, -q[k - 5:k + 6, 2], s[k - 5:k + 6]); s0 = s[np.argmin(np.linalg.norm(q - P0, axis=1))]
        self.curve = lambda g: np.array([np.interp(s1 - g, s, q[:, j]) for j in range(3)])                                   # g = metres still to go to the rim, negative below it
        r = _curve([(f, math.log(v)) for f, v in RATE], 3.0); slow = _curve(SLOW, 1.0); h = 1 / 32; n = int((F1 + 8 - DIVE) / h)
        pace = [(math.exp(r(DIVE + i * h / 2)), slow(DIVE + i * h / 2)) for i in range(2 * n + 1)]; g0 = s1 - s0 - .665 * (DIVE - 1)

        def run(m):
            """Metres to go at every step, when the middle of the dive is m times as brisk."""
            v = lambda j, g: ((pace[j][0] * m ** self.mid(DIVE + j * h / 2) * max(g, 0)) ** 4 + pace[j][1] ** 4) ** .25 * 1.0 if DIVE + j * h / 2 > 60 else .665 + (((pace[j][0] * m ** self.mid(DIVE + j * h / 2)) * g) - .665) * smooth(DIVE + j * h / 2, DIVE, 60)
            g = np.empty(n + 1); g[0] = g0
            for i in range(n):
                a = v(2 * i, g[i]); b = v(2 * i + 1, g[i] - h / 2 * a); g[i + 1] = g[i] - h * b
            return g
        lo, hi = .5, 1.8; want = -1.5088; at = int(round((F1 - DIVE) / h))
        for _ in range(34):
            m = (lo + hi) / 2; g = run(m); lo, hi = (m, hi) if g[at] > want else (lo, m)
        self.brisk = m; f = DIVE + np.arange(n + 1) * h; fa = np.arange(-60, DIVE, 1.0)
        self._go = CubicSpline(np.r_[fa, f[::8]], np.r_[g0 + .665 * (DIVE - fa), g[::8]]); self.go = lambda x: float(self._go(x))
        self.ax, self.ay, self.bank, self.turn = _curve(AIM_X, 7.0), _curve(AIM_Y, 6.0), _curve(BANK, 6.0), _curve(TURN, 2.2)
        self.speed = lambda x: float(-self._go(x, 1))

    mid = staticmethod(lambda f: smooth(f, 60, 100) * (1 - smooth(f, 200, 222)))

    def __call__(self, f):
        g = self.go(f); p = self.curve(g); p[:2] = self.top[:2] + (p[:2] - self.top[:2]) * smooth(g, .3, 4); k = LENS / 36 * 2560       # the last metres are plumb
        t = self.top - p if g > 3 else np.array([0, 0, -1.0]); t = t / np.linalg.norm(t); t = t + [0, -.00094 * smooth(f, F1 - 8, F1 - 1), 0]; t /= np.linalg.norm(t)
        w = smooth(-math.degrees(math.asin(np.clip(t[2], -1, 1))), 34, 78); a = math.radians(self.turn(f)); up = np.array([0, 0, 1.0]) * (1 - w) + np.array([math.sin(a), math.cos(a), 0]) * w
        rt = np.cross(t, up); rt /= np.linalg.norm(rt); up = np.cross(rt, t); c = np.array([self.ax(f) / k, self.ay(f) / k, -1.0]); c /= np.linalg.norm(c)            # look at the hatch, then turn it out of the centre
        z = np.array([0, 0, -1.0]); x = np.cross(z, c); s2, co = float(np.linalg.norm(x)), float(z @ c); X = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); Q = np.eye(3) + X + X @ X * (1 / (1 + co))
        R = np.stack([rt, up, -t], 1) @ Q.T; fw, up = -R[:, 2], R[:, 1]
        b = math.radians(self.bank(f)); g = 1 - smooth(f, DIVE, DIVE + 40) if f > DIVE else 1.0
        rt = np.cross(fw, up); up = up * math.cos(b) + rt * math.sin(b)
        if g > 0:                                                       # the glide keeps its own fixed heading
            h, pi = map(math.radians, GLIDE); f0 = np.array([math.sin(h) * math.cos(pi), math.cos(h) * math.cos(pi), math.sin(pi)]); u0 = np.array([-math.sin(h) * math.sin(pi), -math.cos(h) * math.sin(pi), math.cos(pi)])
            fw = fw * (1 - g) + f0 * g; fw /= np.linalg.norm(fw); up = up * (1 - g) + u0 * g
        up = up - fw * float(up @ fw); up /= np.linalg.norm(up)
        return dict(loc=p, fw=fw, up=up, lens=LENS)


def view_matrix(st):
    fw, up = st["fw"] / np.linalg.norm(st["fw"]), st["up"]
    rt = np.cross(fw, up); rt /= np.linalg.norm(rt); up = np.cross(rt, fw)
    R = np.stack([rt, up, -fw])
    return R, st["loc"]


def project(p, st, w=1280, h=540):
    R, o = view_matrix(st)
    q = (np.asarray(p, float).reshape(-1, 3) - o) @ R.T
    z = -q[:, 2]
    k = st["lens"] / 36.0 * w
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.stack([w / 2 + q[:, 0] / zz * k, h / 2 - q[:, 1] / zz * k, z], 1)
