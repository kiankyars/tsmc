"""Ground: pond bowl, roads with real markings, kerbs, pavements, plots. Also lays out lamps, traffic and planting."""
import math
import numpy as np
from fab.geo import Build
from . import exterior_plan as P
from .exterior_bld import pol, BOWL, CANOPY, ARC_R

D2R = math.pi / 180
Z_ROAD, Z_PAINT, Z_LAWN = .03, .038, .06


class Road:
    """A strip along a polyline. s = metres along, t = metres to the right of the centre line."""

    def __init__(self, pts, step=4.0):
        p = np.asarray(pts, float); d = np.diff(p, axis=0); L = np.linalg.norm(d, axis=1)
        self.p = p; self.s = np.r_[0, np.cumsum(L)]; self.L = self.s[-1]
        t = np.zeros_like(p); t[:-1] += d / L[:, None]; t[1:] += d / L[:, None]; t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.t = t; self.straight = len(p) == 2

    def at(self, s, t=0.0):
        s = np.asarray(s, float); x = np.stack([np.interp(s, self.s, self.p[:, k]) for k in (0, 1)], -1); d = np.stack([np.interp(s, self.s, self.t[:, k]) for k in (0, 1)], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True); n = np.stack([d[..., 1], -d[..., 0]], -1)
        return x + n * np.asarray(t, float)[..., None] if np.ndim(t) else x + n * t

    def dir(self, s):
        d = np.stack([np.interp(s, self.s, self.t[:, k]) for k in (0, 1)], -1); return np.arctan2(d[..., 1], d[..., 0])

    def cuts(self, s0, s1, every=40.0):
        q = [s0, s1] + ([v for v in self.s if s0 < v < s1] if not self.straight else [])
        return np.unique(np.round(q, 4))

    def strip(self, b, t0, t1, z, mat, s0=0.0, s1=None):
        s1 = self.L if s1 is None else s1; s = self.cuts(s0, s1)
        A, B = self.at(s, t0), self.at(s, t1); n = len(s) - 1
        c = np.stack([np.c_[B[:-1], np.full(n, z)], np.c_[B[1:], np.full(n, z)], np.c_[A[1:], np.full(n, z)], np.c_[A[:-1], np.full(n, z)]], 1)
        uv = np.stack([np.c_[s[:-1], np.full(n, t1)], np.c_[s[1:], np.full(n, t1)], np.c_[s[1:], np.full(n, t0)], np.c_[s[:-1], np.full(n, t0)]], 1)
        b.quads(c, mat, uv)

    def dashes(self, b, t, w, on, off, z, mat, s0=0.0, s1=None):
        s1 = self.L if s1 is None else s1; s = np.arange(s0, s1 - on, on + off); n = len(s)
        if not n: return
        A0, A1, B0, B1 = self.at(s, t - w / 2), self.at(s + on, t - w / 2), self.at(s, t + w / 2), self.at(s + on, t + w / 2); zz = np.full(n, z)
        b.quads(np.stack([np.c_[B0, zz], np.c_[B1, zz], np.c_[A1, zz], np.c_[A0, zz]], 1), mat)

    def kerb(self, b, t, mat, s0=0.0, s1=None, h=.17, w=.18):
        s1 = self.L if s1 is None else s1; s = self.cuts(s0, s1); c = self.at((s[1:] + s[:-1]) / 2, t); L = np.diff(s)
        b.boxes(np.c_[c, np.full(len(L), h / 2)], np.c_[L + .02, np.full(len(L), w), np.full(len(L), h)], mat, .02, rotz=self.dir((s[1:] + s[:-1]) / 2))


def arc(cx, cy, r, a0, a1, step=4.0):
    n = max(2, int(abs(a1 - a0) * D2R * r / step)); a = np.radians(np.linspace(a0, a1, n + 1)); return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def smooth_path(pts, r, step=3.0):
    from fab.geo import fillet_path
    q = fillet_path(np.c_[np.asarray(pts, float), np.zeros(len(pts))], r, 14)[:, :2]; return q


BEND_Y, BEND_R, BEND_L = 2060.0, 5000.0, 2350.0


def bend(s, t=0.0):
    """The boulevard beyond its last crossing: metres along, metres to the right -> (x, y), heading (radians from +y towards +x)."""
    s = np.asarray(s, float); a = s / BEND_R; x, y = P.BLVD_X + BEND_R * (1 - np.cos(a)), BEND_Y + BEND_R * np.sin(a); return np.stack([x + t * np.cos(a), y - t * np.sin(a)], -1), a


def bend_dist(x, y):
    """Distance of points from the bending part of the boulevard."""
    c = bend(np.linspace(0, BEND_L, 60))[0]; x, y = np.asarray(x, float), np.asarray(y, float); return np.sqrt(((x[..., None] - c[:, 0]) ** 2 + (y[..., None] - c[:, 1]) ** 2).min(-1))


def curve(pts, step=1.6):
    from scipy.interpolate import CubicSpline
    q = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return CubicSpline(d, q)(np.linspace(0, d[-1], max(3, int(d[-1] / step)) + 1))


def garden(b, S, T):
    """The lawn between the offices and the landing fab: winding footpaths, an entrance court, low lamps, a few trees lit from the ground."""
    from .exterior_bld import LAMPS
    S.garden = []; S.lit = []
    paths = (("pth1", [(75.5, 134.0), (87, 138.6), (100, 135), (113, 139.5), (124, 149), (136.6, 151.5)], 1.35, 6.4), ("pth2", [(100, 135), (98.5, 148), (88, 161), (85, 179.4)], 1.1, 7.4), ("pth3", pol(159.5, np.linspace(63.5, 109, 14)), 1.1, 8.2), ("pth4", [(113, 139.5), (118, 126), (128, 116), (136.6, 113)], 1.1, 7.0),
             ("pth5", pol(119.5 + 1.6 * np.sin(np.linspace(0, 9, 22)), np.linspace(-60, 33, 22)), 1.25, 7.0), ("pth6", [tuple(pol(119.6, -20)), (124, -46), (130, -50), (136.6, -50)], 1.1, 6.5), ("pth7", [tuple(pol(119.8, 13)), (125, 33), (131, 38), (136.6, 38)], 1.1, 6.5))
    for k, (nm, pts, h, ev) in enumerate(paths):
        R = Road(curve(pts)); S.roads[nm] = R; R.strip(b, -h, h, .072 + .002 * k, T["pavers"])
        for sd in (-1, 1): R.kerb(b, sd * (h + .07), T["kerb"], h=.10, w=.12)
        s = np.arange(3.0, R.L - 2, ev)
        for i, v in enumerate(s): x, y = R.at(v, (h + .5) * (1 if i % 2 else -1)); S.lamps.append((x, y, 0.0, .06, "bollard"))
        s = np.arange(7.0, R.L - 5, 11.5)
        for i, v in enumerate(s):
            sd = -1 if (i + k) % 2 else 1; x, y = R.at(v, (h + 3.6) * sd); S.garden.append((x, y, ("oval", "tier", "banyan")[(i + k) % 3], (.72, .80, .58)[(i + k) % 3]))
            if nm in ("pth1", "pth2") or i % 3 == 0: u = R.at(v + .8, (h + 1.7) * sd); LAMPS.append((u[0], u[1], .30, 0, 0, "tree")); S.lit.append((u[0], u[1]))
    # the foot of the landing fab's south wall: footpath with lamp posts, young trees, gravel against the wall
    R = Road([(-6, 192.7), (228, 192.7)]); S.roads["pthw"] = R; R.strip(b, -1.2, 1.2, .086, T["pavers"])
    for sd in (-1, 1): R.kerb(b, sd * 1.27, T["kerb"], h=.10, w=.12)
    b.quads([[(-1.0, 204.9, .088), (232.0, 204.9, .088), (232.0, 207.8, .088), (-1.0, 207.8, .088)]], T["gravel"])
    for x in (4.5, 23.5, 43.5, 62.0, 80.0, 97.5, 118.0, 137.0, 154.0, 174.0, 192.0, 210.5): S.lamps.append((x, 194.6, math.pi / 2, 7.0, "path"))
    for i, x in enumerate(np.arange(-1.5, 226.0, 9.6)):
        if i % 7 != 5: S.garden.append((x + .4 * math.sin(i * 2.3), 196.9 + .3 * math.cos(i * 1.7), ("oval", "tier")[i % 2], (.50, .60, .55)[i % 3]))
    cx, cy = 71.0, 131.0; a = np.linspace(0, 2 * math.pi, 49); c, s = np.cos(a), np.sin(a); z = .081; q = lambda r: np.c_[cx + r * c, cy + r * s, np.full(49, z)]
    b.quads(np.stack([q(1.6)[:-1], q(6.4)[:-1], q(6.4)[1:], q(1.6)[1:]], 1), T["pavers"]); b.lathe([(2.15, .08), (2.15, .50), (1.75, .50), (1.75, .40), (0.0, .40)], T["wsteel"], 48, center=(cx, cy, 0)); b.lathe([(6.4, .05), (6.4, .17), (6.24, .17)], T["kerb"], 48, center=(cx, cy, 0))
    S.garden.append((cx, cy, "banyan", .62)); [LAMPS.append((cx + 1.2 * math.cos(t), cy + 1.2 * math.sin(t), .55, 0, 0, "tree")) for t in (.4, 2.5, 4.6)]; S.roads["pthc"] = Road([(cx - 3.4, cy), (cx + 3.4, cy)])
    for t in np.arange(0, 6.2, 1.05): S.lamps.append((cx + 6.0 * math.cos(t), cy + 6.0 * math.sin(t), 0.0, .08, "bollard"))
    for v, sd in ((13, 1), (30, -1), (44, 1)):                                    # benches
        R = S.roads["pth1"]; p = R.at(v, sd * 2.0); an = float(R.dir(v)); b.boxes([[*p, .44]], [[1.9, .46, .07]], T["ledge"], .012, rotz=an); d = np.array([math.cos(an), math.sin(an)]); b.boxes([[*(p + d * .7), .24], [*(p - d * .7), .24]], [[.10, .42, .36]], T["rack"], .01, rotz=an)


ARROWS = dict(                                              # along +s, metres
    ahead=[(-.08, 0), (.08, 0), (.08, 3.2), (.30, 3.2), (0, 5.0), (-.30, 3.2), (-.08, 3.2)],
    right=[(-.08, 0), (.08, 0), (.08, 2.3), (.55, 2.9), (.55, 2.4), (1.15, 3.35), (.55, 4.1), (.55, 3.5), (-.08, 2.75)],
    left=[(.08, 0), (.08, 2.75), (-.55, 3.5), (-.55, 4.1), (-1.15, 3.35), (-.55, 2.4), (-.55, 2.9), (-.08, 2.3), (-.08, 0)])


def arrow(b, road, s, t, kind, mat, flip=False):
    for poly in ([ARROWS[kind]] if kind != "both" else [ARROWS["ahead"], ARROWS["right"]]):
        q = np.array(poly) * [1.25, 1]; ss = s + (q[:, 1] if not flip else -q[:, 1]); tt = t + (q[:, 0] if not flip else -q[:, 0])
        c = road.at(ss, tt); n = len(c); area = np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
        idx = np.arange(n) if area > 0 else np.arange(n)[::-1]
        b.add(np.c_[c, np.full(n, Z_PAINT)], np.tile([0, 0, 1.0], (n, 1)), idx, [n], mat)


def zebra(b, road, s, t0, t1, T, w=3.4, green=True):
    """Crossing at s, bars parallel to traffic, on a green field like the real one."""
    if green: road.strip(b, t0, t1, Z_PAINT - .004, T["pg"], s - w / 2, s + w / 2)
    t = np.arange(t0 + .3, t1 - .3, .82)
    for q in t:
        road.strip(b, q, q + .42, Z_PAINT, T["pw"], s - w / 2 + .15, s + w / 2 - .15)


# ------------------------------------------------------------------------------------------------------ network
class Site:
    def __init__(self):
        self.roads, self.lamps, self.cars, self.no_tree = {}, [], [], []
        self.wall_lamps = []; self.half = {}                    # half widths of the campus roads, for keeping cars on them


def lamp_row(site, road, t, every, h, kind, s0=5.0, s1=None, face=None, skip=()):
    s1 = road.L if s1 is None else s1
    for s in np.arange(s0, s1, every):
        if any(a < s < e for a, e in skip): continue
        x, y = road.at(s, t); a = road.dir(s) + (math.pi / 2 if t > 0 else -math.pi / 2) if face is None else face
        site.lamps.append((x, y, a, h, kind))


def network(T):
    """All near roads: surfaces, paint, kerbs, pavements. Returns the mesh object and a Site with lamps and traffic lanes."""
    b = Build(); S = Site(); A, W_, Y_, G_ = T["asphalt"], T["pw"], T["py"], T["pg"]
    bx = P.BLVD_X; Y0, Y1 = -1000.0, BEND_Y
    B = Road([(bx, Y0), (bx, Y1)]); S.roads["B"] = B; sy = lambda y: y - Y0
    X = [(P.CROSS1_Y, 9.0), (P.CROSS2_Y, 13.0), (930.0, 9.0), (1420.0, 9.0), (1980.0, 9.0)]                      # cross streets: y, half width
    B.strip(b, -16.2, -3.2, Z_ROAD, A); B.strip(b, 3.2, 16.2, Z_ROAD, A)
    gaps = [(sy(y) - h - 1.5, sy(y) + h + 1.5) for y, h in X]
    runs = []; s = 0
    for a, e in gaps + [(B.L, B.L)]: runs.append((s, a)); s = e
    for a, e in gaps: B.strip(b, -3.2, 3.2, Z_ROAD, A, a, e)
    stop = 9.0
    for a, e in runs:
        if e - a < 30: continue
        B.strip(b, -3.0, 3.0, .10, T["lawn"], a + 1, e - 1)
        for sd in (-1, 1):
            B.kerb(b, sd * 3.1, T["kerb"], a, e); B.kerb(b, sd * 16.3, T["kerb"], a, e)
            B.strip(b, *sorted((sd * 16.4, sd * 19.0)), .10, T["lawn"], a, e); B.strip(b, *sorted((sd * 19.0, sd * 23.0)), .16, T["pavers"], a, e)
            B.dashes(b, sd * 3.55, .15, e - a, 1, Z_PAINT, Y_, a, e + 1e-3)
            for t in (7.0, 10.4): B.dashes(b, sd * t, .12, 4, 6, Z_PAINT, W_, a + 14, e - 14)
            B.dashes(b, sd * 13.8, .15, e - a - 6, 1, Z_PAINT, W_, a + 3, e - 2.9); B.dashes(b, sd * 16.02, .12, e - a, 1, Z_PAINT, T["pr"], a, e + 1e-3)
            # approach side of each junction: solid lane lines, stop bar, arrows, scooter box
            j = e if sd > 0 else a; q = -1 if sd > 0 else 1                      # right-hand traffic: +y flow on the right
            if 20 < j < B.L - 20:
                lo, hi = sorted((j + q * 6.2, j + q * 6.6)); B.strip(b, *sorted((sd * 3.3, sd * 16.0)), Z_PAINT, W_, lo, hi)
                lo, hi = sorted((j + q * 10.2, j + q * 10.5)); B.strip(b, *sorted((sd * 3.3, sd * 16.0)), Z_PAINT, W_, lo, hi)
                for t, k in ((5.2, "left"), (8.7, "ahead"), (12.1, "both"), (14.9, "ahead")): arrow(b, B, j + q * 26, sd * t, k, W_, flip=sd < 0); arrow(b, B, j + q * 52, sd * t, k, W_, flip=sd < 0)
            zebra(b, B, (e - 2.6) if sd > 0 else (a + 2.6), *sorted((sd * 3.4, sd * 16.0)), T); zebra(b, B, (a + 2.6) if sd > 0 else (e - 2.6), *sorted((sd * 3.4, sd * 16.0)), T)
        lamp_row(S, B, 17.2, 29.0, 10.0, "street", a + 12, e - 6); lamp_row(S, B, -17.2, 29.0, 10.0, "street", a + 12, e - 6)
    # cross streets
    for i, (y, h) in enumerate(X):
        xw, xe = ((-2600.0, 2600.0), (-2600.0, 1900.0), (-1150.0, 1460.0), (-640.0, 980.0), (-900.0, 620.0))[i]
        for x0, x1 in ((xw, bx - 16.2), (bx + 16.2, xe)):
            if i == 0 and x0 > bx: continue                                     # campus gate side is drawn below
            R = Road([(x0, y), (x1, y)]); S.roads[f"X{i}{'W' if x0 < bx else 'E'}"] = R
            R.strip(b, -h, h, Z_ROAD, A); q = 1.8 if h > 10 else 0
            if q: R.strip(b, -q + .1, q - .1, .10, T["lawn"], 12, R.L - 12); [R.kerb(b, s_ * q, T["kerb"], 12, R.L - 12) for s_ in (-1, 1)]
            else: [R.dashes(b, s_ * .13, .11, R.L - 24, 1, Z_PAINT, Y_, 12, R.L - 11) for s_ in (-1, 1)]
            for sd in (-1, 1):
                R.kerb(b, sd * (h + .1), T["kerb"]); R.strip(b, *sorted((sd * (h + .2), sd * (h + 2.4))), .10, T["lawn"]); R.strip(b, *sorted((sd * (h + 2.4), sd * (h + 5.2))), .16, T["pavers"])
                for t in ((q + 3.4, q + 6.8) if h > 10 else (3.5,)): R.dashes(b, sd * t, .12, 4, 6, Z_PAINT, W_, 24, R.L - 24)
                R.dashes(b, sd * (h - 1.9), .13, R.L - 30, 1, Z_PAINT, W_, 14, R.L - 14); R.dashes(b, sd * (h - .16), .12, R.L - 24, 1, Z_PAINT, T["pr"], 12, R.L - 11)
                near = R.L if x0 < bx else 0.0; qd = -1 if near > 0 else 1
                if (sd > 0) == (near > 0): lo, hi = sorted((near + qd * 6.0, near + qd * 6.4)); R.strip(b, *sorted((sd * (q + .2), sd * (h - .1))), Z_PAINT, W_, lo, hi); [arrow(b, R, near + qd * 22, sd * t, k, W_, flip=near == 0) for t, k in ((q + 1.7, "left"), (q + 5.1, "ahead"))]
                zebra(b, R, near + qd * 2.6, *sorted((sd * (q + .1), sd * (h - .1))), T)
            lamp_row(S, R, h + 1.0, 30.0, 9.5, "street", 14, R.L - 8); lamp_row(S, R, -h - 1.0, 30.0, 9.5, "street", 29, R.L - 8)
    s = np.linspace(0, BEND_L, 48); K = lambda t0, t1, z: np.stack([np.c_[bend(s[:-1], t1)[0], np.full(47, z)], np.c_[bend(s[1:], t1)[0], np.full(47, z)], np.c_[bend(s[1:], t0)[0], np.full(47, z)], np.c_[bend(s[:-1], t0)[0], np.full(47, z)]], 1)
    b.quads(K(-16.2, 16.2, Z_ROAD), A); b.quads(K(-3.0, 3.0, .10), T["lawn"]); b.quads(K(-23.0, -16.4, .14), T["pavers"]); b.quads(K(16.4, 23.0, .14), T["pavers"])
    # signals on mast arms at the big junctions: green up the boulevard, red across
    for y, h in X[:3]:
        for sx, sy, dx, dy, mt in ((1, 1, -1, 0, "sgreen"), (-1, -1, 1, 0, "sgreen"), (-1, 1, 0, -1, "sred"), (1, -1, 0, 1, "sred")):
            x0, y0 = bx + sx * 17.4, y + sy * (h + 2.6); L_ = 9.0 if dx else 6.0; b.cyls([[x0, y0, 0]], [[x0, y0, 6.3]], .10, T["grey"], 10); b.cyls([[x0, y0, 6.1]], [[x0 + dx * L_, y0 + dy * L_, 6.3]], .06, T["grey"], 8)
            for t in (.55, .95):
                c = np.array([x0 + dx * L_ * t, y0 + dy * L_ * t]); b.boxes([[*c, 6.05]], [[1.35, .30, .42] if dx else [.30, 1.35, .42]], T["black"], .05); f = np.array([0, -1 if sx > 0 else 1]) if dx else np.array([1 if sx < 0 else -1, 0]); u = np.array([-f[1], f[0]]); q = c + f * .16 + u * (.42 if mt == "sgreen" else -.42)
                b.cyls([[*q, 6.05]], [[*(q + f * .03), 6.05]], .15, T[mt], 14)
    # ---- campus: gate road, loop round the pond, arrival road, service roads
    y1 = P.CROSS1_Y
    # arrival road under the canopy and the turning circle at its head
    arr = Road(pol(95.5, np.linspace(118, -68, 90))); S.roads["arrival"] = arr
    arr.strip(b, -10.5, 13.2, .012, T["pavers"]); arr.strip(b, -7.6, 6.4, Z_ROAD, T["asphalt2"], 0, arr.L)
    for t in (-7.7, 6.5): arr.kerb(b, t, T["kerb"], h=.14)
    arr.dashes(b, -1.0, .11, 3, 3, Z_PAINT, W_)
    cx, cy = pol(96.5, 126.0); n = 56; a = np.linspace(0, 2 * math.pi, n + 1); ring = lambda r0, r1, z, m: b.quads(np.stack([np.c_[cx + r0 * np.cos(a[:-1]), cy + r0 * np.sin(a[:-1]), np.full(n, z)], np.c_[cx + r1 * np.cos(a[:-1]), cy + r1 * np.sin(a[:-1]), np.full(n, z)], np.c_[cx + r1 * np.cos(a[1:]), cy + r1 * np.sin(a[1:]), np.full(n, z)], np.c_[cx + r0 * np.cos(a[1:]), cy + r0 * np.sin(a[1:]), np.full(n, z)]], 1), m)
    ring(13.6, 17.5, .010, T["pavers"]); ring(5.0, 13.6, Z_ROAD + .004, T["asphalt2"]); ring(0.0, 5.0, .22, T["lawn"]); b.lathe([(5.0, .02), (5.0, .24), (4.7, .24)], T["kerb"], 48, center=(cx, cy, 0))
    S.circle = (cx, cy)
    # loop on the west side of the pond, down to the south service road
    # one road from the boulevard through the gate and round the west side of the pond
    head = smooth_path([(bx + 16.2, y1), (-102, y1), (-82.5, 76), tuple(pol(108, 150))], 22, 1.5)
    R = Road(np.concatenate([head[:-1], pol(108, np.linspace(150, 196, 32)), smooth_path([tuple(pol(108, 196)), (-96, -56.4), (-96, -240)], 60, 2.0)[1:]])); S.roads["loop"] = R
    R.strip(b, -6.6, 6.6, Z_ROAD, T["asphalt2"]); zebra(b, R, 6, -6.4, 6.4, T); R.dashes(b, 0, .12, 4, 4, Z_PAINT, W_, 12, R.L)
    for s_ in (-6.2, 6.2): n_ = np.arange(1.0, R.L - 1.5, 1.5); A, B_ = R.at(n_, s_ - .06), R.at(n_ + 1.5, s_ - .06); C_, D_ = R.at(n_ + 1.5, s_ + .06), R.at(n_, s_ + .06); z_ = np.full(len(n_), Z_PAINT); b.quads(np.stack([np.c_[D_, z_], np.c_[C_, z_], np.c_[B_, z_], np.c_[A, z_]], 1), Y_)      # edge lines follow the bend
    for sd in (-1, 1): R.kerb(b, sd * 6.7, T["kerb"]); R.strip(b, *sorted((sd * 6.8, sd * 9.0)), .16, T["pavers"])
    lamp_row(S, R, 7.6, 26.0, 7.0, "path", 8)
    R = Road([(-86.0, 67.5), (-66.5, 74.6)]); S.roads["I0"] = R; S.half["I0"] = 4.4; R.strip(b, -4.4, 4.4, .172, T["asphalt2"]); [R.kerb(b, sd * 4.5, T["kerb"], 6.0, R.L - 2.2, h=.24) for sd in (-1, 1)]; R.dashes(b, 0, .12, 2, 2, .176, W_)       # link from the loop to the turning circle
    # straight service roads: name, points, half width, lamps
    for nm, pts, h, ev in (("I1", [(141, -420), (141, 188)], 4.2, 28), ("I1b", [(162, -420), (162, 188)], 3.4, 32), ("I2", [(-112, 184.5), (640, 184.5)], 5.0, 30), ("I3", [(384, -420), (384, 184)], 5.0, 30), ("I4", [(141, -116), (640, -116)], 4.6, 30),
                       ("I5", [(268, 184), (268, 416)], 4.2, 30), ("I12", [(382, 184), (382, 222)], 5.0, 0), ("I13", [(268, 360), (486, 360)], 4.0, 30), ("I6", [(-25, 184), (-25, 416)], 4.0, 28), ("I8", [(-96, -214), (141, -214)], 4.4, 28), ("I9", [(-400, -210), (-172, -210)], 4.0, 34), ("I10", [(-404, -210), (-404, 98)], 4.0, 34), ("I11", [(-184, -210), (-184, 98)], 3.2, 30)):
        R = Road(pts); S.roads[nm] = R; S.half[nm] = h; R.strip(b, -h, h, Z_ROAD + .001 * (len(S.roads) % 7), T["asphalt2"])
        for sd in (-1, 1): R.dashes(b, sd * (h - .35), .13, R.L, 1, Z_PAINT + .006, Y_, 0, R.L + .01); R.kerb(b, sd * (h + .1), T["kerb"], h=.14)
        if h > 4: R.dashes(b, 0, .11, 3, 5, Z_PAINT + .006, W_)
        if ev: lamp_row(S, R, h + .8, ev, 7.0, "path", 10)
    garden(b, S, T); from . import exterior_detail as detail, exterior_garden as park; detail.park_lamps(S); park.paths(b, S, T)
    return b.object("roads"), S


# -------------------------------------------------------------------------------------------------------- plots
LAKE = np.array([(-474, 178), (-510, 154), (-562, 150), (-608, 168), (-655, 160), (-712, 160), (-766, 186), (-790, 232), (-752, 268), (-706, 284), (-676, 318), (-618, 346), (-560, 332), (-524, 300), (-480, 290), (-446, 240)], float)
FAR_LAKE = np.array([(-44, 1124), (26, 1090), (96, 1104), (170, 1084), (262, 1100), (326, 1150), (318, 1204), (250, 1236), (196, 1284), (104, 1290), (52, 1244), (-20, 1238), (-66, 1180)], float)


def closed_spline(p, n=240):
    from scipy.interpolate import CubicSpline
    q = np.r_[p, p[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; c = CubicSpline(d, q, bc_type="periodic"); t = np.linspace(0, d[-1], n + 1)[:-1]
    r = c(t); rng = np.random.default_rng(1); th = np.arange(n) / n * 2 * math.pi; w = sum(rng.normal(0, 3.0 / k ** .8) * np.cos(k * 3 * th + rng.uniform(0, 6)) for k in range(1, 16)); ctr = r.mean(0); e = r - ctr
    return ctr + e * (1 + w[:, None] / np.linalg.norm(e, axis=1, keepdims=True))


def land(T):
    """Base plane with a hole for the bowl, lakes, lawns."""
    b = Build(); n = 360; a = np.linspace(0, 2 * math.pi, n + 1); far = 30000.0
    rh = np.where((np.degrees(np.where(a > math.pi, a - 2 * math.pi, a)) > CANOPY["a0"] - 6) & (np.degrees(np.where(a > math.pi, a - 2 * math.pi, a)) < CANOPY["a1"] + 7), 79.2, 93.0)
    prev = rh
    for r in (130.0, 400.0, 2000.0, far, 140000.0):
        q0, q1 = np.broadcast_to(prev, (n + 1,)), np.full(n + 1, r)
        b.quads(np.stack([np.c_[q0[:-1] * np.cos(a[:-1]), q0[:-1] * np.sin(a[:-1]), np.zeros(n)], np.c_[q1[:-1] * np.cos(a[:-1]), q1[:-1] * np.sin(a[:-1]), np.zeros(n)], np.c_[q1[1:] * np.cos(a[1:]), q1[1:] * np.sin(a[1:]), np.zeros(n)], np.c_[q0[1:] * np.cos(a[1:]), q0[1:] * np.sin(a[1:]), np.zeros(n)]], 1), T["ground"])
        prev = r
    o = b.object("land"); from . import exterior_garden as park; park.lawn(T)
    from .exterior_lake import mirror
    T["lake"] = mirror("water_lake", 30.0, pond=False, size=2.6); b = Build()
    for k, L in enumerate((LAKE, FAR_LAKE)):
        c = closed_spline(L); m = len(c); ctr = c.mean(0)
        area = np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]); c = c if area > 0 else c[::-1]
        q = np.r_[c, c[:1]]; e_ = q - ctr; tt = 1 - np.r_[0, .02, .05, .10, .17, .26, .37, .50, .66, .83, 1.0]; X, Y = ctr[0] + tt[:, None] * e_[None, :, 0], ctr[1] + tt[:, None] * e_[None, :, 1]; w_ = Build(); w_.grid(X, Y, np.full(X.shape, .05), T["lake"]); o = w_.object(f"lake{k}"); me = o.data; co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        from scipy.spatial import cKDTree
        me.attributes.new("ds", "FLOAT", "POINT").data.foreach_set("value", cKDTree(c).query(co[:, :2])[0].astype(np.float32))
        e = c - ctr; e /= np.linalg.norm(e, axis=1, keepdims=True); nx = np.roll(np.arange(m), -1)
        for w0, w1, z0, z1, mt in ((0, 1.2, .05, .75, "soil"), (1.2, 6.5, .75, 1.7, "bank"), (6.5, 14, 1.7, .02, "bank")):
            p, q = c + e * w0, c + e * w1; b.quads(np.stack([np.c_[p, np.full(m, z0)], np.c_[q, np.full(m, z1)], np.c_[q[nx], np.full(m, z1)], np.c_[p[nx], np.full(m, z0)]], 1), T[mt])
    b.object("lakes")
    # kept lawns and planting strips
    b = Build()
    for x0, x1, y0, y1, m in ((113, 134, -84, 180, "lawn"), (147, 157, -110, 178, "lawn"), (-200, -188, -206, 60, "lawn"), (-180, -166, -206, 92, "lawn"), (-90, 100, -209, -182, "lawn"), (100, 134, -209, -90, "lawn"), (-112, -30, 190.5, 204, "lawn"), (-20, 230, 190.5, 204, "lawn"), (273, 298, 190, 206, "lawn"),
                               (167, 171, -110, 176, "lawn"), (364, 376, -400, -122, "lawn"), (364, 376, -110, 176, "lawn"), (392, 404, -400, -122, "lawn"), (392, 404, -110, 176, "lawn"), (-20, 250, 397, 411, "lawn"), (-88, -70, -170, -90, "lawn")):
        b.quads([[(x0, y0, Z_LAWN), (x1, y0, Z_LAWN), (x1, y1, Z_LAWN), (x0, y1, Z_LAWN)]], T[m])
    b.object("lawns")
    return o
