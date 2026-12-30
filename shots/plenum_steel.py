"""Plenum: trusses, secondary steel, walkways, ducts, pipes, cable ladders, lamps, roof slab."""
import math
import numpy as np
from scipy.spatial import ConvexHull
from fab.geo import Build, rrect, fillet_path, inset
from shots.plenum_move import *


def frame_of(d, up):
    """Rotation (columns: along, side, up) for a member pointing along d."""
    x = np.asarray(d, float); x = x / np.linalg.norm(x)
    u = np.asarray(up, float); u = u - x * np.dot(u, x); u /= np.linalg.norm(u)
    return np.stack([x, np.cross(u, x), u], 1)


def hbeam(b, p0, p1, h, w, tf, tw, mat, up=(0, 0, 1), ch=.0025):
    """Rolled H section from p0 to p1. `up` points from flange to flange."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    R = frame_of(p1 - p0, up); L = np.linalg.norm(p1 - p0); c = (p0 + p1) / 2
    k = (h - tf) / 2
    f = .55 * tf                                                     # small fillet blocks at the web roots
    C = [c + R[:, 2] * k, c - R[:, 2] * k, c]
    S = [[L, w, tf], [L, w, tf], [L, tw, h - 2 * tf]]
    b.boxes(C, S, mat, [ch, ch, 0], rot=R)
    q = h / 2 - tf - f / 2
    b.boxes([c + R[:, 2] * s * q + R[:, 1] * t * (tw + f) / 2 for s in (-1, 1) for t in (-1, 1)], [[L, f, f]], mat, f * .49, rot=R)


def cbeam(b, p0, p1, h, w, t, mat, up=(0, 0, 1), side=1, ch=.0015):
    """Channel, open toward side * local y."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    R = frame_of(p1 - p0, up); L = np.linalg.norm(p1 - p0); c = (p0 + p1) / 2
    y = R[:, 1] * side
    b.boxes([c - y * (w - t) / 2, c + R[:, 2] * (h - t) / 2, c - R[:, 2] * (h - t) / 2], [[L, t, h], [L, w, t], [L, w, t]], mat, ch, rot=R)


def angle(b, p0, p1, w, t, mat, up=(0, 0, 1), ch=.001):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    R = frame_of(p1 - p0, up); L = np.linalg.norm(p1 - p0); c = (p0 + p1) / 2
    b.boxes([c + R[:, 1] * t / 2, c + R[:, 2] * t / 2], [[L, t, w], [L, w, t]], mat, ch, rot=R)


def euler_to(n):
    """XYZ euler that turns +z into n (n,3)."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    rx = -np.arcsin(np.clip(n[..., 1], -1, 1)); ry = np.arctan2(n[..., 0], n[..., 2])
    # Rx then Ry (blender XYZ order applies x first)
    return np.stack([rx, ry, np.zeros_like(rx)], -1)


class Bolts:
    """Collects bolt positions; becomes one instancer."""

    def __init__(self):
        self.p, self.n, self.s = [], [], []

    def add(self, pts, normal, size=1.0):
        pts = np.asarray(pts, float).reshape(-1, 3)
        self.p.append(pts); self.n.append(np.broadcast_to(np.asarray(normal, float), pts.shape)); self.s.append(np.full(len(pts), size))

    def arrays(self):
        return np.concatenate(self.p), np.concatenate(self.n), np.concatenate(self.s)


def bolt(M):
    """M24 bolt head with washer, axis +z, seat at 0."""
    b = Build()
    b.cyls([[0, 0, 0]], [[0, 0, .004]], .025, M["zinc"], segs=18)
    b.cyls([[0, 0, .004]], [[0, 0, .017]], .0205, M["zinc"], segs=6)
    b.cyls([[0, 0, .017]], [[0, 0, .026]], .0118, M["zinc"], segs=10, r1=.0105)
    return b


# ------------------------------------------------------------------------------------------------ truss
TY0 = -33.6
CH_H, CH_W = .40, .40


def truss(b, B, M, x, y0, y1, near=True):
    """Warren truss with verticals in the plane x = const. Flanges face +-x so gusset plates lie on them."""
    m = M["steel"]
    X = np.array([1.0, 0, 0])
    k0, k1 = int(math.floor((y0 - TY0) / PANEL)), int(math.ceil((y1 - TY0) / PANEL))
    Y = TY0 + PANEL * np.arange(k0, k1 + 1)
    hbeam(b, [x, Y[0], Z_BOT], [x, Y[-1], Z_BOT], CH_H, CH_W, .021, .013, m, up=X)
    hbeam(b, [x, Y[0], Z_TOPCH], [x, Y[-1], Z_TOPCH], CH_H, CH_W, .021, .013, m, up=X)
    members = {}
    for i, y in enumerate(Y):
        k = k0 + i
        a, c = (x, y, Z_BOT + CH_W / 2), (x, y, Z_TOPCH - CH_W / 2)
        hbeam(b, a, c, CH_H - .002, .25, .014, .009, m, up=X)
        members.setdefault((k, 0), []).append((0.0, 1.0)); members.setdefault((k, 1), []).append((0.0, -1.0))
        if i + 1 < len(Y):
            up = k % 2 == 0
            p, q = ((y, Z_BOT), (y + PANEL, Z_TOPCH)) if up else ((y, Z_TOPCH), (y + PANEL, Z_BOT))
            d = np.array(q) - np.array(p); L = np.linalg.norm(d); d /= L
            s = .34
            hbeam(b, [x, *(np.array(p) + d * s)], [x, *(np.array(q) - d * s)], CH_H - .001, .30, .016, .010, m, up=X)
            members.setdefault((k, 0 if up else 1), []).append(tuple(d)); members.setdefault((k + 1, 1 if up else 0), []).append(tuple(-d))
    for (k, top), ds in members.items():
        y, z = TY0 + PANEL * k, (Z_TOPCH if top else Z_BOT)
        c = np.array([y, z])
        P = [c + [sy * .62, sz * .17] for sy in (-1, 1) for sz in (-1, 1)]
        bolts = [(c + [sy * u, sz * .11]) for sy in (-1, 1) for u in (.20, .29, .38, .47, .56) for sz in (-1, 1)]
        for d in ds:
            d = np.array(d); n = np.array([-d[1], d[0]])
            w = .125 if abs(d[1]) > .98 else .15
            e = .86 if abs(d[1]) <= .98 else .72
            P += [c + d * e + n * s * (w - .01) for s in (-1, 1)] + [c + d * e * .55 + n * s * (w + .04) for s in (-1, 1)]
            for u in np.arange(e - .05, e - .42, -.085):
                bolts += [c + d * u + n * s * v for s in (-1, 1) for v in ((.055, .11) if w > .14 else (.075,))]
        hull = np.array(P)[ConvexHull(np.array(P)).vertices]
        for s in (-1, 1):
            plate(b, hull, x + s * (CH_H / 2 + .009), s, .018, m)
            if near:
                B.add([[x + s * (CH_H / 2 + .018), *q] for q in bolts], [s, 0, 0])
    return Y


def plate(b, poly, x, s, t, mat, ch=.002):
    """Flat plate in the y-z plane, centred at x, thickness t, front face toward s."""
    p = np.asarray(poly, float)
    i = inset(p, ch)
    if s < 0:
        p, i = p[::-1], i[::-1]
    n = len(p)
    f = lambda q, xx: np.c_[np.full(n, xx), q]
    A, B_, C = f(p, x - s * t / 2), f(p, x + s * (t / 2 - ch)), f(i, x + s * t / 2)
    r = lambda a: np.roll(a, -1, 0)
    b.quads(np.stack([A, r(A), r(B_), B_], 1), mat); b.quads(np.stack([B_, r(B_), r(C), C], 1), mat)
    b.add(C, np.tile([s, 0, 0.0], (n, 1)), np.arange(n), [n], mat)


def cross_steel(b, B, M, xs, ys, z, h=.25, w=.25, mat="steel"):
    """Struts along x between trusses at truss nodes, with end plates."""
    xs = sorted(xs)
    for y in ys:
        for a, c in zip(xs, xs[1:]):
            x0, x1 = a + CH_H / 2 + .03, c - CH_H / 2 - .03
            hbeam(b, [x0, y, z], [x1, y, z], h, w, .014, .009, M[mat])
            for x, s in ((x0 - .010, 1), (x1 + .010, -1)):
                b.boxes([[x, y, z]], [[.020, w + .06, h + .16]], M[mat], .003)
                B.add([[x + s * .010, y + sy * (w / 2 - .035), z + sz * (h / 2 + .045)] for sy in (-1, 1) for sz in (-1, 1)], [s, 0, 0], .9)


def bracket(b, B, M, x, s, y, tip, z=Z_BOT, rise=2.25):
    """Outrigger bolted to a truss node: a beam at chord level reaching out in direction s, and a brace back up to the truss vertical."""
    m = M["steel"]
    xf = x + s * (CH_H / 2 + .018)
    hbeam(b, [xf + s * .022, y, z], [tip, y, z], .20, .20, .013, .009, m)
    b.boxes([[xf + s * .011, y, z + .02]], [[.022, .26, .40]], m, .003)                    # end plate, stiffener, tip plate
    b.boxes([[tip - s * .007, y, z]], [[.014, .21, .21]], m, .002)
    B.add([[xf + s * .022, y + sy * .092, z + .02 + sz] for sy in (-1, 1) for sz in (-.155, -.075, .075, .155)], [s, 0, 0], .9)
    p, q = np.array([tip - s * .30, y, z + .10]), np.array([x + s * (CH_H / 2 + .004), y, z + rise])
    d = (q - p) / np.linalg.norm(q - p)
    hbeam(b, p + d * .10, q - d * .08, .15, .15, .011, .008, m, up=[-d[2], 0, d[0]] if s < 0 else [d[2], 0, -d[0]])
    b.boxes([[p[0], y, z + .108]], [[.36, .20, .016]], m, .002); b.boxes([[q[0] + s * .006, y, q[2]]], [[.016, .22, .40]], m, .002)
    B.add([[p[0] + sx * .15, y + sy * .065, z + .116] for sx in (-1, 1) for sy in (-1, 1)], [0, 0, 1], .8)
    B.add([[q[0] + s * .014, y + sy * .078, q[2] + sz * .165] for sy in (-1, 1) for sz in (-1, 1)], [s, 0, 0], .8)
    for t in (-1, 1):                                                                      # web plates where the brace lands
        b.boxes([[p[0], y + t * .052, z]], [[.012, .090, .172]], m, .001)


def rods_x(b, M, xs, ys, z):
    """Horizontal cross bracing: round rods with turnbuckles between truss nodes."""
    xs = sorted(xs)
    for y0, y1 in ys:
        for a, c in zip(xs, xs[1:]):
            for (xa, xb) in ((a, c), (c, a)):
                p, q = np.array([xa + np.sign(xb - xa) * .55, y0 + .28, z]), np.array([xb - np.sign(xb - xa) * .55, y1 - .28, z + (.03 if xa < xb else -.03)])
                b.cyls([p], [q], .014, M["steel2"], segs=10)
                d = (q - p) / np.linalg.norm(q - p); m = p + (q - p) * .30
                b.cyls([m - d * .16], [m + d * .16], .026, M["zinc"], segs=12)


# ------------------------------------------------------------------------------------------------ secondary steel and struts
def strut(b, M, x, y0, y1, z=Z_STRUT):
    """Slotted channel, open side down, the grid hangers bolt through it."""
    m = M["zinc"]
    c, L = (y0 + y1) / 2, y1 - y0
    b.boxes([[x, c, z + .039]], [[.041, L, .0028]], m, .0006)
    b.boxes([[x - .0193, c, z + .020], [x + .0193, c, z + .020]], [[.0025, L, .041]], m, .0005)
    b.boxes([[x - .0145, c, z + .0012], [x + .0145, c, z + .0012]], [[.0085, L, .0025]], m, .0005)


def post(b, B, M, x, y, z0, z1):
    b.boxes([[x, y, (z0 + z1) / 2]], [[.10, .10, z1 - z0]], M["steel2"], .006)
    for z, s in ((z0, 1), (z1, -1)):
        b.boxes([[x, y, z + s * .008]], [[.24, .24, .016]], M["steel2"], .002)
        B.add([[x + sx * .085, y + sy * .085, z + s * .016] for sx in (-1, 1) for sy in (-1, 1)], [0, 0, s], .8)


# ------------------------------------------------------------------------------------------------ walkway
def grating_panel(M, w=.90, L=.995):
    """Welded bar grating, bearing bars across the walkway."""
    b = Build(); g = M["grating"]
    n = int(L / .0302)
    y = -L / 2 + L * (np.arange(n) + .5) / n
    b.boxes(np.c_[np.zeros(n), y, np.full(n, -.0125)], [[w, .0030, .025]], g, .0005)
    x = np.linspace(-w / 2 + .05, w / 2 - .05, 9)
    b.boxes(np.c_[x, np.zeros(9), np.full(9, -.003)], [[.005, L, .005]], g, .0008)
    for s in (-1, 1):
        b.boxes([[s * (w / 2 - .0015), 0, -.0125], ], [[.003, L, .025]], g, .0005)
        b.boxes([[0, s * (L / 2 - .0015), -.0125], ], [[w, .003, .025]], g, .0005)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.boxes([[sx * (w / 2 - .10), sy * (L / 2 - .12), .0012]], [[.045, .045, .003]], M["zinc"], .0006)
            b.cyls([[sx * (w / 2 - .10), sy * (L / 2 - .12), .0025]], [[sx * (w / 2 - .10), sy * (L / 2 - .12), .008]], .0075, M["zinc"], segs=6)
    return b


def walkway(b, B, M, axis, c, a0, a1, z=Z_WALK, w=.90, gaps=(), sides=(-1, 1)):
    """Stringers, toe boards and railings for a walkway along `axis` (0 = x, 1 = y) centred on c. Returns grating panel positions."""
    T = (lambda u, v, zz: [v, u, zz]) if axis == 1 else (lambda u, v, zz: [u, v, zz])       # u along, v across
    P = lambda u, v, zz: np.array(T(u, c + v, zz), float)
    for s in (-1, 1):
        cbeam(b, P(a0, s * (w / 2 + .012), z - .10), P(a1, s * (w / 2 + .012), z - .10), .15, .065, .007, M["steel2"], side=(-s if axis == 0 else s))
    rail = M["rail"]
    segs = [(a0, a1)]
    for g0, g1 in gaps:
        segs = [q for (p0, p1) in segs for q in (((p0, min(p1, g0)), (max(p0, g1), p1)) if g0 < p1 and g1 > p0 else ((p0, p1),)) if q[1] - q[0] > .2]
    for s in sides:
        v = s * (w / 2 + .030)
        for p0, p1 in segs:
            n = max(1, int(round((p1 - p0) / 1.5)))
            us = np.linspace(p0 + .06, p1 - .06, n + 1)
            for u in us:
                b.cyls([P(u, v, z - .16)], [P(u, v, z + 1.08)], .0213, rail, segs=14)
                b.boxes([P(u, v - s * .022, z - .10)], [T(.10, .012, .12)], M["steel2"], .002)
                B.add([P(u + q, v + s * .022, z - .10 + r) for q in (-.034, .034) for r in (-.035, .035)], T(0, s, 0), .42)
            b.tube([P(p0 + .06, v, z + .15), P(p0 + .06, v, z + 1.10), P(p1 - .06, v, z + 1.10), P(p1 - .06, v, z + .15)], .0213, rail, segs=14, fillet=.08)
            b.cyls([P(p0 + .06, v, z + .57)], [P(p1 - .06, v, z + .57)], .0170, rail, segs=12)
            b.boxes([P((p0 + p1) / 2, s * (w / 2 + .006), z + .052)], [T(p1 - p0, .005, .104)], rail, .001)
    n = int(round(a1 - a0))
    return [P(a0 + (k + .5) * (a1 - a0) / n, 0, z) for k in range(n)]


# ------------------------------------------------------------------------------------------------ ducts
def round_duct(b, M, axis, c, z, r, a0, a1, joint=2.4, spiral=True, mat="duct", segs=72):
    """Flanged sheet duct with rolled stiffening beads."""
    T = (lambda u, p, q: [p, u, q]) if axis == 1 else (lambda u, p, q: [u, p, q])
    n = max(1, int(round((a1 - a0) / joint)))
    J = np.linspace(a0, a1, n + 1)
    prof = []
    for k in range(n):
        s, e = J[k] + .006, J[k + 1] - .006
        prof += [(r, s)]
        for q in np.arange(.30, joint - .25, .30):                     # beads
            u = s + q * (e - s) / joint
            prof += [(r, u - .020), (r, u - .014), (r + .0045, u - .005), (r + .0045, u + .005), (r, u + .014), (r, u + .020)]
        prof += [(r, e)]
    p = np.array(prof)
    ax = "y" if axis == 1 else "x"
    ctr = (c, 0, z) if axis == 1 else (0, c, z)
    b.lathe(p, M[mat], segs=segs, center=ctr, axis=ax, sharp=60)
    bolts = []
    for u in J:                                                        # angle-ring flanges
        for s in (-1, 1):
            q = [(r - .001, u + s * .0015), (r + .040, u + s * .0015), (r + .040, u + s * .0062), (r + .006, u + s * .0062), (r + .006, u + s * .034), (r - .001, u + s * .034)]
            q = np.array(q)
            b.lathe(q if s > 0 else q[::-1], M["zinc"], segs=segs, center=ctr, axis=ax, sharp=20)
        m = int(2 * math.pi * r / .115)
        a = np.linspace(0, 2 * math.pi, m, endpoint=False)
        bolts.append((u, a))
    return J, bolts


def duct_bolts(B, axis, c, z, r, bolts):
    for u, a in bolts:
        y, w = (r + .023) * np.cos(a), (r + .023) * np.sin(a)
        for s in (-1, 1):
            p = np.stack([c + y, np.full(len(a), u + s * .0062), z + w], 1) if axis == 1 else np.stack([np.full(len(a), u + s * .0062), c + y, z + w], 1)
            B.add(p, [0, s, 0] if axis == 1 else [s, 0, 0], .42)


def trapeze(b, M, axis, c, z, r, at, top):
    """Channel under the duct on two rods."""
    T = (lambda u, p, q: [p, u, q]) if axis == 1 else (lambda u, p, q: [u, p, q])
    e = r + .16
    zz = z - r - .026
    b.boxes([T(at, c, zz)], [T(.041, 2 * e + .12, .052)], M["zinc"], .003)
    for s in (-1, 1):
        b.cyls([T(at, c + s * e, zz - .07)], [T(at, c + s * e, top)], .010, M["zinc"], segs=10)
        b.cyls([T(at, c + s * e, zz - .042), T(at, c + s * e, zz + .027)], [T(at, c + s * e, zz - .027), T(at, c + s * e, zz + .042)], .018, M["zinc"], segs=6)


# ------------------------------------------------------------------------------------------------ pipes
def pipe_run(b, M, axis, c, z, r, a0, a1, mat, clamp=2.4, collars=0.0, joint=0.0, segs=20):
    T = (lambda u, p, q: [p, u, q]) if axis == 1 else (lambda u, p, q: [u, p, q])
    b.cyls([T(a0, c, z)], [T(a1, c, z)], r, M[mat], segs=segs)
    if collars:                                                        # grooved couplings or cladding bands
        u = np.arange(math.ceil(a0 / collars) * collars, a1, collars)
        d = .032 if joint else .010
        b.cyls([T(q - d, c, z) for q in u], [T(q + d, c, z) for q in u], r * (1.22 if joint else 1.012) + .001, M[mat if joint else "zinc"], segs=segs)


def ladder(b, M, axis, c, z, a0, a1, w=.45, rung=.30):
    T = (lambda u, p, q: [p, u, q]) if axis == 1 else (lambda u, p, q: [u, p, q])
    m = (a0 + a1) / 2; L = a1 - a0
    b.boxes([T(m, c - w / 2, z), T(m, c + w / 2, z)], [T(L, .006, .10)], M["zinc"], .0012)
    b.boxes([T(m, c + s * (w / 2 - .010), z + q * .047) for s in (-1, 1) for q in (-1, 1)], [T(L, .024, .003)], M["zinc"], .0008)
    u = np.arange(a0 + .1, a1, rung)
    b.boxes([T(q, c, z - .030) for q in u], [T(.040, w, .018)], M["zinc"], .0015)


def supports(b, M, ys, struts, pipe_rows, ladder_x, main_x, z_beam=Z_SEC - .10):
    """What holds the services up: clamps from beam to channel, a trapeze under the cable ladder, hangers for main and branches."""
    zc = M["zinc"]
    C = [(x, y) for y in ys for x, y0 in struts if y > y0 and (abs(x) < 16 or y > 10)]
    C = np.array(C)
    n = len(C)
    b.boxes(np.c_[C, np.full(n, (Z_STRUT + .040 + z_beam) / 2)], [[.052, .075, z_beam - Z_STRUT - .040]], zc, .002)
    b.boxes(np.r_[np.c_[C[:, 0], C[:, 1] - .092, np.full(n, z_beam + .010)], np.c_[C[:, 0], C[:, 1] + .092, np.full(n, z_beam + .010)]], [[.050, .040, .030]], zc, .002)
    near = [y for y in ys if y < 40]
    for y in near:                                                     # cable ladder: channel and two rods at every beam
        x, z = ladder_x, 2.72 - .061
        b.boxes([[x, y, z]], [[.62, .041, .021]], zc, .001)
        for s in (-1, 1):
            b.cyls([[x + s * .275, y, z - .045]], [[x + s * .275, y, z_beam]], .005, zc, segs=8)
            b.cyls([[x + s * .275, y, z - .022], [x + s * .275, y, z + .012]], [[x + s * .275, y, z - .011], [x + s * .275, y, z + .022]], .0095, zc, segs=6)
        b.cyls([[main_x, y + .02, 2.62]], [[main_x, y + .045, 2.62]], .064, zc, segs=20)
        b.cyls([[main_x, y + .0325, 2.68]], [[main_x, y + .0325, z_beam]], .006, zc, segs=8)
    H = np.array([(x, y) for y in pipe_rows if y < 34 for x, y0 in struts if abs(x) < 15 and y > y0])      # branches: a strap at every channel
    m = len(H)
    b.cyls(np.c_[H, np.full(m, 2.445)], np.c_[H, np.full(m, Z_STRUT + .004)], .0045, zc, segs=6)
    b.cyls(np.c_[H[:, 0] - .012, H[:, 1], np.full(m, 2.42)], np.c_[H[:, 0] + .012, H[:, 1], np.full(m, 2.42)], .0245, zc, segs=14)


def stencil(b, M, text, c, right, up, h, mat="stencil"):
    """Lettering on a flat face: centre c, reading direction, up direction, letter-row height h."""
    u0, v0, u1, v1, asp = M["_sten"][text]
    c, r, u = np.asarray(c, float), np.asarray(right, float), np.asarray(up, float)
    w = h * asp
    q = [c - r * w / 2 - u * h / 2, c + r * w / 2 - u * h / 2, c + r * w / 2 + u * h / 2, c - r * w / 2 + u * h / 2]
    b.quads([q], M[mat], uv=[[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])


def pipe_label(b, M, axis, c, z, r, at, text, band, h=None, tilt=0.0, flip=1):
    """Marker sleeve round a pipe with lettering along it, facing up (tilt turns it around the pipe)."""
    T = (lambda u, p, q: [p, u, q]) if axis == 1 else (lambda u, p, q: [u, p, q])
    h = h or min(1.35 * r, .085)
    u0, v0, u1, v1, asp = M["_sten"][text]
    w = h * asp
    b.cyls([T(at - w / 2 - .05, c, z)], [T(at + w / 2 + .05, c, z)], r + .0012, M[band], segs=28)
    n = 7; a = np.linspace(-1, 1, n) * h / 2 / (r + .002) + tilt
    rr = r + .0022
    Q, UV = [], []
    for k in range(n - 1):
        f0, f1 = k / (n - 1), (k + 1) / (n - 1)
        # across = +sin side; the text's up direction points to -across for +u reading so it is not mirrored from above
        s = -1 if axis == 1 else 1
        p = lambda u, aa: T(at + flip * u, c + s * flip * rr * math.sin(aa), z + rr * math.cos(aa))
        Q.append([p(-w / 2, a[k]), p(w / 2, a[k]), p(w / 2, a[k + 1]), p(-w / 2, a[k + 1])])
        UV.append([[u0, v0 + (v1 - v0) * f0], [u1, v0 + (v1 - v0) * f0], [u1, v0 + (v1 - v0) * f1], [u0, v0 + (v1 - v0) * f1]])
    b.quads(Q, M["ink"], uv=UV)


def take_off(b, M, x, y, zd, rd, r=.18, z1=1.15):
    """Make-up air drop from the big duct: spigot, damper with actuator, flexible sleeve, perforated drum above the units."""
    z0 = zd - rd * .97
    b.lathe([(r + .10, z0 + .14), (r + .05, z0 + .02), (r + .012, z0 - .05), (r, z0 - .10), (r, z0 - .42)][::-1], M["duct"], segs=40, center=(x, y, 0), sharp=50)
    for z in (z0 - .10, z0 - .42, z0 - .95):
        b.lathe([(r - .002, z - .006), (r + .032, z - .006), (r + .032, z + .006), (r - .002, z + .006)], M["zinc"], segs=40, center=(x, y, 0), sharp=20)
    b.lathe([(r, z0 - .95), (r, z0 - .43)], M["duct"], segs=40, center=(x, y, 0))
    b.cyls([[x - r - .10, y, z0 - .27]], [[x + r + .05, y, z0 - .27]], .009, M["zinc"], segs=10)       # damper shaft and actuator
    b.boxes([[x - r - .115, y, z0 - .27]], [[.085, .19, .13]], M["white"], .008)
    b.boxes([[x - r - .162, y - .03, z0 - .25]], [[.012, .06, .03]], M["label_yellow"], .002)
    n = 14                                                                                              # pleated flexible connector
    zz = np.linspace(z0 - .955, z0 - 1.35, 2 * n + 1); rr = r + .004 + .014 * (np.arange(2 * n + 1) % 2)
    b.lathe(np.stack([rr, zz], 1)[::-1], M["rubber"], segs=40, center=(x, y, 0), sharp=80)
    zt = z0 - 1.36
    b.lathe([(r, z1 + .62), (r, zt)], M["duct"], segs=40, center=(x, y, 0))
    b.lathe([(r - .002, zt - .006), (r + .032, zt - .006), (r + .032, zt + .006), (r - .002, zt + .006)], M["zinc"], segs=40, center=(x, y, 0), sharp=20)
    R = r + .09
    b.lathe([(.0, z1), (R, z1), (R, z1 + .045), (R - .004, z1 + .05), (R - .004, z1 + .55), (R, z1 + .555), (R, z1 + .60), (r, z1 + .63)], M["white"], segs=48, center=(x, y, 0), sharp=20)
    m = 32; a = 2 * math.pi * np.arange(m) / m                                                         # slots in the drum
    for k in range(7):
        z = z1 + .09 + k * .068
        ca = np.stack([x + (R - .0035) * np.cos(a), y + (R - .0035) * np.sin(a), np.full(m, z)], 1)
        b.boxes(ca, [[.004, .030, .040]], M["black"], 0, rotz=a)


def conduit(b, M, pts, r=.0125, saddle=1.2, mat="zinc"):
    b.tube(pts, r, M[mat], segs=10, fillet=.09)


# ------------------------------------------------------------------------------------------------ lamps
def lamp(M, L=1.28, r=.032):
    """Tubular LED luminaire: clear polycarbonate tube with a frosted light engine, two end caps, two brackets. Axis along y, hangs from z = +.09."""
    b = Build()
    a = np.linspace(math.radians(200), math.radians(340), 13)
    p = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    h = L / 2 - .055
    P0, P1 = np.c_[p[:, 0], np.full(13, -h), p[:, 1]], np.c_[p[:, 0], np.full(13, h), p[:, 1]]
    b.quads(np.stack([P0[:-1], P1[:-1], P1[1:], P0[1:]], 1), M["lamp"])
    a = np.linspace(math.radians(-20), math.radians(200), 15)
    q = np.stack([(r + .0015) * np.cos(a), (r + .0015) * np.sin(a)], 1)
    Q0, Q1 = np.c_[q[:, 0], np.full(15, -h), q[:, 1]], np.c_[q[:, 0], np.full(15, h), q[:, 1]]
    b.quads(np.stack([Q0[:-1], Q1[:-1], Q1[1:], Q0[1:]], 1), M["alu"])
    for s in (-1, 1):
        b.lathe([(.0, s * (L / 2)), (r * .9, s * (L / 2)), (r + .004, s * (L / 2 - .006)), (r + .004, s * h)][::(1 if s < 0 else -1)], M["black"], segs=24, axis="y")
        b.boxes([[0, s * .38, .058]], [[.030, .034, .052]], M["zinc"], .003)
        b.boxes([[0, s * .38, .088]], [[.060, .050, .006]], M["zinc"], .001)
        b.boxes([[s * (r + .004), t * .38, .012] for t in (-1, 1)], [[.003, .024, .05]], M["zinc"], .0008)
    return b


# ------------------------------------------------------------------------------------------------ roof
def deck_profile(x0, x1, pitch=.30, d=.075):
    """Trapezoidal steel deck, cross-section points along x (height 0 at the bottom of the ribs)."""
    P = []
    k0, k1 = int(math.floor(x0 / pitch)), int(math.ceil(x1 / pitch))
    for k in range(k0, k1):
        o = k * pitch
        P += [(o, 0), (o + .125, 0), (o + .155, d), (o + .270, d)]
    return np.array([p for p in P if x0 <= p[0] <= x1])


def roof(b, M, x0, x1, y0, y1, hole):
    """Slab on corrugated deck with a rectangular opening hole = (x0, x1, y0, y1)."""
    hx0, hx1, hy0, hy1 = hole
    t = .0012
    def patch(a0, a1, c0, c1):
        p = deck_profile(a0, a1)
        p = np.r_[[[a0, np.interp(a0, p[:, 0], p[:, 1])]], p, [[a1, np.interp(a1, p[:, 0], p[:, 1])]]]
        n = len(p) - 1
        A = np.c_[p[:-1, 0], np.full(n, c0), Z_DECK + p[:-1, 1]]; B_ = np.c_[p[1:, 0], np.full(n, c0), Z_DECK + p[1:, 1]]
        C, D = B_.copy(), A.copy(); C[:, 1] = D[:, 1] = c1
        b.quads(np.stack([A, D, C, B_], 1), M["duct"])                 # seen from below
        for y, s in ((c0, -1), (c1, 1)):                               # cut concrete above the profile
            E, F = np.c_[p[:-1, 0], np.full(n, y), Z_DECK + p[:-1, 1]], np.c_[p[1:, 0], np.full(n, y), Z_DECK + p[1:, 1]]
            G, H = F.copy(), E.copy(); G[:, 2] = H[:, 2] = Z_SLAB
            q = np.stack([E, F, G, H], 1)
            b.quads(q if s < 0 else q[:, ::-1], M["concrete"])
            e = .007                                                   # sawn edge of the sheet
            E, F = E + [0, s * .0012, 0], F + [0, s * .0012, 0]
            q = np.stack([E - [0, 0, e], F - [0, 0, e], F, E], 1)
            b.quads(q if s < 0 else q[:, ::-1], M["zinc"])
            b.quads((np.stack([E, F, F - [0, s * .012, 0], E - [0, s * .012, 0]], 1)) if s < 0 else np.stack([E, F, F - [0, s * .012, 0], E - [0, s * .012, 0]], 1)[:, ::-1], M["zinc"])
        for x, s in ((a0, -1), (a1, 1)):
            z = Z_DECK + np.interp(x, p[:, 0], p[:, 1])
            q = [[x, c0, z], [x, c1, z], [x, c1, Z_SLAB], [x, c0, Z_SLAB]]
            b.quads([q if s > 0 else q[::-1]], M["concrete"])
    patch(x0, hx0, y0, y1); patch(hx1, x1, y0, y1); patch(hx0, hx1, y0, hy0); patch(hx0, hx1, hy1, y1)
