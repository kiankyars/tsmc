"""Hardware inside the EUV source vessel. Units mm, z along the optical axis (bowl at -z), x along the droplet line, y up in the picture."""
import math
import numpy as np
import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon
from fab.geo import Build, instances, inset, rrect
from . import source_time as T

RNG = np.random.default_rng(41)


# ------------------------------------------------------------------ helpers
def frame(origin, z, x=None):
    """4x4 matrix of a local frame: local z along `z`, local x near `x`."""
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.array([0, 0, 1.0]) if x is None else np.asarray(x, float)
    if abs(np.dot(x, z)) > .999 * np.linalg.norm(x):
        x = np.array([0, 1.0, 0]) if abs(z[1]) < .9 else np.array([1.0, 0, 0])
    x = x - z * np.dot(x, z); x /= np.linalg.norm(x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, origin
    return M


def spin(phi):
    M = np.eye(4); c, s = math.cos(phi), math.sin(phi); M[:2, :2] = [[c, -s], [s, c]]
    return M


def euler(M):
    return tuple(Matrix(np.asarray(M)[:3, :3].tolist()).to_euler())


class Rig(Build):
    """Build with a transform stack, plates with holes and a list of screws to scatter."""

    def __init__(self):
        super().__init__(); self.xf = np.eye(4); self.screws = []

    def at(self, M):
        rig, old = self, self.xf
        rig.xf = old @ np.asarray(M, float)

        class _C:
            def __enter__(s): return rig
            def __exit__(s, *a): rig.xf = old
        return _C()

    def add(self, verts, normals, loops, totals, mat, uv=None):
        R, t = self.xf[:3, :3], self.xf[:3, 3]
        v = np.asarray(verts, float) @ R.T + t
        n = np.asarray(normals, float) @ R.T if normals is not None else None
        super().add(v, n, loops, totals, mat, uv)

    def lathe(self, profile, mat, segs=64, center=(0, 0, 0), axis="z", sharp=30.0, arc=2 * math.pi):
        """Like Build.lathe, plus UVs in mm (u around, v along the profile) for turned-metal shading."""
        p = np.asarray(profile, float); d = np.diff(p, axis=0)
        ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        fn = np.stack([d[:, 1], -d[:, 0]], 1) / ln[:, None]
        vv = np.concatenate([[0], np.cumsum(ln)]) + RNG.uniform(0, 500)
        full = abs(arc - 2 * math.pi) < 1e-6
        th = np.linspace(0, arc, segs, endpoint=not full); m = len(th); cols = segs if full else segs - 1
        cs = math.cos(math.radians(sharp)); rm = max(float(p[:, 0].max()), 1.0)
        c, s = np.cos(th), np.sin(th)
        i = np.arange(cols); j = (i + 1) % m; q = np.stack([i, j, j + m, i + m], 1).reshape(-1)
        uu = np.stack([i, i + 1, i + 1, i], 1) * (arc / (segs if full else segs - 1)) * rm
        for k in range(len(d)):
            na = fn[k] if k == 0 or np.dot(fn[k], fn[k - 1]) < cs else fn[k] + fn[k - 1]
            nb = fn[k] if k == len(d) - 1 or np.dot(fn[k], fn[k + 1]) < cs else fn[k] + fn[k + 1]
            na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
            v = np.concatenate([np.stack([a[0] * c, a[0] * s, np.full(m, a[1])], 1) for a in (p[k], p[k + 1])])
            n = np.concatenate([np.stack([a[0] * c, a[0] * s, np.full(m, a[1])], 1) for a in (na, nb)])
            if axis == "x": v, n = v[:, [2, 0, 1]], n[:, [2, 0, 1]]
            elif axis == "y": v, n = v[:, [1, 2, 0]], n[:, [1, 2, 0]]
            w = np.stack([np.full(cols, vv[k]), np.full(cols, vv[k]), np.full(cols, vv[k + 1]), np.full(cols, vv[k + 1])], 1)
            self.add(v + np.asarray(center, float), n, q, np.full(cols, 4), mat, np.stack([uu, w], -1).reshape(-1, 2))
        return self

    def screw(self, p, size=5.0, z=(0, 0, 1)):
        """Remember a socket-head screw: head sits on p, axis z (local)."""
        M = self.xf @ frame(p, z)
        self.screws.append((M[:3, 3].copy(), euler(M @ spin(RNG.uniform(0, 6.28))), size))

    def ring_of_screws(self, r, z, n, size=5.0, a0=0.0, arc=None):
        for k in range(n):
            a = a0 + (2 * math.pi if arc is None else arc) * k / n
            self.screw((r * math.cos(a), r * math.sin(a), z), size)

    def plate(self, outer, holes, z0, z1, mat, ch=0.5, back=True):
        """Flat plate with holes in the local xy plane from z0 (back) to z1 (front), chamfered front and back edges."""
        def ccw(p):
            p = np.asarray(p, float); a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); return p if a > 0 else p[::-1]
        polys = [ccw(outer)] + [ccw(h)[::-1] for h in holes]
        ins = [inset(p, ch) for p in polys]
        tri = np.array(tessellate_polygon([[Vector((*q, 0)) for q in p] for p in ins]), int).reshape(-1, 3)
        P = np.concatenate(ins); n = len(P)
        a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
        flip = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) < 0
        tri[flip] = tri[flip][:, ::-1]
        self.add(np.c_[P, np.full(n, z1)], np.tile([0, 0, 1.0], (n, 1)), tri.ravel(), np.full(len(tri), 3), mat, P[tri.ravel()])
        if back:
            self.add(np.c_[P, np.full(n, z0)], np.tile([0, 0, -1.0], (n, 1)), tri[:, ::-1].ravel(), np.full(len(tri), 3), mat, P[tri[:, ::-1].ravel()])
        for p, q in zip(polys, ins):
            m = len(p); i = np.arange(m); j = (i + 1) % m
            e = p[j] - p[i]; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
            fn = np.stack([e[:, 1], -e[:, 0]], 1)
            prv = np.roll(fn, 1, 0); nxt = np.roll(fn, -1, 0)
            n0 = np.where((np.sum(prv * fn, 1) > .8)[:, None], prv + fn, fn); n1 = np.where((np.sum(nxt * fn, 1) > .8)[:, None], nxt + fn, fn)
            n0 /= np.linalg.norm(n0, axis=1, keepdims=True); n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
            rows = [(p, z0 + ch, p, z1 - ch, 0.0), (p, z1 - ch, q, z1, .7)] + ([(q, z0, p, z0 + ch, -.7)] if back else [])
            for (a, za, b, zb, k) in rows:
                v = np.stack([np.c_[a[i], np.full(m, za)], np.c_[a[j], np.full(m, za)], np.c_[b[j], np.full(m, zb)], np.c_[b[i], np.full(m, zb)]], 1)
                N0, N1 = np.c_[n0 * math.sqrt(1 - k * k), np.full(m, k)], np.c_[n1 * math.sqrt(1 - k * k), np.full(m, k)]
                self.add(v.reshape(-1, 3), np.stack([N0, N1, N1, N0], 1).reshape(-1, 3), np.arange(4 * m), np.full(m, 4), mat)
        return self


def circle(r, n=32, cx=0.0, cy=0.0, a0=0.0):
    a = a0 + np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def slot(l, w, cx=0.0, cy=0.0, ang=0.0, n=6):
    p = rrect(l, w, w / 2 * .999, n)
    c, s = math.cos(ang), math.sin(ang)
    return p @ np.array([[c, s], [-s, c]]) + [cx, cy]


def screw_mesh(m_head, m_in):
    """Socket head cap screw for a 1 mm thread, scaled by the instancer. Head 1.5 d wide, 1 d high, hex recess."""
    b = Rig()
    b.lathe([(.84, 0), (.84, .06), (.76, .06), (.76, .92), (.69, 1.0), (.46, 1.0)], m_head, segs=28)
    hx = circle(.43, 6)
    k = 28
    out = circle(.46, k)
    # flat land from the round edge to the hexagon, then the hexagonal well
    ang = np.arctan2(out[:, 1], out[:, 0])
    rad = .43 * math.cos(math.pi / 6) / np.cos(((ang + math.pi / 6) % (math.pi / 3)) - math.pi / 6)
    inn = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    i = np.arange(k); j = (i + 1) % k
    b.quads(np.stack([np.c_[out[i], np.full(k, 1.0)], np.c_[out[j], np.full(k, 1.0)], np.c_[inn[j], np.full(k, .98)], np.c_[inn[i], np.full(k, .98)]], 1), m_head)
    i = np.arange(6); j = (i + 1) % 6
    b.quads(np.stack([np.c_[hx[j], np.full(6, .98)], np.c_[hx[i], np.full(6, .98)], np.c_[hx[i], np.full(6, .42)], np.c_[hx[j], np.full(6, .42)]], 1), m_in)
    b.add(np.c_[hx, np.full(6, .42)], np.tile([0, 0, 1.0], (6, 1)), np.arange(6), [6], m_in)
    return b.object("screw_src")


# ------------------------------------------------------------------ the bowl
def collector(mat, mat_edge, mat_steel):
    """Ellipsoid mirror with exact normals."""
    nr, ns = 200, 900
    r = np.concatenate([np.linspace(T.R_HOLE, T.R_RIM, nr)])
    th = np.linspace(0, 2 * math.pi, ns, endpoint=False)
    z = T.ell_z(r)
    X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
    V = np.stack([X, Y, np.repeat(z[:, None], ns, 1)], -1)
    N = -np.stack([X / T.B ** 2, Y / T.B ** 2, np.repeat((z[:, None] - T.C) / T.A ** 2, ns, 1)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    a = (np.arange(nr - 1)[:, None] * ns + np.arange(ns)[None]); b = np.arange(nr - 1)[:, None] * ns + (np.arange(ns)[None] + 1) % ns
    L = np.stack([a, a + ns, b + ns, b], -1).reshape(-1)
    g = Rig(); g.add(V.reshape(-1, 3), N.reshape(-1, 3), L, np.full((nr - 1) * ns, 4), mat)
    # polished bevels and ground side of the substrate, outer and inner edge
    zr, zh = float(z[-1]), float(z[0])
    g.lathe([(T.R_RIM, zr), (T.R_RIM + 1.6, zr - .5), (T.R_RIM + 2.0, zr - 2.0), (T.R_RIM + 2.0, zr - 40)][::1], mat_edge, segs=360)
    g.lathe([(T.R_HOLE - 1.6, zh - 30), (T.R_HOLE - 1.6, zh - 1.2), (T.R_HOLE, zh)], mat_steel, segs=180)
    return g.object("collector")


def bore(m):
    """Centre hole. It opens out behind the mirror, so its wall lies in shadow: from the front it is a black pupil with a hint of depth."""
    g = Rig(); zh = float(T.ell_z(T.R_HOLE))
    # stainless centre ring, a hair below the mirror
    g.lathe([(51.6, zh - 12), (51.6, zh - 3.0), (51.0, zh - 2.4), (49.4, zh - 2.4), (48.8, zh - 3.0), (48.8, zh - 7.5), (50.0, zh - 9)], m["hole_ring"], segs=240)
    slope = 54.0 / -zh                                        # the shadow edge of the hole: anything outside this cone gets no direct light
    prof, z = [], zh - 9
    for k in range(7):
        r = slope * -z * 1.0 + 12
        z2 = z - 46 - 6 * k
        prof += [(r + 6, z), (slope * -z2 + 18, z2 + 3), (slope * -z2 + 4, z2 + 3), (slope * -z2 + 4, z2)]
        z = z2
    g.lathe(prof, m["bore"], segs=160)
    rl = slope * -z + 6
    # far end: black baffle and the last lens of the laser line
    g.lathe([(rl + 30, z), (74, z - 2), (72, z - 5), (72, z - 26)], m["bore"], segs=160)
    g.lathe([(72, z - 12), (70, z - 11), (68, z - 12), (68, z - 20)], m["bore"], segs=160)
    th = np.linspace(0, 1, 14)
    g.lathe([(68 * (1 - q) + 1e-3, z - 20 + 9 * (1 - (1 - q) ** 2)) for q in th], m["bore"], segs=128)                # no glass: it shows a small ring in the dark opening
    return g.object("bore")


def rim(m):
    """Gas slot, stainless cover lip and the black clamp ring around the bowl."""
    g = Rig(); zr = T.Z_RIM
    lip = Rig(); lip.lathe([(342, zr - 46), (342, zr + .5), (342.6, zr + 2.4), (344.2, zr + 3.2), (361, zr + 5.6), (364, zr + 5.0), (364, zr + 1)][::1], m["lip"], segs=360); lip.object("lip")
    # black clamp ring with countersunk bright screws
    n, out = 720, 389.0
    holes = [circle(6.6, 24, 376.5 * math.cos(a), 376.5 * math.sin(a)) for a in np.arange(16) * 2 * math.pi / 16 + .1]
    g.lathe([(365.5, zr - 10), (365.5, zr + 7.2), (366.6, zr + 8.4), (387.6, zr + 8.4), (388.8, zr + 7.2), (388.8, zr - 2)], m["black"], segs=360)
    for k in range(16):
        a = 2 * math.pi * k / 16 + .1
        c, s = 376.8 * math.cos(a), 376.8 * math.sin(a)
        g.lathe([(9.2, zr + 8.45), (6.4, zr + 8.7), (6.2, zr + 8.5)], m["steel"], segs=32, center=(c, s, 0))
        g.screw((c, s, zr + 8.3), 6.0)
        for d in (-.075, .075):                                   # dowel holes
            c2, s2 = 377 * math.cos(a + math.pi / 16 + d), 377 * math.sin(a + math.pi / 16 + d)
            g.cyls([[c2, s2, zr + 8.0]], [[c2, s2, zr + 8.55]], 2.4, m["dark"], segs=16)
    # floor flange between the ring and the wall
    g.lathe([(389.5, zr - 4), (389.5, zr + 1.2), (390.5, zr + 2.2), (424, zr + 2.2)], m["steel_turn"], segs=360)
    g.ring_of_screws(408, zr + 2.2, 48, 5.0, a0=.03)
    return g


# ------------------------------------------------------------------ vessel wall
VANE0, VANE1 = 214.0, 1006.0


def r_in(z):
    return T.cone(z) + 20.0


def r_wall(z):
    return r_in(z) + np.interp(z, [VANE0, VANE1], [92.0, 42.0])


def barrel(g, m):
    """Port section between the clamp ring and the vanes: liner panels with seams."""
    z0, z1 = T.Z_RIM + 2.2, 188.0
    n = 16
    for k in range(n):
        a0 = 2 * math.pi * k / n + .006
        with g.at(spin(a0)):
            arc = 2 * math.pi / n - .012
            g.lathe([(424.0, z1), (422.6, z1 - 1.4), (422.6, z0 + 12), (424.0, z0 + 10.6)], m["liner"], segs=20, arc=arc)
            for zz in (z0 + 24, z1 - 14):
                for a in (.035, arc / 2, arc - .035):
                    c, s = math.cos(a), math.sin(a)
                    g.screw((422.6 * c, 422.6 * s, zz), 4.0, (-c, -s, 0))
    g.lathe([(430, z1), (430, z0)], m["dark"], segs=180)
    # heated gutter under the vanes with a film of liquid tin
    R = 402.0
    th = np.linspace(math.pi * 1.02, math.pi * 2.02, 18)
    prof = [(R + 15 * math.cos(a), 206 + 15 * math.sin(a)) for a in th]
    g.lathe([(R - 17.0, 207)] + prof[::1] + [(R + 17, 207)], m["steel_turn"], segs=300)
    g.lathe([(R - 11.0, 197.2), (R + 11.0, 197.2)][::-1], m["tin_wet"], segs=300)
    g.lathe([(R + 17, 207), (R + 17, 190), (R - 12, 190), (R - 17, 196), (R - 17, 207)], m["steel_turn"], segs=300)


def cone_wall(g, m):
    zz = np.linspace(VANE1, VANE0 - 6, 24)
    g.lathe([(float(r_wall(z)), z) for z in zz], m["liner"], segs=256)


HOOPS = (300, 420, 540, 660, 780, 890)


def hoops(m):
    """Support hoops on the wall. They and their shadows cut the light between the fins into white squares, and in the bowl they draw dotted rings around the
    star. So they only exist where the shot before this one shows them (its last frames and our first ones); then their material dissolves."""
    g = Rig()
    for z in HOOPS:
        r = float(r_wall(z))
        g.lathe([(r - 1, z + 7), (r - 9, z + 6), (r - 10, z + 5), (r - 10, z - 5), (r - 9, z - 6), (r - 1, z - 7)], m["hoop"], segs=256)
    return g.object("hoops")


def vane_mesh(kind, m, seed):
    """One radial fin, lying in the local xz plane (x = radius), 2.6 mm thick, with stress-relief slots and an uneven, tin-loaded inner edge."""
    r = np.random.default_rng(seed)
    z = np.linspace(VANE0, VANE1, 150)
    # inner edge: straight cut with shallow waves of frozen tin
    t = np.linspace(0, 1, len(z))
    wob = sum(r.uniform(.15, .5) * np.sin(2 * math.pi * k * t + r.uniform(0, 6.28)) for k in (3, 7, 13, 23))
    inner = np.c_[r_in(z) + .11 * wob, z]
    outer = np.c_[r_wall(z[::-1]) - .5, z[::-1]]
    poly = np.concatenate([inner, outer])
    holes = []
    for zc in (258, 340, 380, 460, 500, 580, 620, 700, 740, 830, 936):
        rc = float(r_in(zc) + (r_wall(zc) - r_in(zc)) * .56)
        ang = math.atan2(T.Z_IF - T.Z_RIM, -T.R_RIM)
        holes.append(slot(26 if zc < 800 else 20, 6.5 if zc < 800 else 5.0, rc, zc, ang))
    g = Rig()
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = (1, 0, 0), (0, 0, 1), (0, -1, 0)
    with g.at(M):
        g.plate(poly[::-1], holes, -1.3, 1.3, m["vane"], ch=.45)
    # feet with screws on the wall
    for zc in (300, 420, 540, 660, 780, 890):
        rc = float(r_wall(zc)) - 13
        g.boxes([[rc + 2.5, 2.9, zc]], [[7, 3.2, 30]], m["flange"], chamfer=1.4)               # long flat cleats: square blocks would stand there as white tiles
    return g.object(f"vane_{kind}")


def vanes(m, n=80):
    src = [vane_mesh(k, m, 100 + k) for k in range(5)]
    a = 2 * math.pi * (np.arange(n) + .5) / n
    r = np.random.default_rng(7)
    rot = np.c_[np.zeros(n), np.zeros(n), a + r.normal(0, .0015, n)]
    return instances("vanes", src, np.zeros((n, 3)), rot=rot, index=r.integers(0, 5, n))


def drip_mesh(k, mat):
    """A frozen run of tin: thin tail, wavy body, a bead at the low end. Lies along -z, half sunk into the surface at x = 0."""
    r = np.random.default_rng(300 + k)
    t = np.linspace(0, 1, 26)
    bead = np.exp(-((t - .86) / .10) ** 2)
    rad = (.16 + .20 * t + .10 * np.sin(t * r.uniform(9, 16) + r.uniform(0, 6)) * t + r.uniform(.42, .62) * bead) * np.sqrt(np.clip((1 - t) / .10, 0, 1)) * np.sqrt(np.clip(t / .06, 0, 1))
    pts = [(max(float(a), 1e-4), -float(b) * r.uniform(5.0, 5.0)) for a, b in zip(rad, t)]
    g = Rig(); g.lathe(pts[::-1], mat, segs=14, sharp=80)
    return g.object(f"drip_{k}")


def drips(m, n=80):
    """Beads and runs of frozen tin along the fins (they creep down towards the bowl) and hanging drops at their lower tips."""
    r = np.random.default_rng(77)
    src = [drip_mesh(k, m["tin_frozen"]) for k in range(6)]
    P, R, S, I = [], [], [], []
    ax = np.array([T.R_RIM, 0, -(T.Z_IF - T.Z_RIM)]); ax /= np.linalg.norm(ax)          # downhill along the inner edge: outwards and to the bowl
    for a in 2 * math.pi * (np.arange(n) + .5) / n:
        k = r.poisson(15)
        z = VANE0 + (VANE1 - VANE0) * r.beta(1.0, 1.9, k)
        on_edge = r.random(k) < .55
        dep = np.where(on_edge, r.uniform(-.1, .5, k), r.uniform(3, 60, k) * np.interp(z, [VANE0, VANE1], [1.0, .45]))
        side = np.where(r.random(k) < .5, -1, 1) * np.where(on_edge, r.uniform(0, .9, k), 1.25)
        w = np.where(on_edge, r.gamma(4, .42, k), r.gamma(3, .32, k)) + .35
        ln = w * r.uniform(.8, 2.6, k)
        z = np.append(z, VANE0 + 1.0); dep = np.append(dep, r.uniform(0, 6)); side = np.append(side, 0); w = np.append(w, r.uniform(1.8, 3.8)); ln = np.append(ln, r.uniform(1.6, 3.2))
        for zi, di, si, wi, li in zip(z, dep, side, w, ln):
            rad = float(r_in(zi)) + di
            p = np.array([rad * math.cos(a) - si * math.sin(a), rad * math.sin(a) + si * math.cos(a), zi])
            d = np.array([ax[0] * math.cos(a), ax[0] * math.sin(a), ax[2]])
            M = frame(p, -d) @ spin(r.uniform(0, 6.28))
            P.append(p); R.append(euler(M)); S.append((wi, wi, li)); I.append(r.integers(0, 6))
    return instances("drips", src, np.array(P), rot=np.array(R), scale=np.array(S), index=np.array(I))


def if_cap(g, m):
    """Smooth cone from the last vanes to the intermediate focus."""
    r0 = float(r_wall(VANE1))
    g.lathe([(3.0, 1262), (3.0, 1238), (4.2, 1235.4), (9, 1233), (17, 1215), (19, 1214), (20.5, 1206), (30, 1172), (32.5, 1171), (33.5, 1160),
             (47, 1108), (50, 1107), (51, 1094), (r_in(1030) + 4, 1030), (r0 - 14, 1012), (r0, 1010)][::1], m["cap"], segs=200)
    g.lathe([(3.2, 1244), (.01, 1244)], m["cap"], segs=64)


OBS_Z = 905.0


def obscuration(main, m):
    """Not in the picture any more: it hid the star in the first frames. Kept because the shot before this one names it.
    Small cooled stop on the axis that keeps direct light and debris off the focus, on one slim finger from the low side. It sits in the
    cone that the bowl's hole leaves dark. Own object, left out of mirrors: enlarged by the bowl it would hang behind the star like a paddle."""
    g = Rig(); z, R = OBS_Z, 11.0
    rr = float(r_wall(z))
    g.lathe([(.01, z - 5), (R - 1.0, z - 5), (R, z - 4), (R, z + 3.4), (R - .9, z + 4.3), (R - 2.6, z + 4.3), (R - 3.0, z + 3.7), (.01, z + 3.7)], m["dark"], segs=128)
    with g.at(frame((0, -rr + 2, z), (0, 1, 0), (0, 0, 1))):
        L = rr - 2 - R
        g.lathe([(11, 0), (11, 4), (10, 5), (5.2, 5), (4.6, 6), (4.0, 14), (2.6, L * .62), (1.9, L + 1.5)], m["dark"], segs=48)
        g.ring_of_screws(8, 5, 4, 2.5)
    main.screws += g.screws
    ob = g.object("stop"); ob.visible_glossy = False
    return ob


# ------------------------------------------------------------------ ports
def port(g, m, z, phi, r_fl=34, snout=(20, 13), length=86, kind="cam", screws=8):
    """A flange on the barrel wall with a snout that looks at the plasma."""
    p = np.array([421 * math.cos(phi), 421 * math.sin(phi), z])
    d = -p / np.linalg.norm(p)
    M = frame(p, d)
    if kind in ("blind", "window", "pump"):
        with g.at(M):
            if kind == "blind":                                                            # blank cover with a raised hub and a handle
                g.lathe([(r_fl, -14), (r_fl, 6.4), (r_fl - 1.4, 7.8), (r_fl * .52, 7.8), (r_fl * .50, 9.4), (r_fl * .47, 10), (.01, 10)], m["steel_turn"], segs=72)
                g.tube([(-r_fl * .30, 0, 8), (-r_fl * .30, 0, 21), (r_fl * .30, 0, 21), (r_fl * .30, 0, 8)], 1.7, m["steel"], segs=14, fillet=5)
            elif kind == "window":                                                         # sight glass
                g.lathe([(r_fl, -14), (r_fl, 9.4), (r_fl - 1.6, 11), (r_fl * .66, 11), (r_fl * .62, 9.6), (r_fl * .60, 3)], m["flange"], segs=72)
                g.lathe([(r_fl * .62, 4), (r_fl * .3, 5.6), (.01, 6.2)], m["lens"], segs=48)
            else:                                                                          # pump mouth behind a coarse grid
                g.lathe([(r_fl, -14), (r_fl, 8), (r_fl - 1.6, 9.6), (r_fl * .80, 9.6), (r_fl * .76, 12), (r_fl * .76, 30), (r_fl * .72, 32), (r_fl * .67, 30.5), (r_fl * .66, -8)], m["steel"], segs=72)
                g.lathe([(r_fl * .66, -7), (.01, -7)], m["dark"], segs=48)
                for q in np.linspace(-.5, .5, 6):
                    h = r_fl * .66 * math.sqrt(1 - (q * 1.24) ** 2)
                    g.boxes([[q * 1.24 * r_fl * .66, 0, 22]], [[1.5, 2 * h, 2.4]], m["flange"], chamfer=.4)
            g.ring_of_screws(r_fl * (.76 if kind == "blind" else .84 if kind == "window" else .89), {"blind": 7.8, "window": 11, "pump": 9.6}[kind], screws + (2 if kind == "pump" else 0), 5.0 if r_fl > 28 else 4.0, a0=.35)
        return
    with g.at(M):
        g.lathe([(r_fl, -14), (r_fl, 6.4), (r_fl - 1.4, 7.8), (snout[0] + 5.5, 7.8), (snout[0] + 3.5, 9.4), (snout[0] + 2.2, 14)], m["flange"], segs=72)
        L = length
        r0, r1 = snout
        g.lathe([(r0 + 2.2, 14), (r0 + .4, 18), (r0, 24), (r0, L * .55), (r0 + 1.6, L * .55 + .8), (r0 + 1.6, L * .55 + 5), (r0, L * .55 + 5.8), (r1 + 1.2, L - 1.2), (r1, L),
                 (r1 - 2.2, L), (r1 - 2.6, L - .8), (r1 - 2.6, L - 34)], m["steel"], segs=64)
        g.lathe([(r1 - 2.6, L - 34), (.01, L - 34)], m["lamp"] if kind == "lamp" else m["lens"], segs=48)
        if kind == "cam":
            g.lathe([(r1 - 2.6, L - 28), (r1 - 4.6, L - 28.5), (r1 - 4.6, L - 33)], m["black"], segs=48)
        g.ring_of_screws(r_fl - 6.5, 7.8, screws, 5.0, a0=.2)


def generator(g, m):
    """Droplet generator: flange, nozzle block and the slim shroud that carries the stream towards the plasma. Droplets fly along +x."""
    with g.at(frame((-424, 0, 0), (1, 0, 0), (0, 0, 1))):
        g.lathe([(96, -14), (96, 9), (94, 11), (58, 11), (55, 13), (54, 26), (52.5, 27.5), (40, 27.5), (38.5, 29), (38.5, 58), (37, 59.5), (25, 59.5), (23.5, 61), (22, 84),
                 (13.5, 112), (12.5, 114)], m["steel_turn"], segs=128)
        g.ring_of_screws(84, 11, 16, 8.0, a0=.1)
        g.ring_of_screws(46, 27.5, 8, 5.0, a0=.3)
        g.ring_of_screws(31, 59.5, 6, 4.0, a0=.1)


SHX = ([-312, -272, -60, -46], [12.5, 8.6, 6.4, 6.4])                      # outer radius of the shroud along x


def shroud(main, m, tip=-46.0):
    """Thin-walled channel around the stream with a long slot facing the lens and a turned collar at its end. Own object: the afterglow lamp skips it."""
    g = Rig(); st, tp = m["shroud"], m["tip"]
    x0, x1 = -312.0, tip
    sa, sb, g0 = -236.0, -72.0, .52                                                      # slot from sa to sb, half-width in radians
    e = 3.4                                                                              # its ends are round
    c = 1 - np.cos(np.linspace(0, math.pi / 2, 14))
    X = np.unique(np.concatenate([np.linspace(x0, sa, 12), sa + e * c, sa + e * (2 - c), np.linspace(sa + 2 * e, sb - 2 * e, 40), sb - e * c, sb - e * (2 - c), np.linspace(sb, x1, 8)]).round(5))
    ro = np.interp(X, *SHX); ri = ro - .9
    d = np.minimum(X - sa, sb - X)
    gap = g0 * np.sqrt(np.clip(1 - np.clip(1 - d / e, 0, 1) ** 2, 0, 1)) * (d > 0)
    mid = math.radians(62)                                                                 # slot direction in the yz plane
    a = np.linspace(0, 1, 97)
    for rr, flip in ((ro, False), (ri, True)):
        A = mid + gap[:, None] + (2 * math.pi - 2 * gap[:, None]) * a[None]
        Y, Z = rr[:, None] * np.cos(A), rr[:, None] * np.sin(A)
        XX = np.repeat(X[:, None], len(a), 1)
        if flip: Y, Z, XX = Y[:, ::-1], Z[:, ::-1], XX[:, ::-1]
        g.grid(XX, Y, Z, st)
    for s in (1, -1):                                                                      # cut faces of the slot
        A = mid + s * gap
        p, q = np.c_[X, ro * np.cos(A), ro * np.sin(A)], np.c_[X, ri * np.cos(A), ri * np.sin(A)]
        f = np.stack([p[:-1], p[1:], q[1:], q[:-1]], 1)[(gap[1:] + gap[:-1]) > 0]
        g.quads(f if s > 0 else f[:, ::-1], st)
    with g.at(frame((0, 0, 0), (1, 0, 0), (0, 0, 1))):
        # collar with a rounded mouth, clamp bands with a screw block
        g.lathe([(6.35, -62), (7.3, -62), (7.7, -61.6), (7.7, -52.4), (7.3, -52), (6.9, -52), (6.9, -51), (7.4, -50.6), (7.4, x1 - 1.1), (7.0, x1 - .35), (6.45, x1), (5.9, x1 - .15), (5.55, x1 - .7), (5.5, x1 - 12)], tp, segs=128)
        # recessed front plate: the stream leaves through a small raised lip
        g.lathe([(5.52, x1 - 2.6), (5.3, x1 - 3.0), (2.75, x1 - 3.0), (2.45, x1 - 2.8), (2.15, x1 - 1.7), (1.95, x1 - 1.5), (1.70, x1 - 1.5), (1.45, x1 - 1.8), (1.35, x1 - 2.6), (1.35, x1 - 16)], tp, segs=96)
        for k in range(3):
            a3 = 2 * math.pi * k / 3 + .9
            g.screw((4.0 * math.cos(a3), 4.0 * math.sin(a3), x1 - 3.0), 1.0)
        for k in range(6):
            a6 = 2 * math.pi * k / 6 + .3
            g.screw((7.55 * math.cos(a6), 7.55 * math.sin(a6), -57), 1.5, (math.cos(a6), math.sin(a6), 0))
        for xb in (-250, -150):
            r = float(np.interp(xb, *SHX))
            g.lathe([(r - .2, xb - 5), (r + 1.8, xb - 5), (r + 2.4, xb - 4.4), (r + 2.4, xb + 4.4), (r + 1.8, xb + 5), (r - .2, xb + 5)], st, segs=96)
            g.boxes([[0, r + 4.2, xb]], [[7, 6.5, 8.4]], st, chamfer=.5)
            g.screw((0, r + 7.4, xb), 2.5, (0, 1, 0))
    main.screws += g.screws
    return g.object("shroud")


def splat_mesh(k, mat):
    """A frozen splash: low dome with a soft foot, a little out of round."""
    r = np.random.default_rng(500 + k); h = r.uniform(.28, .55); t = np.linspace(0, math.pi / 2, 9)
    g = Rig(); g.lathe([(1.06, -.05), (1.03, .02)] + [(max(math.cos(q) ** .9, 1e-3), h * math.sin(q) ** .9 + .02) for q in t[1:]], mat, segs=20, sharp=80)
    return g.object(f"splat_{k}")


def splats(m):
    """Tin splashes on the shroud, the liner and the clamp ring."""
    r = np.random.default_rng(91); src = [splat_mesh(k, m["tin_frozen"]) for k in range(4)]
    P, R, S = [], [], []

    def put(p, n, w):
        P.append(p); R.append(euler(frame((0, 0, 0), n, r.normal(size=3)))); S.append((w * r.uniform(.8, 1.25), w, w))
    n = 0
    while n < 240:                                                                         # shroud: dense at the tip
        x = -63 - 170 * r.beta(.8, 2.4); A = r.uniform(0, 2 * math.pi)
        if abs((A - math.radians(62) + math.pi) % (2 * math.pi) - math.pi) < .62: continue
        nn = np.array([0, math.cos(A), math.sin(A)]); put(np.array([x, 0, 0]) + nn * float(np.interp(x, *SHX)), nn, min(r.gamma(1.5, .10) + .05, .7)); n += 1
    for _ in range(1500):                                                                  # liner of the port section
        A, z = r.uniform(0, 2 * math.pi), r.uniform(T.Z_RIM + 14, 186)
        put(np.array([422.6 * math.cos(A), 422.6 * math.sin(A), z]), (-math.cos(A), -math.sin(A), 0), min(r.gamma(1.4, .55) + .25, 4.5))
    for _ in range(500):                                                                   # clamp ring and floor
        A, q = r.uniform(0, 2 * math.pi), r.uniform(367, 420)
        if 387 < q < 391: continue
        put(np.array([q * math.cos(A), q * math.sin(A), T.Z_RIM + (8.4 if q < 388 else 2.2)]), (0, 0, 1), min(r.gamma(1.4, .35) + .2, 2.4))
    return instances("splats", src, np.array(P), rot=np.array(R), scale=np.array(S), index=r.integers(0, 4, len(P)))


def catcher(g, m):
    """Tin catcher: heated tube, dark mouth on the droplet line."""
    with g.at(frame((424, 0, 0), (-1, 0, 0), (0, 0, 1))):
        g.lathe([(92, -14), (92, 9), (90, 11), (62, 11), (60, 13), (60, 40), (56, 44), (50, 46), (47, 48), (45, 96), (46.5, 98), (46.5, 104), (45, 106), (43, 126),
                 (42, 127.5), (40.4, 127.5), (39.4, 126.4), (31, 70), (30, -10)], m["steel_turn"], segs=128)
        g.lathe([(30, -10), (.01, -12)], m["dark"], segs=64)
        g.ring_of_screws(80, 11, 14, 8.0)
        for z in (60, 72, 84):                                                            # band heaters
            g.lathe([(45.6, z - 4), (49, z - 4), (49.6, z - 3.4), (49.6, z + 3.4), (49, z + 4), (45.6, z + 4)], m["black"], segs=96)


def hoses(g, m):
    """Steel lines and braided hoses that hug the wall."""
    def ring_pt(a, r, z):
        return (r * math.cos(a), r * math.sin(a), z)
    for (a0, a1, z, r, rad) in ((2.0, 2.95, 120, 408, 5.0), (2.05, 2.92, 136, 407, 5.0), (.35, 1.3, 104, 409, 6.0), (3.4, 4.6, 96, 408, 5.0), (3.45, 4.55, 112, 408, 5.0), (4.9, 5.95, 128, 407, 6.0)):
        a = np.linspace(a0, a1, 40)
        zz = z + 10 * np.sin((a - a0) * 3.1)
        pts = [ring_pt(a0 - .02, 430, zz[0] + 14)] + [ring_pt(q, r, w) for q, w in zip(a, zz)] + [ring_pt(a1 + .02, 430, zz[-1] - 14)]
        g.tube(pts, rad, m["braid"] if rad > 5 else m["steel"], segs=16, fillet=7)
        for q, w in list(zip(a, zz))[5::9]:
            with g.at(frame(ring_pt(q, r + 6, w), (-math.cos(q), -math.sin(q), 0), (0, 0, 1))):
                g.boxes([[0, 0, 5]], [[9, 26, 15]], m["steel"], chamfer=1.0)
                g.screw((0, 9, 12.4), 4); g.screw((0, -9, 12.4), 4)


def nozzles(g, m, n=30):
    """Hydrogen nozzles around the clamp ring, aimed over the bowl."""
    for k in range(n):
        a = 2 * math.pi * (k + .5) / n
        c, s = math.cos(a), math.sin(a)
        p0 = np.array([402 * c, 402 * s, T.Z_RIM + 2]); p1 = np.array([396 * c, 396 * s, T.Z_RIM + 26]); p2 = np.array([376 * c, 376 * s, T.Z_RIM + 40])
        g.tube([p0, p1, p2], 3.4, m["steel"], segs=14, fillet=8)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        with g.at(frame(p2, d)):
            g.lathe([(3.4, -8), (4.4, -7.4), (4.4, .6), (3.6, 1.6), (2.3, 1.8), (1.9, 1.2), (1.8, -5)], m["tip"], segs=32)
        with g.at(frame(p0, (0, 0, 1))):
            g.lathe([(7.5, 0), (7.5, 3), (6.8, 3.8), (3.4, 3.8)], m["steel_turn"], segs=24)
