"""Shot 7 helpers: metal stack, routing, wire and via meshes. Unit: 1 um. z = 0 is the underside of M0.

Even levels run along x, odd levels along y. In level coordinates `u` is across the wires (the track direction), `v` along them.
"""
import math
from dataclasses import dataclass
import numpy as np
import bpy


# ------------------------------------------------------------------ metal stack
@dataclass
class Level:
    n: int
    z0: float          # underside
    t: float           # thickness
    wt: float          # width at the top
    wb: float          # width at the bottom
    pitch: float
    gap: float         # glass up to the next level

    @property
    def z1(self): return self.z0 + self.t
    @property
    def along_x(self): return self.n % 2 == 0


def _stack():
    #      thick   top    bottom  pitch  gap above
    rows = [(.0200, .0160, .0140, .0247, .028), (.0400, .0250, .0210, .0480, .018), (.0290, .0230, .0187, .0328, .029),
            (.0440, .0240, .0200, .0420, .031), (.0420, .0450, .0380, .0870, .032), (.0445, .0450, .0380, .0850, .037),
            (.0740, .0710, .0595, .1430, .048), (.0815, .0720, .0620, .1430, .054), (.0810, .0740, .0620, .1460, .062),
            (.0730, .0720, .0620, .1460, .060), (.0750, .0700, .0600, .1300, .060), (.0750, .0700, .0600, .1300, .060),
            (.0780, .0720, .0620, .1360, .060), (.0800, .0740, .0640, .1470, .650), (.8000, .4200, .3600, .8200, .680),
            (.8000, 2.050, 1.930, 4.3000, .0)]
    z, out = 0.0, []
    for n, (t, wt, wb, p, g) in enumerate(rows):
        out.append(Level(n, round(z, 5), t, wt, wb, p, g))
        z += t + g
    return out


LV = _stack()
Z_TOP = LV[15].z1


# ---------------------------------------------------------------------- meshes
def raw_mesh(name, V, Q, mat, attrs=None, smooth=True):
    """Quads only."""
    V, Q = np.asarray(V, np.float32), np.asarray(Q, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel())
    me.loops.add(Q.size); me.loops.foreach_set("vertex_index", Q.ravel())
    me.polygons.add(len(Q)); me.polygons.foreach_set("loop_start", np.arange(0, Q.size, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(Q), smooth))
    if mat is not None:
        me.materials.append(mat)
    attrs = {k: np.asarray(v, np.float32) for k, v in (attrs or {}).items()}
    up = attrs["liner"] < 0 if "liner" in attrs else np.zeros(len(V), bool)
    for k, v in attrs.items():
        a = me.attributes.new(k, "FLOAT", "POINT"); a.data.foreach_set("value", np.maximum(v, 0))
    me.update(calc_edges=True)
    if up.any():                                                # broad polished tops: exactly flat, whatever the mesh does at the ends
        N = np.zeros(len(V) * 3, np.float32); me.vertex_normals.foreach_get("vector", N); N = N.reshape(-1, 3)
        N[up] = (0, 0, 1)
        me.normals_split_custom_set_from_vertices(N)
    return me


def obj(name, me, collection=None):
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def _ring_noise(m, step, corr, rng):
    """Smooth closed noise, unit variance, correlation length `corr`, samples `step` apart."""
    k = np.fft.rfftfreq(m, d=step)
    a = np.fft.rfft(rng.standard_normal(m)) * np.exp(-2 * (np.pi * k * corr) ** 2 * 0.5)
    y = np.fft.irfft(a, m)
    return (y - y.mean()) / max(y.std(), 1e-9)


def _arc_noise(s, total, corr, rng):
    """Smooth closed noise sampled at any arc positions s (0..total)."""
    n = max(16, int(total / corr * 4)); y = _ring_noise(n, total / n, corr, rng)
    return np.interp(s, np.arange(n + 1) * total / n, np.append(y, y[0]))


def wire_geo(L, wt, wb, h, rc=None, ds=None, narc=9, ler=0.0, corr=.03, rng=None, liner=None, dish=None, horn=None, bow=0.0, xs=None):
    """One damascene wire centred on the origin, running along x, underside at z = 0.

    Trapezoid with rounded lower corners, a dark liner that stands a hair proud of the slightly dished copper, rounded
    ends (rc = plan radius of the ends, default a full half circle) and wavy side walls (ler = rms). -> V, Q, liner mask
    """
    rng = rng or np.random.default_rng(0)
    a, b = wt / 2, wb / 2
    rc = a if rc is None else min(rc, a)
    ds = ds or wt * .22
    lin = liner if liner is not None else max(.0013, .032 * wt)
    dish = .0030 * wt if dish is None else dish
    horn = .0025 * wt if horn is None else horn
    hx, hy = max(L / 2 - rc, 1e-6), a - rc
    if xs is None:
        n = max(2, int(math.ceil(2 * hx / ds)) + 1)
        xs = np.linspace(-hx, hx, n)
    else:                                                       # caller chooses where the detail goes
        xs = np.unique(np.concatenate([[-hx], np.clip(xs, -hx, hx), [hx]])); n = len(xs)
    flat = hy > 1e-9
    th = np.linspace(-90, 90, 2 * narc + 1)
    def end(sx):
        ang = np.radians(th if sx > 0 else th + 180)
        cy = np.where(th < 0, -1, 1) * hy * sx if flat else np.zeros(len(th))
        C = np.stack([np.full(len(th), sx * hx), cy], 1); N = np.stack([np.cos(ang), np.sin(ang)], 1)
        if flat:                                                # the straight end between two rounded corners
            i = narc
            C = np.insert(C, i, [sx * hx, -hy * sx], 0); N = np.insert(N, i, N[i], 0)
        return C[1:-1], N[1:-1]
    lo = np.stack([xs, np.full(n, -hy)], 1), np.tile([0., -1.], (n, 1))
    hi = np.stack([xs[::-1], np.full(n, hy)], 1), np.tile([0., 1.], (n, 1))
    er, el = end(1), end(-1)
    C = np.concatenate([lo[0], er[0], hi[0], el[0]]); N = np.concatenate([lo[1], er[1], hi[1], el[1]])
    m = len(C)
    rb = min(.24 * wb, .4 * h)                                  # lower corner radius
    side = lambda z: b + (a - b) * z / h + bow * wt * math.sin(math.pi * z / h)
    #        half width          height              liner  waviness
    R = [(0.0, h - 1.6 * dish - horn, 0, 0), (.45 * (a - lin), h - 1.35 * dish - horn, 0, .3), (.78 * (a - lin), h - .8 * dish - horn, 0, .7),
         (a - 1.25 * lin, h - .25 * dish - horn, 0, 1), (a - lin, h - horn * .9, .6, 1), (a - .82 * lin, h - .1 * horn, 1, 1),
         (a - .30 * lin, h, 1, 1), (a - .02 * lin, h - .25 * lin, 1, 1), (side(h - .9 * lin), h - .9 * lin, .55, 1), (side(.84 * h), .84 * h, .12, 1)]
    for q in (.6, .36):
        R.append((side(q * h), q * h, .12, .85))
    for k in range(5):
        t = math.radians(90 * k / 4)
        R.append((side(rb) - rb * (1 - math.cos(t)), rb * (1 - math.sin(t)), .15 + .1 * k, .7))
    R += [(.5 * (side(rb) - rb), 0, .4, .3), (0.0, 0, .4, 0)]
    if ler > 0:
        E = C + rc * N; d = np.hypot(*(np.roll(E, -1, 0) - E).T); arc = np.concatenate([[0], np.cumsum(d)]); T = arc[-1]
        base = _arc_noise(arc[:-1], T, corr, rng) * ler
        fine = [_arc_noise(arc[:-1], T, corr * .5, rng) * ler * .3 for _ in R]
    V, A = [], []
    for k, (r, z, li, w) in enumerate(R):
        off = r - hy
        if off >= 0:
            P = C + off * N
        else:
            P = np.stack([np.clip(C[:, 0], -(hx + off), hx + off), C[:, 1] * (r / hy)], 1)
        if ler > 0 and w > 0:
            P = P + N * ((base + fine[k]) * w)[:, None]
        V.append(np.c_[P, np.full(m, z)]); A.append(np.full(m, -1.0 if flat and k < 3 else li))      # -1: keep this row's normals upright
    V, A = np.concatenate(V), np.concatenate(A)
    i = np.arange(m); j = (i + 1) % m
    Q = []
    for k in range(len(R) - 1):
        p, q = k * m, (k + 1) * m
        Q.append(np.stack([q + i, q + j, p + j, p + i], 1))
    return V, np.concatenate(Q), A


def brick_geo(L, wt, wb, h, narc=2):
    """A wire for the far distance: same outline, few faces."""
    a, b = wt / 2, wb / 2; hx = max(L / 2 - a, 1e-6); lin = .07 * wt
    th = np.radians(np.linspace(-90, 90, 2 * narc + 3))
    N = np.concatenate([np.c_[np.cos(th), np.sin(th)], np.c_[-np.cos(th), -np.sin(th)]])
    C = np.concatenate([np.c_[np.full(len(th), hx), 0 * th], np.c_[np.full(len(th), -hx), 0 * th]])
    m = len(C); R = [(0, h - .02 * wt, 0), (a - lin, h - .02 * wt, 0), (a - .5 * lin, h, 1), (a, h - .03 * h, .5), (b, 0, .2)]
    V = np.concatenate([np.c_[C + r * N, np.full(m, z)] for r, z, _ in R]); A = np.concatenate([np.full(m, l) for *_, l in R])
    i = np.arange(m); j = (i + 1) % m
    return V, np.concatenate([np.stack([(k + 1) * m + i, (k + 1) * m + j, k * m + j, k * m + i], 1) for k in range(len(R) - 1)]), A


def via_geo(h, r0, along, across, over=0.0, segs=24, rings=11, flare=1.32, wob=0.0, rng=None, s0=.50, liner_foot=True, lid=False):
    """A via as it really is: a funnel sagging out of the line above. Foot (radius r0) at z = 0, mouth at z = h.
    `along`/`across`: half widths of the mouth along and across the upper wire (x is along)."""
    rng = rng or np.random.default_rng(0)
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    R = []
    for k in range(5):
        t = k / 4 * s0
        R.append((t * h, 1 + (flare - 1) * t / s0, 0.0))
    for k in range(1, rings + 1):
        e = math.sin(math.pi / 2 * k / rings)                   # quarter circle: vertical at s0, flat at the mouth
        R.append(((s0 + (1 - s0) * e) * h, flare, 1 - math.sqrt(max(0.0, 1 - e * e))))
    V, A = [], []
    if over > 0:
        R.insert(0, (-over, .97, 0.0))
    for z, f, q in R:
        rx, ry = r0 * f + (along - r0 * f) * q, r0 * f + (max(across, r0 * f) - r0 * f) * q
        V.append(np.stack([rx * c, ry * s, np.full(segs, z)], 1)); A.append(np.full(segs, .9 if z < .09 * h else .12))
    if wob > 0:
        n = _ring_noise(segs, 1 / segs, .1, rng) * wob
        V = [v * [1, 1, 1] + np.stack([c * n, s * n, 0 * n], 1) for v in V]
    V, A = np.concatenate(V), np.concatenate(A)
    i = np.arange(segs); j = (i + 1) % segs
    Q = np.concatenate([np.stack([k * segs + i, k * segs + j, (k + 1) * segs + j, (k + 1) * segs + i], 1) for k in range(len(R) - 1)])
    if lid:                                                     # where the mouth is wider than the line above, one looks into it: close it, on points of its own so the rim stays sharp
        top = V[-segs:]; mid = top.mean(0); n = len(V)
        V = np.concatenate([V] + [mid + (top - mid) * q for q in (1.0, .55, .02)]); A = np.concatenate([A, np.full(3 * segs, .12)])
        Q = np.concatenate([Q] + [np.stack([n + k * segs + i, n + k * segs + j, n + (k + 1) * segs + j, n + (k + 1) * segs + i], 1) for k in range(2)])
    return V, Q, A


class Merge:
    """Collects several quad meshes into one object."""
    def __init__(self):
        self.V, self.Q, self.A, self.n = [], [], [], 0

    def add(self, geo, pos=(0, 0, 0), turn=False, flip=False):
        V, Q, A = geo
        V = np.asarray(V, float)
        if flip:
            V = V * [-1, -1, 1]
        if turn:                                                # run along y instead of x
            V = np.stack([-V[:, 1], V[:, 0], V[:, 2]], 1)
        self.V.append(V + np.asarray(pos, float)); self.Q.append(Q + self.n); self.A.append(A); self.n += len(V)

    def object(self, name, mat, extra=None):
        me = raw_mesh(name, np.concatenate(self.V), np.concatenate(self.Q), mat, {"liner": np.concatenate(self.A), **(extra or {})})
        return obj(name, me)


# --------------------------------------------------------------------- routing
@dataclass
class Segs:
    """Wire pieces of one level: track coordinate u, ends v0..v1, width factor, net number (-1 = none yet), kind."""
    u: np.ndarray
    v0: np.ndarray
    v1: np.ndarray
    w: np.ndarray
    net: np.ndarray
    kind: np.ndarray                                            # 0 signal, 1 power, 2 fill

    def __len__(self): return len(self.u)
    def take(self, i): return Segs(*(getattr(self, k)[i] for k in ("u", "v0", "v1", "w", "net", "kind")))

    @staticmethod
    def join(parts):
        return Segs(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("u", "v0", "v1", "w", "net", "kind")))

    @staticmethod
    def make(u, v0, v1, w=1.0, net=-1, kind=0):
        u = np.atleast_1d(np.asarray(u, float)); n = len(u)
        f = lambda x, t=float: np.broadcast_to(np.asarray(x, t), (n,)).copy()
        return Segs(u, f(v0), f(v1), f(w), f(net, int), f(kind, int))


def fill_level(lv, box, rng, cell=1.0, dense=.55, pills=(2.2, 4.2), p_empty=.06, long_mean=16.0, gap=(.38, .55), u_origin=0.0, wvar=0.0, lmax=99.0):
    """Fill box (u0,u1,v0,v1) with routing: rectangular patches of long parallel wires next to patches of staggered short pills."""
    u0, u1, v0, v1 = box
    W = lv.wt
    k0, k1 = int(math.ceil((u0 - u_origin) / lv.pitch)), int(math.floor((u1 - u_origin) / lv.pitch))
    nu, nv = int((u1 - u0) / cell) + 3, int((v1 - v0) / cell) + 3
    style = rng.random((nu, nv)); plen = rng.uniform(*pills, (nu, nv)); thin = rng.random((nu, nv))
    ju, jv = rng.uniform(0, cell, 2)
    U, A, B = [], [], []
    for k in range(k0, k1 + 1):
        u = u_origin + k * lv.pitch
        cu = int((u - u0 + ju) / cell)
        v = v0 - rng.uniform(0, 4 * W)
        while v < v1:
            cv = min(nv - 1, max(0, int((v - v0 + jv) / cell)))
            st = style[cu, cv]
            if st < dense:                                      # routed: lengths all over the place
                L = min(lmax, W * max(2.0, rng.lognormal(math.log(long_mean), .75))); g = W * rng.uniform(*gap) * (1 if rng.random() < .8 else rng.uniform(2, 6))
            else:                                               # brick pattern: constant length, offset by half every other track
                L = W * plen[cu, cv]; g = W * gap[1] * 1.05
                if rng.random() < .16:
                    L = 2 * L + g
                period = L + g
                v = math.floor(v / period) * period + (period / 2 if k & 1 else 0) + period * .0
                if len(U) and U[-1] == u and v < B[-1] + g * .8:
                    v = B[-1] + g
            if rng.random() < p_empty * (2.2 if thin[cu, cv] > .75 else .7):
                v += L; continue
            U.append(u); A.append(v); B.append(v + L)
            v += L + g
    s = Segs.make(np.array(U), np.array(A), np.array(B))
    if wvar > 0:
        s.w = 1 + wvar * np.where(np.round((s.u - u_origin) / lv.pitch).astype(int) & 1, -1, 1)
    return s


def bus_level(lv, box, rng, long=.62, mean=2.6, lmin=.9, empty=.06, power=8, pw=1.35, gap=(.45, .9), wvar=.0, patches=(), breaks=.35, u_origin=0.0):
    """A routed level of a busy block: most tracks run straight through from edge to edge, others are cut into long pieces, every
    power/2-th one is a wider supply line (net 0 or 1 by turns). patches: boxes in level coordinates that hold staggered dummy pills instead."""
    u0, u1, v0, v1 = box; W, p = lv.wt, lv.pitch
    U, A, B, F, NN, K = [], [], [], [], [], []
    def put(u, a, b, w=1.0, net=-1, kind=0):
        U.append(u); A.append(a); B.append(b); F.append(w); NN.append(net); K.append(kind)
    for k in range(int(math.ceil((u0 - u_origin) / p)), int(math.floor((u1 - u_origin) / p)) + 1):
        u, r = u_origin + k * p, rng.random()
        if power and k % (power // 2) == 2:                     # track 0 is where the flight goes, its neighbours are thin
            net, a = (k // (power // 2)) % 2, v0 - .2
            while a < v1:                                       # supply lines are cut only rarely
                b = v1 + .2 if rng.random() > breaks * .5 else a + rng.uniform(.4, .9) * (v1 - v0)
                put(u, a, min(b, v1 + .2), pw, net, 1); a = b + W * rng.uniform(*gap)
            continue
        if r < empty:
            continue
        if r < empty + long:                                    # straight through, at most one cut somewhere
            c = rng.uniform(v0, v1) if rng.random() < breaks else None
            for a, b in ([(v0 - .2, v1 + .2)] if c is None else [(v0 - .2, c), (c + W * rng.uniform(*gap), v1 + .2)]):
                put(u, a, b)
            continue
        a = v0 - rng.uniform(0, mean)
        while a < v1:
            L = max(lmin, rng.lognormal(math.log(mean), .55))
            put(u, a, a + L); a += L + W * (rng.uniform(*gap) if rng.random() < .8 else rng.uniform(2, 9))
    s = Segs.make(np.array(U), np.array(A), np.array(B), np.array(F), np.array(NN), np.array(K))
    if wvar > 0:
        s.w = s.w * (1 + wvar * np.where(np.round((s.u - u_origin) / p).astype(int) & 1, -1, 1) * (s.kind == 0))
    if len(patches):                                            # a field of fill now and then, as wide as a few tracks
        s = cut(s, patches, W, lmin=8)
        P = []
        for a0, a1, b0, b1 in patches:
            L = W * rng.uniform(3.2, 5.5); per = L + W * .6
            for k in range(int(math.ceil((a0 - u_origin) / p)), int(math.floor((a1 - u_origin) / p)) + 1):
                v = np.arange(b0 + W * .7 + (per / 2 if k & 1 else 0), b1 - L - W * .5, per)
                P += [(u_origin + k * p, a, a + L) for a in v]
        if P:
            q = np.array(P); s = Segs.join([s, Segs.make(q[:, 0], q[:, 1], q[:, 2], 1.0, -1, 2)])
    return s


def path_track(lv, P, r):
    """The track the flight P crosses this level on."""
    m = (P[:, 2] > lv.z0 - r) & (P[:, 2] < lv.z1 + r)
    return float(np.mean([P[m, 1 if lv.along_x else 0].min(), P[m, 1 if lv.along_x else 0].max()])) if m.any() else 0.0


def clear_path(s, lv, P, r, rng=None, away=(0, 0), lmin=3.0):
    """Take out what the lens would touch: a wire that comes nearer than r to the flight P (n, 3) stops some way before it and goes on
    some way after it (away: shortest and longest distance), so the tracks we pass between lie open like a street."""
    pu, pv = (P[:, 1], P[:, 0]) if lv.along_x else (P[:, 0], P[:, 1])
    hw = lv.wt * s.w / 2
    dz = np.maximum(np.maximum(lv.z0 - P[:, 2], P[:, 2] - lv.z1), 0)
    keep, add = np.ones(len(s), bool), []
    for i in range(len(s)):
        d2 = np.maximum(np.abs(s.u[i] - pu) - hw[i], 0) ** 2 + dz ** 2
        m = d2 < r * r
        if not m.any():
            continue
        h = np.sqrt(r * r - d2[m]); a, b = (pv[m] - h).min(), (pv[m] + h).max()
        if rng is not None:
            a, b = a - rng.uniform(*away), b + rng.uniform(*away)
        if b < s.v0[i] or a > s.v1[i]:
            continue
        keep[i] = False; one = s.take(np.array([i]))
        for lo, hi in ((s.v0[i], a), (b, s.v1[i])):
            if hi - lo > lmin * lv.wt:
                q = one.take(slice(None)); q.v0 = np.array([lo]); q.v1 = np.array([hi]); add.append(q)
    return Segs.join([s.take(np.where(keep)[0]), *add])


def clear_sight(s, lv, rays, margin=.35, lmin=4.0, rng=None, away=0.0):
    """Keep the view open: rays is (n, 6) from the lens to points that must be seen; a wire of this level in their way gets two ends.
    away: up to so many widths further back, so that the ends do not stand in a row like seats."""
    if len(rays) == 0:
        return s
    o, q = rays[:, :3], rays[:, 3:]
    m = (q[:, 2] < lv.z0 + 1e-6) & (o[:, 2] > lv.z0)
    o, q = o[m], q[m]
    if len(o) == 0:
        return s
    A, B = [], []                                               # where each ray enters and leaves the level
    for z in (np.minimum(lv.z1, o[:, 2]), np.full(len(o), lv.z0)):
        k = ((o[:, 2] - z) / (o[:, 2] - q[:, 2]))[:, None]; A.append(o + (q - o) * k)
    a, b = A
    iu, iv = (1, 0) if lv.along_x else (0, 1)
    ulo, uhi, vlo, vhi = np.minimum(a[:, iu], b[:, iu]), np.maximum(a[:, iu], b[:, iu]), np.minimum(a[:, iv], b[:, iv]), np.maximum(a[:, iv], b[:, iv])
    hw, W = lv.wt * s.w / 2, lv.wt
    keep, add = np.ones(len(s), bool), []
    for i in np.where((s.u + hw > ulo.min() - W) & (s.u - hw < uhi.max() + W) & (s.v1 > vlo.min() - W) & (s.v0 < vhi.max() + W))[0]:
        h = (ulo < s.u[i] + hw[i] + margin * W) & (uhi > s.u[i] - hw[i] - margin * W) & (vhi > s.v0[i]) & (vlo < s.v1[i])
        if not h.any():
            continue
        x0, x1 = vlo[h].min() - margin * W, vhi[h].max() + margin * W
        if rng is not None:
            r = rng.random(2) ** 1.4 * away * W; x0, x1 = x0 - r[0], x1 + r[1]
        keep[i] = False; one = s.take(np.array([i]))
        for lo, hi in ((s.v0[i], x0), (x1, s.v1[i])):
            if hi - lo > lmin * W:
                c = one.take(slice(None)); c.v0 = np.array([lo]); c.v1 = np.array([hi]); add.append(c)
    return Segs.join([s.take(np.where(keep)[0]), *add])


def mesh_vias(up, lo, lv_up, lv_lo, box=None):
    """Supply lines of the same kind are tied together wherever they cross. -> x, y, net"""
    out = []
    a, b = up.take(np.where(up.kind == 1)[0]), lo.take(np.where(lo.kind == 1)[0])
    for i in range(len(a)):
        m = (b.net == a.net[i]) & (b.u > a.v0[i] + .6 * lv_up.wt) & (b.u < a.v1[i] - .6 * lv_up.wt) & (b.v0 < a.u[i] - .6 * lv_lo.wt) & (b.v1 > a.u[i] + .6 * lv_lo.wt)
        for u in b.u[m]:
            out.append((a.u[i], u, a.net[i]) if not lv_up.along_x else (u, a.u[i], a.net[i]))
    q = np.array(out, float).reshape(-1, 3)
    if box is not None and len(q):
        q = q[(q[:, 0] > box[0]) & (q[:, 0] < box[1]) & (q[:, 1] > box[2]) & (q[:, 1] < box[3])]
    return q


def cut(s, boxes, W, lmin=1.7):
    """Remove everything inside the boxes (u0,u1,v0,v1), leaving proper line ends."""
    for (a0, a1, b0, b1) in boxes:
        hit = (s.u > a0) & (s.u < a1) & (s.v1 > b0) & (s.v0 < b1)
        if not hit.any():
            continue
        h = s.take(np.where(hit)[0]); rest = s.take(np.where(~hit)[0])
        lo, hi = h.take(slice(None)), h.take(slice(None))
        lo.v1 = np.minimum(lo.v1, b0); hi.v0 = np.maximum(hi.v0, b1)
        s = Segs.join([rest, lo.take(np.where(lo.v1 - lo.v0 > lmin * W)[0]), hi.take(np.where(hi.v1 - hi.v0 > lmin * W)[0])])
    return s


def covered(s, lv, x, y):
    """Is there metal of this level at world points x, y?"""
    u, v = (y, x) if lv.along_x else (x, y)
    return np.array([np.any((np.abs(s.u - a) < lv.wt * s.w / 2) & (s.v0 < b) & (s.v1 > b)) for a, b in zip(u, v)], bool)


def connect(up, lo, lv_up, lv_lo, rng, tries=7, want=(1, 3), margin=.55):
    """Drop vias where an upper and a lower wire cross. Every lower piece gets at most one parent, so nets are trees.
    Works on the real track positions of the lower level, regular or not. Returns x, y (world), index of upper and of lower piece."""
    n = len(up)
    tracks, k_of = np.unique(np.round(lo.u, 6), return_inverse=True)
    key = k_of * 1e4 + (lo.v0 + 2e3)
    order = np.argsort(key); skey = key[order]
    extra = rng.integers(want[0], want[1] + 1, n)
    have = np.zeros(n, int)
    parent = lo.net >= 0
    X, Y, I, J = [], [], [], []
    m_up, m_lo = margin * lv_up.wt, margin * lv_lo.wt
    for go in range(2 * tries):                                 # first one via for everybody, then the branches
        need = np.minimum(extra, 1) if go < tries else extra
        a, b = up.v0 + m_up, up.v1 - m_up
        y = rng.uniform(0, 1, n) * (b - a) + a
        k = np.clip(np.searchsorted(tracks, y), 1, len(tracks) - 1)
        k = np.where(np.abs(tracks[k - 1] - y) < np.abs(tracks[k] - y), k - 1, k); y = tracks[k]
        ok = (have < need) & (y > a) & (y < b) & (up.kind != 2)
        q = np.searchsorted(skey, k * 1e4 + up.u + 2e3) - 1
        ok &= q >= 0
        j = order[np.clip(q, 0, len(order) - 1)]
        ok &= (k_of[j] == k) & (lo.v0[j] + m_lo < up.u) & (lo.v1[j] - m_lo > up.u) & (lo.kind[j] != 2) & ~parent[j]
        idx = rng.permutation(np.where(ok)[0])
        _, first = np.unique(j[idx], return_index=True)
        idx = idx[first]
        if len(idx) == 0:
            continue
        jj = j[idx]
        parent[jj] = True; have[idx] += 1
        lo.net[jj] = up.net[idx]
        I.append(idx); J.append(jj)
        pu, pl = up.u[idx], y[idx]
        X.append(pu if not lv_up.along_x else pl); Y.append(pl if not lv_up.along_x else pu)
    if not X:
        return np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(I), np.concatenate(J)


def number_nets(s, start):
    """Give every piece without a net its own number."""
    f = s.net < 0
    s.net[f] = start + np.arange(f.sum())
    return start + int(f.sum())
