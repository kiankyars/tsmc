"""Liquid tin: the hanging droplet, and what the pre-pulse makes of it (dome, sheet with rim, ligaments, fragments).

All shapes are computed as functions of physical time and stored as absolute shape keys, one per frame, so motion is smooth and
motion blur works. Lengths in here are micrometres, the scene gets mm. Local z = down-beam (away from the laser, towards the lens).
The far side of the droplet stays round while the sheet opens, so the middle runs ahead; the rim curls forward and carries the ligaments.
"""
import math
import numpy as np
import bpy
from scipy.interpolate import PchipInterpolator
from . import source_time as T

V0 = 4 / 3 * math.pi * 13.5 ** 3
_R = PchipInterpolator([0, .02, .05, .1, .2, .35, .5, .75, 1, 1.5, 2, 2.5, 3.2], [13.5, 16.9, 22.1, 30.6, 47, 72, 97, 125, 145, 170, 185, 190, 188])
_dR = _R.derivative()
_CUP = PchipInterpolator([0, .05, .1, .2, .4, .8, 1.4, 2.4, 3.2], [0, -24, -33, -34, -29, -24, -20, -17, -16])     # slope of the dome towards its edge, degrees
_LIP = PchipInterpolator([0, .035, .06, .09, .13, .2, .3, .5, .75, 1.4, 2.4, 3.2], [0, 0, 3.0, 7.0, 11.5, 18, 25, 37, 47, 58, 66, 68])                 # and what the soft lip adds to it
X_LIP, P_LIP = .765, 1.55                                                                            # the lip begins here (share of the way out)
_PHI = PchipInterpolator([0, .2, .5, 1.0, 2.4, 3.2], [.10, .16, .23, .29, .33, .34])                    # share of the tin in the rim: 1.9 um thick at the end, as measured
F_A, F_B = 183, 222                                                                                  # frames with a key


def sm(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- randomness that stays the same for every frame
class _Lig:
    def __init__(self, n=52, seed=11):
        r = np.random.default_rng(seed)
        self.n = n
        a = 2 * math.pi * (np.arange(n) + .5 + r.uniform(-.36, .36, n)) / n
        lean = r.normal(0, math.radians(11), n)
        self.lmax = np.clip(r.gamma(5.0, 2.7, n), 5.5, 25)
        # V pairs: neighbours that share a foot
        for k in r.choice(np.arange(0, n - 1, 2), 8, replace=False):
            a[k + 1] = a[k] + 1.4 / 190
            s = r.uniform(.28, .5); lean[k], lean[k + 1] = -s, s * r.uniform(.6, 1.1)
            self.lmax[k:k + 2] = np.clip(self.lmax[k:k + 2] * 1.15, 11, 24)
        self.a, self.lean = a, lean
        self.bend = r.normal(0, .35, n)
        self.rise = r.normal(0, .09, n)
        self.t0 = r.uniform(.30, .75, n)
        self.tau = r.uniform(.9, 1.7, n)
        self.rn = np.clip(r.normal(.90, .13, n), .66, 1.25)
        self.rb = self.rn * r.uniform(1.25, 1.75, n)
        self.pinch = [np.sort(r.uniform(.75, 2.35, r.integers(1, 3))) for _ in range(n)]
        self.lam = self.rn * r.uniform(7.5, 11.5, n)                                          # Rayleigh-Plateau wavelength
        self.pv = r.uniform(0, 6.28, n)
        self.av = np.clip(r.normal(.26, .12, n), .06, .48)


LIG = _Lig()


def lig_state(k, t):
    """Length and tip bulb radius of ligament k at time t."""
    L = LIG.lmax[k] * float(sm((t - LIG.t0[k]) / LIG.tau[k], 0, 1))
    bulb = 1.0
    for p in LIG.pinch[k]:
        if t > p:
            q = math.exp(-(t - p) / .28)
            L *= 1 - .34 * q; bulb *= 1 - .45 * q
    return L, LIG.rb[k] * bulb


def rim_radius(t):
    return math.sqrt(float(_PHI(t)) * V0 / (2 * math.pi ** 2 * float(_R(t))))


def outline(th, t):
    """Rim radius of the sheet against angle: nearly round, pulled out a little where ligaments leave."""
    g = float(sm(t, .1, 1.2))
    o = 1 + g * (.0045 * np.cos(2 * th + .7) + .0038 * np.cos(3 * th + 2.1) + .0030 * np.cos(5 * th + 4.0) + .0022 * np.cos(9 * th + 1.1) + .0016 * np.cos(14 * th + 2.6))
    return float(_R(t)) * o


def bumps(th, t, width=2.9):
    R = float(_R(t)); o = np.zeros_like(th)
    for k in range(LIG.n):
        d = np.angle(np.exp(1j * (th - LIG.a[k]))) * R
        o += np.exp(-(d / width) ** 2) * float(sm(t, LIG.t0[k] - .15, LIG.t0[k] + .3))
    return np.minimum(o, 1.3)


_fine = np.linspace(0, 1, 4001)


def section(t):
    """Middle of the sheet as a curve: r and z over the way out from the centre, both in units of the rim radius, its slope, and its length."""
    g = np.radians(float(_CUP(t))) * _fine + np.radians(float(_LIP(t))) * np.clip((_fine - X_LIP) / (1 - X_LIP), 0, 1) ** P_LIP
    c, q, d = np.cos(g), np.sin(g), _fine[1]
    r = np.concatenate([[0], np.cumsum(c[1:] + c[:-1])]) * d / 2; z = np.concatenate([[0], np.cumsum(q[1:] + q[:-1])]) * d / 2
    L = 1 / r[-1]; r, z = r * L, z * L
    return r, z - np.trapezoid(z * r, _fine) / np.trapezoid(r, _fine), g, L


_wr = np.random.default_rng(5)
_W = [(2 * math.pi * _wr.uniform(.35, 1.1), _wr.uniform(0, 2 * math.pi), _wr.uniform(0, 6.28), _wr.normal(0, .8)) for _ in range(7)]
_WR = [(2 * math.pi * q, p, w, a) for q, p, w, a in ((4.2, .4, -2.6, 1.0), (7.0, 2.0, -3.4, .6))]
_wr = np.random.default_rng(31)
_WA = [(int(_wr.integers(5, 17)), 2 * math.pi * _wr.uniform(2.0, 4.6), _wr.uniform(0, 6.28), _wr.normal(0, 1.2), _wr.uniform(0, 6.28)) for _ in range(6)]


def ripples(x, y, t):
    """Bending waves on the sheet, in um: a slow uneven swell, rings that run in from the rim, and an unrest that the ligaments leave behind at the edge."""
    R = float(_R(t)); rr = np.sqrt(x * x + y * y); th = np.arctan2(y, x)
    o = 0
    for k, d, p, w in _W: o = o + .0180 * R / k * np.sin(k * (x * math.cos(d) + y * math.sin(d)) + p + w * t)
    for k, p, w, a in _WR: o = o + .0210 * a * R / k * np.sin(k * rr + p + w * t) * np.exp(-((1 - rr) / .30) ** 2)
    for m, k, p, w, q in _WA: o = o + .0130 * R / math.hypot(k, m) * np.sin(k * rr + p + w * t) * np.sin(m * th + q) * np.exp(-((.80 - rr) / .22) ** 2)
    return o * float(sm(t, .12, .8)) * (1 - np.clip(rr, 0, 1) ** 14)


# ---------------------------------------------------------------- the skin of the droplet: slow wobbles, and ripples that run over it from a few places. The sheet inherits them and stretches them out
_ws = np.random.default_rng(5)
_unit = lambda n: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(_ws.normal(size=(n, 3)))
WOBBLE = [(a, l, amp, per, ph) for a, l, amp, per, ph in zip(_unit(4), (2, 3, 4, 5), (.020, .012, .0075, .0045), (40.0, 26.0, 18.0, 13.5), (.3, 1.9, 4.1, 2.2))]      # axis, order, share of the radius, frames per swing, phase
RUN = [(d, 8.0 + 1.0 * i, .062 / (8.0 + 1.0 * i), .15 + .026 * i, q) for i, (d, q) in enumerate(zip(_unit(9), _ws.uniform(0, 6.28, 9)))]                              # origin, waves per radian, height, radians per frame, phase


def skin_shapes(U):
    """Height of every basic shape over the unit directions U (..., 3), as a share of the radius."""
    P = np.polynomial.legendre.legval
    o = [amp * P(U @ a, [0] * l + [1]) for a, l, amp, _, _ in WOBBLE]
    for d, k, h, _, q in RUN:
        x = np.clip(U @ d, -1, 1); c = np.arccos(x); w = (1 - x * x) / (1 - x * x + .12)                  # still at its origin, so no eye forms there
        o += [h * w * np.sin(k * c + q), h * w * np.cos(k * c + q)]
    return o


def skin_values(f):
    """How far each of them is swung out at frame f."""
    return [math.sin(2 * math.pi * f / per + ph) for _, _, _, per, ph in WOBBLE] + [v for _, _, _, w, _ in RUN for v in (math.cos(w * f), -math.sin(w * f))]


_U0 = None


def inherited(P, f):
    """The sheet P (rows, around, 3) in um with what is left of the droplet's ripples on it."""
    global _U0
    e = float(1 - sm(f, 187, 200))
    if e <= 0: return P
    if _U0 is None:
        x = np.linspace(0, 1, NM) * math.pi / 2; r, z = np.concatenate([np.sin(x), np.sin(x)[-2::-1]]), np.concatenate([np.cos(x), -np.cos(x)[-2::-1]]); th = np.arange(NT) * 2 * math.pi / NT
        U = np.stack([r[:, None] * np.cos(th), r[:, None] * np.sin(th), np.repeat(z[:, None], NT, 1)], -1); U = (place(U, T.F_PRE) - place(np.zeros(3), T.F_PRE)).reshape(P.shape)
        _U0 = skin_shapes(U / np.linalg.norm(U, axis=-1, keepdims=True))
    n = np.cross(np.roll(P, -1, 1) - np.roll(P, 1, 1), np.gradient(P, axis=0)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-30); n[0], n[-1] = n[1].mean(0) / np.linalg.norm(n[1].mean(0)), n[-2].mean(0) / np.linalg.norm(n[-2].mean(0))
    if n[0, 0, 2] * (P[0, 0, 2] - P[-1, 0, 2]) < 0: n = -n                                               # outwards
    return P + (e * T.RD * 1e3 * sum(v * s for v, s in zip(skin_values(f), _U0)))[..., None] * n


# ---------------------------------------------------------------- sheet
NT, NM = 960, 128
PULL = .85                                                                         # how far the rim is drawn out at a ligament, in rim radii


def sheet(t):
    """-> (2*NM-1, NT, 3) points: front centre -> rim -> back centre."""
    th = np.arange(NT) * 2 * math.pi / NT
    R0, a = float(_R(t)), rim_radius(t)
    r1, z1, g1, L = section(t)
    w, wx = float(sm(t, .08, .42)), float(sm(t, .03, .26))
    xi = np.linspace(0, 1, NM)
    # stations along the sheet: 72 % of them on the open part, the rest on the rim
    d = np.empty(NM); m0 = xi < .72; m1 = (xi >= .72) & (xi < .84); m2 = xi >= .84
    n, W = 4.2 * a, L * R0
    q = xi[m0] / .72; d[m0] = W - (W - n) * (.72 * q + .28 * q * (2 - q)); d[m1] = n + (a - n) * (xi[m1] - .72) / .12; d[m2] = a * (1 - np.cos(math.pi / 2 * (1 - (xi[m2] - .84) / .16)))
    rel = (1 - wx) * np.sin(math.pi / 2 * xi) + wx * (1 - np.clip(d / W, 0, 1)); rel[0], rel[-1] = 0, 1
    r, z, g = np.interp(rel, _fine, r1), np.interp(rel, _fine, z1), np.interp(rel, _fine, g1)
    Rt = outline(th, t); bp = bumps(th, t); Rs = R0 + (Rt - R0)[None] * rel[:, None] ** 3        # the uneven outline fades towards the middle
    knob = .07 * np.sin(23 * th + 1.3 + 2 * np.sin(5 * th)) + .05 * np.sin(41 * th + .4 + 3 * np.sin(3 * th + 1))
    at = a * (1 + .34 * (bp - .35) + knob * float(sm(t, .15, .8)))                          # (NT,)
    pull = a * PULL * bp[None] * sm(rel, 1 - 12 / max(W, 40), 1.0)[:, None]                 # along the sheet
    dd = np.maximum((1 - rel)[:, None] * L * Rt[None] + a * PULL * bp[None] - pull, 0)
    # thickness
    lig = sum(math.pi * LIG.rn[k] ** 2 * lig_state(k, t)[0] for k in range(LIG.n))
    vs, area = 2 * math.pi ** 2 * R0 * a * a, 2 * math.pi * R0 ** 2 * L * np.trapezoid(r1, _fine)
    hs = max(.045, (V0 - vs - lig) / (2 * area))
    rimh = np.sqrt(np.maximum(dd * (2 * at[None] - dd), 0))
    H_s = np.where(dd <= at[None], rimh, hs + (at[None] - hs) * np.exp(-((dd - at[None]) / (1.1 * at[None] * (1 + 4 * (1 - w)))) ** 2))
    dome = np.sqrt(np.maximum(1 - rel ** 2, 0))
    hc = max(0.0, V0 - lig - w * (vs + 2 * hs * area)) / (max(1 - w, 1e-3) * 4 * math.pi * R0 ** 2 * L * np.trapezoid(r1 * np.sqrt(1 - _fine ** 2), _fine)) if w < .999 else 0.0
    H = (1 - w) * hc * dome[:, None] + w * H_s
    x, y = rel[:, None] * np.cos(th), rel[:, None] * np.sin(th)
    rm = r[:, None] * Rs + pull * np.cos(g)[:, None]; zm = z[:, None] * Rs + pull * np.sin(g)[:, None] + ripples(x, y, t)
    s_, c_ = np.sin(g)[:, None] * H, np.cos(g)[:, None] * H
    P = np.empty((2 * NM - 1, NT, 3))
    for part, k, v in ((slice(0, NM), slice(None), 1), (slice(NM, None), slice(-2, None, -1), -1)):
        q, h = (rm - v * s_)[k], (zm + v * c_)[k]
        P[part, :, 0], P[part, :, 1], P[part, :, 2] = q * np.cos(th), q * np.sin(th), h
    return P


def sheet_faces():
    n = 2 * NM - 1
    a = np.arange(1, n - 2)[:, None] * NT + np.arange(NT)[None]; b = np.arange(1, n - 2)[:, None] * NT + (np.arange(NT)[None] + 1) % NT
    return np.stack([a, a + NT, b + NT, b], -1).reshape(-1, 4)


# ---------------------------------------------------------------- ligaments
NS, NC = 46, 18
FLIGHT = .28                                                                       # slope of the ligaments' flight against the slope of the lip


def lig_axis(k, t, s):
    """Centre line of ligament k: s in um from the foot (inside the rim) outwards."""
    R0, a = float(_R(t)), rim_radius(t)
    th = LIG.a[k]
    Rk = float(outline(np.array([th]), t)[0])
    er, et = np.array([math.cos(th), math.sin(th), 0]), np.array([-math.sin(th), math.cos(th), 0])
    _, z1, g1, _ = section(t)
    foot = er * (Rk - .1 * a) + np.array([0, 0, z1[-1] * Rk])
    L = max(LIG.lmax[k], 1)
    ang = LIG.lean[k] + LIG.bend[k] * (s / L)                                              # leaning and gently curved
    far = FLIGHT * g1[-1] + LIG.rise[k]; up = far + (g1[-1] - far) * np.exp(-s / (5 * a))    # leaves along the lip, then flies outwards
    d = np.cos(up)[:, None] * (np.cos(ang)[:, None] * er + np.sin(ang)[:, None] * et) + np.sin(up)[:, None] * np.array([0, 0, 1.0])
    ds = np.diff(s, prepend=0)
    return foot + np.cumsum(d * ds[:, None], 0), d


def ligament(k, t):
    a = rim_radius(t); L, rb = lig_state(k, t)
    rn = LIG.rn[k] * float(sm(t, LIG.t0[k] - .1, LIG.t0[k] + .35))
    rn = max(min(rn, .92 * a), 1e-3); rb = max(rb * float(sm(t, LIG.t0[k], LIG.t0[k] + .5)), rn)
    Lt = L + .9 * a
    # stations: dense at foot and tip
    u = np.linspace(0, 1, NS); u = .5 - .5 * np.cos(math.pi * u)
    s = u * (Lt + rb)
    p, d = lig_axis(k, t, s)
    # radius: flared foot, thin stem, round bulb
    grow = float(sm(t, LIG.t0[k] + .25, LIG.t0[k] + 1.2))
    vari = 1 + LIG.av[k] * grow * np.cos(2 * math.pi * (Lt - s) / LIG.lam[k] + LIG.pv[k]) * np.clip((s - 1.2 * a) / (2.5 * a + 1e-6), 0, 1)
    born = float(sm(t, LIG.t0[k] - .05, LIG.t0[k] + .45))
    stem = rn * vari + born * max(1.12 * a - rn, 0) * np.exp(-(s / (2.1 * a + 1e-6)) ** 1.5)
    e = s - Lt                                                                              # bulb centre sits at Lt
    ball = np.sqrt(np.maximum(rb ** 2 - e ** 2, 0))
    neck = np.where(e < 0, stem * (1 - .22 * np.exp(-((e + 2.0 * rb) / (1.2 * rb)) ** 2)), 0)
    q = 3.0
    rad = np.where(e < 0, (np.maximum(neck, 1e-9) ** q + ball ** q) ** (1 / q), ball)
    ref = np.array([0, 0, 1.0])
    A = np.cross(np.repeat(ref[None], NS, 0), d); A /= np.linalg.norm(A, axis=1, keepdims=True)
    B = np.cross(d, A)
    c = np.arange(NC) * 2 * math.pi / NC
    return p[:, None] + rad[:, None, None] * (A[:, None] * np.cos(c)[None, :, None] + B[:, None] * np.sin(c)[None, :, None])


def lig_faces():
    F = []
    for k in range(LIG.n):
        o = k * NS * NC
        a = np.arange(NS - 1)[:, None] * NC + np.arange(NC)[None]; b = np.arange(NS - 1)[:, None] * NC + (np.arange(NC)[None] + 1) % NC
        F.append(o + np.stack([a, b, b + NC, a + NC], -1).reshape(-1, 4))
    return np.concatenate(F)


# ---------------------------------------------------------------- fragments
class _Frag:
    def __init__(self):
        r = np.random.default_rng(23)
        k, t, rad, vr, vz, vt = [], [], [], [], [], []
        for i in range(LIG.n):
            for p in LIG.pinch[i]:
                k.append(i); t.append(p); rad.append(LIG.rb[i] * r.uniform(.66, .95)); vr.append(float(_dR(p)) * r.uniform(1.02, 1.18) + r.uniform(4, 16)); vz.append(r.normal(1.0, .35)); vt.append(r.normal(0, 6))
        for _ in range(26):                                                               # first, faster spray
            p = r.uniform(.10, .55)
            k.append(int(r.integers(0, LIG.n))); t.append(p); rad.append(r.uniform(.6, 1.1)); vr.append(float(_dR(p)) * r.uniform(.72, 1.02)); vz.append(r.normal(1.1, .5)); vt.append(r.normal(0, 9))
        self.k, self.t, self.rad, self.vr, self.vz, self.vt = map(np.array, (k, t, rad, vr, vz, vt))
        self.jit = r.uniform(-.055, .055, len(k)) * (np.arange(len(k)) >= sum(len(q) for q in LIG.pinch))


FRAG = _Frag()


def fragment_size(t):
    """Radii in um: nothing before a bead has pinched off, then it swells to full size within 0.06 us."""
    return FRAG.rad * sm((t - FRAG.t) / .06, 0, 1)


def ico(n=3):
    """Unit icosphere."""
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=n, radius=1.0)
    V = np.array([v.co for v in bm.verts]); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free()
    return V / np.linalg.norm(V, axis=1, keepdims=True), F


def fragments(t):
    P = np.zeros((len(FRAG.k), 3))
    for i, k in enumerate(FRAG.k):
        t0 = FRAG.t[i]; tt = min(t, t0)
        L, rb = lig_state(k, tt - 1e-6)
        a = rim_radius(tt); s = np.linspace(0, L + .9 * a, 12)
        p, _ = lig_axis(k, tt, s)
        tip = p[-1] if FRAG.jit[i] == 0 else p[0]
        th = LIG.a[k] + FRAG.jit[i]
        c, sn = math.cos(FRAG.jit[i]), math.sin(FRAG.jit[i])
        tip = np.array([tip[0] * c - tip[1] * sn, tip[0] * sn + tip[1] * c, tip[2]])
        v = FRAG.vr[i] * np.array([math.cos(th), math.sin(th), 0]) + FRAG.vt[i] * np.array([-math.sin(th), math.cos(th), 0])
        v[2] = math.tan(FLIGHT * float(section(t0)[2][-1])) * FRAG.vz[i] * FRAG.vr[i]
        P[i] = tip + v * max(0.0, t - t0)
    return P


# ---------------------------------------------------------------- into the scene
def place(P, f):
    """um in the sheet frame -> mm in the scene: slight tilt that grows, kick and drift."""
    t = T.disc_time(f)
    a = math.radians(4.2) * float(sm(t, 0, 2.2)); ax = np.array([math.cos(.6), math.sin(.6), 0])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return (P.reshape(-1, 3) @ R.T) * 1e-3 + np.array([T.V_X * t, 0, T.V_Z * t])


def keyed_mesh(name, shapes, faces, mats):
    """Mesh with one absolute shape key per frame F_A..F_B."""
    me = bpy.data.meshes.new(name)
    n = len(shapes[0])
    me.vertices.add(n); me.vertices.foreach_set("co", shapes[0].astype(np.float32).ravel())
    if faces is not None:
        me.loops.add(faces.size); me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
        me.polygons.add(len(faces)); me.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * faces.shape[1])
        me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    for m in mats: me.materials.append(m)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    for i, s in enumerate(shapes):
        kb = ob.shape_key_add(name=f"{F_A + i}", from_mix=False)
        kb.data.foreach_set("co", s.astype(np.float32).ravel()); kb.interpolation = "KEY_LINEAR"
    sk = me.shape_keys; sk.use_relative = False
    for i in range(len(shapes)):
        sk.eval_time = sk.key_blocks[i].frame; sk.keyframe_insert("eval_time", frame=F_A + i)
    return ob


def splash(mat, mat2):
    A, B, C = [], [], []
    U, F = ico(3)
    for f in range(F_A, F_B + 1):
        t = T.disc_time(f)
        A.append(place(inherited(sheet(t), f), f)); B.append(place(np.stack([ligament(k, t) for k in range(LIG.n)]), f))
        C.append(place(fragments(t)[:, None] + fragment_size(t)[:, None, None] * U[None], f))
    n = len(FRAG.k)
    return (keyed_mesh("tin_sheet", A, _cap(sheet_faces()), [mat]), keyed_mesh("tin_ligaments", B, lig_faces(), [mat2]),
            keyed_mesh("tin_fragments", C, (F[None] + np.arange(n)[:, None, None] * len(U)).reshape(-1, 3), [mat2]))


def _cap(F):
    """Close both poles with quads that touch the pole ring (ring 0 and the last ring are all at the centre point)."""
    n = 2 * NM - 1; i = np.arange(NT); j = (i + 1) % NT
    top = np.stack([i, i + NT, j + NT, j], 1)                                              # zero-length edge at the pole
    k = (n - 2) * NT
    bot = np.stack([k + i, k + i + NT, k + j + NT, k + j], 1)
    return np.concatenate([top, F, bot])


def droplet(mat, n=150):
    """The hero: a sphere without poles, with three slow surface modes as shape keys."""
    g = np.tan(np.linspace(-math.pi / 4, math.pi / 4, n))
    a, b = np.meshgrid(g, g); o = np.ones_like(a)
    V, F, k = [], [], 0
    idx = np.arange(n * n).reshape(n, n)
    q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    for face in ((o, a, b), (-o, -a, b), (-a, o, b), (a, -o, b), (a, b, o), (a, -b, -o)):
        V.append(np.stack(face, -1).reshape(-1, 3)); F.append(q + k * n * n); k += 1
    V, F = np.concatenate(V), np.concatenate(F)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    # weld the seams so normals are smooth across them
    key = np.round(V * 1e6).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V, F = V[first], inv.reshape(-1)[F]
    me = bpy.data.meshes.new("droplet"); me.vertices.add(len(V)); me.vertices.foreach_set("co", (V * T.RD).astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 4)
    me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool)); me.materials.append(mat)
    ob = bpy.data.objects.new("droplet", me); bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="rest", from_mix=False)
    keys = []
    for i, h in enumerate(skin_shapes(V)):
        kb = ob.shape_key_add(name=f"skin{i}", from_mix=False)
        kb.data.foreach_set("co", (V * T.RD * (1 + h)[:, None]).astype(np.float32).ravel())
        kb.slider_min, kb.slider_max = -3, 3; keys.append(kb)
    for f in range(100, 188):
        for kb, v in zip(keys, skin_values(f)):
            kb.value = v; kb.keyframe_insert("value", frame=f)
    return ob
