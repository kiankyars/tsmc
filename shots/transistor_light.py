"""Inside the silicon crystal, drawn as light. The solid atoms of shots/transistor.py dissolve from the middle of the picture outward; then the flight goes on through the charge itself: bonds of blue mist
around golden cores, waves of electrons passing, and at the end one atom, shell by shell, down to its nucleus.

Everything soft is a real volume: the periodic charge of the crystal (one unit cell, blurred beforehand as far as focus asks) and, around the last atom, its shells with the same amount of
structure at every distance from the nucleus, lit from the nucleus outward. No random numbers per frame, so no noise. Processor only, no bpy. Unit = 1 nm.

  python -m shots.transistor_light all [2560]       compute every picture in advance (kept in work/assets/transistor/light)
  python -m shots.transistor_light 120,150,200 960 out.png
"""
import functools, threading, hashlib, math, os, sys, time
from pathlib import Path
import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from shots import transistor_view as VIEW

A = 0.5431020511; AP = A / math.sqrt(2); CELL = np.array([AP, AP, A])                    # diamond silicon: x and y along <110>, z along [001]
BASE = np.array([(0, 0, 0), (0, .5, .25), (.5, .5, .5), (.5, 0, .75)]); OFF = np.array([0, AP / 2, 0.875 * A])
XF = -3.2                                                # the cut end of the silicon sheet, as in transistor_atoms.py
N = 280                                                  # last frame of the shot
STORE = Path(__file__).resolve().parent.parent / "work" / "assets" / "transistor" / "light"


def smooth01(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def ease(t, a, b, v0=0., v1=1.):
    return v0 + (v1 - v0) * float(smooth01((t - a) / (b - a)))


# ----------------------------------------------------------------------------------------------- the way
# Up to SOLID this is the camera of the rendered atoms and must not change. No atom of the cut face may move half a repeat per frame while the lattice can be seen.
FIRST, SOLID = 94, 124                                   # first frame in which light replaces solid atoms; from this one on nothing solid is left and the renderer is not needed
SPEED = {0: 6.6, 12: 5.15, 24: 3.6, 34: 1.9, 42: .82, 50: .48, 60: .42, 74: .43, 88: .43, 96: .375, 104: .235, 112: .135, 120: .082, 128: .056, 138: .045, 160: .042, 280: .042}
D88 = 8.4884                                             # distance to the cut face at frame 88
LAT = np.array([0, AP / 2, .0678878]); ATOM = LAT + np.array([-2 * AP, 0, 0])             # the last atom stands in the wall of our channel, two and a half nanometres ahead when the light takes over
VK = {118: .0919, 124: .0662, 131: .061, 140: .063, 152: .068, 170: .072, 300: .072}       # nm per frame in the open crystal
RK = {124: .050, 160: .0545, 186: .0565, 206: .0575, 224: .059, 240: .062, 256: .067, 290: .078}                                # near the atom: share of the distance per frame
B4 = np.array([[-.8165, 0, -.57735], [0, -.8165, .57735], [.8165, 0, -.57735], [0, .8165, .57735]])                      # its four bonds


def _way():
    k = sorted(SPEED); sp = PchipInterpolator(k, np.log([SPEED[i] for i in k])); t = np.linspace(0, 140, 140 * 32 + 1); v = np.exp(sp(t)); h = t[1] - t[0]
    x = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * h)]); x += XF - D88 - np.interp(88, t, x)
    u = np.linspace(SOLID, N + 6, (N + 6 - SOLID) * 32 + 1); q = lambda K: PchipInterpolator(sorted(K), [K[i] for i in sorted(K)])(u); v, r = q(VK), q(RK); s = np.empty(len(u))
    s[0] = math.hypot(ATOM[0] - np.interp(SOLID, t, x), math.hypot(*LAT[1:]))
    for i in range(1, len(u)): s[i] = s[i - 1] - h * (v[i - 1] ** -4 + (r[i - 1] * s[i - 1]) ** -4) ** -.25
    return t, x, u, np.log(s)


_t, _x, _u, _ls = _way()
T_IN = float(np.interp(XF, _x, _t))                      # frame at which the lens passes the cut face


def xcam(t):
    """Place on the axis of the channel. (Only the rendered part needs it.)"""
    return float(np.interp(t, _t, _x)) if t <= 140 else float(_x[-1])


def dist(t):
    return math.exp(float(np.interp(t, _u, _ls)))


def _unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def _dirs():
    """Direction from the atom to the lens: first along the channel, then round to one of the bonds, through it and on."""
    K = {t: _unit(np.array([xcam(t), 0, 0]) - ATOM) for t in (112, 116, 120, 124)}
    K.update({132: (-.9945, -.0962, -.0358), 140: (-.9874, -.144, -.066), 154: (-.952, -.26, -.16), 168: (-.89, -.36, -.28), 180: (-.82, -.40, -.40), 192: (-.80, -.27, -.53), 206: (-.79, -.06, -.61), 222: (-.75, .14, -.645), 240: (-.68, .32, -.66), 262: (-.58, .47, -.665), 290: (-.44, .60, -.67)})
    k = sorted(K); return CubicSpline(k, [_unit(K[i]) for i in k])


_dir = _dirs()
AIM = {124: (.157, .26), 132: (.115, .22), 140: (.05, .16), 148: (-.035, .11), 160: (-.16, .065), 172: (-.25, .04), 188: (-.24, .03), 206: (-.16, -.05), 226: (-.10, -.05), 246: (-.04, .01), 262: (0, 0), 290: (0, 0)}                        # where in the picture the atom stands: -1 left .. 1 right, -1 bottom .. 1 top
_aim = PchipInterpolator(sorted(AIM), [AIM[i] for i in sorted(AIM)])


_l0 = {0: 34, 30: 40, 60: 50, 90: 50, 108: 42, 128: 35, 142: 34, 300: 34}; _l1 = {100: 38, 124: 35, 142: 32, 170: 29, 200: 28, 300: 28}
_l0, _l1 = (PchipInterpolator(sorted(k), [k[i] for i in sorted(k)]) for k in (_l0, _l1))


def lens(t):
    """Focal length in mm. Until SOLID that of the rendered atoms: do not change."""
    q = ease(t, SOLID, 160); return float(_l0(t)) * (1 - q) + float(_l1(t)) * q


def frame(F, roll=0.):
    F = np.asarray(F, float) / np.linalg.norm(F); R = np.cross(F, (0, 0, 1)); R /= np.linalg.norm(R); U = np.cross(R, F); c, s = math.cos(roll), math.sin(roll)
    return R * c + U * s, U * c - R * s, F


def ahead(t):
    """Where the lens looks until SOLID: the light at the end of the channel stands at two thirds of the width (shots/transistor_view.py, the same for the rendered atoms)."""
    return np.array(VIEW.forward(*VIEW.turned(t, lens(t))))


def state(t):
    """-> position, (right, up, forward), distance in focus. Until SOLID exactly the camera of shots/transistor.py: on the axis of the channel."""
    if t <= SOLID: return np.array([xcam(t), 0, 0]), frame(ahead(t)), max(1.25, XF - xcam(t))
    s = dist(t); e = ATOM + s * _unit(_dir(t)); a = ATOM - e; a /= s; roll = -math.radians(ease(t, SOLID, 178, 0, 32) + ease(t, 160, N + 24, 0, 50))
    tw = 18 / lens(t); u, v = _aim(t); F = a
    for _ in range(4): X, Y, F = frame(F, roll); F = _unit(F + X * (a @ X / (a @ F) - u * tw) + Y * (a @ Y / (a @ F) - v * tw * 1080 / 2560))
    q = ease(t, SOLID, 144); F = _unit(ahead(t) * (1 - q) + F * q)
    return e, frame(F, roll), _soft_min(1.25 + .5 * ease(t, SOLID, 140), s)


def _soft_min(a, b, p=6):
    return (a ** -p + b ** -p) ** (-1 / p)


WLOG = {88: None}                                        # width of the view for the scale bar: see width_nm


def width_nm(f):
    """Width of the view at the distance we look at, for the scale bar: it only ever gets smaller."""
    if f <= 104: return 2 * 18 / lens(f) * (XF - xcam(f))
    return math.exp(float(_wid(f)))


def _widths():
    """From the cut face to things nearer and nearer, and from about frame 176 on the last atom itself."""
    g = lambda f: math.log(2 * 18 / lens(f) * (XF - xcam(f))); K = {f: g(f) for f in (100, 102, 104)}; a, b = K[104], math.log(2 * 18 / lens(174) * dist(174))
    for f, q in ((108, .0676), (116, .1812), (128, .347), (140, .512), (152, .6772), (164, .845)): K[f] = a + (b - a) * q          # nowhere slower than a quarter of a decade a second
    for f in range(174, N + 7, 8): K[f] = math.log(2 * 18 / lens(f) * dist(f))
    k = sorted(K); return PchipInterpolator(k, [K[i] for i in k])


_wid = _widths()


def width_m(f, scene):
    """Width for the scale bar where rendered atoms (scene: their width in m) and light are mixed."""
    q = ease(f, FIRST - 6, 112); return math.exp(math.log(scene) * (1 - q) + math.log(width_nm(f) * 1e-9) * q)


# ----------------------------------------------------------------------------------------------- when things happen
VE = .30                                                 # drift of the electrons in the channel, nm per film frame: 24 frames = 100 fs, so 0.7e7 cm/s, a normal nanosheet value
VP = .175                                                # the ones that overtake us in the open crystal, slow enough to be followed with the eye
# frame at which it passes the lens, half length, strength, bend, radius. Each is bigger than the one before; the last one is the gold of the atom itself, closing round us
WAVES = [(104.0, 1.0, .75, .16, 2.0), (139.0, .42, .85, .25, .55), (157.0, .60, 1.25, .20, .85), (194.0, 0, 0, 0, 0)]
SIDE = {139.0: (.34, -.20), 157.0: (-.42, -.16)}          # on which side of the lens it passes, nm: right, up
SHUT = .45
WHITE, ATOM_F = N - 9, 172                               # for the sound: nothing but light; the last atom begins to show its electrons


def along(t):
    return xcam(t) if t <= SOLID else float(state(t)[0][0])


@functools.lru_cache(maxsize=8)
def _packet(f):
    e, (X, Y, F), _ = state(f); c = e + X * SIDE[f][0] + Y * SIDE[f][1]; d = ATOM - c; D = float(np.linalg.norm(d)); return c, d / D, D


def waves(t):
    """Electrons on their way: rows of place (3), direction (3), half length, radius, strength, bend. The first one forms at the mouth of the channel and leads us in; the others come from behind and fly into the atom."""
    out = []
    for f, L, a, bend, rad in WAVES:
        if a == 0: continue
        if f < T_IN:
            x = XF - .4 + VE * (t - f); dx = x - along(t)
            if -3 < dx < 13: out.append((x, 0, 0, 1, 0, 0, L, rad, a * ease(dx, -2.2, .8) * (1 - ease(dx, 6, 12)) * ease(x - XF, -.4, 1.6), bend))
        elif t > f - 20:
            c, d, D = _packet(f); u = VP * (t - f); g = ease(u, D - .35, D + 1.35); a = a * ease(t, f - 16, f - 5) * (1 - g)          # it gathers round the atom and sinks into it
            if a > 1e-3: out.append((*(c + d * min(u, D)), *d, L * (1 - .6 * g), rad * (1 - .6 * g), a, bend))
    return out


def wave_at(wv, p):
    """The same sum as in _wave, for places p (n, 3)."""
    g = np.zeros(len(p))
    for w in wv: q = p - w[:3]; u = q @ w[3:6]; bb = (q ** 2).sum(1) - u * u; v = (u + w[9] * bb) / w[6]; v = np.where(v > 0, v / .6, v); g += w[8] * np.exp(-v * v - bb / w[7] ** 2)
    return g


def solid(t, w, h):
    """How much is still solid: 1 = the rendered atoms, 0 = light. The change starts in the channel, where the light stands, and spreads outward."""
    if t >= SOLID: return None
    q = VIEW.weight(t); sx, sy = np.meshgrid((2 * (np.arange(w) + .5) / w - 1) - VIEW.U * q, ((1 - 2 * (np.arange(h) + .5) / h) - VIEW.V * q) * h / w); r = np.sqrt(sx ** 2 + (sy * 1.25) ** 2)
    front = 2.02 * min(max((t - FIRST) / (SOLID - 1 - FIRST), 0), 1) ** 1.45; return (1 - smooth01((front - r) / .55)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- what the light passes through
@nb.njit(fastmath=True, cache=True)
def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


@nb.njit(fastmath=True, cache=True)
def _perlin(G, n, x, y, z):
    """Gradient noise that repeats after n cells in every direction."""
    i, j, k = math.floor(x), math.floor(y), math.floor(z); fx, fy, fz = x - i, y - j, z - k; i, j, k = int(i) % n, int(j) % n, int(k) % n; i1, j1, k1 = (i + 1) % n, (j + 1) % n, (k + 1) % n; u, v, w = _fade(fx), _fade(fy), _fade(fz); s = 0.0
    for ii, wx, dx in ((i, 1 - u, fx), (i1, u, fx - 1)):
        for jj, wy, dy in ((j, 1 - v, fy), (j1, v, fy - 1)):
            for kk, wz, dz in ((k, 1 - w, fz), (k1, w, fz - 1)): g = G[ii, jj, kk]; s += wx * wy * wz * (g[0] * dx + g[1] * dy + g[2] * dz)
    return s


@nb.njit(parallel=True, fastmath=True, cache=True)
def _wisps(N_, G3, G6, G12, G24, W3, W6, warp):
    o = np.empty((N_, N_, N_, 2), np.float32)
    for a in nb.prange(N_):
        for b in range(N_):
            for c in range(N_):
                x, y, z = (a + .5) / N_, (b + .5) / N_, (c + .5) / N_
                w0 = _perlin(W3, 3, x * 3, y * 3, z * 3) + .5 * _perlin(W6, 6, x * 6, y * 6, z * 6); w1 = _perlin(W3, 3, x * 3 + 1.37, y * 3 + .71, z * 3 + 1.9) + .5 * _perlin(W6, 6, x * 6 + 1.7, y * 6 + 2.3, z * 6 + .4)
                w2 = _perlin(W3, 3, x * 3 + .53, y * 3 + 1.61, z * 3 + 2.2) + .5 * _perlin(W6, 6, x * 6 + 3.1, y * 6 + .9, z * 6 + 1.8); x += warp * w0; y += warp * w1; z += warp * w2
                n3, n6, n12, n24 = _perlin(G3, 3, x * 3, y * 3, z * 3), _perlin(G6, 6, x * 6, y * 6, z * 6), _perlin(G12, 12, x * 12, y * 12, z * 12), _perlin(G24, 24, x * 24, y * 24, z * 24)
                o[a, b, c, 0] = n3 + .55 * n6 + .30 * n12 + .15 * n24; r3, r6, r12 = max(1 - abs(n3) * 2.6, 0.), max(1 - abs(n6) * 2.6, 0.), max(1 - abs(n12) * 2.6, 0.)
                o[a, b, c, 1] = r3 ** 3 * .55 + r6 ** 3 * r3 * .8 + r12 ** 3 * r6 * .5
    return o


def _keep(name, make):
    """Something slow to make, kept on disk."""
    p = STORE.parent / f"{name}.npz"
    if p.exists():
        with np.load(p) as z: return [z[k] for k in sorted(z.files)]
    v = make(); STORE.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(f".{os.getpid()}_{p.name}"); np.savez(q, **{f"a{i:02d}": a for i, a in enumerate(v)}); os.replace(q, p); return v


@functools.lru_cache(maxsize=1)
def wisps():
    """Two tileable textures, 128^3, mean 0, variance 1: soft wisps and thin threads."""
    def make():
        r = np.random.default_rng(5); g = lambda n: (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))(r.normal(0, 1, (n, n, n, 3))); W3, W6 = g(3), g(6); T = _wisps(128, g(3), g(6), g(12), g(24), W3, W6, .11)
        return [((T - T.mean((0, 1, 2))) / T.std((0, 1, 2))).astype(np.float32)]
    return _keep("light_wisps1", make)[0]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _folds(N_, Ga, Gb, Gc, Gd, W2, W4, warp, a2):
    o = np.empty((N_, N_, N_, 2), np.float32)
    for a in nb.prange(N_):
        for b in range(N_):
            for c in range(N_):
                x, y, z = (a + .5) / N_, (b + .5) / N_, (c + .5) / N_; w0 = _perlin(W2, 2, x * 2, y * 2, z * 2) + .45 * _perlin(W4, 4, x * 4, y * 4, z * 4); w1 = _perlin(W2, 2, x * 2 + .77, y * 2 + .31, z * 2 + 1.4) + .45 * _perlin(W4, 4, x * 4 + 1.7, y * 4 + 2.3, z * 4 + .4)
                w2 = _perlin(W2, 2, x * 2 + 1.53, y * 2 + .61, z * 2 + .2) + .45 * _perlin(W4, 4, x * 4 + 3.1, y * 4 + .9, z * 4 + 1.8); x += warp * w0; y += warp * w1; z += warp * w2
                o[a, b, c, 0] = _perlin(Ga, 3, x * 3, y * 3, z * 3) + a2 * _perlin(Gb, 7, x * 7, y * 7, z * 7); o[a, b, c, 1] = _perlin(Gc, 4, x * 4, y * 4, z * 4) + a2 * _perlin(Gd, 9, x * 9, y * 9, z * 9)
    return o


@functools.lru_cache(maxsize=1)
def folds():
    """Two smooth tileable fields; where they pass through zero lie the veils: thin folded sheets, like smoke or an aurora."""
    def make():
        r = np.random.default_rng(12); g = lambda n: (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))(r.normal(0, 1, (n, n, n, 3))); T = _folds(128, g(3), g(7), g(4), g(9), g(2), g(4), .16, .22)
        return [((T - T.mean((0, 1, 2))) / T.std((0, 1, 2))).astype(np.float32)]
    return _keep("light_folds1", make)[0]


@nb.njit(fastmath=True, cache=True)
def _erf(x):
    t = 1 / (1 + .3275911 * abs(x)); y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * math.exp(-x * x)
    return y if x >= 0 else -y


@nb.njit(fastmath=True, cache=True)
def _veil(a, b, d, soft):
    """Mean density along a step on which the field goes from a to b: a sheet of thickness d (mean density over all space 1), softened by focus. Exact for a straight run, so thin sheets need no fine steps."""
    e = math.sqrt(d * d + soft * soft); v = b - a
    if abs(v) > .02 * e: m = .8862269 * e * (_erf(b / e) - _erf(a / e)) / v
    else: u = .5 * (a + b) / e; m = math.exp(-u * u)
    return m * math.sqrt(1 + 2 / (e * e)) if soft < 3 else 1.0


@nb.njit(fastmath=True, cache=True)
def _ramp(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)


SIG = (0, .006, .012, .024, .048, .096)                  # blur of each copy of the cell, nm
GRID = ((96, 96, 136), (96, 96, 136), (48, 48, 68), (32, 32, 44), (16, 16, 22), (16, 16, 22))


JOIN = .055                                              # nm over which the charge of one atom goes over into that of its neighbour
NK = 20                                                  # every octave of the structure around the last atom is turned its own way, so nothing repeats on the way in


def _turns():
    r = np.random.default_rng(3); q = r.normal(0, 1, (NK, 4)); a, b, c, d = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.moveaxis(np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)], [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]]), 2, 0).copy(), r.uniform(0, 1, (NK, 3))


TURN, SHIFT = _turns()


@nb.njit(fastmath=True, cache=True)
def _tex(T, x, y, z):
    x = (x - math.floor(x)) * 128; y = (y - math.floor(y)) * 128; z = (z - math.floor(z)) * 128; i = int(x); j = int(y); k = int(z); fx = x - i; fy = y - j; fz = z - k; i &= 127; j &= 127; k &= 127; i1 = (i + 1) & 127; j1 = (j + 1) & 127; k1 = (k + 1) & 127
    a = (1 - fx) * (1 - fy); b = (1 - fx) * fy; c = fx * (1 - fy); d = fx * fy; g = 1 - fz
    return (a * (T[i, j, k, 0] * g + T[i, j, k1, 0] * fz) + b * (T[i, j1, k, 0] * g + T[i, j1, k1, 0] * fz) + c * (T[i1, j, k, 0] * g + T[i1, j, k1, 0] * fz) + d * (T[i1, j1, k, 0] * g + T[i1, j1, k1, 0] * fz),
            a * (T[i, j, k, 1] * g + T[i, j, k1, 1] * fz) + b * (T[i, j1, k, 1] * g + T[i, j1, k1, 1] * fz) + c * (T[i1, j, k, 1] * g + T[i1, j, k1, 1] * fz) + d * (T[i1, j1, k, 1] * g + T[i1, j1, k1, 1] * fz))


@nb.njit(fastmath=True, cache=True)
def _octave(T, R, H, k, s, x, y, z, o0, o1, o2):
    m = R[k]; s = s * 2.0 ** k
    return _tex(T, (m[0, 0] * x + m[0, 1] * y + m[0, 2] * z) * s + H[k, 0] + o0, (m[1, 0] * x + m[1, 1] * y + m[1, 2] * z) * s + H[k, 1] + o1, (m[2, 0] * x + m[2, 1] * y + m[2, 2] * z) * s + H[k, 2] + o2)


@nb.njit(fastmath=True, cache=True)
def _swirl(T, R, H, g, s, x, y, z, up, o0, o1, o2):
    """The same amount of structure at every distance exp(g) from the nucleus; up: how many octaves finer."""
    q = -g * 1.442695 + up; k = int(q); f = (q - k - .25) * 2
    if f <= 0: return _octave(T, R, H, k, s, x, y, z, o0, o1, o2)
    if f >= 1: return _octave(T, R, H, k + 1, s, x, y, z, o0, o1, o2)
    f = f * f * (3 - 2 * f); a0, a1 = _octave(T, R, H, k, s, x, y, z, o0, o1, o2); b0, b1 = _octave(T, R, H, k + 1, s, x, y, z, o0, o1, o2); n = 1 / math.sqrt((1 - f) ** 2 + f * f)
    return (a0 * (1 - f) + b0 * f) * n, (a1 * (1 - f) + b1 * f) * n


def shells(g):
    """Electrons per doubling of the radius, at exp(g) nm: a silicon atom's three shells."""
    return .30 + 1.3 * np.exp(-((g - math.log(.0039)) / .40) ** 2) + 1.6 * np.exp(-((g - math.log(.022)) / .36) ** 2) + 1.2 * np.exp(-((g - math.log(.095)) / .30) ** 2)


# numbers of the look around an atom, in the order the compiled code reads them
APAR = ("scale", "fine", "k_soft", "k_thread", "l_soft", "l_thread", "m_soft", "m_thread", "lobe", "k_amt", "l_amt", "gap", "m_amt", "v_scale", "v_lay", "v_bend", "v_radial", "v_across", "v_twist", "v_wave", "k_in", "k_lay")


@nb.njit(fastmath=True, cache=True)
def _shells(B, Q, x, y, z, g, sg, dn):
    """Mean charge per length of the innermost shell, the middle shell and the four lobes. sg = -1 for the atoms whose bonds point the other way. -> amount per doubling of the distance"""
    r = math.exp(g); K = 1.3 * math.exp(-((g + 5.5468) / .40) ** 2) + Q[20] * _ramp((-5.5 - g) / .7) if g < -4.2 else 0.0; L = 1.6 * math.exp(-((g + 3.8167) / .36) ** 2) if -5. < g < -2.7 else 0.0; M = 1.2 * math.exp(-((g + 2.3539) / .30) ** 2) if g > -3.2 else 0.0; q = 0.0
    if M > 1e-4:
        for i in range(4): q += math.exp(Q[8] * (sg * (x * B[i, 0] + y * B[i, 1] + z * B[i, 2]) / r - 1))
    K *= Q[9]; L = L * Q[10] + Q[11] * _ramp((g + 5.2) / .8); M *= Q[12] * q; dn[0] = K / r; dn[1] = L / r; dn[2] = M / r; return K + L + M


@nb.njit(fastmath=True, cache=True)
def _uneven(T, R, H, Q, x, y, z, g, lod, o0, o1, o2, dn):
    """Thinner and denser places in the charge. lod 1 = without the finest structure"""
    a, b = _swirl(T, R, H, g, Q[0], x, y, z, 0.0, o0, o1, o2)
    if lod < 1: c, d = _swirl(T, R, H, g, Q[0], x, y, z, 2.0, o0, o1, o2); a += Q[1] * c * (1 - lod); b += Q[1] * d * (1 - lod)
    if dn[0] > 0: dn[0] *= math.exp(Q[2] * a + Q[3] * b - .5 * (Q[2] ** 2 + Q[3] ** 2))
    dn[1] *= math.exp(Q[4] * a + Q[5] * b - .5 * (Q[4] ** 2 + Q[5] ** 2))
    if dn[2] > 0: dn[2] *= math.exp(Q[6] * a + Q[7] * b - .5 * (Q[6] ** 2 + Q[7] ** 2))


@nb.njit(fastmath=True, cache=True)
def _layers(FO, R, H, Q, x, y, z, o0, o1, o2):
    """Three fields that are zero on the veils: wavy layers one inside the other around the nucleus, free folds, curtains that run outward along the bonds."""
    r = math.sqrt(x * x + y * y + z * z); g = math.log(r); a, b = _swirl(FO, R, H, g, Q[13], x, y, z, 0.0, o0, o1, o2); c = 0.0
    if r > .035:                                         # turned further and further about a slanting axis on the way out, and rippled, so that no curtain is a flat pane
        u = Q[16] / r + Q[17]; f = Q[18] * r * 10; s = math.sin(f); f = math.cos(f); d = (.36 * x + .48 * y + .80 * z) * (1 - f); a1 = Q[19] * a; b1 = Q[19] * b
        c, d = _tex(FO, (x * f + (.48 * z - .80 * y) * s + .36 * d) * u + .37 + o1 + a1, (y * f + (.80 * x - .36 * z) * s + .48 * d) * u + .11 + o2 + b1, (z * f + (.36 * y - .48 * x) * s + .80 * d) * u + .73 + o0 - a1)
    u = g + 4.4; g = Q[21] * u + (1 - Q[21]) * .5 * (u + math.sqrt(u * u + .04)) - 4.4          # inside the innermost shell fewer layers for every halving of the distance: we fall through them faster than the eye likes
    return math.sin(3.14159265 * (Q[14] * g + Q[15] * a)), b, c


G0, G1, NG, ND = math.log(.0004), math.log(.30), 200, 48


@nb.njit(parallel=True, fastmath=True, cache=True)
def _shade(T, R, H, B, Q):
    """How much of each shell lies between the nucleus and a point: on a cube of directions, for every distance."""
    o = np.zeros((6, ND, ND, NG, 3), np.float32); dg = (G1 - G0) / (NG - 1)
    for q in nb.prange(6 * ND):
        f, i = q // ND, q % ND; dn = np.zeros(3)
        for j in range(ND):
            u, v = 2 * i / (ND - 1) - 1, 2 * j / (ND - 1) - 1; l = 1 / math.sqrt(1 + u * u + v * v); s = 1.0 if f % 2 == 0 else -1.0; n = (s * l, u * l, v * l) if f < 2 else (u * l, s * l, v * l) if f < 4 else (u * l, v * l, s * l); t0 = t1 = t2 = 0.0
            for k in range(NG):
                g = G0 + k * dg; r = math.exp(g); _shells(B, Q, n[0] * r, n[1] * r, n[2] * r, g, 1.0, dn); _uneven(T, R, H, Q, n[0] * r, n[1] * r, n[2] * r, g, 1.0, 0.0, 0.0, 0.0, dn); t0 += dn[0] * r * dg; t1 += dn[1] * r * dg; t2 += dn[2] * r * dg; o[f, i, j, k, 0] = t0; o[f, i, j, k, 1] = t1; o[f, i, j, k, 2] = t2
    return o


@nb.njit(fastmath=True, cache=True)
def _shadow(S, x, y, z, g, o):
    ax, ay, az = abs(x), abs(y), abs(z)
    if ax >= ay and ax >= az: f = 0 if x > 0 else 1; u, v = y / ax, z / ax
    elif ay >= az: f = 2 if y > 0 else 3; u, v = x / ay, z / ay
    else: f = 4 if z > 0 else 5; u, v = x / az, y / az
    u = (u + 1) * .5 * (ND - 1); v = (v + 1) * .5 * (ND - 1); k = min(max((g - G0) / (G1 - G0) * (NG - 1), 0.0), NG - 1.001); i = min(int(u), ND - 2); j = min(int(v), ND - 2); l = int(k); fu = u - i; fv = v - j; fk = k - l; a, b, c, d = (1 - fu) * (1 - fv), (1 - fu) * fv, fu * (1 - fv), fu * fv
    for q in range(3): o[q] = (a * S[f, i, j, l, q] + b * S[f, i, j + 1, l, q] + c * S[f, i + 1, j, l, q] + d * S[f, i + 1, j + 1, l, q]) * (1 - fk) + (a * S[f, i, j, l + 1, q] + b * S[f, i, j + 1, l + 1, q] + c * S[f, i + 1, j, l + 1, q] + d * S[f, i + 1, j + 1, l + 1, q]) * fk


# ---- the crystal: far away the periodic charge from a table, near the lens every atom in full
@nb.njit(fastmath=True, cache=True)
def _look(T, D, n, x, y, z, w, o):
    n0, n1, n2, q0 = D[n, 0], D[n, 1], D[n, 2], D[n, 3]; x = x * n0 - .5; y = y * n1 - .5; z = z * n2 - .5; i = math.floor(x); j = math.floor(y); k = math.floor(z); fx = x - i; fy = y - j; fz = z - k
    i = int(i) % n0; j = int(j) % n1; k = int(k) % n2; i1 = i + 1 if i + 1 < n0 else 0; j1 = j + 1 if j + 1 < n1 else 0; k1 = k + 1 if k + 1 < n2 else 0
    a, b, c, d = (1 - fx) * (1 - fy) * w, (1 - fx) * fy * w, fx * (1 - fy) * w, fx * fy * w; gz = 1 - fz; p00, p01, p10, p11 = q0 + (i * n1 + j) * n2, q0 + (i * n1 + j1) * n2, q0 + (i1 * n1 + j) * n2, q0 + (i1 * n1 + j1) * n2
    for q in range(3): o[q] += a * (T[p00 + k, q] * gz + T[p00 + k1, q] * fz) + b * (T[p01 + k, q] * gz + T[p01 + k1, q] * fz) + c * (T[p10 + k, q] * gz + T[p10 + k1, q] * fz) + d * (T[p11 + k, q] * gz + T[p11 + k1, q] * fz)


@nb.njit(fastmath=True, cache=True)
def _crystal(T, D, r, x, y, z, a):
    """The periodic charge at a point, blurred by r nm: lobes, inner shells, light from the far end."""
    a[0] = a[1] = a[2] = 0.0; v = max(0.0, math.log(max(r, .003) / .006) * 1.442695 + 1); n = min(int(v), 4); f = min(v - n, 1.0); _look(T, D, n, x, y, z, 1 - f, a); _look(T, D, n + 1, x, y, z, f, a)


@nb.njit(fastmath=True, cache=True)
def _wave(wv, p0, p1, p2):
    g = 0.0
    for k in range(len(wv)):
        x = p0 - wv[k, 0]; y = p1 - wv[k, 1]; z = p2 - wv[k, 2]; u = x * wv[k, 3] + y * wv[k, 4] + z * wv[k, 5]; bb = x * x + y * y + z * z - u * u
        v = (u + wv[k, 9] * bb) / wv[k, 6]; v = v / .6 if v > 0 else v; v = v * v + bb / wv[k, 7] ** 2
        if v < 9: g += wv[k, 8] * math.exp(-v)
    return g


@nb.njit(parallel=True, fastmath=True, cache=True)
def _nearest(n0, n1, n2, P, cel, off):
    """For every small box of the cell: the two nearest atoms (place relative to the box, which of the two kinds)."""
    o = np.empty((n0, n1, n2, 2, 5), np.float32)
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                x, y, z = (i + .5) / n0 * cel[0] - off[0], (j + .5) / n1 * cel[1] - off[1], (k + .5) / n2 * cel[2] - off[2]; a = b = 1e9
                for q in range(len(P)):
                    for s0 in (-1, 0, 1):
                        for s1 in (-1, 0, 1):
                            for s2 in (-1, 0, 1):
                                v0, v1, v2 = P[q, 0] + s0 * cel[0] - x, P[q, 1] + s1 * cel[1] - y, P[q, 2] + s2 * cel[2] - z; r = v0 * v0 + v1 * v1 + v2 * v2; d = q + 4 * (s0 + 1) + 12 * (s1 + 1) + 36 * (s2 + 1)
                                if r < a: b = a; o[i, j, k, 1] = o[i, j, k, 0]; a = r; o[i, j, k, 0, 0] = v0; o[i, j, k, 0, 1] = v1; o[i, j, k, 0, 2] = v2; o[i, j, k, 0, 3] = 1 - 2 * (q % 2); o[i, j, k, 0, 4] = d
                                elif r < b: b = r; o[i, j, k, 1, 0] = v0; o[i, j, k, 1, 1] = v1; o[i, j, k, 1, 2] = v2; o[i, j, k, 1, 3] = 1 - 2 * (q % 2); o[i, j, k, 1, 4] = d
    return o


@functools.lru_cache(maxsize=1)
def nearest():
    return _nearest(64, 64, 90, BASE * CELL - OFF, CELL, OFF)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _cell(o, NA, B, cel, off, lobe, gap, l_amt, m_amt):
    """Mean charge of the lobes and of the middle shell, without the fine structure."""
    n0, n1, n2, _ = o.shape; m0, m1, m2 = NA.shape[:3]
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                u, v, w = (i + .5) / n0, (j + .5) / n1, (k + .5) / n2; a, b, c = int(u * m0), int(v * m1), int(w * m2); d0, d1, d2 = (u - (a + .5) / m0) * cel[0], (v - (b + .5) / m1) * cel[1], (w - (c + .5) / m2) * cel[2]; A, A2 = NA[a, b, c, 0], NA[a, b, c, 1]
                r1 = math.sqrt((d0 - A[0]) ** 2 + (d1 - A[1]) ** 2 + (d2 - A[2]) ** 2); r2 = math.sqrt((d0 - A2[0]) ** 2 + (d1 - A2[1]) ** 2 + (d2 - A2[2]) ** 2); w2 = .5 * (1 - _ramp((r2 - r1) / JOIN))
                for q in range(2):
                    G = A if q == 0 else A2; x, y, z = d0 - G[0], d1 - G[1], d2 - G[2]; r = max(math.sqrt(x * x + y * y + z * z), .004); g = math.log(r); e = 0.0
                    for l in range(4): e += math.exp(lobe * (G[3] * (x * B[l, 0] + y * B[l, 1] + z * B[l, 2]) / r - 1))
                    e *= 1.2 * m_amt * math.exp(-((g + 2.3539) / .30) ** 2) / r; f = (1.6 * l_amt * math.exp(-((g + 3.8167) / .36) ** 2) + gap) / r; o[i, j, k, 0] += e * (1 - w2 if q == 0 else w2); o[i, j, k, 1] += f * (1 - w2 if q == 0 else w2)


@functools.lru_cache(maxsize=4)
def cell(lobe, gap, l_amt, m_amt, kap, haze):
    """One unit cell of the crystal, sharp and ever softer: charge of the lobes, of the golden cores, light from the far end of the channels caught by charge and haze. For everything too far away for single veils."""
    def make():
        from scipy.fft import fftn, ifftn, fftfreq
        n = GRID[0]; T = np.zeros((*n, 3)); _cell(T, nearest(), B4, CELL, OFF, lobe, gap, l_amt, m_amt); col = (T[..., 0] + T[..., 1]).mean(0); lit = np.exp(-kap * col / col.mean()); T[..., 2] = (T[..., 0] / T[..., 0].mean() + haze) * (lit / lit.max())[None]          # after many layers only the open channels still carry light
        F = fftn(T, axes=(0, 1, 2)); k2 = sum(np.meshgrid(*[(2 * np.pi * fftfreq(m, c / m)) ** 2 for m, c in zip(n, CELL)], indexing="ij")); out = []
        for s, g in zip(SIG, GRID):
            f = F * np.exp(-k2 * s * s / 2)[..., None]
            if g != n:                                   # resampled by its Fourier series: exact for something this soft
                ix = [np.r_[0:a // 2, -(a // 2 - 1):0] for a in g]; m = np.zeros((*g, 3), complex); m[np.ix_(*[i % a for i, a in zip(ix, g)])] = f[np.ix_(*[i % a for i, a in zip(ix, n)])]
                sh = [np.exp(1j * np.pi * fftfreq(a, 1 / a) * (1 / a - 1 / b)) for a, b in zip(g, n)]; f = m * sh[0][:, None, None, None] * sh[1][None, :, None, None] * sh[2][None, None, :, None] * np.prod(g) / np.prod(n)
            out.append(np.maximum(np.real(ifftn(f, axes=(0, 1, 2))), 0).astype(np.float32))
        return out
    L = _keep("light_cell_" + hashlib.md5(repr((lobe, gap, l_amt, m_amt, kap, haze, SIG, GRID, 2)).encode()).hexdigest()[:8], make); at = np.cumsum([0] + [a[..., 0].size for a in L[:-1]])
    return np.concatenate([a.reshape(-1, 3) for a in L]), np.array([(*a.shape[:3], i) for a, i in zip(L, at)], np.int64)


CPAR = ("foc", "ap", "pix", "far", "dt0", "dtk", "step", "hg", "near", "near_a", "full", "warm", "a_hg", "fall", "multi", "gain", "k_ext", "l_ext", "m_ext", "take", "v_thin", "v_k", "v_l", "v_m", "v_free", "other", "bright", "other_m", "mine_m", "gold_r", "l_fall", "burn", "thin", "coarse", "v_free_l", "dust", "v_thin_l", "dust_o", "v_thin_k", "dust_k", "clear", "front")


@nb.njit(fastmath=True, cache=True)
def _row(jj, out, tr, zz, E, X, Y, F, tw, th, T, D, NA, W, FO, R, H, S, SM, B, Q1, Q2, atom, cel, off, xf, wv, C, C1, hz, AC, AE, own_c, core, P):
    """Mist along every line of sight. E, X, Y, F (m, 3): the camera at m moments while the shutter is open. T, D: tables of the periodic charge, NA: nearest atoms, W, FO: textures, S: shadows around the last atom, SM: their mean for all others.
    C (3, 3): brightness of the periodic charge (lobes, inner shells, light of the far end), C1 (2, 3): lobes and shells where electrons pass, hz (3): what the haze takes. AC (3, 3): colour of each shell in the light of its nucleus, own_c (3, 3): its own light,
    AE (3, 3): what it takes from each colour, core (5, 3): light of the nucleus, what it adds close by, and inside the golden front (rf) the colour of the innermost shell near the nucleus, further out, and its own light. P: see CPAR, Q1 (the last atom), Q2 (all others): see APAR."""
    h, w, _ = out.shape; m = len(E); n0, n1, n2 = NA.shape[:3]
    foc, ap, pix, far, dt0, dtk, step, hg, near, na_, full, warm, ahg, fall, multi, gain, ke, le, me, take, vd, vk, vl, vm, vf, other, bright, om, mm, rg, lfall, burn, thin, coarse, vfl, dust, vdl, dusto, vdk, dustk, clear, rf = P
    a = np.zeros(3); sh = np.zeros(3); dn = np.zeros(3); em = np.zeros(3); kk = np.zeros(3); sy = (1 - 2 * (jj + .5) / h) * th
    for ii in range(w):
        sx = (2 * (ii + .5) / w - 1) * tw; o0 = o1 = o2 = u0 = u1 = u2 = 0.0
        for q in range(m):
            d0, d1, d2 = F[q, 0] + X[q, 0] * sx + Y[q, 0] * sy, F[q, 1] + X[q, 1] * sx + Y[q, 1] * sy, F[q, 2] + X[q, 2] * sx + Y[q, 2] * sy; l = 1 / math.sqrt(d0 * d0 + d1 * d1 + d2 * d2); d0 *= l; d1 *= l; d2 *= l; t0 = t1 = t2 = 1.0; c0 = c1 = c2 = zw = zs = 0.0
            ph = (1 - hg * hg) / (1 + hg * hg - 2 * hg * d0) ** 1.5; t = 0.0; last = -1e9; f0 = f1 = f2 = 0.0
            if E[q, 0] < xf: t = (xf - E[q, 0]) / d0 if d0 > .01 else far
            while t < far:
                p0, p1, p2 = E[q, 0] + d0 * t, E[q, 1] + d1 * t, E[q, 2] + d2 * t; dt = dt0 + dtk * t; near_atom = t < full * 1.5; ra = 1.0
                if near_atom:
                    x, y, z = (p0 + off[0]) / cel[0], (p1 + off[1]) / cel[1], (p2 + off[2]) / cel[2]; b0, b1, b2 = math.floor(x), math.floor(y), math.floor(z); i, j, k = int((x - b0) * n0), int((y - b1) * n1), int((z - b2) * n2); i = min(i, n0 - 1); j = min(j, n1 - 1); k = min(k, n2 - 1); N1 = NA[i, j, k, 0]; N2 = NA[i, j, k, 1]
                    g0, g1, g2 = (b0 + (i + .5) / n0) * cel[0] - off[0], (b1 + (j + .5) / n1) * cel[1] - off[1], (b2 + (k + .5) / n2) * cel[2] - off[2]                          # middle of the box
                    x, y, z = p0 - g0 - N1[0], p1 - g1 - N1[1], p2 - g2 - N1[2]; ra = math.sqrt(x * x + y * y + z * z); dt = min(dt, max(step * (ra + .00006), coarse * t * (ra > .004)), .25 * t + .02 * ra + .00002)
                s = t + .5 * dt; sb = math.sqrt((ap * (s * l / foc - 1)) ** 2 * .25 + (.7 * pix * s) ** 2); p0 += d0 * .5 * dt; p1 += d1 * .5 * dt; p2 += d2 * .5 * dt; wd = (1 - _ramp((s / full - 1) * 2)) if near_atom else 0.0; g = _wave(wv, p0, p1, p2); gw = _ramp(1.9 * g - .15); gd = 1 - gw + clear * (gw - _ramp(2.6 * g)); br = 1 + warm * g
                edge = _ramp((p0 - xf) / .05); em[0] = em[1] = em[2] = 0.0; kk[0], kk[1], kk[2] = hz[0], hz[1], hz[2]
                if near_atom and wd > 0:
                    x, y, z = p0 - g0 - N1[0], p1 - g1 - N1[1], p2 - g2 - N1[2]; r1 = math.sqrt(x * x + y * y + z * z); r2 = math.sqrt((p0 - g0 - N2[0]) ** 2 + (p1 - g1 - N2[1]) ** 2 + (p2 - g2 - N2[2]) ** 2); w2 = .5 * (1 - _ramp((r2 - r1) / JOIN))
                    for pick in range(2):
                        we = 1 - w2 if pick == 0 else w2
                        if we < .004: continue
                        A = N1 if pick == 0 else N2; ax, ay, az = g0 + A[0], g1 + A[1], g2 + A[2]; x, y, z = p0 - ax, p1 - ay, p2 - az; ra = math.sqrt(x * x + y * y + z * z); g_ = math.log(ra); mine = abs(ax - atom[0]) + abs(ay - atom[1]) + abs(az - atom[2]) < .01; Q = Q1 if mine else Q2; key = ax * 91.7 + ay * 57.3 + az * 23.9
                        if mine: v0 = v1 = v2 = 0.0
                        else: v0, v1, v2 = 7.13 * ax + 3.1 * ay, 5.77 * ay + 2.3 * az, 6.31 * az + 4.7 * ax
                        am = _shells(B, Q, x, y, z, g_, A[3], dn)
                        if am < thin: last = -1e9; continue          # next to nothing here
                        y0 = sb / ra * Q[13] * 9
                        if y0 < 2.5:
                            e0, e1, e2 = x - d0 * .5 * dt, y - d1 * .5 * dt, z - d2 * .5 * dt
                            if pick == 1 or abs(key - last) > 1e-3: f0, f1, f2 = _layers(FO, R, H, Q, e0, e1, e2, v0, v1, v2)
                            q0, q1, q2 = _layers(FO, R, H, Q, e0 + d0 * dt, e1 + d1 * dt, e2 + d2 * dt, v0, v1, v2); y3 = _veil(f0, q0, vdk * 1.4, y0 * 3) * .72; y4 = _veil(f1, q1, vdk, y0); y1 = (1 - vf) * y3 + vf * y4; y3 = (1 - vfl) * _veil(f0, q0, vdl, y0 * 3) * .72 + vfl * y4; ld = .5 * (f0 + q0); ld = ((dust if mine else dusto) * dn[1] + dustk * dn[0]) * (.4 + (ld * ld - .4) / (1 + (y0 * 1.5) ** 2)); y2 = _veil(f2, q2, vd, y0 * .6); f0 = q0; f1 = q1; f2 = q2; last = key if pick == 0 and w2 < .004 else -1e9
                        else: y1 = y2 = y3 = 1.0; ld = .4 * ((dust if mine else dusto) * dn[1] + dustk * dn[0]); last = -1e9
                        _uneven(W, R, H, Q, x, y, z, g_, min(1.0, max(0.0, (sb / ra - .01) / .05)), v0, v1, v2, dn); dn[0] *= 1 - vk + vk * y1; dn[1] *= 1 - vl + vl * y3; dn[2] *= (1 - vm + vm * y2) * (mm if mine else om)
                        if mine: _shadow(S, x, y, z, g_, sh)
                        else:
                            y0 = min(max((g_ - G0) / (G1 - G0) * (NG - 1), 0.0), NG - 1.001); k = int(y0); y0 -= k
                            for c in range(3): sh[c] = SM[k, c] * (1 - y0) + SM[k + 1, c] * y0
                        mu = -(x * d0 + y * d1 + z * d2) / ra; nf = min(1.0, am / thin - 1) * we * wd * edge * _ramp(s / (na_ * ra)) * (1.0 if mine else _ramp(s / near) * other); I = gain * (ra / .02) ** -fall / (1 + (ra / .13) ** 3); J = gain * bright * (.004 / (ra + .0005)) ** 2 / (1 + ra / .012) ** 2; gx = 1 / (1 + (ra / rg) ** 3); fx = 1 / (1 + (ra / rf) ** 6) if mine else 0.0; fl = min((ra / .02) ** -lfall, 2.0); pa = (1 - ahg * ahg) / (1 + ahg * ahg - 2 * ahg * mu) ** 1.5 * .8 + .2; pb = (1 - .25 * ahg * ahg) / (1 + .25 * ahg * ahg - ahg * mu) ** 1.5
                        for c in range(3):
                            tau = sh[0] * ke * AE[0, c] + sh[1] * le * AE[1, c] + sh[2] * me * AE[2, c]; li = math.exp(-tau) * pa + multi * math.exp(-.33 * tau) * pb; lj = core[1, c] * J * li; li *= I
                            em[c] += nf * (dn[0] * (burn if mine else 1.0) * ((AC[0, c] * core[0, c] * (1 - fx) + fx * (core[3, c] * (1 - gx) + core[2, c] * gx)) * li + lj + own_c[0, c] * (1 - fx) + fx * core[4, c] * (1 - gx)) + br * (dn[1] * fl * (AC[1, c] * core[0, c] * li + own_c[1, c]) + dn[2] * ((AC[2, c] * core[0, c] * li + own_c[2, c]) * gd + gw * C1[0, c]))); kk[c] += nf * (dn[0] * ke * AE[0, c] + dn[1] * le * AE[1, c] + dn[2] * me * AE[2, c] + ld * (.7 + .3 * c))
                _crystal(T, D, math.sqrt(sb * sb + (.35 * dt) ** 2), (p0 + off[0]) / cel[0], (p1 + off[1]) / cel[1], (p2 + off[2]) / cel[2], a); nf = edge * _ramp(s / near)
                for c in range(3): em[c] += nf * (a[2] * ph * C[2, c] + (1 - wd) * br * (a[0] * (C[0, c] * gd + C1[0, c] * gw) + a[1] * C[1, c])); kk[c] += nf * (1 - wd) * take * (a[0] * me * AE[2, c] + a[1] * le * AE[1, c])
                x0, x1, x2 = math.exp(-kk[0] * dt), math.exp(-kk[1] * dt), math.exp(-kk[2] * dt)
                z = t1 * (em[0] + em[1] + em[2]) * dt; zw += z / s; zs += z; c0 += t0 * em[0] * dt * (.5 + .5 * x0); c1 += t1 * em[1] * dt * (.5 + .5 * x1); c2 += t2 * em[2] * dt * (.5 + .5 * x2); t0 *= x0; t1 *= x1; t2 *= x2; t += dt
                if t0 < .003 and t1 < .003 and t2 < .003: break
            o0 += c0; o1 += c1; o2 += c2; u0 += t0; u1 += t1; u2 += t2
        zz[jj, ii] = zw / (zs + 1e-12); out[jj, ii, 0] = o0 / m; out[jj, ii, 1] = o1 / m; out[jj, ii, 2] = o2 / m; tr[jj, ii, 0] = u0 / m; tr[jj, ii, 1] = u1 / m; tr[jj, ii, 2] = u2 / m


@nb.njit(parallel=True, fastmath=True, cache=True)
def volume(out, tr, zz, E, X, Y, F, tw, th, T, D, NA, W, FO, R, H, S, SM, B, Q1, Q2, atom, cel, off, xf, wv, C, C1, hz, AC, AE, own_c, core, P):
    """All lines of sight, see _row. (The work of a line stands in its own function: written inside the parallel loop, numba lost track of its small arrays.)"""
    for jj in nb.prange(out.shape[0]): _row(jj, out, tr, zz, E, X, Y, F, tw, th, T, D, NA, W, FO, R, H, S, SM, B, Q1, Q2, atom, cel, off, xf, wv, C, C1, hz, AC, AE, own_c, core, P)


@nb.njit(parallel=True, fastmath=True, cache=True)
def shutter(im, iz, E, A, B, tw, th, out):
    """Every pixel smeared along the way that what it shows moves while the shutter is open; E, A, B: camera (place, right, up, forward) in the middle, at the beginning and at the end; iz: 1 / distance. Weights fade out towards both ends."""
    h, w, n = im.shape
    for j in nb.prange(h):
        sy = (1 - 2 * (j + .5) / h) * th; u = np.zeros(4)
        for i in range(w):
            sx = (2 * (i + .5) / w - 1) * tw; l = 1 / (max(iz[j, i], 1e-5) * math.sqrt(1 + sx * sx + sy * sy))
            for c in range(2):
                M = A if c == 0 else B; v0 = E[0, 0] - M[0, 0] + (E[3, 0] + E[1, 0] * sx + E[2, 0] * sy) * l; v1 = E[0, 1] - M[0, 1] + (E[3, 1] + E[1, 1] * sx + E[2, 1] * sy) * l; v2 = E[0, 2] - M[0, 2] + (E[3, 2] + E[1, 2] * sx + E[2, 2] * sy) * l
                z = max(v0 * M[3, 0] + v1 * M[3, 1] + v2 * M[3, 2], .05 * l); u[2 * c] = (v0 * M[1, 0] + v1 * M[1, 1] + v2 * M[1, 2]) / z; u[2 * c + 1] = (v0 * M[2, 0] + v1 * M[2, 1] + v2 * M[2, 2]) / z
            mx = (u[2] - u[0]) / tw * w * .5; my = -(u[3] - u[1]) / th * h * .5; L = math.sqrt(mx * mx + my * my); k = min(int(L / 1.5) + 1, 40)
            if L > 90: mx *= 90 / L; my *= 90 / L
            s = 0.0
            for c in range(n): out[j, i, c] = 0.0
            for q in range(-k, k + 1):
                g = q / (k + .5) * .62; a = 1 - (g / .62) ** 2; x = min(max(i + mx * g, 0.0), w - 1.001); y = min(max(j + my * g, 0.0), h - 1.001); x0 = int(x); y0 = int(y); fx = x - x0; fy = y - y0; s += a
                for c in range(n): out[j, i, c] += a * ((im[y0, x0, c] * (1 - fx) + im[y0, x0 + 1, c] * fx) * (1 - fy) + (im[y0 + 1, x0, c] * (1 - fx) + im[y0 + 1, x0 + 1, c] * fx) * fy)
            for c in range(n): out[j, i, c] /= s


@nb.njit(parallel=True, fastmath=True, cache=True)
def through(p, E, T, D, cel, off, xf, AE, le, me, hz, take, near):
    """How much light reaches the lens from each of the points p."""
    n = len(p); o = np.ones((n, 3))
    for i in nb.prange(n):
        a = np.zeros(3); d0, d1, d2 = p[i, 0] - E[0], p[i, 1] - E[1], p[i, 2] - E[2]; L = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2); d0 /= L; d1 /= L; d2 /= L; L -= .03; t = max(0.0, (xf - E[0]) / d0) if E[0] < xf and d0 > .01 else 0.0; s0 = s1 = s2 = 0.0
        while t < L:
            dt = min(.012 + .02 * t, L - t + 1e-9); s = t + .5 * dt; _crystal(T, D, .35 * dt, (E[0] + d0 * s + off[0]) / cel[0], (E[1] + d1 * s + off[1]) / cel[1], (E[2] + d2 * s + off[2]) / cel[2], a); v = _ramp(s / near) * take
            s0 += dt * (v * (a[0] * me * AE[2, 0] + a[1] * le * AE[1, 0]) + hz[0]); s1 += dt * (v * (a[0] * me * AE[2, 1] + a[1] * le * AE[1, 1]) + hz[1]); s2 += dt * (v * (a[0] * me * AE[2, 2] + a[1] * le * AE[1, 2]) + hz[2]); t += dt
        o[i, 0] = math.exp(-s0); o[i, 1] = math.exp(-s1); o[i, 2] = math.exp(-s2)
    return o


@nb.njit(parallel=True, fastmath=True, cache=True)
def dots(out, sx, sy, r, mx, my, amp, col, flat):
    """Points of light (all in pixels): soft round patches of radius r, drawn out along (mx, my) as the shutter does, without ends. flat 1 = an even disc with a soft rim, as a lens draws what is out of focus."""
    h, w, _ = out.shape; nt = 60; n = len(sx)
    for q in nb.prange(nt):
        y0, y1 = h * q // nt, h * (q + 1) // nt
        for i in range(n):
            a, b, c = r[i] ** 2 + mx[i] ** 2 / 6, r[i] ** 2 + my[i] ** 2 / 6, mx[i] * my[i] / 6; ax, ay = 2.7 * math.sqrt(a), 2.7 * math.sqrt(b)
            if sy[i] + ay < y0 or sy[i] - ay >= y1 or sx[i] + ax < 0 or sx[i] - ax >= w: continue
            det = a * b - c * c; k = amp[i] * r[i] * r[i] / math.sqrt(det); A0, B0, C0 = b / det, a / det, -c / det; r0, g0, b0 = col[i]; f = flat[i]
            for j in range(max(y0, int(sy[i] - ay)), min(y1, int(sy[i] + ay) + 2)):
                dy = j - sy[i]
                for p in range(max(0, int(sx[i] - ax)), min(w, int(sx[i] + ax) + 2)):
                    dx = p - sx[i]; e = A0 * dx * dx + B0 * dy * dy + 2 * C0 * dx * dy
                    if e < 7:
                        v = math.exp(-e) - .0009
                        if f > 0: v = v * (1 - f) + f * .62 * math.exp(-(e / 1.6) ** 4)
                        v *= k; out[j, p, 0] += v * r0; out[j, p, 1] += v * g0; out[j, p, 2] += v * b0


@functools.lru_cache(maxsize=1)
def motes(n=3600, seed=11):
    """Drops of light that hang in the shells of the last atom: as many for every doubling of the distance, more in the shells, their size in proportion. They stand still; only the lens moves."""
    r = np.random.default_rng(seed); g = np.linspace(math.log(.0006), math.log(.17), 4000); w = shells(g) - .12; c = np.cumsum(w); R = np.exp(np.interp(r.random(n), c / c[-1], g)); u = r.normal(0, 1, (n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    k = np.argmax(u @ B4.T, 1); f = np.clip((np.log(R) - math.log(.045)) / math.log(2.2), 0, 1); v = u * (1 - .7 * f)[:, None] + B4[k] * (.7 * f)[:, None]; v /= np.linalg.norm(v, axis=1)[:, None]
    lr = np.log(R); f1, f2 = smooth01((lr - math.log(.036)) / .75)[:, None], smooth01((lr - math.log(.0075)) / .6)[:, None]; c = (np.array([.62, .84, 1.0]) * (1 - f2) + np.array([1.0, .60, .20]) * f2) * (1 - f1) + np.array([.22, .50, 1.0]) * f1
    return v * R[:, None], R, R * .0020 * np.exp(r.normal(0, .60, n)), np.exp(r.normal(-.5, .7, n)), c


ROWS = {19.5: (1.5, 12.), -19.5: (.22, 2.), 90.: (.12, 2.), -90.: (.70, 4.), 160.5: (.35, 2.5), -160.5: (.9, 6.)}         # direction of a row from the axis: brightness, how far (nm) it can be seen. The strong one is the row of the last atom


def rows(p, d):
    """The rows of atoms that run along the channel towards the light are not all alike, or they would make a star with six equal rays."""
    a = np.degrees(np.arctan2(p[:, 2], p[:, 1])); r = np.hypot(p[:, 1], p[:, 2]); h = np.modf(np.abs(np.sin(np.round(p[:, 1] * 100) * 12.9898 + np.round(p[:, 2] * 100) * 78.233)) * 437.58)[0]; W, L = .2 + 1.2 * h, 2 + 6 * h
    for k, (x, y) in ROWS.items(): i = (np.abs(a - k) < 1) & (r < .36); W[i] = x; L[i] = y
    return 1 + (W * np.exp(-(np.maximum(d - 1.2, 0) / L) ** 2) - 1) * smooth01((d - 1.15) / .9)


def lattice(e, F, far, tw, th):
    """Nuclei in view."""
    n = (np.array([far, far * .75, far * .60]) / CELL).astype(int) + 2; c = np.floor((np.asarray(e) + OFF) / CELL).astype(int); lo = math.hypot(tw, th) * 1.1; o = []
    I = np.stack(np.meshgrid(*[np.arange(c[i] - n[i], c[i] + n[i] + 1) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    for b in BASE:
        p = (I + b) * CELL - OFF; v = p - e; z = v @ F; r2 = (v ** 2).sum(1); o.append(p[(p[:, 0] > XF) & (z > .01) & (r2 < far * far) & (np.sqrt(np.maximum(r2 - z * z, 0)) < z * lo + .02)])
    return np.concatenate(o)


# ----------------------------------------------------------------------------------------------- the look
GRADE = dict(look="AgX - Very High Contrast", exposure=.30, sat=1.04, bloom=.05, vignette=.14)


def graded(t):
    """The grade at frame t: the white at the end has no dark corners."""
    return {**GRADE, "vignette": GRADE["vignette"] * (1 - ease(t, 254, 266))}


LOOK = dict(
    foc=1.5, ap=.0085, open=1.5, open_in=3., far=5.0, dt0=.006, dtk=.02, step=.07, near=.10, near_a=1.6, full=1.0, m=1, thin=.055, coarse=.012,
    # the crystal: light of the far end, haze, what is behind everything; colour of the lobes where electrons pass
    kap=1.6, haze=.5, shaft=(.002, .004, .010), hg=.70, hz=(.8, .7, .55), sky=(.0002, .001, .005), wave_c=(.52, .215, .026), warm=.45, take=1.0, other=1.0, other_m=.60, mine_m=1.0, far_m=.10, far_l=0., ball=2.0, ball_r=.028, star_hz=1.0,
    # an atom: K the innermost shell, L the middle one, M the lobes that reach to its neighbours
    scale=.55, fine=.45, k_soft=.45, k_thread=.20, l_soft=.45, l_thread=.30, m_soft=.55, m_thread=.55, lobe=16., k_amt=1., l_amt=1., gap=.012, m_amt=1.3,
    AC=((.19, .55, 1.10), (.85, .50, .16), (.26, .52, 1.0)), AE=((.8, .9, 1.0), (.55, 1.0, 1.7), (1.3, 1.0, .7)), own_c=((.01, .08, .48), (.06, .022, .003), (.018, .07, .32)), core=((1.0, .95, .86), (1.0, .54, .13), (1.0, .50, .10), (1.0, .70, .31), (.07, .028, .005)), l_fall=1.0, k_ext=.35, l_ext=1.2, m_ext=.45, a_hg=.3, fall=.5, multi=.22, gain=2.2, bright=2.5,
    v_scale=.42, v_thin=.11, v_k=.8, v_l=.97, v_m=.94, v_lay=2.6, v_bend=.5, v_free=.4, v_free_l=.2, v_thin_l=.09, dust=4., dust_o=1., v_thin_k=.11, dust_k=0., k_in=.8, k_lay=.5, clear=1., v_twist=.9, v_wave=.07, v_radial=.42, v_across=1.6, others=dict(v_scale=.27, v_lay=1.5, v_bend=1.0),
    star=2.0, star_r=.0022, star_far=.5, end=1.0, end_w=.026, end_glow=.007, mote=1.0, mote_ap=3.0, sun_r=.0016, sun_g=.070, halo=1.1, corona=.50, rows=1., gold_s=.8, front=.12, front_g=.36, sun_x=.0022, burn=3.0, glow=.55, div=0, blur=True,
    # Cold white from outside; then the gold in it opens: from about frame 224 a golden front (front, front_g: its radius as a share of our distance, and how fast it grows) runs outward from the nucleus and past us, and these take over
    in_t=(225, 235), inside=dict(core=(0, (1.0, .50, .10), 0, 0, 0), v_k=.96, v_thin_k=.06, dust_k=10., halo=.9, corona=.25))


@functools.lru_cache(maxsize=4)
def _light_inside(Q):
    S = _shade(wisps(), TURN, SHIFT, B4, np.array(Q)); return S, S.mean((0, 1, 2)).astype(np.float64)


GAIN = {94: .13, 108: .13, 112: .3203, 116: .4851, 120: .6089, 124: .6933, 128: .8328, 130: .8447, 132: .8543, 134: .8897, 136: .8994, 138: .906, 140: .9235, 142: .9075, 144: .8578, 146: .882, 148: .9291, 150: .9811, 152: 1.026, 154: 1.077, 156: 1.066, 158: 1.039, 160: .9875, 162: .995, 164: 1.062, 166: 1.154, 168: 1.138, 170: 1.125, 172: 1.109, 176: 1.084, 180: 1.03, 184: .9693, 188: 1.007, 192: 1.162, 196: 1.247, 200: 1.239, 204: .9726, 208: .6801, 212: .4678, 216: .347, 217: .3337, 218: .3222, 219: .3103, 220: .3034, 221: .2959, 222: .2757, 223: .2395, 224: .201, 225: .1674, 226: .1505, 227: .1558, 228: .1777, 229: .2133, 230: .2689, 231: .3417, 232: .3796, 233: .3891, 234: .3914, 235: .3917, 236: .3881, 237: .382, 238: .3932, 239: .4089, 240: .3992, 241: .3638, 242: .3204, 243: .2846, 244: .2626, 245: .2487, 246: .236, 247: .2163, 248: .1916, 249: .1741, 250: .1645, 251: .1608, 252: .1421, 253: .119, 254: .09705, 255: .07807, 256: .06342, 257: .05386, 258: .04198, 259: .03125, 260: .02282, 261: .01433, 262: .004537, 263: .002141, 264: .001927, 280: .001927}                                          # brightness of the drawn light over the film, set by measuring the mean of the finished picture


def gain(t):
    k = sorted(GAIN); return math.exp(float(PchipInterpolator(k, [math.log(GAIN[i]) for i in k])(t))) if len(k) > 1 else GAIN[k[0]]


def _bigger(a, w, h):
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(a[..., c]).resize((w, h), Image.BICUBIC)) for c in range(a.shape[2])], -1)


def picture(t, w, h, **kw):
    """-> (h, w, 3) linear light at (fractional) frame t"""
    a, b = parts(t, w, h, **kw); return np.minimum(a * gain(t) + b, 60)


def parts(t, w, h, **kw):
    """-> the crystal and its charge, which gain() brings to the brightness the film wants; and what is bright on its own: drops of light, the last nucleus."""
    k = {**LOOK, **kw}; v = {n: np.array(k[n], float) for n in ("AC", "AE", "own_c", "core", "hz")}; tw = 18 / lens(t); th = tw * h / w; pix = 2 * tw / w; q = ease(t, *k["in_t"]); e, (X, Y, F), foc = state(t)          # inside the innermost shell, see LOOK
    for n, x in k["inside"].items():
        if n in v: v[n] = v[n] + (np.array([a if a else b for a, b in zip(x, v[n])], float) - v[n]) * q
        else: k[n] = k[n] + (x - k[n]) * q
    s = float(np.linalg.norm(e - ATOM)); f = _soft_min(k["foc"], s); ap = k["ap"] * f / k["foc"] * (1 + k["open"] * ease(t, 160, 192)) * (1 + k["open_in"] * ease(t, 222, 240))
    if t < 130: q = ease(t, 112, 130); ap *= .35 + .65 * q; f = f * q + 1.25 * (1 - q)
    m = k["m"]; cams = [state(t + SHUT * ((i + .5) / m - .5)) for i in range(m)]; E = np.array([c[0] for c in cams]); V = np.array([c[1] for c in cams]); T = cell(*(float(k[n]) for n in ("lobe", "gap", "l_amt", "m_amt", "kap", "haze"))); wv = np.array(waves(t), float).reshape(-1, 10); div = k["div"] or (2 if w > 1400 else 1); W, H = w // div, h // div
    Q = tuple(float(k[n]) for n in APAR); S, SM = _light_inside(Q); P = np.array([{**k, "far": k["far"] * math.exp(-3.2 * ease(t, 206, 244)), "foc": f, "ap": ap, "pix": 2 * tw / W, "burn": 1 + k["burn"] * ease(t, 172, 198) * (1 - ease(t, 204, 222)), "gold_r": k["gold_s"] * s, "front": k["front"] * s * math.exp(k["front_g"] * (min(t, 240) - 226)), "mine_m": k["other_m"] + (k["mine_m"] - k["other_m"]) * ease(t, 130, 162)}[n] for n in CPAR], float); o = np.zeros((H, W, 3), np.float32); tr = np.zeros((H, W, 3), np.float32)
    # mean brightness of the charge that is too far away to be drawn atom by atom
    lit = lambda r, i: np.array([v["AC"][i, c] * v["core"][0, c] * k["gain"] * (r / .02) ** -k["fall"] * ((1 + k["multi"]) * math.exp(-sum(SM[int((math.log(r) - G0) / (G1 - G0) * (NG - 1)), j] * x * v["AE"][j, c] for j, x in enumerate((k["k_ext"], k["l_ext"], k["m_ext"]))))) for c in range(3)]) + v["own_c"][i]
    C = np.array([lit(.090, 2) * k["far_m"], lit(.020, 1) * k["far_l"], np.array(k["shaft"], float)]); C1 = np.array([k["wave_c"], (0, 0, 0)], float)
    zz = np.zeros((H, W), np.float32); volume(o, tr, zz, E, V[:, 0].copy(), V[:, 1].copy(), V[:, 2].copy(), tw, th, *T, nearest(), wisps(), folds(), TURN, SHIFT, S, SM, B4, np.array(Q), np.array([float({**k, **k["others"]}[n]) for n in APAR]), ATOM, CELL, OFF, XF, wv, C, C1, v["hz"], v["AC"], v["AE"], v["own_c"], v["core"], P)
    if k["blur"]:
        from scipy.ndimage import gaussian_filter
        q = [np.stack([c[0], *c[1]]) for c in (state(t), state(t - SHUT / 2), state(t + SHUT / 2))]; x = np.concatenate([o, tr], -1); y = np.empty_like(x); shutter(x, gaussian_filter(zz, W / 320), *q, tw, th, y); o, tr = y[..., :3], y[..., 3:]
    if div > 1: o, tr = np.maximum(_bigger(o, w, h), 0), np.clip(_bigger(tr, w, h), 0, 1)
    sx, sy = np.meshgrid((2 * (np.arange(w) + .5) / w - 1) * tw, (1 - 2 * (np.arange(h) + .5) / h) * th); c = (F[0] + X[0] * sx + Y[0] * sy) / np.sqrt(1 + sx ** 2 + sy ** 2); q = ease(t, 102, 130); ew = .052 * (1 - q) + k["end_w"] * q; a2 = 2 * (1 - np.minimum(c, 1)) / ew ** 2; ea = k["end"] * (3.6 * (1 - q) + 2.6 * q) * (1 - .80 * ease(t, 138, 160))
    o += (tr * np.array(k["sky"])).astype(np.float32); lamp = ((ea * (1 / (1 + a2) ** 1.6 + k["end_glow"] * (1 / (1 + a2 / 14) ** 1.3 + .15 / (1 + a2 / 120))))[..., None] * np.array([.38, .69, 1.0]) * (.6 + .4 * np.minimum(1, tr * 4))).astype(np.float32)
    # the nuclei
    p = lattice(e, F, k["far"] * 1.5, tw, th); d = np.linalg.norm(p - e, axis=1); q = d > .03; p, d = p[q], d[q]; ot = np.linalg.norm(p - ATOM, axis=1) > .01; (e0, a0, _), (e1, a1, _) = state(t - SHUT / 2), state(t + SHUT / 2)
    at = lambda q, a, u: np.stack([((u - q) @ a[0]) / np.maximum((u - q) @ a[2], .004), ((u - q) @ a[1]) / np.maximum((u - q) @ a[2], .004)], 1); g = at(e, (X, Y, F), p); mv = np.clip(at(e1, a1, p) - at(e0, a0, p), -.5, .5) / pix
    lt = through(p, e, *T, CELL, OFF, XF, v["AE"], k["l_ext"], k["m_ext"], v["hz"] * (k["star_hz"] * ease(t, 104, 140, .3, 1.8)), k["take"], k["near"]); r0 = np.sqrt((k["star_r"] / d / pix) ** 2 + (.62 * w / 2560 + .25) ** 2); bl = ap * np.abs(1 / d - 1 / f) / pix; r = np.sqrt(r0 ** 2 + bl ** 2); wl = wave_at(wv, p); rw = 1 + (rows(p, d) - 1) * k["rows"] * ease(t, 102, 116); fw = smooth01((d / k["full"] - 1) * 2) * rw
    r1 = np.sqrt((k["ball_r"] / d / pix) ** 2 + bl ** 2 + .3); dots(o, (g[:, 0] / tw + 1) * w / 2 - .5, (1 - g[:, 1] / th) * h / 2 - .5, r1, mv[:, 0], -mv[:, 1], k["ball"] * fw * (k["ball_r"] / d / pix) ** 2 / r1 ** 2 * (1 + k["warm"] * 1.5 * wl), lt * np.array([1.0, .47, .085]), np.full(len(p), .35))
    am = ot * k["star"] * (k["star_r"] / d / pix) ** 2 / r ** 2 * smooth01((d - .05) / .15) * (1 + 1.5 * wl) * np.maximum(1, (d / 1.2)) ** k["star_far"] * rw; co = lt * np.array([1.0, .86, .66])
    dots(o, (g[:, 0] / tw + 1) * w / 2 - .5, (1 - g[:, 1] / th) * h / 2 - .5, r, mv[:, 0], -mv[:, 1], am, co, smooth01((bl / r0 - 1.5) / 3))
    x = lamp; g = ease(t, 164, 190); (vx, vy), a = at(e, (X, Y, F), ATOM[None])[0], ATOM - e; bl = ap * abs(1 / s - 1 / f) / pix
    if g > 0:                                            # drops of light hanging in the shells
        q, R, size, lum, col = motes(); p = ATOM + q; d = np.linalg.norm(p - e, axis=1); z = (p - e) @ F; q = (z > .03 * s) & (d > .05 * s) & (R > .03 * s); p, d, R, size, lum, col = p[q], d[q], R[q], size[q], lum[q], col[q]; col = col + (np.array([1.0, .80, .52]) - col) * (ease(t, 214, 230) * smooth01((math.log(.03) - np.log(R)) / 1.0))[:, None]; g2 = at(e, (X, Y, F), p); q = (np.abs(g2[:, 0]) < tw * 1.3) & (np.abs(g2[:, 1]) < th * 1.6); p, d, R, size, lum, col, g2 = p[q], d[q], R[q], size[q], lum[q], col[q], g2[q]
        mv = np.clip(at(e1, a1, p) - at(e0, a0, p), -.5, .5) / pix; r0 = np.sqrt((size / d / pix) ** 2 + (.55 * w / 2560 + .22) ** 2); bl = k["mote_ap"] * ap * np.abs(1 / d - 1 / f) / pix; r = np.sqrt(r0 ** 2 + bl ** 2)
        am = k["mote"] * g * (1 - .6 * ease(t, 216, 232)) * lum * (size / d / pix) ** 2 / r ** 2 * smooth01((d / s - .05) / .25) * smooth01((np.log(R) - math.log(.03 * s)) / .8); dots(x, (g2[:, 0] / tw + 1) * w / 2 - .5, (1 - g2[:, 1] / th) * h / 2 - .5, r, mv[:, 0], -mv[:, 1], am, col, smooth01((bl / r0 - 1.2) / 2.5))
    # the last nucleus: a blinding point that grows by the same share with every frame, gold around it, until it is everything
    r2 = (sx - vx) ** 2 + (sy - vy) ** 2; j = min(max(int((1 - vy / th) * h / 2), 0), h - 1), min(max(int((vx / tw + 1) * w / 2), 0), w - 1); see = tr[max(j[0] - 2, 0):j[0] + 3, max(j[1] - 2, 0):j[1] + 3].mean((0, 1)) ** .4; see = (see + (1 - see) * ease(t, 206, 228)) * ease(t, 124, 150); u = ease(t, WHITE - 6, WHITE)
    rc = math.hypot(k["sun_r"] * math.exp((k["sun_g"] if t > 196 else .03) * (t - 196) + k["sun_x"] * max(t - 250, 0) ** 2), .35 * 2 * tw / w); mix = lambda a, b=0.: (np.array(a) * (1 - u) + np.array([.98, .99, 1.0]) * u) * (see * (1 - u) + u); tm = .3 + .7 * tr
    rk = .0060 / s; x += ((k["glow"] * ease(t, 176, 198) * (1 - ease(t, 204, 220)) / (1 + r2 / rk ** 2) ** 1.5)[..., None] * np.array([1.0, .80, .52])).astype(np.float32)          # the innermost shell burns: soft light around it
    x += (14 * np.exp(-r2[..., None] / (rc * np.array([1.12, 1.0, .86])) ** 2) * mix([1.0, .97, .92]) + ((1 + 3 * u) * k["halo"] / (1 + r2 / (2.0 * rc) ** 2) ** 2)[..., None] * mix([1.0, .60, .20]) + ((1 + 5 * u) * k["corona"] / (1 + r2 / (6.0 * rc) ** 2) ** 1.3)[..., None] * mix([1.0, .42, .055]) * tm + 25 * u ** 5).astype(np.float32)
    return o, x


# ----------------------------------------------------------------------------------------------- for the film
ONE = threading.Lock()


@functools.lru_cache(maxsize=1)
def _tag():
    return hashlib.md5(Path(__file__).read_bytes() + Path(VIEW.__file__).read_bytes()).hexdigest()[:8]


def stored(f, w, h):
    """The picture of a whole frame, from disk if it has been computed before."""
    from fab.look import read_exr, write_exr
    p = STORE / f"{w}_{f:05d}_{_tag()}.exr"
    if p.exists(): return read_exr(p)["rgb"]
    with ONE:                                            # numba runs one parallel loop at a time
        im = picture(f, w, h)
    STORE.mkdir(parents=True, exist_ok=True); q = p.with_name(f".{os.getpid()}_{p.name}"); write_exr(q, im); os.replace(q, p); return im


def only(f):
    """True: the whole frame is drawn here, no render needed."""
    return f >= SOLID


def apply(f, rgb, size, crop=None):
    """Mix the light into a rendered frame. rgb may be None where only(f)."""
    if f < FIRST: return rgb
    w, h = size; im, s = stored(f, w, h), solid(f, w, h)
    if crop:
        x0, y0, x1, y1 = (int(round(v * q)) for v, q in zip(crop, (w, h, w, h))); n = rgb.shape[:2] if rgb is not None else (y1 - y0, x1 - x0); im = im[y0:y0 + n[0], x0:x0 + n[1]]; s = s if s is None else s[y0:y0 + n[0], x0:x0 + n[1]]
    return im if s is None or rgb is None else rgb * s[..., None] + im * (1 - s[..., None])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from fab.look import grade, save_png
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2560; h = int(round(w * 1080 / 2560 / 2) * 2); t0 = time.time()
    if sys.argv[1] == "all":
        for f in range(FIRST, N + 1): stored(f, w, h); print(f, f"{time.time() - t0:.0f}s", flush=True)
    else:
        ims = [grade(picture(float(f), w, h), {**graded(float(f)), "grain": 0}, 1) for f in sys.argv[1].split(",")]; c = 1 if len(ims) == 1 else 2
        while len(ims) % c: ims.append(ims[0] * 0)
        save_png(sys.argv[3], np.concatenate([np.concatenate(ims[i:i + c], 1) for i in range(0, len(ims), c)], 0)); print(f"{time.time() - t0:.0f}s")
