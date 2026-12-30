"""Atom positions for the transistor shot (unit = 1 nm). Built once from code, cached in work/assets/transistor.

x = channel direction <110>, y = along the gate <110>, z = up [001]. The device is a label field (which material is where),
filled with the real structure of each material: diamond silicon, random glass networks, rock-salt TiN and bcc W grains.
"""
import hashlib, inspect, math
from pathlib import Path
import numba as nb
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ASSETS = Path(__file__).resolve().parent.parent / "work" / "assets" / "transistor"
A = 0.5431020511                                   # silicon lattice constant
AP = A / math.sqrt(2)                              # repeat along <110>

# ---------------------------------------------------------------- device sizes
PITCH = 48.0                                       # gate pitch
SHEETS = (-14.0, 0.0, 14.0)                        # sheet mid-planes
SHEET_W = (31.5, 30.0, 28.5)                       # lowest sheet widest
HT = 2.5                                           # half thickness
YC = -16.0                                         # side cut plane (everything at smaller y is removed)
YS = -7.0                                          # sheet centre in y; left end at +8
RC = 1.75                                          # corner radius of a sheet end
OX, HK, WF = 1.0, 1.5, 2.2                         # interface oxide, hafnium oxide, work-function metal
GW = 9.25                                          # half gate cavity (metal + high-k)
SPW = 6.0                                          # spacer width
GTOP, CAPTOP = 34.0, 50.0                          # gate metal top, dielectric cap top
SUB = -25.5                                        # top of the silicon stub
STI = -31.0                                        # gate bottom beside the stub
M0Z = (61.5, 81.5)
YMIR = 22.5                                        # cell boundary: the next cell is this one mirrored
CUT = 6.0                                          # half width of the dielectric wall that separates the two gates
YM = -14.5                                         # an M0 line and its vias sit on the cut plane

EMPTY, SI, EPI, OXI, HFO, TIN, W, SPC, CAP, ILD, SILI, CON, STIO, CU, CO, ESL, TINC = range(17)
NAMES = ["empty", "si", "epi", "oxide", "hfo2", "tin", "w", "spacer", "cap", "ild", "silicide", "contact", "sti", "cu", "co", "esl", "liner"]


def fbm(x, y, z, scale, seed):
    """Cheap smooth random field, about -1..1."""
    r = np.random.default_rng(seed)
    out = np.zeros(np.broadcast(x, y, z).shape, np.float32)
    for _ in range(9):
        k = r.normal(0, 1, 3); k = k / np.linalg.norm(k) * r.uniform(0.6, 1.5) * 2 * math.pi / scale
        out += np.sin(k[0] * x + k[1] * y + k[2] * z + r.uniform(0, 6.283)).astype(np.float32)
    return out / 3.0


def sd_rrect(u, v, hu, hv, r):
    qu, qv = np.abs(u) - (hu - r), np.abs(v) - (hv - r)
    return np.hypot(np.maximum(qu, 0), np.maximum(qv, 0)) + np.minimum(np.maximum(qu, qv), 0) - r


def sd_sheets(y, z):
    """Distance to the nearest sheet surface, negative inside."""
    s = np.full(np.broadcast(y, z).shape, 1e9, np.float32)
    for zc, w in zip(SHEETS, SHEET_W):
        s = np.minimum(s, sd_rrect(y - (YS + 15 - w / 2 - (15 - 15)), z - zc, w / 2, HT, RC))
    return s


def labels(x, y, z, rough=True):
    """Material at each point of the uncut device."""
    x, y, z = (np.asarray(v, np.float32) for v in (x, y, z))
    k = np.round(x / PITCH)
    dx = x - k * PITCH
    g = np.abs(dx)                                                   # distance from the gate centre
    e = np.abs(g - PITCH / 2)                                        # distance from the source/drain centre
    y1 = YS + 15
    y0 = y
    ycut = YMIR - np.where(y > YMIR, 2 * YMIR - y, y)                 # distance to the cell boundary
    n1 = fbm(x, y, z, 2.6, 11) if rough else 0.0
    n2 = fbm(x, y, z, 1.7, 12) if rough else 0.0
    n3 = fbm(x, y, z, 5.0, 13) if rough else 0.0
    y = np.where(y > YMIR, 2 * YMIR - y, y)
    s = sd_sheets(y, z) + 0.11 * n1
    stub = sd_rrect(y - YS, z - (SUB - 60), 16.2 + 0.05 * np.clip(SUB - z, 0, 60), 60, 2.2) + 0.12 * n1
    ss = np.minimum(s, stub)
    out = np.full(x.shape, ILD, np.int8)
    # ---- silicon stub and trench oxide
    low = z < SUB + 0.5
    out[low] = STIO
    out[(stub < 0)] = SI
    plug = (z < SUB + 1) & (z > -41) & (e < 8.6 - (SUB + 1 - z) * 0.42 + 0.2 * n2) & (y < y1 + 1)
    # ---- gate cavity
    wall = GW - g + 0.10 * n2
    floor = z - STI
    cav = (wall > 0) & (z < GTOP + 0.35 * n3) & (floor > 0) & (ss >= 0)
    out[cav] = W
    t = cav & ((ss < OX + HK + WF + 0.22 * n3) | (wall < HK + WF + 0.2 * n3) | (floor < HK + WF)); out[t] = TIN
    t = cav & ((ss < OX + HK + 0.16 * n2) | (wall < HK + 0.12 * n1) | (floor < HK)); out[t] = HFO
    t = cav & (ss < OX + 0.10 * n2); out[t] = OXI
    dcut = CUT + 0.02 * (z - STI) + 0.15 * n2 - ycut                   # gate-cut wall, lined with the gate's own high-k
    t = cav & (dcut > -HK - 0.1 * n1); out[t] = HFO
    t = cav & (dcut > 0); out[t] = CAP
    out[(wall > 0) & (z >= GTOP + 0.35 * n3) & (z < CAPTOP)] = CAP
    # ---- spacers
    sp = (g >= GW) & (z < CAPTOP) & (z > SUB)
    outer = sp & (g < GW + SPW + 0.15 * n2) & ((z > SHEETS[2] + HT) | (y > y1 + 1))
    zg = np.abs((z - SHEETS[0] + 7.0) - np.round((z - SHEETS[0] + 7.0) / 14.0) * 14.0)      # height from the middle of a gap
    bulge = GW + 2.9 + 3.1 * np.sqrt(np.clip(1 - (zg / 4.75) ** 2, 0, 1)) + 0.15 * n2
    inner = sp & (z < SHEETS[2] + HT) & (y <= y1 + 1) & (g < bulge) & (zg < 4.5 + 0.06 * n1)
    # ---- source and drain: continuous silicon between the spacers, {111} facets at the top (54.7 degrees)
    yend = y1 + 6.5 - np.abs(((z - SHEETS[0]) - np.round((z - SHEETS[0]) / 14.0) * 14.0)) * 0.72
    top = np.minimum(21.0, 14.2 + (8.75 - e) * 1.414)
    epi = (g >= GW) & (z >= SUB - 0.5) & (z < top + 0.1 * n1) & (y < yend)
    out[epi] = EPI
    out[plug] = EPI
    out[outer] = SPC
    out[inner] = SPC
    t = (s < 0) & (g < GW + SPW + 0.5); out[t] = SI
    # ---- contact wedge with liner and silicide, rounded tip sunk into the epi
    zt = 14.0
    d = -sd_rrect(e, z - (zt + 40), 4.2 + np.clip(z - zt, 0, 40) * 0.062, 40, 3.0) + 0.12 * n3
    incon = (z < CAPTOP) & (d > 0) & (y < y1 + 9) & (g > GW + 2)
    out[(d > -1.8 + 0.25 * n2) & (d <= 0) & (out == EPI)] = SILI
    out[incon] = CON
    out[incon & (d < 1.25)] = TINC
    # contact etch-stop liner between spacer and contact
    t = (out == ILD) & (g > GW + SPW) & (g < GW + SPW + 1.2) & (z < CAPTOP) & (z > 14); out[t] = ESL
    # ---- above the device: etch stop, vias, M0 lines along x
    up = z >= CAPTOP
    out[up] = ILD
    out[up & (z < CAPTOP + 2.0)] = ESL
    ym = y0 - YM; ln = np.round(ym / 24.7); ym = ym - ln * 24.7
    hz = 7.0 + (z - M0Z[0]) * 0.05
    dm = np.minimum(np.minimum(hz - np.abs(ym), z - M0Z[0]), M0Z[1] - z) + 0.12 * n3
    m0 = up & (dm > 0)
    out[m0] = CU
    out[m0 & ((dm < 1.4) | (M0Z[1] - z < 2.0))] = CO
    vias = up & (z < M0Z[0] + 0.1) & (np.hypot(e, y0 - YM) < 4.9 + 0.09 * (z - CAPTOP) + 0.1 * n3)
    out[vias] = CON
    out[vias & (np.hypot(e, y0 - YM) > 3.8 + 0.09 * (z - CAPTOP))] = TINC
    return out


# front cut (x) and side cut (y) per material: layers stripped back like a museum model, soft materials etched a little deeper
XF = {SI: -3.2, EPI: -3.2, OXI: -2.1, HFO: -1.1, TIN: 0.0, W: 0.5, SPC: 0.5, CAP: 0.4, ILD: 2.2, SILI: 0, CON: 0, STIO: 1.6, CU: 0.0, CO: -0.2, ESL: 0.9, TINC: 0}
YF = {SI: 0.0, EPI: 0.05, OXI: 0.75, HFO: 0.15, TIN: 0.45, W: 0.35, SPC: 0.85, CAP: 0.7, ILD: 1.7, SILI: 0.35, CON: 0.1, STIO: 1.4, CU: 0.2, CO: 0.05, ESL: 1.0, TINC: 0.3}
_xf = np.array([XF.get(i, 0.0) for i in range(17)], np.float32)
_yf = np.array([YF.get(i, 0.0) for i in range(17)], np.float32) + YC


def kept(x, y, z, lab):
    """What is left after cutting. A small bevel takes the knife edge off the corner."""
    a, b = x - _xf[lab], y - _yf[lab]
    return (a >= 0) & (b >= 0) & (a + b > 0.35)


# ------------------------------------------------------------------ structures
@nb.njit(parallel=True, fastmath=True, cache=True)
def _relax(p, t, L, dmin, iters, omega):
    n = len(p); dmax = dmin.max(); nc = int(L / dmax); cs = L / nc
    disp = np.zeros_like(p)
    for it in range(iters):
        ci = np.empty(n, np.int32)
        for i in range(n):
            a = [0, 0, 0]
            for k in range(3):
                p[i, k] = p[i, k] % L
                a[k] = min(int(p[i, k] / cs), nc - 1)
            ci[i] = (a[0] * nc + a[1]) * nc + a[2]
        order = np.argsort(ci); start = np.zeros(nc ** 3 + 1, np.int32)
        for i in range(n):
            start[ci[i] + 1] += 1
        start = np.cumsum(start)
        for i in nb.prange(n):
            x, y, z = p[i, 0], p[i, 1], p[i, 2]
            c = ci[i]; cz = c % nc; cy = (c // nc) % nc; cx = c // (nc * nc)
            dx = dy = dz = 0.0
            for ox in range(-1, 2):
                for oy in range(-1, 2):
                    for oz in range(-1, 2):
                        cc = (((cx + ox) % nc) * nc + (cy + oy) % nc) * nc + (cz + oz) % nc
                        for q in range(start[cc], start[cc + 1]):
                            j = order[q]
                            if j == i:
                                continue
                            ux, uy, uz = x - p[j, 0], y - p[j, 1], z - p[j, 2]
                            ux -= L * np.round(ux / L); uy -= L * np.round(uy / L); uz -= L * np.round(uz / L)
                            r = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-6
                            d = dmin[t[i], t[j]]
                            if r < d:
                                f = omega * 0.5 * (d - r) / r
                                dx += f * ux; dy += f * uy; dz += f * uz
            disp[i, 0], disp[i, 1], disp[i, 2] = dx, dy, dz
        p += disp
    return p


def glass(kind, L=9.0, seed=1):
    """Periodic box of amorphous material: (positions, species index 0=cation 1=anion)."""
    r = np.random.default_rng(seed)
    nc, na, cc, ca, aa = {"sio2": (22.0, 44.0, .305, .158, .25), "hfo2": (27.7, 55.4, .335, .207, .252), "sin": (39.0, 52.0, .295, .172, .262)}[kind]
    n1, n2 = int(nc * L ** 3), int(na * L ** 3)
    p = _relax(r.uniform(0, L, (n1, 3)), np.zeros(n1, np.int64), L, np.array([[cc]]), 120, 0.7)
    if kind == "sio2":                                                # an oxygen on every bridge between neighbouring silicon atoms
        tr = cKDTree(p % L, boxsize=L)
        dd, ii = tr.query(p % L, k=9)
        a = np.repeat(np.arange(n1), 8); b = ii[:, 1:].ravel(); dd = dd[:, 1:].ravel()
        m = a < b; a, b, dd = a[m], b[m], dd[m]; o = np.argsort(dd); deg = np.zeros(n1, int); pick = []
        for q in o:
            if deg[a[q]] < 4 and deg[b[q]] < 4:
                deg[a[q]] += 1; deg[b[q]] += 1; pick.append(q)
        a, b = a[pick], b[pick]
        u = p[b] - p[a]; u -= L * np.round(u / L)
        w = np.cross(u, r.normal(0, 1, u.shape)); w /= np.linalg.norm(w, axis=1, keepdims=True)
        q = p[a] + u / 2 + w * 0.05
    else:
        q = r.uniform(0, L, (n2, 3))
    P = np.concatenate([p, q]); T = np.r_[np.zeros(len(p), np.int64), np.ones(len(q), np.int64)]
    P = _relax(P, T, L, np.array([[cc * .98, ca], [ca, aa]]), 160, 0.55) % L
    return P.astype(np.float32), T.astype(np.int8)


def rand_rot(r):
    q = r.normal(0, 1, 4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


CELLS = {"tin": (0.4241, [(0, 0, 0, 0), (0, .5, .5, 0), (.5, 0, .5, 0), (.5, .5, 0, 0), (.5, 0, 0, 1), (0, .5, 0, 1), (0, 0, .5, 1), (.5, .5, .5, 1)], 0.15),
         "w": (0.3165, [(0, 0, 0, 0), (.5, .5, .5, 0)], 0.235), "cu": (0.3615, [(0, 0, 0, 0), (0, .5, .5, 0), (.5, 0, .5, 0), (.5, .5, 0, 0)], 0.22),
         "co": (0.3545, [(0, 0, 0, 0), (0, .5, .5, 0), (.5, 0, .5, 0), (.5, .5, 0, 0)], 0.22)}


def grains(kind, lo, hi, size, seed, want, spots):
    """Polycrystal in a box: random grain centres and orientations. `want(p)` says which positions are needed,
    `spots` are coarse sample points of the wanted region, so grains elsewhere are skipped."""
    r = np.random.default_rng(seed)
    lo, hi = np.array(lo, float), np.array(hi, float)
    a, basis, dmin = CELLS[kind]
    n = max(4, int(np.prod(hi - lo + size) / size ** 3))
    c = r.uniform(lo - size / 2, hi + size / 2, (n, 3))
    tree = cKDTree(c)
    R = size * 1.55; m = int(R / a) + 1
    g = np.arange(-m, m + 1); I = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    I = I[(I ** 2).sum(1) <= (R / a + 0.9) ** 2]
    B = np.array(basis)
    lat = ((I[:, None] + B[None, :, :3]) * a).reshape(-1, 3); sp = np.tile(B[:, 3].astype(np.int8), len(I))
    out, spo, gid = [], [], []
    if len(spots) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int32)
    for k in np.unique(tree.query(spots)[1]):
        near = spots[np.abs(spots - c[k]).max(1) < R + 1]
        q0, q1 = near.min(0) - 0.6, near.max(0) + 0.6
        p = lat @ rand_rot(r).T + c[k]
        m = np.all((p >= np.maximum(lo, q0)) & (p <= np.minimum(hi, q1)), 1)
        if not m.any():
            continue
        p, s = p[m], sp[m]
        m = want(p)
        if not m.any():
            continue
        p, s = p[m], s[m]
        m = tree.query(p)[1] == k
        out.append(p[m].astype(np.float32)); spo.append(s[m]); gid.append(np.full(int(m.sum()), k, np.int32))
    P, S, G = np.concatenate(out), np.concatenate(spo), np.concatenate(gid)
    pr = cKDTree(P).query_pairs(dmin, output_type="ndarray")
    keep = np.ones(len(P), bool)
    if len(pr):
        keep[pr[:, 1]] = False
    return P[keep], S[keep], G[keep]


def crystal(lo, hi):
    """Diamond silicon, x and y along <110>, z along [001], with an open channel centred on y = z = 0."""
    b = np.array([(0, 0, 0), (0, .5, .25), (.5, .5, .5), (.5, 0, .75)]); off = np.array([0, AP / 2, 0.875 * A]); c = np.array([AP, AP, A])
    i0, i1 = np.floor((np.array(lo) + off) / c).astype(int) - 1, np.ceil((np.array(hi) + off) / c).astype(int) + 1
    I = np.stack(np.meshgrid(*[np.arange(a, b_ + 1) for a, b_ in zip(i0, i1)], indexing="ij"), -1).reshape(-1, 1, 3)
    p = ((I + b) * c - off).reshape(-1, 3)
    return p[np.all((p >= lo) & (p <= hi), 1)].astype(np.float32)


# --------------------------------------------------------------------- species
# name: radius (nm), colour (linear), metallic, roughness
SPECIES = {
    "Si":   (0.100, (0.320, 0.375, 0.460), 0.0, 0.30),
    "SiE":  (0.100, (0.375, 0.415, 0.475), 0.0, 0.29),
    "P":    (0.102, (0.450, 0.400, 0.350), 0.0, 0.30),
    "SiO":  (0.082, (0.235, 0.260, 0.300), 0.0, 0.40),
    "O":    (0.066, (0.200, 0.062, 0.042), 0.0, 0.42),
    "Hf":   (0.150, (0.780, 0.655, 0.425), 0.35, 0.34),
    "OH":   (0.068, (0.240, 0.085, 0.050), 0.0, 0.42),
    "Ti":   (0.136, (0.360, 0.315, 0.270), 0.85, 0.34),
    "N":    (0.074, (0.190, 0.178, 0.180), 0.5, 0.40),
    "W":    (0.139, (0.430, 0.413, 0.388), 0.90, 0.36),
    "SiN":  (0.100, (0.170, 0.175, 0.180), 0.0, 0.40),
    "NN":   (0.080, (0.125, 0.130, 0.138), 0.0, 0.42),
    "TiS":  (0.130, (0.360, 0.330, 0.310), 0.75, 0.40),
    "Cu":   (0.128, (0.860, 0.480, 0.330), 1.0, 0.30),
    "Co":   (0.126, (0.560, 0.560, 0.540), 1.0, 0.34),
}
SPN = list(SPECIES)
SPI = {k: i for i, k in enumerate(SPN)}
SHELL = {SI: 1.9, EPI: 1.7, OXI: 1.5, HFO: 1.1, TIN: 0.9, W: 0.75, SPC: 1.2, CAP: 1.1, ILD: 1.3, SILI: 1.0, CON: 0.75, STIO: 1.3, CU: 0.7, CO: 0.7, ESL: 1.1, TINC: 0.8}


def far(p):
    """Shell thickness factor: full where the lens comes close, thin in the dark outskirts."""
    return np.where((p[:, 1] > 30) | (p[:, 2] < -44) | (p[:, 2] > 58) | (p[:, 0] > 60), 0.62, 1.0)


class Block:
    """One cut piece of the row: a voxel map gives depth below the visible surface and the smooth surface direction."""

    def __init__(self, lo, hi, h=0.4, front=True, shell=1.0, deep=None):
        self.lo, self.hi, self.h, self.front, self.shell, self.deep = np.array(lo, float), np.array(hi, float), h, front, shell, deep
        ax = [np.arange(a - w * h, b + w * h, h, dtype=np.float32) for a, b, w in zip(lo, hi, (9, 2, 2))]      # the row goes on past both ends of the block
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        L = labels(X, Y, Z)
        solid = self.keep(X, Y, Z, L)
        solid |= (Y > hi[1]) | (Z > hi[2]) | (Z < lo[2])                        # only the two cuts are open
        self.o = np.array([a[0] for a in ax])
        D = ndimage.distance_transform_edt(solid, sampling=h).astype(np.float32)
        D2 = ndimage.distance_transform_edt(~solid, sampling=h).astype(np.float32)
        self.D = D
        self.E = ndimage.distance_transform_edt(L == EPI, sampling=h).astype(np.float32)      # depth inside the grown source/drain silicon
        near = solid & (D < 2.2) & (X > lo[0] - h) & (X < hi[0] + h)
        self.vox = np.stack([X[near], Y[near], Z[near]], -1); self.vl = L[near]; self.vd = D[near]
        F = ndimage.gaussian_filter(np.minimum(D, 3) - np.minimum(D2, 3), 0.9 / h)
        self.G = [ndimage.gaussian_filter(np.gradient(F, h, axis=k), 0.3 / h).astype(np.float32) for k in range(3)]

    def keep(self, x, y, z, lab):
        if self.front:
            return kept(x, y, z, lab)
        return y >= _yf[lab]

    def spots(self, mats):
        lim = np.zeros(17, np.float32)
        for m in mats:
            lim[m] = SHELL[m] * self.shell + self.h
        return self.vox[self.vd <= lim[self.vl]]

    def _s(self, V, p):
        return ndimage.map_coordinates(V, ((p - self.o) / self.h).T, order=1, mode="nearest")

    def depth(self, p):
        return self._s(self.D, p)

    def normal(self, p):
        n = -np.stack([self._s(g, p) for g in self.G], -1)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)

    def want(self, mats):
        sh = np.zeros(17, np.float32)
        for m in mats:
            sh[m] = SHELL[m] * self.shell
        lim = sh.max()

        def f(p):
            d = self.depth(p)
            m = d <= lim
            if self.deep is not None:
                m |= self.deep(p)
            if m.any():
                q = p[m]; L = labels(q[:, 0], q[:, 1], q[:, 2])
                ok = (sh[L] > 0) & self.keep(q[:, 0], q[:, 1], q[:, 2], L)
                ok &= (d[m] <= sh[L] * far(q)) | (self.deep(q) if self.deep is not None else False)
                r = np.zeros(len(p), bool); r[np.flatnonzero(m)[ok]] = True
                return r
            return m
        return f

    def tile(self, box, L, mats):
        """Fill the wanted materials from a periodic box."""
        P, T = box; want = self.want(mats); out, sp = [], []
        i0, i1 = np.floor(self.lo / L).astype(int), np.ceil(self.hi / L).astype(int)
        for i in range(i0[0], i1[0]):
            for j in range(i0[1], i1[1]):
                for k in range(i0[2], i1[2]):
                    p = P + np.array([i, j, k], np.float32) * L
                    m = np.all((p >= self.lo) & (p <= self.hi), 1)
                    if not m.any():
                        continue
                    q, t = p[m], T[m]; m = want(q)
                    if m.any():
                        out.append(q[m]); sp.append(t[m])
        return (np.concatenate(out), np.concatenate(sp)) if out else (np.zeros((0, 3), np.float32), np.zeros(0, np.int8))


def build_block(lo, hi, front, seed, h=0.4, shell=1.0, deep=None):
    """-> dict of arrays: pos, sp (species index), n (smooth surface normal), lab, tone (per-grain value shift)."""
    B = Block(lo, hi, h, front, shell, deep)
    r = np.random.default_rng(seed)
    P, S, T, K = [], [], [], []

    def add(p, names, sp, tone=None, tilt=None):
        if len(p) == 0:
            return
        K.append(np.zeros(p.shape, np.float32) if tilt is None else tilt.astype(np.float32))
        P.append(p.astype(np.float32)); S.append(np.array([SPI[n] for n in names], np.int8)[sp]); T.append(np.zeros(len(p), np.float32) if tone is None else tone.astype(np.float32))
    # silicon
    c = []
    want = B.want([SI, EPI])
    xs = np.arange(lo[0], hi[0], 8.0)
    for x0 in xs:
        q = crystal((x0, lo[1], lo[2]), (min(x0 + 8.0, hi[0]) - 1e-4, hi[1], hi[2])); c.append(q[want(q)])
    p = np.concatenate(c)
    # drop loosely attached atoms, then let the outer rows relax a little (they are measurably displaced in real sheets)
    tr = cKDTree(p); nn = np.array([len(q) - 1 for q in tr.query_ball_point(p, 0.25)])
    x, y, z = p.T
    ds = -np.minimum(sd_sheets(y, z), 0); lab = labels(x, y, z)
    edge = (nn < 2) & (ds < 0.5) & (x > _xf[SI] + 0.4) & (y > YC + 0.4) & (lab == SI)
    p, ds, lab = p[~edge], ds[~edge], lab[~edge]
    amp = np.where(lab == SI, 0.030 * np.exp(-ds / 0.42), 0.004)[:, None]
    p = p + amp * r.normal(0, 1, p.shape).clip(-2, 2)
    dop = (lab == EPI) & (r.random(len(p)) < 1 / 34)
    tn = np.zeros(len(p), np.float32); tn[lab == EPI] = B._s(B.E, p[lab == EPI])           # depth, turned into a shade when loaded
    add(p, ["Si", "SiE", "P"], np.where(dop, 2, np.where(lab == EPI, 1, 0)), tn)
    sil = cKDTree(p)
    # glasses
    for kind, mats, names, sd in (("sio2", [OXI], ("SiO", "O"), 1), ("sio2", [ILD, STIO], ("SiO", "O"), 2), ("hfo2", [HFO], ("Hf", "OH"), 3), ("sin", [SPC, CAP, ESL], ("SiN", "NN"), 4)):
        L = 9.0
        q, t = B.tile(glass(kind, L, sd + seed * 10), L, mats)
        if len(q):
            d, _ = sil.query(q, distance_upper_bound=0.3); m = d > np.where(t == 0, 0.215, 0.15)
            add(q[m], names, t[m])
    # metals
    for kind, mats, names, size in (("tin", [TIN, TINC], ("Ti", "N"), 3.2), ("tin", [SILI], ("TiS", "SiO"), 2.4), ("w", [W, CON], ("W",), 6.5), ("cu", [CU], ("Cu",), 26.0), ("co", [CO], ("Co",), 5.0)):
        q, t, g = grains(kind, lo, hi, size, seed * 7 + len(P), B.want(mats), B.spots(mats))
        if len(q):
            r = np.random.default_rng(seed + 99); m = int(g.max()) + 1
            add(q, names, t, r.normal(0, 1, m)[g], r.normal(0, .075, (m, 3))[g])                  # etched grains catch the light differently
    P, S, T, K = np.concatenate(P), np.concatenate(S), np.concatenate(T), np.concatenate(K)
    n = B.normal(P) + K; n /= np.linalg.norm(n, axis=1, keepdims=True)
    return dict(pos=P, sp=S, tone=T, n=n.astype(np.float32))


def growth(d):
    """Source/drain silicon is grown in steps: a thin liner first, then the fill. Each step reads as a slightly different grey."""
    return 1.0 - 4.0 / (1 + np.exp((d - 2.3) / 0.16)) + 1.4 * np.cos(2 * math.pi * (d - 2.9) / 2.9) * np.exp(-d / 8.0) * (d > 2.0)


def cached(name, fn, *key):
    """Rebuilds only when the code that makes the atoms changes."""
    src = "".join(inspect.getsource(f) for f in (labels, kept, far, build_block, Block, glass, grains, crystal, sd_sheets, fbm)) + repr((XF, YF, SHELL, key, SHEETS, SHEET_W, YC, YS, YM, YMIR, CUT))
    h = hashlib.sha1(src.encode()).hexdigest()[:10]
    ASSETS.mkdir(parents=True, exist_ok=True)
    p = ASSETS / f"{name}_{h}.npz"
    if not p.exists():
        d = fn()
        tmp = ASSETS / f".{name}_{h}.tmp.npz"; np.savez(tmp, **d); tmp.replace(p)
        for q in ASSETS.glob(f"{name}_*.npz"):
            if q != p:
                q.unlink()
    with np.load(p) as f:
        d = {k: f[k] for k in f.files}
    m = d["sp"] == SPI["SiE"]; d["tone"][m] = growth(d["tone"][m])
    return d
