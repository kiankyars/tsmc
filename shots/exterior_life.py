"""Everything scattered: trees, shrubs, street lamps and their light, traffic, parked cars, the city to the horizon."""
import math
import numpy as np
import bpy
from fab.geo import Build, instances, spheres, rrect
from . import exterior_plan as P, exterior_trees as trees, exterior_bld as bld, exterior_detail as detail
from .exterior_nodes import material, grid_lines, sparkle
from .exterior_ground import closed_spline, LAKE, FAR_LAKE, Z_ROAD, bend, bend_dist, BEND_Y, BEND_L, BEND_R
from .exterior_bld import CANOPY

D2R = math.pi / 180


# ---------------------------------------------------------------------------------------------- helpers
def vnoise(x, y, cell, seed, octs=3):
    """Smooth value noise 0..1 on arrays."""
    out, amp, tot = 0.0, 1.0, 0.0
    for o in range(octs):
        rng = np.random.default_rng(seed + o * 101); g = rng.random((257, 257)); u, v = x / cell, y / cell
        i, j = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = u - i, v - j; fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv); i0, i1, j0, j1 = i & 255, (i + 1) & 255, j & 255, (j + 1) & 255
        out = out + amp * ((g[i0, j0] * (1 - fu) + g[i1, j0] * fu) * (1 - fv) + (g[i0, j1] * (1 - fu) + g[i1, j1] * fu) * fv); tot += amp; amp *= .5; cell = cell / 2.03
    return out / tot


def in_poly(x, y, p):
    c = np.zeros(len(x), bool); q = np.roll(p, 1, 0)
    for (x0, y0), (x1, y1) in zip(q, p):
        if y0 == y1: continue
        t = (y - y0) / (y1 - y0); c ^= ((y0 > y) != (y1 > y)) & (x < x0 + t * (x1 - x0))
    return c


def poisson(x0, x1, y0, y1, d, rng):
    """Jittered hex grid: even but not regular."""
    nx, ny = int((x1 - x0) / d) + 1, int((y1 - y0) / (d * .87)) + 1; X, Y = np.meshgrid(np.arange(nx) * d, np.arange(ny) * d * .87); X = X + (np.arange(ny)[:, None] % 2) * d / 2
    X, Y = X + rng.uniform(-.36, .36, X.shape) * d + x0, Y + rng.uniform(-.36, .36, Y.shape) * d + y0; k = (X < x1) & (Y < y1); return X[k], Y[k]


class Mask:
    """Where nothing may grow or stand: buildings, roads, water."""

    def __init__(self, S):
        self.b = [(b["x"][0] - 5, b["x"][1] + 5, b["y"][0] - 5, b["y"][1] + 5) for b in list(P.FABS.values()) + list(P.CUPS.values()) + [P.GASYARD, P.SLAB]] + [tuple(z) for z in EXTRA_CLEAR]
        self.a = list(bld.APRONS)
        self.r = []
        for nm, R in S.roads.items():
            h = dict(B=24, gate=11, arrival=16, loop=9.5, pthc=4.6).get(nm, 14.5 if nm[0] == "X" else 1.7 if nm.startswith("pth") else 5.6)
            if nm.startswith("X1"): h = 18.5
            self.r.append((R, h))
        self.l = [closed_spline(q) for q in (LAKE, FAR_LAKE)]

    def __call__(self, x, y, pad=0.0):
        ok = np.ones(len(x), bool)
        for x0, x1, y0, y1 in self.b: ok &= ~((x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad))
        for x0, x1, y0, y1 in self.a: ok &= ~((x > x0 - .3 - pad) & (x < x1 + .3 + pad) & (y > y0 - pad) & (y < y1 + pad))
        for R, h in self.r:
            p = R.p
            for a, c in zip(p[:-1], p[1:]):
                d = c - a; L2 = d @ d; t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L2, 0, 1); ok &= (x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 > (h + pad) ** 2
        for q in self.l:
            ctr = q.mean(0); ok &= ~in_poly(x, y, ctr + (q - ctr) * 1.05)
        ok &= ~((x * x + y * y < (111 + pad) ** 2) & (np.degrees(np.arctan2(y, x)) > CANOPY["a0"] - 8) & (np.degrees(np.arctan2(y, x)) < CANOPY["a1"] + 14)); ok &= x * x + y * y > (62 + pad) ** 2
        a = np.degrees(np.arctan2(y, x)); r = np.hypot(x, y); ok &= ~((a > 34) & (a < 129) & (r > 108) & (r < 156 + pad))
        return ok


EXTRA_CLEAR = [(-114, -32, 340, 414), (-394, -164, 246, 418), (-334, -186, 132, 240)] + detail.PARKS          # car park, building site, solar field, parking strips


# ---------------------------------------------------------------------------------------------- planting
class Forest:
    def __init__(self, T):
        self.src, self.idx = [], {}
        L = {"banyan": "leafA", "wood": "leafA", "tier": "leafB", "oval": "leafB", "scrub": "leafC", "shrub": "leafB", "hedge": "leafA", "grass": "leafC", "clumpA": "bedA", "clumpB": "bedB", "clumpC": "bedC", "clumpR": "bedR"}; from . import exterior_garden as park; park.bed_leaves(T)
        for k, ss in trees.LIB.items():
            self.idx[k] = []
            for s in ss: self.idx[k].append(len(self.src)); self.src.append(trees.mesh_object(f"t_{k}{s}", trees.data(k, s), T[L[k]], T["bark"]))
        self.P, self.I, self.R, self.S = [], [], [], []
        self.rng = np.random.default_rng(77)

    def add(self, kind, x, y, z=0.0, scale=(.8, 1.2), lean=.05, rot=None):
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float); n = len(x)
        if not n: return
        r = self.rng; kinds = kind if isinstance(kind, (list, tuple)) else [kind]
        self.P.append(np.c_[x, y, np.broadcast_to(z, (n,))]); pool = np.concatenate([self.idx[k] for k in kinds]); self.I.append(r.choice(pool, n))
        self.R.append(np.c_[r.normal(0, lean, n), r.normal(0, lean, n), r.uniform(0, 2 * math.pi, n) if rot is None else np.broadcast_to(rot, (n,)) + r.integers(0, 2, n) * math.pi])
        s = scale if isinstance(scale, np.ndarray) else r.uniform(*scale, n); self.S.append(np.c_[s * r.uniform(.9, 1.1, n), s * r.uniform(.9, 1.1, n), s * r.uniform(.88, 1.12, n)])

    def clear_lamps(self, S, p, sc, idx):
        """Lamps stand in gaps between crowns, as on a real street. Leaves a metre from a lamp are a hundred times brighter than the road and blink at low samples."""
        from scipy.spatial import cKDTree
        rad, top = np.zeros(len(self.src)), np.zeros(len(self.src))
        for k in ("banyan", "wood", "tier", "oval"):
            for i in self.idx[k]: v = np.empty(len(self.src[i].data.vertices) * 3, np.float32); self.src[i].data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); rad[i] = np.percentile(np.hypot(v[:, 0], v[:, 1]), 97); top[i] = v[:, 2].max()
        r, h = rad[idx] * sc[:, :2].max(1), top[idx] * sc[:, 2]; T_ = np.flatnonzero(r > 0); kd = cKDTree(p[T_, :2]); moved = np.zeros(len(p), bool); drop = np.zeros(len(p), bool)
        for x, y, a, z, kind in S.lamps:
            if kind not in ("street", "path") or math.hypot(x, y) > 2600: continue
            rch, clear = (2.35, 2.8) if kind == "street" else (.45, 1.5); d, t = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); c = np.array([x, y]) + d * rch
            for i in T_[kd.query_ball_point(c, 11.0)]:
                q = p[i, :2] - c; D = r[i] + clear
                if h[i] < z - 4.5 or q @ q > D * D: continue
                n, u = q @ d, q @ t; p[i, :2] = c + d * n + t * (1 if u >= 0 else -1) * math.sqrt(max(D * D - n * n, 0)); moved[i] = True
        for i, j in cKDTree(p[T_, :2]).query_pairs(3.0):                         # pushed into a neighbour: one of the two goes
            i, j = T_[i], T_[j]
            if (moved[i] or moved[j]) and not (drop[i] or drop[j]): drop[i if moved[i] else j] = True
        print("trees moved clear of lamps", moved.sum(), "dropped", drop.sum()); return drop

    def done(self, S):
        p = np.concatenate(self.P); keep = ~self.clear_lamps(S, p, np.concatenate(self.S), np.concatenate(self.I)); near = np.abs(p[:, :2]).max(1) < 760; q = p[near, :2]; ok = np.ones(len(q), bool)
        for nm, R in S.roads.items():                                       # rows of trees run past junctions: nothing may stand on the crossing road
            h = S.half.get(nm, dict(gate=7.2, loop=6.6, arrival=6.1, pthc=0).get(nm, 1.1 if nm.startswith("pth") else 0)) + .25
            if h < 1: continue
            for a, c in zip(R.p[:-1], R.p[1:]): d = c - a; L2 = d @ d; t = np.clip((q - a) @ d / L2, 0, 1); ok &= ((q - a - t[:, None] * d) ** 2).sum(1) > h * h
        r = np.hypot(q[:, 0] - S.circle[0], q[:, 1] - S.circle[1]); ok &= ~((r > 4.7) & (r < 13.9))
        for x0, x1, y0, y1 in list(bld.APRONS) + P.YARDS + detail.PARKS: ok &= ~((q[:, 0] > x0 - .5) & (q[:, 0] < x1 + .5) & (q[:, 1] > y0 - .3) & (q[:, 1] < y1 + .3))
        keep[near] &= ok; print("plants", keep.sum(), "taken off roads", (~keep).sum()); r = lambda v: np.concatenate(v)[keep]; return instances("plants", self.src, p[keep], r(self.R), r(self.S), r(self.I))


def plant(T, S, extra=None, occ=None):
    from .exterior_lake import bowl_z
    from . import exterior_terrace as terrace, exterior_garden as park
    shore = P.shore_r; F = Forest(T); rng = np.random.default_rng(5); M = Mask(S); B = S.roads["B"]; bx = P.BLVD_X
    junction = lambda y, pad=16: np.all([np.abs(y - c) > h + pad for c, h in ((P.CROSS1_Y, 9), (P.CROSS2_Y, 13), (930, 9), (1420, 9), (1980, 9))], axis=0)
    # boulevard: big umbrella trees on the west walk, younger upright ones on the east, clipped median
    y = np.arange(-560, BEND_Y, 8.6); y = y[junction(y)]; y += rng.normal(0, .9, len(y)); k = rng.random(len(y)) > .06; F.add("banyan", np.full(k.sum(), bx - 20.6) + rng.normal(0, .5, k.sum()), y[k], .12, (.86, 1.22))
    y = np.arange(-560, BEND_Y, 10.5); y = y[junction(y)]; k = rng.random(len(y)) > .10; F.add(["oval", "tier"], np.full(k.sum(), bx + 17.9) + rng.normal(0, .3, k.sum()), y[k] + rng.normal(0, .8, k.sum()), .1, (.62, 1.0))
    y = np.arange(-560, BEND_Y, 13.5); y = y[junction(y)]; k = rng.random(len(y)) > .16; F.add(["oval", "tier"], np.full(k.sum(), bx) + rng.normal(0, .3, k.sum()), y[k] + rng.normal(0, 1.2, k.sum()), .1, (.55, .85))
    for sd, kd, sc_ in ((-20.6, "banyan", (.9, 1.3)), (18.5, ["oval", "tier"], (.8, 1.15)), (-31, ["wood", "banyan"], (1.0, 1.6)), (31, ["wood", "banyan"], (1.0, 1.6))): s_ = np.arange(6, BEND_L, 9.5 if abs(sd) < 25 else 13.0); s_ = s_[rng.random(len(s_)) < (.85 if abs(sd) < 25 else .62)]; q = bend(s_, sd)[0]; F.add(kd, q[:, 0] + rng.normal(0, 1, len(s_)), q[:, 1] + rng.normal(0, 1, len(s_)), .1, sc_)
    y = np.arange(-560, 1500, 1.35); y = y[junction(y, 5)]
    for t in (-1.6, 0, 1.6): F.add(["shrub", "hedge"], np.full(len(y), bx + t) + rng.normal(0, .12, len(y)), y + rng.normal(0, .2, len(y)), .08, (.65, 1.0), rot=math.pi / 2)
    y = np.arange(-560, 1500, 1.5); y = y[junction(y, 8)]
    for t in (-17.6, 17.6): F.add("hedge", np.full(len(y), bx + t), y, .08, (.72, .95), rot=math.pi / 2)
    # cross streets
    for nm, R in S.roads.items():
        if nm[0] != "X": continue
        h = 13 if nm.startswith("X1") else 9; s = np.arange(18, R.L - 18, 9.5); s = s + rng.normal(0, 1, len(s))
        for sd in (-1, 1):
            k = rng.random(len(s)) > .12; q = R.at(s[k], sd * (h + 1.5)); w = np.abs(q[:, 0]) < 1500; F.add(["banyan", "oval"] if nm.startswith("X0") else ["tier", "oval", "banyan"], q[w, 0], q[w, 1], .1, (.65, 1.05))
    # service road saplings, loop road planting, lawns
    for nm, t, ev, kd, sc in (("I1", 7.4, 7.5, ["oval", "tier"], (.42, .66)), ("I1b", -5.6, 9.0, ["oval"], (.4, .62)), ("I2", 7.0, 9.5, ["oval", "tier"], (.6, .95)), ("I3", 7.6, 9.0, ["tier"], (.5, .8)), ("I3", -7.6, 9.0, ["tier"], (.5, .8)), ("I11", -6.4, 7.5, ["oval"], (.42, .62)), ("I11", 5.6, 8.0, ["tier", "oval"], (.5, .7))):
        R = S.roads[nm]; s = np.arange(8, R.L - 6, ev); s = s + rng.normal(0, .5, len(s)); s = s[rng.random(len(s)) > .12]; q = R.at(s, t); F.add(kd, q[:, 0], q[:, 1], .05, sc)
    for nm, t in (("I1", 8.7), ("I11", 4.6), ("I2", 6.2), ("I11", -8.2)):
        R = S.roads[nm]; s = np.arange(6, R.L - 6, 1.55); q = R.at(s, t); F.add("hedge", q[:, 0], q[:, 1], .05, (.7, .95), rot=R.dir(s))
    # pond bank: loose trees on the west side, reeds and grass along the water, planted strip on the arrival wall
    park.plant(T, S, F, M)

    a = rng.uniform(-math.pi, math.pi, 2600); cl = vnoise(np.cos(a) * 60 + 300, np.sin(a) * 60 + 300, 14, 3) > .60; a = a[cl]; r = shore(a) + rng.uniform(.1, 1.7, len(a)); F.add("grass", r * np.cos(a), r * np.sin(a), bowl_z(r, a)[0], (.7, 1.7), .12)
    # (the lawn of the bowl stays empty)
    terrace.greens(F)
    for x_, y_, kd, sc in S.garden:
        if any(a_ - 1.2 < x_ < b_ + 1.2 and c_ < y_ < d_ for a_, b_, c_, d_ in bld.APRONS): continue          # keep the docks and door paths free
        F.add(kd, [x_], [y_], .02 if kd != "banyan" else .3, (sc * .94, sc * 1.06), .03)
    wild = lambda x, y: ~park.zone(x, y)
    # a loose grove round the garden paths
    x, y = poisson(58, 134, 108, 177, 8.2, rng); g_ = np.array([q[:2] for q in S.garden]); k = (vnoise(x + 3300, y + 2100, 30, 27) > .40) & M(x, y, 2.2) & (np.hypot(x, y) > 156) & (np.min(np.hypot(x[:, None] - g_[None, :, 0], y[:, None] - g_[None, :, 1]), 1) > 5.5); F.add(["oval", "tier", "banyan"], x[k], y[k], 0, (.5, .86), .06)
    aa = np.radians(np.arange(CANOPY["a0"] + 1, CANOPY["a1"] - 1, .95)); F.add(["hedge", "shrub"], 80.3 * np.cos(aa), 80.3 * np.sin(aa), .02, (.6, .9), rot=aa + math.pi / 2)
    aa = np.radians(np.arange(CANOPY["a0"] + 2, CANOPY["a1"] - 27, .78)); aa = aa[np.sin(aa * 21) > -.93]; F.add("hedge", 109.3 * np.cos(aa), 109.3 * np.sin(aa), .02, (.85, 1.1), rot=aa + math.pi / 2); pass      # planting in front of the colonnade
    cx, cy = S.circle; a = rng.uniform(0, 6.28, 40); r = np.sqrt(rng.uniform(0, 1, 40)) * 4.2; F.add("shrub", cx + r * np.cos(a), cy + r * np.sin(a), .2, (.6, 1.1)); F.add("oval", [cx], [cy], .2, (.8, .8))
    # ---- woods on empty plots
    def wood(x0, x1, y0, y1, d, kinds, sc, thr=.0, seed=1, cell=60, edge=0.0):
        x, y = poisson(x0, x1, y0, y1, d, rng); n = vnoise(x + 4000, y + 4000, cell, seed); e = np.minimum.reduce([x - x0, x1 - x, y - y0, y1 - y]); k = (n > thr + edge * np.clip(1 - e / 70, 0, 1) ** 1.3 * (.4 + vnoise(x + 1000, y + 7000, 38, seed + 50))); q = rng.random(len(x)); k = (k | ((n > thr - .13) & (q < .16))) & (q < .95) & M(x, y, 1.5); x, y = x[k], y[k]        # ragged edge with single trees in front of it
        s = rng.uniform(*sc, len(x)) * (.66 + .62 * vnoise(x + 2500, y + 6500, 44, seed + 90)); s[rng.random(len(x)) < .07] *= 1.42; F.add(kinds, x, y, 0, s, .07)             # stands of different age, a few old giants
    wood(-900, -172, -560, -216, 6.0, ["wood", "wood", "banyan", "scrub"], (.7, 1.25), .24, 3, edge=.35)
    wood(-900, -412, -210, 96, 6.3, ["wood", "banyan", "scrub"], (.7, 1.2), .34, 4)
    wood(-900, -455, 126, 414, 6.8, ["wood", "banyan", "scrub"], (.65, 1.1), .45, 5)
    wood(-470, -186, 126, 414, 7.5, ["wood", "banyan", "scrub"], (.6, 1.05), .50, 6)
    wood(-560, -166, 446, 468, 6.0, ["wood", "banyan"], (.8, 1.2), .15, 7)
    wood(-900, -425, 446, 920, 6.6, ["wood", "banyan", "scrub"], (.7, 1.2), .36, 8, edge=.55)
    wood(-118, -20, 192, 414, 6.0, ["wood", "banyan", "oval"], (.6, 1.1), .30, 9)
    wood(-118, 150, -330, -218, 6.2, ["wood", "banyan", "oval"], (.55, 1.05), .42, 10)
    wood(-118, 700, 446, 462, 6.5, ["wood", "oval"], (.7, 1.1), .3, 11); wood(-118, 700, 652, 915, 6.6, ["wood", "banyan", "scrub"], (.7, 1.25), .34, 12, 90, edge=.55)
    wood(604, 1500, -560, 415, 7.4, ["wood", "banyan", "scrub"], (.8, 1.3), .40, 13, 110, edge=.4); wood(236, 262, 190, 414, 7, ["oval"], (.5, .8), .3, 14)
    # reservoir margins: willows leaning over, reeds standing in the shallows, bare gaps between
    for q, nt, ng in ((closed_spline(LAKE), 420, 5200), (closed_spline(FAR_LAKE), 340, 0)):
        c_ = q.mean(0); m = len(q)
        def along(n): s = rng.random(n) * m; i = s.astype(int); t = (s - i)[:, None]; p = q[i] * (1 - t) + q[(i + 1) % m] * t; e = p - c_; return p, e / np.linalg.norm(e, axis=1, keepdims=True)
        p, e = along(nt); p = p + e * (3.5 + 11 * rng.random(nt) ** 1.4)[:, None]; k = (vnoise(p[:, 0] + 6000, p[:, 1] + 6000, 42, 71) > .47) & (p[:, 1] > 136); F.add(["wood", "banyan", "scrub"], p[k, 0], p[k, 1], .8, (.5, 1.1), .10)
        if ng: p, e = along(ng); w = rng.normal(.2, 1.3, ng); p = p + e * w[:, None]; k = vnoise(p[:, 0] + 2000, p[:, 1] + 2000, 19, 73) > .50; F.add("grass", p[k, 0], p[k, 1], .05 + .35 * np.clip(w[k], 0, 2), (1.3, 2.9), .12)
    # scrub and grass between the trees, near plots only
    x, y = poisson(-640, 150, -330, 415, 3.4, rng); k = (vnoise(x + 900, y + 900, 26, 21) > .54) & wild(x, y) & M(x, y, .5); F.add(["scrub", "shrub", "shrub"], x[k], y[k], 0, (.5, 1.15), .1)
    x, y = poisson(-360, 170, -230, 415, 2.1, rng); k = (vnoise(x + 700, y + 700, 18, 31) > .52) & wild(x, y) & M(x, y, .2); F.add("grass", x[k], y[k], 0, (.6, 1.6), .15)
    # far country: belts and copses
    n = 150000; r = 900 + 6800 * rng.random(n) ** .75; a = rng.uniform(-1.05, 1.05, n) + math.radians(-6); x, y = 100 + r * np.sin(a), -600 + r * np.cos(a); k = (y > 660) | (np.abs(x) > 900); x, y, r = x[k], y[k], r[k]
    belt = np.maximum(vnoise(x + 9000, y + 9000, 420, 41, 4), vnoise(x * .35 + 20000, y * 1.6 + 9000, 300, 43, 3) * .97); k = (belt > .605) & M(x, y, 3) & ~city_mask(x, y) & ~((y > BEND_Y - 60) & (bend_dist(x, y) < 27)); k &= rng.random(len(k)) < .55; k &= ~occ(x, y) if occ is not None else True; F.add(["wood", "banyan", "scrub"], x[k], y[k], 0, (1.0, 1.9), .05)
    if extra is not None and len(extra): F.add(["wood", "banyan", "scrub", "wood"], extra[:, 0], extra[:, 1], 0, (.55, 1.25), .08)
    return F.done(S)


# ------------------------------------------------------------------------------------------------- city
CELL = (190.0, 128.0)


def city_kind(ix, iy):
    """Land use per city cell: 0 open, 1 industry, 2 town, 3 towers."""
    x, y = ix * CELL[0], iy * CELL[1]; n = vnoise(x + 30000, y + 30000, 900, 61, 3); m = vnoise(x + 50000, y + 9000, 520, 67, 2); d = np.hypot(x, y)
    k = np.zeros(np.shape(x), int); near = (d < 2600); k = np.where(n > np.where(near, .43, .485), 1, k); k = np.where((n > .47) & (m > .52) & (d > 2000), 2, k); k = np.where((n > .60) & (m > .60) & (d > 3000), 3, k); return k


def city_mask(x, y): return city_kind(np.floor(x / CELL[0]), np.floor(y / CELL[1])) > 0


def city_mats(T):
    """Town walls: a window grid with a few lit rooms, whole lit floors, a stairwell that glows from bottom to top, shops on the street. Every house draws its own numbers."""
    m, g, done = material("citywall")
    u, v, _ = g.xyz(g.uv()); r = g.rnd(); R = lambda k: g.frac(g.mul(r, k))
    fl, bay = g.floor(g.div(v, 3.4)), g.floor(g.div(u, 3.2)); fu, fv = g.frac(g.div(u, 3.2)), g.frac(g.div(v, 3.4))
    strip = g.gt(R(29.3), .62); x0, x1 = g.fmix(strip, .20, .03), g.fmix(strip, .80, .97)                                       # punched windows or window bands
    win = g.mul(g.mul(g.gt(fu, x0), g.lt(fu, x1)), g.mul(g.gt(fv, .34), g.lt(fv, .78)))
    rn = g.white(g.vec(bay, fl, g.mul(r, 97.0))); busy = g.pow(R(13.7), 1.8); lit = g.lt(rn, g.mul(busy, .42)); row = g.lt(g.white(g.vec(3.0, fl, g.mul(r, 41.0))), g.mul(g.gt(R(3.1), .55), .16)); lit = g.max(lit, row)
    col = g.ramp(R(5.13), [(0, (.40, .39, .37)), (.2, (.55, .54, .51)), (.38, (.30, .30, .31)), (.5, (.46, .39, .32)), (.63, (.66, .65, .62)), (.80, (.20, .21, .23)), (.90, (.38, .27, .22))], "CONSTANT")
    n = g.noise(g.vec(g.mul(u, .12), g.mul(v, .3), g.mul(r, 9)), 1, 4); col = g.vscale(col, g.remap(n, .3, .7, .74, 1.08))
    tint = g.ramp(g.frac(g.mul(rn, 31.7)), [(0, (1, .95, .86)), (.34, (.86, .95, 1.0)), (.52, (1, .80, .54)), (.76, (1, .60, .28))], "CONSTANT")
    glow = g.mul(g.mul(win, lit), g.fmix(g.pow(g.frac(g.mul(rn, 7.7)), 2.4), .10, 1.7))
    st = g.mul(g.mul(g.lt(g.abs(g.sub(g.m("FLOORED_MODULO", bay, 9.0), g.floor(g.mul(R(17.9), 9.0)))), .5), g.gt(R(8.3), .58)), g.mul(g.mul(g.gt(fu, .30), g.lt(fu, .70)), g.gt(g.abs(g.sub(fv, .92)), .12)))       # stairwell
    shop = g.mul(g.mul(g.lt(fl, .5), g.gt(R(23.7), .42)), g.mul(g.gt(g.white(g.vec(g.floor(g.div(u, 6.4)), 5.0, g.mul(r, 61.0))), .38), g.mul(g.gt(fv, .14), g.lt(fv, .86))))
    sc = g.ramp(g.white(g.vec(g.floor(g.div(u, 6.4)), 9.0, g.mul(r, 37.0))), [(0, (1, .90, .74)), (.45, (.90, .97, 1.0)), (.66, (1, .62, .26)), (.80, (1, .16, .08)), (.88, (.12, .85, .45)), (.94, (.16, .42, 1.0))], "CONSTANT")
    vis = g.max(g.lp("Is Camera Ray"), g.lp("Is Glossy Ray")); em = g.v("ADD", g.vscale(tint, glow), g.v("ADD", g.vscale((1, .93, .80), g.mul(st, .85)), g.vscale(sc, g.mul(shop, 1.5))))
    T["citywall"] = done(g.sadd(g.principled(g.mix(g.mul(win, .85), col, (.05, .056, .065)), g.fmix(win, .6, .15)), g.emission(em, vis)))
    m, g, done = material("cityroof"); r = g.rnd(); c = g.ramp(g.frac(g.mul(r, 3.71)), [(0, (.42, .41, .39)), (.3, (.52, .51, .48)), (.5, (.32, .34, .35)), (.62, (.20, .31, .28)), (.7, (.40, .19, .13)), (.78, (.60, .59, .57))], "CONSTANT"); T["cityroof"] = done(g.principled(g.vscale(c, g.remap(g.noise(g.obj(), .12, 4), .3, .7, .75, 1.12)), .8))


# main roads of the plain: they cross it at an angle and bend, none runs level with the horizon. points, lamp pitch, amber, mean gap between cars
FAR_ROADS = [([(1460, 640), (1640, 1500), (1980, 2700), (2160, 4100), (2900, 6200)], 34, False, 24), ([(-1900, 760), (-2150, 1900), (-2050, 3000), (-2600, 4700)], 38, False, 28), ([(2700, 1300), (3250, 2700), (3500, 4600)], 40, True, 34),
             ([(-6200, 2500), (-4300, 2950), (-2900, 3500), (-1500, 3650), (-500, 4300)], 36, True, 24), ([(640, 2000), (1250, 2350), (2050, 2500), (3300, 3250)], 34, True, 30), ([(-3400, 5900), (-1500, 5300), (300, 5700)], 44, False, 40)]


def far_road(pts, step):
    """Points every `step` metres along a smooth curve through pts, with the direction of travel."""
    from scipy.interpolate import CubicSpline
    q = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; c = CubicSpline(d, q); u = np.linspace(0, d[-1], 400); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c(u), axis=0), axis=1))]
    s = np.interp(step if hasattr(step, "__len__") else np.arange(0, L[-1], step), L, u); e = c(s, 1); return c(s), e / np.linalg.norm(e, axis=1, keepdims=True), L[-1]


def city(T):
    """Instanced buildings on a loose street grid out to the haze. The light is in the houses and along the streets; between the quarters it stays dark."""
    city_mats(T); rng = np.random.default_rng(9); src = []; dims = []
    def bld(w, d, h, seed, kind):
        r = np.random.default_rng(seed); b = Build()
        def vol(x0, x1, y0, y1, z0, z1):
            for (p, q) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                L = math.hypot(q[0] - p[0], q[1] - p[1]); o = r.integers(0, 50) * 3.2; b.quads([[(*p, z0), (*q, z0), (*q, z1), (*p, z1)]], T["citywall"], np.array([[(o, z0), (o + L, z0), (o + L, z1), (o, z1)]]))
            b.quads([[(x0, y0, z1 - .9), (x1, y0, z1 - .9), (x1, y1, z1 - .9), (x0, y1, z1 - .9)]], T["cityroof"])
            for a, c in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))): b.quads([[(*c, z1 - .9), (*a, z1 - .9), (*a, z1), (*c, z1)]], T["cityroof"])
        if kind == 3: vol(-w / 2, w / 2, -d / 2, d / 2, 0, h * .30); vol(-w * .36, w * .36, -d * .38, d * .38, h * .30 - .9, h); vol(-w * .16, w * .16, -d * .2, d * .2, h - .9, h + 5)       # podium, shaft, plant room
        else: vol(-w / 2, w / 2, -d / 2, d / 2, 0, h)
        if kind == 2 and r.random() < .6: k = r.uniform(.35, .65); vol(-w / 2, -w / 2 + w * k, -d / 2, d / 2, h - .9, h + r.uniform(3, 7))                                              # one more storey on half the roof
        if kind == 1:
            for _ in range(int(r.integers(2, 6))): a, c = r.uniform(-w * .4, w * .3), r.uniform(-d * .4, d * .3); l, e = r.uniform(5, w * .3), r.uniform(4, d * .25); b.box(a, a + l, c, c + e, h - .9, h + r.uniform(1.5, 5), T["cityroof"], .1)
            for _ in range(int(r.integers(1, 5))): c = r.uniform(-d * .45, d * .45); b.cyls([[-w * .45, c, h + .8]], [[r.uniform(0, w * .45), c, h + .8]], r.uniform(.4, .9), T["galv"], 8)
            if r.random() < .5: a = r.uniform(-w * .4, w * .4); [b.cyls([[a + q * 2.4, d * .3, h - 1]], [[a + q * 2.4, d * .3, h + 7]], .6, T["galv"], 8) for q in range(3)]
        elif kind == 2:
            for _ in range(int(r.integers(1, 4))): a, c = r.uniform(-w * .35, w * .2), r.uniform(-d * .35, d * .2); b.box(a, a + 4, c, c + 3.5, h - .9, h + 2.4, T["cityroof"], .05)
            for _ in range(int(r.integers(2, 6))): a, c = r.uniform(-w * .4, w * .4), r.uniform(-d * .4, d * .4); b.cyls([[a, c, h - .4]], [[a, c, h + 1.5]], .7, T["tank"], 10)
        return b.object(f"c_{kind}_{seed}")
    ind = [(150, 78, 22), (118, 64, 18), (90, 52, 26), (64, 46, 15), (140, 40, 14), (72, 72, 31), (52, 30, 20), (104, 84, 12)]; town = [(9, 13, 11), (14, 14, 15), (22, 12, 18), (10, 18, 9), (32, 14, 21), (7, 14, 13), (18, 18, 28)]; tow = [(38, 30, 52), (46, 28, 66), (34, 30, 41), (56, 30, 48)]
    for k, L in ((1, ind), (2, town), (3, tow)):
        for i, (w, d, h) in enumerate(L): src.append(bld(w, d, h, 100 * k + i, k)); dims.append((k, w, d))
    I = {1: list(range(8)), 2: list(range(8, 15)), 3: list(range(15, 19))}
    roads = [far_road(q, 60.0)[0] for q, *_ in FAR_ROADS]; allr = np.concatenate(roads); clear = lambda x, y, w: math.sqrt(((allr[:, 0] - x) ** 2 + (allr[:, 1] - y) ** 2).min()) > w and not (y > BEND_Y - 60 and float(bend_dist(x, y)) < w)
    pos, rot, idx, sc, L, signs = [], [], [], [], [], []
    def house(x, y, i, a, s, w=26.0):
        if clear(x, y, w): pos.append((x, y, 0)); idx.append(i); rot.append(a); sc.append(s)
    ix, iy = np.meshgrid(np.arange(-46, 46), np.arange(-4, 62)); ix, iy = ix.ravel(), iy.ravel(); K = city_kind(ix, iy)
    for i, j, k in zip(ix, iy, K):
        x0, y0 = i * CELL[0], j * CELL[1]; cx, cy = x0 + CELL[0] / 2, y0 + CELL[1] / 2; d = math.hypot(cx - 100, cy + 600); bd = float(bend_dist(cx, cy)) if cy > BEND_Y - 200 else 1e9
        if abs(math.atan2(cx - 100, cy + 600) + .17) > .92 or d > 9500: continue
        if -930 < cx < 1100 and cy < 1000: continue
        if cx < -800 and cy < 4500 and rng.random() < (.97 if cy < 2600 else .8): continue                      # farmland
        if 440 < cx < 760 and 1080 < cy < 1300: continue                                                      # the campus itself
        if -260 < cx < 0 and cy < BEND_Y: continue                                                       # boulevard corridor
        if any(in_poly(np.array([cx]), np.array([cy]), q.mean(0) + (q - q.mean(0)) * 1.5)[0] for q in (LAKE, FAR_LAKE)): continue
        if bd < 620: k = 2 if k < 2 and rng.random() < np.interp(cy, [2400, 3300], [.35, .95]) else k                    # the town the boulevard runs into
        if bd < 420 and cy > 3300 and rng.random() < .45: k = 3
        a = .30 * (vnoise(np.array([x0 + 7000.]), np.array([y0 + 7000.]), 1700, 71, 1)[0] - .5)
        if k == 0:
            if rng.random() < .10: house(cx + rng.uniform(-60, 60), cy + rng.uniform(-40, 40), rng.choice(I[2]), a, 1); L.append((cx + 8, cy, 5.5, 1))
            continue
        if k == 1:
            for sx, sy in ((-.25, 0), (.25, 0)) if rng.random() < .55 else ((0, 0),): house(cx + sx * CELL[0] + rng.uniform(-6, 6), cy + sy * CELL[1] + rng.uniform(-8, 8), rng.choice(I[1] if sx == 0 else [2, 3, 5, 6]), a + (0 if rng.random() < .8 else math.pi / 2), rng.uniform(.82, 1.12), 70)
        else:
            for sx in np.arange(-.44, .45, .098 if k == 2 else .30):
                for sy in (-.34, -.12, .12, .34) if k == 2 else (-.25, .25):
                    if rng.random() < (.80 if k == 2 else .62): house(cx + sx * CELL[0] + rng.uniform(-2, 2), cy + sy * CELL[1] + rng.uniform(-3, 3), rng.choice(I[k] if k == 2 or rng.random() < .75 else I[2]), a + rng.choice([0, math.pi / 2], p=[.85, .15]), rng.uniform(.85, 1.2), 26 if k == 2 else 44)
        on = rng.random(); amb = rng.random() < .5                                          # a street is lit from end to end by one kind of lamp, or it is dark
        if on < (.50 if k == 1 else .78): L += [(x0 + t + rng.uniform(-2, 2), y0 + 2, 7, 5 if amb else 0) for t in np.arange(0, CELL[0], 36) if rng.random() < .86]
        if rng.random() < (.42 if k == 1 else .70): L += [(x0 + 2, y0 + t + rng.uniform(-2, 2), 7, 5 if amb else 0) for t in np.arange(0, CELL[1], 36) if rng.random() < .86]
        for _ in range(rng.poisson(1.1 if k == 1 else 1.3)): L.append((x0 + rng.uniform(5, CELL[0] - 5), y0 + rng.uniform(5, CELL[1] - 5), rng.uniform(3, 14), 2))
        if rng.random() < .010: L += [(cx + a, cy + b, 22, 4) for a in (-30, 0, 30) for b in (-22, 22)]                                              # floodlit pitch
        if k > 1 and rng.random() < .40: signs.append((x0 + rng.uniform(5, CELL[0] - 5), y0 + rng.uniform(5, 40), rng.uniform(7, 24)))
    pos = np.array(pos); print("city buildings", len(pos), "lights", len(L))
    instances("city", src, pos, np.c_[0 * pos[:, 0], 0 * pos[:, 0], rot], np.array(sc), np.array(idx))
    # lamps along the main roads
    for q, step, amb, _ in FAR_ROADS:
        p, e, _ = far_road(q, step); n_ = np.c_[e[:, 1], -e[:, 0]]; L += [(*(a + s_ * 9 * b), 11, 6 if amb else 3) for a, b in zip(p, n_) for s_ in (-1, 1) if rng.random() < .9]
    s = np.arange(18, BEND_L, 31.0); keep = rng.random(len(s)) < np.interp(s, [1100, 2300], [1.0, .25])                            # the boulevard goes in among the houses
    for sd in (-17.2, 17.2): L += [(*q, 10, 3) for q in bend(s[keep], sd)[0]]
    L = np.array(L); wet = np.zeros(len(L), bool)
    for q in (closed_spline(LAKE), closed_spline(FAR_LAKE)): c_ = q.mean(0); wet |= in_poly(L[:, 0], L[:, 1], c_ + (q - c_) * 1.10)
    L = L[~wet]; r = np.hypot(L[:, 0] - 100, L[:, 1] + 600); n = len(L); rng = np.random.default_rng(4); kd = L[:, 3]
    lum = rng.lognormal(0, np.where((kd == 3) | (kd == 6), .22, np.where((kd == 0) | (kd == 5), .40, 1.15))) * np.select([kd == 0, kd == 5, kd == 2, kd == 4], [.30, .30, .26, 3.0], .85); warm = np.select([(kd == 5) | (kd == 6), (kd == 0) | (kd == 3) | (kd == 4)], [True, False], rng.random(n) < .6)
    sparkle("city_lights", L[:, :3], 11.0 * lum, np.where(warm[:, None], (1.0, .54, .22), (1.0, .94, .86)))
    if signs: c = np.array([(1, .10, .06), (.10, .80, .40), (.18, .45, 1.0), (1, .85, .60), (1, .35, .08)]); sparkle("city_signs", np.array(signs), 9.0 * rng.lognormal(0, .7, len(signs)), c[rng.choice(5, len(signs), p=[.30, .14, .16, .26, .14])], k=.0005)
    # soft pools on the ground under them
    m, g, done = material("citypool"); u, v, _ = g.xyz(g.uv()); q = g.sat(g.one(g.m("SQRT", g.add(g.mul(u, u), g.mul(v, v))))); c = g.mix(g.attr("warm", True), (1.0, .94, .86), (1.0, .54, .22))
    done(g.sadd(g.transparent(), g.emission(c, g.mul(g.mul(g.pow(q, 2.0), g.attr("lum", True)), g.mul(.42, g.lp("Is Camera Ray"))))))
    b = Build(); a = np.linspace(0, 2 * math.pi, 17)[:-1]; b.add(np.c_[np.cos(a) * 17, np.sin(a) * 17, 0 * a], np.tile([0, 0, 1.], (16, 1)), np.arange(16), [16], m, np.c_[np.cos(a), np.sin(a)]); s = b.object("poolsrc"); s.visible_shadow = False
    k = (kd != 1) & (kd != 2) & (r < 6000); instances("city_pools", s, np.c_[L[k, :2], np.full(k.sum(), .12)], attrs=dict(lum=lum[k], warm=warm[k].astype(float)))


# -------------------------------------------------------------------------------------------------- lamps
def lamp_posts(T, S):
    b = Build(); h = 10.0
    b.cyls([[0, 0, 0]], [[0, 0, h - .4]], .11, T["grey"], 12, r1=.065); b.boxes([[0, 0, .12]], [[.42, .42, .24]], T["concrete"], .03); b.tube([(0, 0, h - .5), (0, 0, h), (2.2, 0, h + .12)], .045, T["grey"], 8, .5); b.boxes([[2.35, 0, h + .10]], [[.78, .30, .10]], T["grey"], .03)
    b.quads([[(2.05, -.12, h + .045), (2.05, .12, h + .045), (2.68, .12, h + .045), (2.68, -.12, h + .045)]], T["led"]); b.boxes([[2.36, 0, h + .03]], [[.66, .26, .05]], T["ledrim"], .012); s1 = b.object("p_street")
    def post(h, name):
        b = Build(); b.cyls([[0, 0, 0]], [[0, 0, h]], .07, T["grey"], 10, r1=.045); b.boxes([[.42, 0, h + .02]], [[.62, .24, .07]], T["grey"], .02); b.boxes([[.44, 0, h - .03]], [[.50, .20, .045]], T["ledrim"], .012); b.quads([[(.22, -.09, h - .056), (.22, .09, h - .056), (.68, .09, h - .056), (.68, -.09, h - .056)]], T["led"]); return b.object(name)
    s2 = post(7.0, "p_path")
    b = Build(); b.cyls([[0, 0, 0]], [[0, 0, .78]], .055, T["grey"], 12); b.cyls([[0, 0, .78]], [[0, 0, .88]], .05, T["ledrim"], 12, False); b.cyls([[0, 0, .88]], [[0, 0, .92]], .075, T["grey"], 12); s3 = b.object("p_bollard")
    L = [q for q in S.lamps]; p = np.array([(q[0], q[1], q[3] if q[4] == "bollard" else 0) for q in L]); a = np.array([q[2] for q in L]); kd = np.array([dict(street=0, path=1, bollard=2, park=3)[q[4]] for q in L])
    k = np.hypot(p[:, 0], p[:, 1]) < 3200; s4 = post(4.6, "p_park"); instances("lamps", [s1, s2, s3, s4], p[k], np.c_[0 * a, 0 * a, a][k], None, kd[k])


def light_data(name, power, color, angle=152, blend=.9, size=.16):
    l = bpy.data.lights.new(name, "SPOT"); l.energy = power; l.color = color; l.spot_size = math.radians(angle); l.spot_blend = blend; l.shadow_soft_size = size; return l


BOLL = 3.0                                                                                   # the low path lamps throw their light sideways through a lens; a soft cone from above draws the same pool, 4 to 5 m across
NEUTRAL, NEUTRAL2, WARM, PATH = (1.0, .950, .875), (1.0, .925, .825), (1.0, .60, .29), (1.0, .84, .64)               # campus and roofs: one kind of lamp, about 4500 K, a batch of slightly older ones; amber only far away


def field_blocked(S):
    """Raster of everything the farmland must keep clear of. Returns f(x, y) -> bool."""
    M = Mask(S); xs, ys = np.arange(-5480, 2300, 9.0), np.arange(-960, 4900, 9.0); X, Y = np.meshgrid(xs, ys, indexing="ij"); ok = M(X.ravel(), Y.ravel(), 9.0); ok = ok.reshape(X.shape) & ~((X > -930) & (X < 0) & (Y < 960)) & ((X < -640 - .02 * np.abs(Y)) | ((X > 596) & (Y > 436) & (Y < 2300) & ~((X > 0) & (X < 790) & (Y > 1070))))
    ok &= ~city_mask(X, Y) | (X < 0)
    ang = np.degrees(np.arctan2(X - 100, Y + 640)); ok &= (ang > -58) & (ang < 40)
    def f(x, y):
        i, j = int((x + 5480) / 9.0), int((y + 960) / 9.0); return not (0 <= i < len(xs) and 0 <= j < len(ys) and ok[i, j])
    return f


def lights(T, S, panels, roof_lamps, wall_lamps, scale=1.0, far=(), farm=()):
    """Real light for everything within reach of the lens. Shared data, one object per lamp."""
    col = bpy.data.collections.new("rig"); bpy.context.scene.collection.children.link(col); rng = np.random.default_rng(3); n = 0
    D = {k: [light_data(f"{k}{i}", v * f * scale, (NEUTRAL, NEUTRAL2, WARM, PATH)[i], **kw) for i, f in enumerate((1.0, .82, .95, 1.0))] for k, v, kw in (("street", 6800, {}), ("path", 2300, {}), ("bollard", 640, dict(angle=112, blend=1.0, size=.12)), ("terrace", 340, dict(angle=112, blend=1.0, size=.12)), ("park", 760, dict(angle=140, blend=1.0, size=.14)), ("wall", 700, dict(angle=164, blend=1.0, size=.35)), ("gate", 620, dict(angle=160, blend=1.0, size=.5)), ("door", 170, dict(angle=170, blend=1.0, size=.08)), ("sign", 520, dict(angle=150, blend=1.0, size=.25)), ("flood", 2100, dict(angle=156, blend=1.0, size=.45)), ("post", 760, dict(angle=164, blend=1.0, size=.35)), ("work", 260, dict(angle=165, size=.4)), ("hatch", 2000, dict(angle=160, blend=1.0, size=.07)), ("tower", 9000, dict(angle=150, size=.5)), ("up", 1500, dict(angle=110, size=.3)), ("crane", 20000, dict(angle=46, size=.6)), ("rack", 330, dict(angle=164, blend=1.0, size=.35)), ("seat", 24, dict(angle=168, size=.05)), ("tree", 520, dict(angle=84, size=.08)), ("plant", 70, dict(angle=120, size=.05)))}
    def put(data, loc, rot=(0, 0, 0)):
        nonlocal n
        o = bpy.data.objects.new(data.name, data); o.location = loc; o.rotation_euler = rot; col.objects.link(o); n += 1; return o
    for x, y, a, h, kind in S.lamps:
        if math.hypot(x - 60, y - 60) > 1150 or y < -420: continue
        if kind == "bollard": put(D[kind][3], (x, y, h + BOLL)); continue
        rch = 2.35 if kind == "street" else .45; i = 0 if rng.random() < .55 else 1
        put(D[kind][i], (x + rch * math.cos(a), y + rch * math.sin(a), h - .10))
    for x, y, z, nx, ny, kind in roof_lamps + wall_lamps:
        i = 2 if rng.random() < (1.1 if kind == "hatch" else .95 if kind in ("seat", "plant") else 0) else int(rng.integers(0, 2)); tilt = .5 if kind == "flood" else .0
        if kind == "wall": x, y = x + .4 * nx, y + .4 * ny                           # a hand further off the wall: a soft scallop instead of a burnt dot
        if kind == "bollard": z += 1.65; i = 3; kind = "terrace"
        put(D[kind][i], (x, y, z), (math.pi, 0, 0) if kind in ("up", "crane", "tree", "plant", "sign") else (0, 0, 0) if not tilt else (tilt * -ny * 1.2, tilt * nx * 1.2, 0))
    for k, p in enumerate(panels):
        l = bpy.data.lights.new(f"panel{k}", "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = p["size"]; l.energy = p["power"] * scale; l.color = p["color"]; o = bpy.data.objects.new(l.name, l); o.location = p["loc"]; o.rotation_euler = (p.get("tilt", 0), 0, p.get("rotz", 0)); o.visible_camera = False; o.visible_glossy = False; col.objects.link(o); n += 1
    near = [q for q in S.lamps if math.hypot(q[0], q[1]) < 3200]; I0 = dict(street=1.5, path=.55, bollard=.10, park=.40); hd = lambda q: (q[0] + 2.35 * math.cos(q[2]), q[1] + 2.35 * math.sin(q[2]), q[3] - .02) if q[4] == "street" else (q[0], q[1], q[3] + (.85 if q[4] == "bollard" else -.02))
    r3 = np.random.default_rng(12); sparkle("lamp_dots", [hd(q) for q in near], [I0[q[4]] * r3.lognormal(0, .42) * (.55 if math.hypot(q[0], q[1]) > 700 else 1.0) for q in near], [(1.0, .74, .42) if math.hypot(q[0], q[1]) > 1100 and (int(q[0]) * 7 + int(q[1]) * 13) % 3 == 0 else NEUTRAL for q in near])
    rl = [q for q in roof_lamps + wall_lamps if q[5] in ("post", "flood", "wall", "tower", "hatch")]; J0 = dict(post=.42, hatch=.42, flood=.95, wall=.26, tower=5.0); sparkle("plant_dots", [(q[0] + q[3] * .12, q[1] + q[4] * .12, q[2] + .10) for q in rl], [J0[q[5]] for q in rl], (1.0, .92, .80), fade=(26.0, 62.0))                         # from close above, a lamp is a dark housing over its pool of light
    if len(far): sparkle("far_roof_dots", [(q[0], q[1], q[2] + .1) for q in far], [dict(J0, rack=.10).get(q[5], .3) for q in far], (1.0, .92, .80))
    if len(farm): F_ = np.array(farm, float); r2 = np.random.default_rng(8); w_ = r2.random(len(F_)) < .5; F_ = F_[r2.random(len(F_)) < .45]; w_ = w_[: len(F_)]; sparkle("farm_dots", F_, 2.6 * r2.lognormal(0, .7, len(F_)), np.where(w_[:, None], (1.0, .50, .18), (.90, .96, 1.0)))
    print("lights", n)


# -------------------------------------------------------------------------------------------------- vehicles
def car(T, kind, paint, name):
    """Lofted body, glazing, wheels, lamps. Nose along +x, wheels on z 0."""
    b = Build()
    if kind == "sedan": X = [-2.28, -2.22, -1.95, -1.30, -.55, .55, 1.25, 1.95, 2.24, 2.30]; Z = [.62, .88, .97, 1.00, 1.01, .99, .93, .80, .66, .50]; W = [.74, .82, .88, .90, .91, .91, .90, .86, .76, .66]; gx, gz, gw = [-1.72, -1.02, -.35, .35, 1.18], [1.00, 1.36, 1.44, 1.42, .97], [.80, .66, .63, .64, .80]
    elif kind == "suv": X = [-2.26, -2.22, -2.0, -1.3, -.5, .5, 1.2, 1.95, 2.24, 2.28]; Z = [.72, 1.00, 1.08, 1.10, 1.10, 1.09, 1.05, .95, .80, .58]; W = [.80, .88, .92, .93, .94, .94, .93, .90, .80, .70]; gx, gz, gw = [-2.12, -1.75, -.7, .25, 1.10], [1.08, 1.60, 1.70, 1.66, 1.09], [.84, .72, .70, .70, .84]
    else: X = [-2.45, -2.43, -2.2, -1.3, -.4, .6, 1.5, 2.1, 2.40, 2.45]; Z = [.8, 1.12, 1.16, 1.18, 1.18, 1.18, 1.14, 1.02, .85, .6]; W = [.84, .91, .93, .94, .94, .94, .93, .91, .84, .76]; gx, gz, gw = [-2.40, -2.28, -.6, .75, 1.85], [1.16, 1.88, 1.96, 1.90, 1.12], [.88, .82, .80, .79, .84]
    # body: rounded sections lofted along x
    sec = lambda x, z, w, z0=.24: [(x, -w, z0 + .05), (x, -w * 1.0, z0 + .30), (x, -w * .985, z - .16), (x, -w * .90, z - .03), (x, -w * .55, z), (x, w * .55, z), (x, w * .90, z - .03), (x, w * .985, z - .16), (x, w, z0 + .30), (x, w, z0 + .05)]
    G_ = np.array([sec(x, z, w) for x, z, w in zip(X, Z, W)]); b.grid(G_[..., 0], G_[..., 1], G_[..., 2], T[paint])
    for i, f in ((0, 1), (-1, -1)): q = G_[i]; b.add(q, np.tile([-f, 0, 0.], (10, 1)), np.arange(10)[::f][::-1], [10], T[paint])
    s2 = lambda x, z, w, zb: [(x, -w * 1.08, zb), (x, -w, z - .10), (x, -w * .82, z), (x, w * .82, z), (x, w, z - .10), (x, w * 1.08, zb)]
    zb = [np.interp(x, X, Z) - .05 for x in gx]; q = np.array([s2(x, max(z, zz + .01), w, zz) for x, z, w, zz in zip(gx, gz, gw, zb)]); b.grid(q[..., 0], q[..., 1], q[..., 2], T["carglass"])
    r = q[1:4, 2:4] + [0, 0, .012]; b.grid(r[..., 0], r[..., 1] * 1.02, r[..., 2], T[paint])
    for x in (-1.38, 1.38):
        for y in (-.80, .80): b.cyls([[x, y - .11, .32]], [[x, y + .11, .32]], .32, T["black"], 16); b.cyls([[x, y - .118, .32]], [[x, y + .118, .32]], .19, T["galv"], 10)
    xf, xr = X[-1], X[0]; zf, zr = Z[-1] + .13, Z[0] + .16
    for y in (-.56, .56):
        b.quads([[(xf + .012, y - .20, zf - .09), (xf + .012, y + .20, zf - .09), (xf - .02, y + .20, zf + .07), (xf - .02, y - .20, zf + .07)]], T["head"]); b.quads([[(xf - .02, y - .20, zf + .072), (xf - .02, y + .20, zf + .072), (xf - .24, y + .20, zf + .13), (xf - .24, y - .20, zf + .13)]], T["headdim"])
        b.quads([[(xr - .012, y + .22, zr - .08), (xr - .012, y - .22, zr - .08), (xr - .012, y - .22, zr + .08), (xr - .012, y + .22, zr + .08)]], T["tail"]); b.quads([[(xr - .01, y + .22, zr + .085), (xr - .01, y - .22, zr + .085), (xr + .10, y - .22, zr + .115), (xr + .10, y + .22, zr + .115)]], T["taildim"])
    b.boxes([[xf - .02, 0, .42]], [[.06, 1.2, .16]], T["black"], .02); b.boxes([[xr - .01, 0, .70]], [[.02, .36, .16]], T["tank"], .004)
    return b.object(name)


def coach(T, name, L=11.8, paint="tank"):
    b = Build(); b.boxes([[0, 0, 1.75]], [[L, 2.5, 2.85]], T[paint], .16)
    for s in (-1, 1): b.boxes([[.1, s * 1.235, 2.12]], [[L - 1.0, .05, 1.02]], T["carglass"], .02)
    b.boxes([[L / 2 - .02, 0, 2.0]], [[.07, 2.2, 1.5]], T["carglass"], .03); b.boxes([[0, 0, 3.26]], [[3.0, 1.7, .22]], T["wsteel"], .06); b.boxes([[-3.4, 0, 3.24]], [[1.6, 1.5, .16]], T["wsteel"], .05)
    for x in (-L * .32, L * .30):
        for y in (-1.1, 1.1): b.cyls([[x, y - .14, .5]], [[x, y + .14, .5]], .5, T["black"], 18)
    for y in (-.9, .9): b.quads([[(L / 2 + .02, y - .22, .75), (L / 2 + .02, y + .22, .75), (L / 2 + .02, y + .22, .98), (L / 2 + .02, y - .22, .98)]], T["head"]); b.quads([[(-L / 2 - .02, y + .14, .8), (-L / 2 - .02, y - .14, .8), (-L / 2 - .02, y - .14, 1.3), (-L / 2 - .02, y + .14, 1.3)]], T["tail"])
    return b.object(name)


def truck(T, name, paint="tank"):
    """Box truck, 8.7 m, nose towards +x."""
    b = Build(); b.boxes([[-1.0, 0, 2.30]], [[6.7, 2.45, 2.55]], T[paint], .04); b.boxes([[-.2, 0, .82]], [[8.0, .9, .26]], T["black"], .03); b.boxes([[3.42, 0, 1.72]], [[1.75, 2.35, 2.05]], T["cp_white"], .16)
    b.boxes([[4.27, 0, 2.12]], [[.08, 2.0, .92]], T["carglass"], .03); b.boxes([[3.70, 1.17, 2.10], [3.70, -1.17, 2.10]], [[.85, .05, .78]] * 2, T["carglass"], .02); b.boxes([[2.45, 0, 2.95]], [[.10, 2.2, .9]], T["wsteel"], .03); b.boxes([[4.30, 0, .72]], [[.12, 2.2, .42]], T["grey"], .04)
    b.boxes([[x, s * 1.235, 2.30] for x in np.arange(-4.0, 2.2, .62) for s in (-1, 1)], [[.05, .03, 2.4]] * 20, T["wsteel"], .006); b.boxes([[-1.0, s * 1.24, z] for s in (-1, 1) for z in (1.05, 3.55)], [[6.72, .05, .09]] * 4, T["grey"], .01); b.boxes([[-4.36, s * .6, 2.30] for s in (-1, 1)], [[.04, 1.14, 2.4]] * 2, T["wsteel"], .02); b.boxes([[-1.0, 0, 3.585]], [[6.6, 2.35, .02]], T["wsteel"], .005)
    for x in (3.25, -2.35, -3.45):
        for y in (-1.02, 1.02): b.cyls([[x, y - .16, .5]], [[x, y + .16, .5]], .5, T["black"], 18)
    return b.object(name)


def scooter(T, name, paint):
    b = Build(); b.boxes([[-.35, 0, .62], [.52, 0, .70], [.05, 0, .30]], [[.85, .30, .34], [.16, .34, .62], [.62, .30, .10]], T[paint], .05); b.boxes([[-.30, 0, .84]], [[.72, .27, .09]], T["black"], .03); b.cyls([[-.55, -.05, .23], [.68, -.05, .23]], [[-.55, .05, .23], [.68, .05, .23]], .23, T["black"], 14); b.cyls([[.45, -.32, 1.02]], [[.45, .32, 1.02]], .02, T["black"], 6); b.tube([(.66, 0, .25), (.50, 0, .95)], .03, T["black"], 6)
    b.quads([[(.70, -.09, .80), (.70, .09, .80), (.66, .09, .96), (.66, -.09, .96)]], T["head"]); b.quads([[(-.80, .10, .70), (-.80, -.10, .70), (-.78, -.10, .82), (-.78, .10, .82)]], T["tail"])
    return b.object(name)


def spinning(name, source, pos, phase, speed):
    """Fans: instances that turn about z at their own speed (rad/s), exact under motion blur."""
    n = len(pos); ob = instances(name, [source], pos, np.zeros((n, 3)), None, np.zeros(n, int), attrs=dict(phase=np.asarray(phase, np.float32), speed=np.asarray(speed, np.float32)))
    ng = ob.modifiers[0].node_group; N, K = ng.nodes, ng.links; ip = next(q for q in N if q.bl_idname == "GeometryNodeInstanceOnPoints"); st = N.new("GeometryNodeInputSceneTime")
    a, b = [N.new("GeometryNodeInputNamedAttribute") for _ in range(2)]
    for q, nm in ((a, "phase"), (b, "speed")): q.data_type = "FLOAT"; q.inputs["Name"].default_value = nm
    m = N.new("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"; K.new(b.outputs["Attribute"], m.inputs[0]); K.new(st.outputs["Seconds"], m.inputs[1]); K.new(a.outputs["Attribute"], m.inputs[2])
    e = N.new("FunctionNodeAxisAngleToRotation"); e.inputs["Axis"].default_value = (0, 0, 1); K.new(m.outputs[0], e.inputs["Angle"]); K.new(e.outputs[0], ip.inputs["Rotation"]); return ob


def moving(name, sources, pos, rot, vel, index, scale=None):
    """Instances that drive: position = pos + vel * seconds. Evaluated in the node tree, so motion blur is exact."""
    ob = instances(name, sources, pos, rot, scale, index, attrs=dict(vel=np.asarray(vel, np.float32)))
    ng = ob.modifiers[0].node_group; N, K = ng.nodes, ng.links
    ip = next(n for n in N if n.bl_idname == "GeometryNodeInstanceOnPoints"); src = ip.inputs["Points"].links[0].from_socket
    st = N.new("GeometryNodeInputSceneTime"); at = N.new("GeometryNodeInputNamedAttribute"); at.data_type = "FLOAT_VECTOR"; at.inputs["Name"].default_value = "vel"
    mu = N.new("ShaderNodeVectorMath"); mu.operation = "SCALE"; K.new(at.outputs["Attribute"], mu.inputs[0]); K.new(st.outputs["Seconds"], mu.inputs["Scale"])
    sp = N.new("GeometryNodeSetPosition"); K.new(src, sp.inputs["Geometry"]); K.new(mu.outputs[0], sp.inputs["Offset"]); K.new(sp.outputs[0], ip.inputs["Points"]); return ob


def follow(Q, room=8.0, T=11.5):
    """Queue of (distance along travel, speed, kind): slow every follower so that it never reaches the one in front while the shot runs."""
    Q = sorted(Q); v = [q[1] for q in Q]
    for i in range(len(Q) - 2, -1, -1): gap = Q[i + 1][0] - Q[i][0] - room - (4 if 8 <= Q[i][2] < 11 else 0) - (4 if 8 <= Q[i + 1][2] < 11 else 0); v[i] = max(3.0, min(v[i], v[i + 1] + gap / T))
    return [(q[0], u, q[2]) for q, u in zip(Q, v)]


def traffic(T, S):
    paints = ["cp_white", "cp_silver", "cp_black", "cp_grey", "cp_white2", "cp_red", "cp_blue", "cp_beige"]; kinds = ["sedan", "suv", "van"]; src = []; rng = np.random.default_rng(12)
    for i, p in enumerate(paints): src.append(car(T, kinds[i % 3], p, f"car{i}"))
    for i, p in enumerate(("cp_white", "cp_silver", "cp_blue")): src.append(coach(T, f"coach{i}", paint=p))
    for i, p in enumerate(("cp_black", "cp_white", "cp_red", "cp_blue")): src.append(scooter(T, f"scoot{i}", p))
    bx = P.BLVD_X; pos, rot, vel, idx = [], [], [], []
    w = np.array([.24, .17, .14, .13, .12, .06, .07, .07])
    def put(x, y, a, v, i): pos.append((x, y, Z_ROAD)); rot.append((0, 0, a)); vel.append((v * math.cos(a), v * math.sin(a), 0)); idx.append(i)
    for sd in (1, -1):
        a = math.pi / 2 * sd
        for t, v0 in ((5.2, 13.5), (8.7, 12.3), (12.1, 11.0)):
            y = -900.0; Q = []
            while y < BEND_Y - 40: k = rng.choice(8, p=w) if rng.random() > .05 else 8 + rng.integers(0, 3); y += rng.exponential(np.interp(y, [300, 1100, 2000], [30, 46, 70])) + (10 if k < 8 else 15); Q.append((sd * y, v0 * rng.uniform(.93, 1.07), k)); y += 5 if k < 8 else 9
            for s_, v, k in follow(Q): put(bx + sd * t + rng.normal(0, .15), sd * s_, a, v, k)
        y = -900.0; Q = []
        while y < 1500: y += rng.exponential(30) + 5; Q.append((sd * y, rng.uniform(9, 12), 11 + rng.integers(0, 4)))
        for s_, v, k in follow(Q, 3.5): put(bx + sd * 14.9, sd * s_, a, v, k)
    for nm, h in (("X0W", 3.5), ("X1W", 5.0), ("X1E", 5.0), ("X2W", 3.5), ("X2E", 3.5)):                                    # cross streets: queues at the lights, movers further out
        R = S.roads[nm]; west = nm.endswith("W")
        for sd in (1, -1):
            a = 0.0 if sd > 0 else math.pi; y = R.p[0][1] - sd * h
            inbound = (sd > 0) == west
            if inbound:
                e = (bx - 16.2 - 7) if west else (bx + 16.2 + 7)
                for k in range(int(rng.integers(3, 8))): put(e - sd * (2.6 + k * 6.3 + rng.uniform(0, .5)), y, a, 0, rng.choice(8, p=w))
            x0, x1 = (max(-1800.0, R.p[:, 0].min() + 12), bx - 26) if west else (bx + 26, min(1800.0, R.p[:, 0].max() - 150)); x = x0; Q = []
            while True:
                x += rng.exponential(75) + 10
                if x > x1: break
                Q.append((sd * x, rng.uniform(9, 13), rng.choice(8, p=w)))
            for s_, v, k in follow(Q):
                if inbound and s_ + v * 11 > sd * e - 75: continue                                        # would run into the queue at the lights before the shot ends
                put(sd * s_, y, a, v, k)
    tt = np.linspace(-1.8, 10.3, 41); runs = []
    def stays(q, v):                                                        # a straight run that never leaves a campus road and never meets another car
        p = q + tt[:, None] * v; ok = np.zeros(len(tt), bool)
        for nm, h in S.half.items():
            A = S.roads[nm].p; e = A[-1] - A[0]; u = (p - A[0]) @ e / (e @ e); ok |= (u > -.004) & (u < 1.004) & (np.abs((p - A[0]) @ np.array([e[1], -e[0]]) / np.linalg.norm(e)) < h - 1.0)
        return ok.all() and all(np.linalg.norm(p - r, axis=1).min() > 9 for r in runs)
    for nm, n in (("I2", 9), ("I1", 5), ("I3", 5), ("I4", 5), ("I5", 2), ("I13", 2), ("I8", 2)):
        R = S.roads[nm]; k = 0
        for _ in range(400):
            sd = 1 if rng.random() < .5 else -1; s = rng.uniform(6, R.L - 6); q = R.at(s, sd * min(2.1, S.half[nm] - 2.0)); a = float(R.dir(s)) + (0 if sd > 0 else math.pi); v = rng.uniform(5, 8.5)
            if stays(q, v * np.array([math.cos(a), math.sin(a)])): runs.append(q + tt[:, None] * v * np.array([math.cos(a), math.sin(a)])); put(q[0], q[1], a, v, rng.choice(8, p=w)); k += 1
            if k >= n: break
    for x, y, a, v, i in ((-93.8, -150.0, math.pi / 2, 6.8, 8), (-93.8, -196.0, math.pi / 2, 7.2, 1), (-98.2, -78.0, -math.pi / 2, 7.6, 4)): put(x, y, a, v, i)                          # the ring road below the pond: a minibus and two cars
    # under and around the canopy: shuttle coaches and cars at the kerb
    from .exterior_bld import pol
    for a, i in ((74, 8), (58, 9), (20, 8), (-22, 3), (-28, 0), (-34, 1), (4, 2), (96, 4), (88, 6), (-50, 7)):
        q = pol(91.2 if i < 8 else 91.8, a); pos.append((*q, Z_ROAD)); rot.append((0, 0, math.radians(a - 90))); vel.append((0, 0, 0)); idx.append(i)
    moving("traffic", src, np.array(pos), np.array(rot), np.array(vel), np.array(idx))
    # lamps of the same vehicles from far away: smaller than a pixel, so they become steady one-pixel dots that drive along
    from .exterior_mats import CARFADE
    dp, dv, df, dw, dc = [], [], [], [], []
    rlamp = np.random.default_rng(31)
    for (x, y, z), (_, _, a), v, i in zip(pos, rot, vel, idx):
        c, s = math.cos(a), math.sin(a); ln, wd, hz, tz, hw, tw = (2.62, .56, .92, .98, 3.1, 1.35) if i < 8 else (6.2, .90, 1.0, 1.0, 4.4, 1.3) if i < 11 else (1.0, 0, 1.0, .95, .8, .42)
        q = rlamp.lognormal(0, .42); hw, tw = hw * q, tw * q
        for sg, zz, pw, col in ((1, hz, hw, (1.0, .95, .86)), (-1, tz, tw, (1.0, .026, .010))):
            for o in ((-wd, wd) if wd else (0,)): dp.append((x + sg * ln * c - o * s, y + sg * ln * s + o * c, z + zz)); dv.append(v); df.append((sg * c * .97, sg * s * .97, .243)); dw.append(pw); dc.append(col)
    sparkle("car_lamps", np.array(dp), np.array(dw), np.array(dc), vel=np.array(dv, float), face=np.array(df), fade=CARFADE)
    # further out a car is only its lamps: one dot, dimming with distance and haze like the street lamps beside it
    fp, fv, ff, fw, fc = [], [], [], [], []
    def dot(p, d, v): away = d[0] * (p[0] - 100) + d[1] * (p[1] + 640) > 0; q = rlamp.lognormal(0, .45); fp.append((p[0], p[1], .9)); fv.append((d[0] * v, d[1] * v, 0)); ff.append((d[0] * (-.97 if away else .97), d[1] * (-.97 if away else .97), .243)); fw.append((2.3 if away else 5.6) * q); fc.append((1.0, .028, .010) if away else (1.0, .95, .86))
    for sd in (1, -1):
        s_ = 0.0
        while s_ < BEND_L - 150:
            s_ += rng.exponential(np.interp(s_, [0, 1800], [13, 34])) + 5; p, h = bend(s_, sd * rng.choice([5.2, 8.7, 12.1])); dot(p, (sd * math.sin(h), sd * math.cos(h)), 12.5 * rng.uniform(.9, 1.08))
    for q, _, _, gap in FAR_ROADS:
        L = far_road(q, 60.0)[2]
        for sd in (1, -1):
            s_ = np.cumsum(rng.exponential(gap * 1.5, 900) + 7); s_ = s_[s_ < L - 200]; p, e, _ = far_road(q, s_)
            for a_, e_ in zip(p, e): dot(a_ + np.array([e_[1], -e_[0]]) * sd * rng.choice([3.0, 6.5]), sd * e_, 16 * rng.uniform(.85, 1.1))
    sparkle("far_cars", np.array(fp), np.array(fw), np.array(fc), vel=np.array(fv, float), face=np.array(ff))
    # parked: no lamps
    psrc = [car(T, kinds[i % 3], p, f"pcar{i}") for i, p in enumerate(paints)]
    for o in psrc:
        for k, m in enumerate(o.data.materials):
            if m in (T["head"], T["tail"], T["headdim"], T["taildim"]): o.data.materials[k] = T["lens"]
    ssrc = [scooter(T, f"pscoot{i}", p) for i, p in enumerate(("cp_black", "cp_white", "cp_red", "cp_blue", "cp_silver"))]
    for o in ssrc:
        for k, m in enumerate(o.data.materials):
            if m in (T["head"], T["tail"]): o.data.materials[k] = T["lens"]
    pos, rot, idx = [], [], []
    def row(p, d, n, i0, gap, a, fill=.8, pool=8, off=0):
        for k in range(n):
            if rng.random() < fill: pos.append((p[0] + d[0] * k * gap + rng.normal(0, .06), p[1] + d[1] * k * gap + rng.normal(0, .06), Z_ROAD)); rot.append((0, 0, a + rng.normal(0, .02) + rng.integers(0, 2) * math.pi * (pool == 8))); idx.append(off + (rng.choice(8, p=w) if pool == 8 else rng.integers(0, 5)))
    for y in np.arange(345, 395, 16.2): row((-109, y), (1, 0), 28, 0, 2.6, math.pi / 2, .86); row((-109, y + 5.3), (1, 0), 28, 0, 2.6, math.pi / 2, .82)
    row((-600, P.CROSS1_Y + 7.7), (1, 0), 55, 0, 6.4, 0, .7); row((-560, P.CROSS1_Y - 7.7), (1, 0), 48, 0, 6.4, 0, .5); row((-168.5, -180), (0, 1), 40, 0, 6.2, math.pi / 2, .0)
    for y in (-60, 20, 90): row((-163.4, y), (0, 1), 60, 0, .72, math.pi, .9, 5, 8)
    for y in (240, 300, 350): row((-163.4, y), (0, 1), 50, 0, .72, math.pi, .85, 5, 8)
    detail.parked(row)
    for x_, y_, w_ in bld.DOCKS[1::2]: pos.append((x_ + .2, y_ - 4.95, .095)); rot.append((0, 0, -math.pi / 2 + rng.normal(0, .012))); idx.append(13)               # lorries backed up to every other dock
    p = np.array(pos); instances("parked", psrc + ssrc + [truck(T, "ptruck")], p, np.array(rot), None, np.array(idx)); print("cars", len(vel), "parked", len(p))
