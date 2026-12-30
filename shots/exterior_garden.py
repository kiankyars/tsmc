"""The park round the pond, as a gardener would plan it: mown lawn, clipped hedges that follow roads and paths, beds with a clear outline and nothing outside them, trees in rows
and loose groups, a pool of light under every lamp."""
import math
import numpy as np
from fab.geo import Build
from . import exterior_plan as P
from .exterior_nodes import material
from .exterior_bld import pol, CANOPY

ZONE = (-206.0, 176.0, -212.0, 190.0)                                  # inside it nothing grows by chance
LAWN = (-119.0, 136.7, -209.5, 179.3)                                  # the kept lawn between boulevard and landing fab
Z = .055


def zone(x, y): return (x > ZONE[0]) & (x < ZONE[1]) & (y > ZONE[2]) & (y < ZONE[3])


def mulch(name="mulch"):
    m, g, done = material(name); p = g.pos(); n = g.noise(p, 1.4, 5, .7); return done(g.principled(g.mix(g.remap(n, .3, .7), (.030, .022, .016), (.066, .048, .034)), .95, spec=.15))


def bed_leaves(T):
    """Closed, clipped foliage: hardly any light goes through it, so its colours are lighter than those of the open crowns. Four species: dark glossy, yellow-green, silver, copper."""
    from .exterior_mats import leaf
    for k, a, b in (("bedA", (.090, .150, .058), (.215, .310, .120)), ("bedB", (.165, .205, .055), (.350, .390, .120)), ("bedC", (.145, .175, .125), (.310, .350, .250)), ("bedR", (.140, .056, .040), (.330, .135, .095))): T[k] = leaf(k, a, b, .10)


def lawn(T):
    """One sheet of grass from the edge of the bowl to the roads round the campus, a finger's breadth above the rough ground and below every pavement."""
    n = 720; a = np.linspace(-math.pi, math.pi, n + 1); d = np.degrees(a); r0 = np.where((d > CANOPY["a0"] - 6) & (d < CANOPY["a1"] + 7), 79.2, 93.0); c, s = np.cos(a), np.sin(a); x0, x1, y0, y1 = LAWN
    far = lambda v, lo, hi: np.where(np.abs(v) < 1e-6, 1e9, np.where(v > 0, hi, lo) / np.where(np.abs(v) < 1e-6, 1.0, v)); r1 = np.minimum(far(c, x0, x1), far(s, y0, y1))
    b = Build(); t = np.linspace(0, 1, 4)[:, None]; R = r0 * (1 - t) + r1 * t; b.grid((R * c)[::-1], (R * s)[::-1], np.full(R.shape, .006), T["lawn"]); return b.object("lawn_park")


def paths(b, S, T):
    """The way from the water to the office slab and a side path to the round canopy. They lie on the slope of the bowl, so every cross section takes the height of the lawn."""
    from .exterior_ground import Road, curve
    from .exterior_lake import walk
    e = walk()[142]
    for nm, pts, h, every in (("pth8", [tuple(e), (16.4, -79), (12.6, -95), (8.4, -112), (5.2, -132), (4, -156.5)], 1.3, 6.6), ("pth9", [tuple(pol(119.5, -60)), (47, -111), (30, -112.5), (10.4, -105.5)], 1.1, 6.8)):
        R = Road(curve(pts)); S.roads[nm] = R; s = np.arange(0, R.L, 1.0)
        for t0, t1, mt, dz in ((-h, h, "pavers", .09), (-h - .14, -h, "kerb", .13), (h, h + .14, "kerb", .13)):
            p, q = R.at(s, t0), R.at(s, t1); p, q = np.c_[p, ground_z(*p.T) + dz], np.c_[q, ground_z(*q.T) + dz]; b.quads(np.stack([q[:-1], q[1:], p[1:], p[:-1]], 1), T[mt])
        for i, v in enumerate(np.arange(4.0, R.L - 2, every)): x, y = R.at(v, (h + .5) * (1 if i % 2 else -1)); S.lamps.append((x, y, 0.0, float(ground_z(x, y)) + .02, "bollard"))


# ---------------------------------------------------------------------------------------------------------- outlines
def ribbon(R, s0, s1, t0, w, k=1.5, ph=0.0):
    """A bed along a path: straight on the path side, slow scallops on the other, rounded ends. -> grid of points (rows, along, 2)"""
    s1 = min(s1, R.L - .5); L = s1 - s0; n = max(14, int(L / .7)); u = np.linspace(0, 1, n + 1); e = np.clip(np.minimum(u, 1 - u) * L / (abs(w) * 1.1), 0, 1); cap = np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)); o = w * cap * (.76 + .24 * np.sin(2 * math.pi * k * u + ph)); m = max(3, int(abs(w) / .9)); s = s0 + L * u
    return np.stack([R.at(s, t0 + o * q) for q in np.linspace(0, 1, m + 1)])


def kidney(cx, cy, a, b, rot, bend=.22, ph=.6):
    q = np.linspace(0, 2 * math.pi, 65); r = 1 + .10 * np.cos(2 * q + ph) + .06 * np.cos(3 * q - ph); x, y = a * r * np.cos(q), b * r * np.sin(q); y = y + bend * a * ((x / a) ** 2 - .4); c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot)); p = np.c_[cx + x * c - y * s, cy + x * s + y * c]
    m = p[:-1].mean(0); return np.stack([m + (p - m) * t for t in np.linspace(.04, 1, 5)])


def outline(G, closed):
    p = G[-1][:-1] if closed else np.r_[G[0], G[-1][::-1]]; q = np.r_[p, p[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.arange(0, d[-1], .30); return np.c_[np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])]


class Beds:
    """Earth, stone edging and plants of every bed. ground(x, y) gives the height of the lawn."""

    def __init__(self, T, F, ground, free):
        self.T, self.F, self.z, self.free, self.b, self.rng, self.n, self.area = T, F, ground, free, Build(), np.random.default_rng(41), 0, 0.0

    def add(self, G, kinds=("clumpA", "clumpC"), closed=False, d=.80, high=1.0, edge=True):
        from .exterior_life import in_poly
        from scipy.spatial import cKDTree
        X, Y = G[..., 0], G[..., 1]; Zg = self.z(X.ravel(), Y.ravel()).reshape(X.shape) + .09; p, q = np.stack([X, Y, Zg], 2)[:, :-1], np.stack([X, Y, Zg], 2)[:, 1:]; Q = np.stack([p[:-1], p[1:], q[1:], q[:-1]], 2).reshape(-1, 4, 3)
        nz = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0])[:, 2] + np.cross(Q[:, 2] - Q[:, 1], Q[:, 0] - Q[:, 1])[:, 2]; Q = np.where((nz < 0)[:, None, None], Q[:, ::-1], Q); self.b.quads(Q, self.T["mulch"]); self.area += np.abs(nz).sum() / 4
        o = outline(G, closed); kd = cKDTree(o); r = self.rng
        if edge:                                                            # a flat stone band between bed and lawn
            q = np.r_[G[-1][:-1], G[-1][:1]] if closed else np.r_[o, o[:1]]; d_ = np.roll(q[:-1], -1, 0) - np.roll(q[:-1], 1, 0); d_ /= np.maximum(np.linalg.norm(d_, axis=1, keepdims=True), 1e-6); nr = np.c_[d_[:, 1], -d_[:, 0]] * (1 if np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]) > 0 else -1); nr = np.r_[nr, nr[:1]]; hz = self.z(q[:, 0], q[:, 1])
            r0, r1, r2 = np.c_[q, hz + .15], np.c_[q + nr * .17, hz + .15], np.c_[q + nr * .17, hz - .05]; k = np.linalg.norm(np.diff(q, axis=0), axis=1) < 3.0
            for v0, v1 in ((r0, r1), (r1, r2)): self.b.quads(np.stack([v0[:-1], v0[1:], v1[1:], v1[:-1]], 1)[k], self.T["kerb"])
        # the border is one low clipped species, the inside another, a little higher towards the middle; planted shoulder to shoulder
        x0, y0 = o.min(0); x1, y1 = o.max(0); X, Y = np.meshgrid(np.arange(x0, x1 + d, d), np.arange(y0, y1 + d, d * .87)); X = X + (np.arange(X.shape[0])[:, None] % 2) * d / 2; x, y = X.ravel() + r.normal(0, .07, X.size), Y.ravel() + r.normal(0, .07, X.size); k = in_poly(x, y, o); x, y = x[k], y[k]
        if not len(x): return
        dist = kd.query(np.c_[x, y])[0]; k = (dist > .36) & self.free(x, y); x, y, dist = x[k], y[k], dist[k]
        if not len(x): return
        rim = dist < 1.05; h = np.where(rim, .62, .74 + .34 * np.clip(dist / 2.6, 0, 1) * high) * r.uniform(.94, 1.06, len(x)); z = self.z(x, y) + .02
        for k, kd_ in ((rim, kinds[1]), (~rim, kinds[0])): self.F.add(kd_, x[k], y[k], z[k], h[k], .03)
        self.n += len(x)

    def hedge(self, R, t, s0=4.0, s1=None, gaps=(), sc=(.84, .92), rows=1):
        s = np.arange(s0, (R.L if s1 is None else s1) - 1, 1.42); s = s[~np.any([[a < v < e for v in s] for a, e in gaps], axis=0)] if gaps else s
        for j in range(rows):
            q = R.at(s, t + j * .7 * (1 if t > 0 else -1)); k = self.free(q[:, 0], q[:, 1]); self.F.add("hedge", q[k, 0], q[k, 1], self.z(q[k, 0], q[k, 1]) - .02, sc, .0, rot=np.asarray(R.dir(s))[k])

    def group(self, cx, cy, n, kind, sc, gap=5.6, spread=8.0):
        """A few trees of one kind that stand together, as planted: never closer than their crowns, never in a grid."""
        r, got = self.rng, []
        for _ in range(400):
            q = np.array([cx, cy]) + r.normal(0, spread * .55, 2)
            if np.hypot(*(q - [cx, cy])) < spread and all(np.hypot(*(q - p)) > gap for p in got) and self.free(q[:1], q[1:], 1.6)[0]: got.append(q)
            if len(got) == n: break
        if got: g = np.array(got); self.F.add(kind, g[:, 0], g[:, 1], self.z(g[:, 0], g[:, 1]) - .06, sc, .03)

    def row(self, R, t, s0, s1, every, kind, sc):
        s = np.arange(s0, min(s1, R.L), every); s = s + self.rng.normal(0, .25, len(s)); q = R.at(s, t); k = self.free(q[:, 0], q[:, 1], .8); self.F.add(kind, q[k, 0], q[k, 1], self.z(q[k, 0], q[k, 1]) - .04, sc, .025)

    def done(self):
        o = self.b.object("beds"); print("beds: plants", self.n, "area m2 %.0f" % self.area); return o


def ground_z(x, y):
    from .exterior_lake import bowl_z
    r, a = np.hypot(x, y), np.arctan2(y, x); z, w = bowl_z(r, a); d = np.degrees(a); return np.where(r < np.where((d > CANOPY["a0"] - 6) & (d < CANOPY["a1"] + 7), 78.6, 93.0), z, Z)


def plant(T, S, F, M):
    """Everything green between the boulevard and the landing fab, except the street trees, the terraces and the strip along the fab's foot."""
    from .exterior_ground import Road
    from .exterior_lake import walk
    T["mulch"] = mulch(); half = {nm: S.half.get(nm, dict(gate=7.2, loop=9.1, arrival=8.0).get(nm, 1.35 if nm.startswith("pth") else 5.0)) for nm in S.roads}

    def free(x, y, pad=0.0):                                                # not on a road, a path, a building or the water
        x, y = np.atleast_1d(x), np.atleast_1d(y); ok = np.ones(len(x), bool); p = np.c_[x, y]; r, a = np.hypot(x, y), np.degrees(np.arctan2(y, x))
        for nm, R in S.roads.items():
            h = half[nm] + .30 + pad
            if nm[0] in "BX": h = 24.4 if nm == "B" else 14.5
            lo, hi = R.p.min(0) - h, R.p.max(0) + h; near = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
            if not near.any(): continue
            for q0, q1 in zip(R.p[:-1], R.p[1:]):
                d = q1 - q0; t = np.clip((p[near] - q0) @ d / (d @ d), 0, 1); near_ok = ((p[near] - q0 - t[:, None] * d) ** 2).sum(1) > h * h; ok[near] &= near_ok
        for z in list(P.FABS.values()) + list(P.CUPS.values()) + [P.SLAB]: ok &= ~((x > z["x"][0] - 1.6 - pad) & (x < z["x"][1] + 1.6 + pad) & (y > z["y"][0] - 1.6 - pad) & (y < z["y"][1] + 1.6 + pad))
        for x0, x1, y0, y1 in P.YARDS: ok &= ~((x > x0 - .5 - pad) & (x < x1 + .5 + pad) & (y > y0 - .5 - pad) & (y < y1 + .5 + pad))
        ok &= ~((r < 109.9 + pad) & (r > 78.4 - pad) & (a > CANOPY["a0"] - 9) & (a < CANOPY["a1"] + 14)); ok &= ~((a > 33) & (a < 130) & (r > 107) & (r < 156.4 + pad)); ok &= np.hypot(x - S.circle[0], y - S.circle[1]) > 14.6 + pad; ok &= np.hypot(x - 71.0, y - 131.0) > 6.7 + pad; ok &= r > P.shore_r(np.arctan2(y, x)) + 1.2 + pad
        return ok
    B = Beds(T, F, ground_z, free); W = Road(walk()); A, C, L = ("clumpA", "clumpC"), ("clumpB", "clumpR"), S.roads["loop"]; n5, n3 = S.roads["pth5"], S.roads["pth3"]
    # the walk round the water: four long beds on its land side, open lawn between them, open lawn down to the shore
    for s0, s1, w, k, ph, kd in ((10, 41, 4.6, 1.5, .4, A), (57, 88, 5.6, 1.5, 2.6, C), (106, 146, 5.2, 2.0, 1.2, A)): B.add(ribbon(W, s0, s1, 1.35, w, k, ph), kd)
    # outside the round canopy: one unbroken band at its foot, beds on the far side of the path
    B.add(ribbon(Road(pol(110.3, np.linspace(-59, 31, 60))), 0, 175, 0.0, 3.1, 7.0, .3), C)
    for s0, s1, w, k, ph, kd in ((8, 34, 4.4, 1.0, .5, A), (62, 92, 5.0, 1.5, 2.2, C), (112, 138, 4.4, 1.0, 1.0, A), (160, 186, 4.2, 1.5, .2, C)): B.add(ribbon(n5, s0, s1, 1.60, w, k, ph), kd)
    # behind the crescent
    B.add(ribbon(n3, 2, n3.L - 2, -1.45, -1.55, 6.0, .3), C)
    for s0, s1, w, k, ph, kd in ((8, 34, 4.4, 1.0, .5, A), (58, 86, 4.8, 1.5, 2.2, C), (100, 121, 4.0, 1.0, 1.0, A)): B.add(ribbon(n3, s0, s1, 1.45, w, k, ph), kd)
    # the garden court east of the offices
    for nm, s0, s1, t0, w, k, ph, kd in (("pth1", 15, 27, -1.7, -3.0, 1.0, .5, C), ("pth1", 30, 46, 1.7, 3.6, 1.0, 1.5, A), ("pth1", 51, 64, 1.7, 3.4, 1.0, .3, C), ("pth2", 8, 24, -1.45, -3.6, 1.0, .8, A), ("pth2", 28, 44, 1.45, 3.4, 1.0, .1, C), ("pth4", 8, 30, 1.45, 3.4, 1.5, 2.0, A)): B.add(ribbon(S.roads[nm], s0, s1, t0, w, k, ph), kd)
    # the way from the water to the office slab, and the side path to the canopy
    for nm, s0, s1, t0, w, k, ph, kd in (("pth8", 5, 33, 1.45, 4.4, 1.5, .4, C), ("pth8", 46, 78, -1.45, -4.8, 1.5, 2.0, A), ("pth8", 54, 82, 1.45, 4.0, 1.0, 1.0, C), ("pth9", 8, 32, 1.45, 4.0, 1.0, .8, A)): B.add(ribbon(S.roads[nm], s0, s1, t0, w, k, ph), kd)
    # islands under the tree groups
    for cx, cy, a, b, rot, kd in ((-82, -92, 8.5, 4.2, 72, A), (-46, -112, 10.5, 4.6, 14, C), (-74, -148, 9.0, 4.4, 80, A), (62, -128, 10.0, 4.6, -24, A), (104, -104, 10.0, 4.4, 60, C), (112, -156, 11.0, 4.8, 84, A), (88, -186, 9.0, 4.2, 10, C), (-108, 70, 7.5, 3.4, 96, C), (-88, 134, 9.0, 4.4, 20, A), (-40, 166, 9.5, 3.8, 6, C), (-83.5, 22, 8.0, 3.6, 92, A), (-86, -18, 8.0, 3.6, 84, C)): B.add(kidney(cx, cy, a, b, rot), kd, closed=True)
    # clipped hedges along the roads
    B.hedge(L, 9.85, 16, L.L - 6, rows=2); B.hedge(L, -9.85, 16, L.L - 6, rows=2); B.hedge(S.roads["I1"], -5.6, 214, 604, rows=2); B.hedge(S.roads["I11"], -4.7, 6, 300, rows=1)
    # trees: rows along the roads, loose groups on the lawn, each with room for its own crown
    B.row(L, -13.4, 128, L.L - 30, 9.6, "oval", (.92, 1.12)); B.row(L, 12.6, 150, L.L - 30, 9.6, "tier", (.62, .74)); B.row(S.roads["I1"], -8.9, 218, 540, 9.4, "oval", (.86, 1.04)); B.row(S.roads["I2"], 8.7, 6, 190, 9.8, "tier", (.62, .76))
    for r, a, n, kd, sc in ((86, 157, 4, "banyan", (.62, .78)), (90, 176, 3, "oval", (.95, 1.15)), (86, 200, 5, "banyan", (.60, .82)), (88, 224, 4, "wood", (.62, .80)), (87, 247, 5, "banyan", (.62, .84)), (88, 272, 4, "oval", (.95, 1.2))): B.group(*pol(r, a), n, kd, sc)
    for cx, cy, n, kd, sc in ((-46, -112, 5, "banyan", (.66, .86)), (-76, -146, 4, "oval", (.9, 1.1)), (62, -128, 5, "banyan", (.62, .84)), (30, -138, 3, "wood", (.62, .8)), (104, -102, 5, "wood", (.62, .82)), (112, -154, 5, "banyan", (.66, .86)), (88, -186, 4, "oval", (.9, 1.15)), (-108, 72, 3, "banyan", (.56, .66)), (-88, 134, 5, "banyan", (.64, .84)), (-40, 166, 4, "oval", (.9, 1.1)), (126, -20, 3, "banyan", (.52, .62)), (126, 72, 4, "wood", (.55, .7)), (72, -100, 3, "oval", (.9, 1.1))): B.group(cx, cy, n, kd, sc)
    return B.done()
