"""Real trees: branches grown by space colonisation inside a species crown, leaves set on the twigs. Cached as npz."""
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ASSETS = Path(__file__).resolve().parent.parent / "work" / "assets" / "exterior"
VERSION = 9


def _lobes(rng, n, lo=.55, hi=1.0):
    """Lumpy crown outline: radius multiplier from a few random directions."""
    d = rng.standard_normal((n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = rng.uniform(lo, hi, n); w = rng.uniform(5, 11, n)
    def f(u):
        c = np.clip(u @ d.T, -1, 1)
        return .62 + .46 * np.max(a * np.exp((c - 1) * w), axis=1)
    return f


def _pads(rng, C, rx, rz, n):
    """Points inside a set of flattened foliage pads, denser towards their upper skins."""
    o = rng.integers(0, len(C), n); u = rng.standard_normal((n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    u[:, 2] = np.where(rng.uniform(0, 1, n) < .72, np.abs(u[:, 2]), u[:, 2])
    r = rng.uniform(0, 1, n) ** .42
    wob = 1 + .22 * np.sin(np.arctan2(u[:, 1], u[:, 0]) * 3 + o * 2.1) + .12 * np.sin(np.arctan2(u[:, 1], u[:, 0]) * 7 + o)
    return C[o] + u * r[:, None] * np.c_[rx[o] * wob, rx[o] * wob, rz[o]]


def crown(kind, rng):
    """Attraction points (n,3) and growth and leaf parameters. Every crown is a set of separate pads, never one ball."""
    U = rng.uniform
    if kind == "banyan":                                    # broad umbrella street tree
        R, H, z0 = U(4.6, 6.0), U(3.4, 4.4), U(2.4, 3.0)
        k = int(rng.integers(13, 19)); a = np.arange(k) * 2.39996 + U(0, 6); q = np.sqrt((np.arange(k) + .4) / k) * U(.82, 1.12, k)
        C = np.c_[q * R * .84 * np.cos(a), q * R * .84 * np.sin(a), z0 + .5 + H * (1 - .78 * q ** 2.1) * U(.80, 1.08, k)]
        C[:, :2] += rng.normal(0, .35, (k, 2)); C[:, :2] *= [U(.9, 1.12), U(.9, 1.12)]
        p = _pads(rng, C, U(1.25, 2.15, k), U(.62, 1.05, k), 11000)
        return p, dict(z0=z0, stems=1, n=6000, leaf=(.19, .115), per=17, spread=.32, kill=.42, infl=3.2, step=.25, tip=.0115, droop=.25)
    if kind == "wood":                                      # taller, looser, uneven crown for the plots
        R, H, z0 = U(2.9, 4.2), U(5.0, 6.8), U(2.4, 3.6)
        k = int(rng.integers(11, 17)); a = np.arange(k) * 2.39996 + U(0, 6); t = (np.arange(k) + .5) / k
        rr = R * np.sin(math.pi * np.clip(t * .82 + .16, 0, 1)) ** .8 * U(.45, 1.1, k)
        C = np.c_[rr * np.cos(a), rr * np.sin(a), z0 + H * t]
        p = _pads(rng, C, U(1.0, 1.85, k), U(.75, 1.3, k), 10000)
        return p, dict(z0=z0, stems=1, n=4800, leaf=(.20, .12), per=16, spread=.36, kill=.44, infl=3.2, step=.26, tip=.0115, droop=.35)
    if kind == "tier":                                      # slim upright tree with flat, well separated storeys (Terminalia)
        H = U(8.6, 10.6); P = []; n = int(rng.integers(5, 7)); z = 2.7
        for i in range(n):
            t = i / (n - 1); rr = (np.interp(t, [0, .3, .7, 1], [2.5, 2.75, 1.9, .8])) * U(.88, 1.12); m = int(1700 * (rr / 2.5) ** 1.5)
            a = U(0, 2 * math.pi, m); q = np.sqrt(U(.02, 1, m)) * rr * (1 + .22 * np.sin(a * 3 + i * 1.7) + .13 * np.sin(a * 5 + 2 * i))
            off = rng.normal(0, .22, 2)
            P.append(np.c_[q * np.cos(a) + off[0], q * np.sin(a) + off[1], z + .05 * q + rng.normal(0, .085, m)]); z += (H - 3.0) / (n - 1) * U(.85, 1.15)
        return np.concatenate(P), dict(z0=z - (H - 3.0) / (n - 1) - .3, stems=1, n=4600, leaf=(.13, .085), per=16, spread=.20, kill=.27, infl=2.0, step=.20, tip=.009, droop=.02)
    if kind == "oval":                                      # slender crown, ragged edge
        R, H, z0 = U(1.7, 2.3), U(5.4, 6.8), U(2.1, 2.8)
        k = int(rng.integers(10, 14)); a = np.arange(k) * 2.39996 + U(0, 6); t = (np.arange(k) + .5) / k
        rr = R * np.sin(math.pi * np.clip(t * .8 + .18, 0, 1)) ** .7 * U(.35, 1.05, k)
        C = np.c_[rr * np.cos(a), rr * np.sin(a), z0 + H * t]
        p = _pads(rng, C, U(.75, 1.25, k), U(.7, 1.2, k), 9000)
        return p, dict(z0=z0, stems=1, n=3800, leaf=(.16, .095), per=17, spread=.28, kill=.36, infl=2.8, step=.23, tip=.010, droop=.2)
    if kind == "scrub":                                     # low, many-stemmed, ragged
        R, H = U(1.5, 2.6), U(1.9, 3.2); k = int(rng.integers(6, 11)); a = U(0, 6.28, k); q = np.sqrt(U(0, 1, k))
        C = np.c_[q * R * np.cos(a), q * R * np.sin(a), .5 + H * U(.35, 1, k) * (1 - .45 * q)]
        p = _pads(rng, C, U(.5, 1.05, k), U(.4, .8, k), 7000)
        return p, dict(z0=.3, stems=int(rng.integers(3, 6)), n=2600, leaf=(.15, .09), per=16, spread=.26, kill=.32, infl=2.4, step=.20, tip=.009, droop=.2)
    raise KeyError(kind)


def grow(att, pr, rng):
    """-> nodes (n,3), parent (n,)"""
    att = att[rng.permutation(len(att))[:pr["n"]]].copy()
    P, par = [], []
    st = pr["stems"]
    for s in range(st):
        a = rng.uniform(0, 2 * math.pi)
        base = np.array([.25 * math.cos(a), .25 * math.sin(a), 0]) * (st > 1)
        lean = rng.normal(0, .06, 2) + (.45 * np.array([math.cos(a), math.sin(a)]) if st > 1 else 0)
        n = max(2, int(pr["z0"] / pr["step"]))
        last = -1; q = base.copy()
        for k in range(n + 1):
            P.append(q.copy()); par.append(last); last = len(P) - 1
            q = q + np.array([lean[0], lean[1], 1.0]) * pr["step"] * (1 if st == 1 else .8) + np.r_[rng.normal(0, .018, 2), 0]
            lean = lean * .97 + rng.normal(0, .012, 2)
    P = [np.asarray(p) for p in P]
    alive = np.ones(len(att), bool)
    for it in range(140):
        A = att[alive]
        if len(A) < 8:
            break
        X = np.array(P); d, i = cKDTree(X).query(A)
        ok = d < pr["infl"] * (3 if it < 6 else 1)
        if not ok.any():
            break
        v = (A - X[i]) / np.maximum(d, 1e-6)[:, None]
        acc = np.zeros_like(X); np.add.at(acc, i[ok], v[ok])
        cnt = np.bincount(i[ok], minlength=len(X))
        idx = np.nonzero(cnt)[0]
        dirn = acc[idx] / cnt[idx][:, None] + rng.normal(0, .12, (len(idx), 3)) + [0, 0, .06]
        dirn /= np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-6)
        new = X[idx] + dirn * pr["step"]
        dd, _ = cKDTree(X).query(new)
        keep = dd > pr["step"] * .45
        if not keep.any():
            break
        for q, k in zip(new[keep], idx[keep]):
            P.append(q); par.append(int(k))
        d2, _ = cKDTree(new[keep]).query(att)
        alive &= d2 > pr["kill"]
    return np.array(P), np.array(par)


def build_tree(kind, seed):
    rng = np.random.default_rng(seed)
    att, pr = crown(kind, rng)
    P, par = grow(att, pr, rng)
    n = len(P)
    kids = np.bincount(par[par >= 0], minlength=n)
    r = np.full(n, 0.0)
    for k in range(n - 1, -1, -1):                              # children always come later: pipe model from the tips
        if kids[k] == 0:
            r[k] = pr["tip"] ** 2.35
        if par[k] >= 0:
            r[par[k]] += r[k]
    r = r ** (1 / 2.35)
    r = np.minimum(r, .34)
    # wood: tapered segments, few sides when thin
    V, F, nv = [], [], 0
    k = np.nonzero((par >= 0) & (r > pr["tip"] * 1.25))[0]
    for lo, hi, s in ((.11, 9, 9), (.045, .11, 6), (0, .045, 3)):
        q = k[(r[k] >= lo) & (r[k] < hi)]
        if not len(q):
            continue
        a, b = P[par[q]], P[q]; ra, rb = np.minimum(r[par[q]], r[q] * 1.35), r[q]
        ra = np.where(par[par[q]] < 0, ra * 1.5, ra)            # root flare
        d = b - a; ln = np.linalg.norm(d, axis=1, keepdims=True); d /= np.maximum(ln, 1e-9)
        a = a - d * np.minimum(rb, .05)[:, None]
        ref = np.where(np.abs(d[:, 2:3]) > .9, [[1.0, 0, 0]], [[0, 0, 1.0]])
        e = np.cross(ref, d); e /= np.linalg.norm(e, axis=1, keepdims=True); f = np.cross(d, e)
        th = np.arange(s) / s * 2 * math.pi
        rad = e[:, None] * np.cos(th)[None, :, None] + f[:, None] * np.sin(th)[None, :, None]
        v = np.stack([a[:, None] + rad * ra[:, None, None], b[:, None] + rad * rb[:, None, None]], 1).reshape(-1, 3)
        i = np.arange(s); j = (i + 1) % s
        t = np.stack([i, j, j + s, i + s], 1)
        F.append((t[None] + (2 * s * np.arange(len(q)))[:, None, None]).reshape(-1, 4) + nv); V.append(v); nv += len(v)
    WV, WF = np.concatenate(V), np.concatenate(F)
    # leaves: sprays along every thin twig
    tw = np.nonzero((r < pr["tip"] * 2.3) & (par >= 0))[0]
    m = pr["per"]
    a, b = P[par[tw]], P[tw]
    ax = b - a; ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-6)
    N = len(tw) * m
    t = rng.uniform(-.2, 1.35, N); o = np.repeat(np.arange(len(tw)), m)
    c = a[o] + (b - a)[o] * t[:, None]
    side = rng.standard_normal((N, 3)); side -= ax[o] * (side * ax[o]).sum(1, keepdims=True); side /= np.linalg.norm(side, axis=1, keepdims=True)
    off = side * (rng.uniform(.0, 1, N) ** .7 * pr["spread"])[:, None]
    c = c + off + [0, 0, -.02]
    fwd = side * .8 + ax[o] * rng.uniform(.1, 1.0, N)[:, None] + rng.normal(0, .35, (N, 3)) - [0, 0, 1] * np.array(pr["droop"])
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0]) + rng.normal(0, .48, (N, 3)); w = np.cross(fwd, up); w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-6)
    nn = np.cross(w, fwd)
    s = rng.uniform(.65, 1.3, N)[:, None]; L, W = pr["leaf"]
    q = np.stack([c - fwd * L * .5 * s, c + w * W * .5 * s + nn * .10 * L * s, c + fwd * L * .55 * s, c - w * W * .5 * s + nn * .10 * L * s], 1)
    # tone: outer, higher and younger sprays are lighter; clusters vary together
    top = P[:, 2].max(); ctr = np.array([0, 0, top * .55])
    rr = np.linalg.norm((c - ctr) / [np.abs(P[:, 0]).max(), np.abs(P[:, 1]).max(), top * .5], axis=1)
    tone = np.clip(.12 + .55 * np.clip(rr - .35, 0, 1) + .25 * (rng.uniform(0, 1, len(tw)) ** 2)[o] + rng.normal(0, .12, N) + .15 * (c[:, 2] / top - .6), 0, 1)
    return dict(wv=WV.astype(np.float32), wf=WF.astype(np.int32), lq=q.astype(np.float32), tone=tone.astype(np.float32), h=np.float32(top), rad=np.float32(np.abs(P[:, :2]).max()))


def build_shrub(seed, hedge=False):
    """Leafy mound or a metre and a half of clipped hedge."""
    rng = np.random.default_rng(seed)
    if hedge:
        n = 5200; p = rng.uniform(-1, 1, (n, 3)); k = rng.integers(0, 3, n); s = np.sign(rng.uniform(-1, 1, n))
        p[np.arange(n), k] = s * rng.uniform(.80, 1.02, n)
        c = p * [.80, .46, .50] + [0, 0, .52]; c = c[c[:, 2] > .02]; nrm = np.zeros_like(p); nrm[np.arange(n), k] = s; nrm = nrm[(p * [.80, .46, .50] + [0, 0, .52])[:, 2] > .02]
    else:
        B = int(rng.integers(5, 9)); bc = np.c_[rng.normal(0, .42, B), rng.normal(0, .42, B), rng.uniform(.20, .55, B)]; br = rng.uniform(.30, .52, B)
        n = 3600; o = rng.integers(0, B, n); u = rng.standard_normal((n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        c = bc[o] + u * (br[o] * rng.uniform(.72, 1.1, n))[:, None]; ok = c[:, 2] > .02; c, nrm = c[ok], u[ok]
    N = len(c)
    fwd = nrm * .7 + rng.normal(0, .6, (N, 3)) + [0, 0, .35]; fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    w = np.cross(fwd, nrm + rng.normal(0, .5, (N, 3))); w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-6)
    nn = np.cross(w, fwd); s = rng.uniform(.6, 1.35, N)[:, None]; L, W = (.105, .062) if hedge else (.13, .075)
    q = np.stack([c - fwd * L * .5 * s, c + w * W * .5 * s + nn * .1 * L * s, c + fwd * L * .5 * s, c - w * W * .5 * s + nn * .1 * L * s], 1)
    tone = np.clip(.25 + .5 * (c[:, 2] / c[:, 2].max()) + rng.normal(0, .2, N), 0, 1)
    return dict(wv=np.zeros((0, 3), np.float32), wf=np.zeros((0, 4), np.int32), lq=q.astype(np.float32), tone=tone.astype(np.float32), h=np.float32(1), rad=np.float32(1))


def build_grass(seed, h=.55, r=.55, n=260):
    """A tussock of rough grass."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * math.pi, n); q = np.sqrt(rng.uniform(0, 1, n)) * r
    b = np.c_[q * np.cos(a), q * np.sin(a), 0 * q]
    d = np.c_[np.cos(a + rng.normal(0, 1, n)), np.sin(a + rng.normal(0, 1, n)), 0 * a]
    ht = h * rng.uniform(.45, 1.15, n)[:, None]; lean = rng.uniform(.15, .8, n)[:, None]; w = np.cross(d, [0, 0, 1]) * .016
    mid = b + d * ht * lean * .3 + [0, 0, 1] * ht * .6; tip = b + d * ht * lean + [0, 0, 1] * ht * np.sqrt(np.clip(1 - .5 * lean ** 2, .2, 1))
    q1 = np.stack([b - w, b + w, mid + w * .8, mid - w * .8], 1); q2 = np.stack([mid - w * .8, mid + w * .8, tip + w * .1, tip - w * .1], 1)
    q = np.concatenate([q1, q2]); tone = np.concatenate([rng.uniform(0, .5, n), rng.uniform(.4, 1, n)])
    return dict(wv=np.zeros((0, 3), np.float32), wf=np.zeros((0, 4), np.int32), lq=q.astype(np.float32), tone=tone.astype(np.float32), h=np.float32(h), rad=np.float32(r))


def build_clump(seed):
    """A cushion of clipped shrub, a metre across, solid under its leaves: a bed made of them is closed and costs little to trace."""
    rng = np.random.default_rng(seed); nu, nv = 18, 7; a = np.linspace(0, 2 * math.pi, nu + 1)[:-1]; t = np.linspace(0, 1, nv + 1); R, H = .60, .82
    lob = 1 + sum(rng.uniform(.03, .07) * np.cos(k * a + rng.uniform(0, 6)) for k in (2, 3, 5)); prof = np.sin(t * math.pi / 2) ** .55; top = np.cos(t * math.pi / 2) ** .62
    V = np.stack([R * prof[:, None] * np.cos(a) * lob, R * prof[:, None] * np.sin(a) * lob, H * top[:, None] * (1 + .05 * np.cos(3 * a + 1) * prof[:, None])], -1) + rng.normal(0, .022, (nv + 1, nu, 3)) * np.r_[0, np.ones(nv)][:, None, None]
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij"); jn = (j + 1) % nu; q0 = np.stack([V[i, j], V[i + 1, j], V[i + 1, jn], V[i, jn]], 2).reshape(-1, 4, 3)
    n = 620; o = rng.integers(0, len(q0), n); w = rng.dirichlet((1, 1, 1, 1), n); c = (q0[o] * w[..., None]).sum(1); nrm = c - [0, 0, .28]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); c = c + nrm * rng.uniform(.0, .06, n)[:, None]
    fwd = nrm * .5 + rng.normal(0, .6, (n, 3)) + [0, 0, .3]; fwd /= np.linalg.norm(fwd, axis=1, keepdims=True); s = np.cross(fwd, nrm + rng.normal(0, .4, (n, 3))); s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6); z = rng.uniform(.7, 1.4, n)[:, None]
    q1 = np.stack([c - fwd * .075 * z, c + s * .046 * z, c + fwd * .075 * z, c - s * .046 * z], 1); q = np.concatenate([q0, q1]); zc = q.mean(1)[:, 2] / H
    tone = np.clip(np.r_[.12 + .45 * zc[:len(q0)] + rng.normal(0, .10, len(q0)), .28 + .5 * zc[len(q0):] + rng.normal(0, .2, n)], 0, 1)
    return dict(wv=np.zeros((0, 3), np.float32), wf=np.zeros((0, 4), np.int32), lq=q.astype(np.float32), tone=tone.astype(np.float32), h=np.float32(1), rad=np.float32(1))


LIB = dict(clumpA=[91, 92], clumpB=[93, 94], clumpC=[95, 96], clumpR=[97], banyan=[11, 12, 13, 14, 15], wood=[21, 22, 23, 24, 25], tier=[31, 32, 33], oval=[41, 42, 43], scrub=[51, 52, 53], shrub=[61, 62, 63], hedge=[71, 72], grass=[81, 82, 83])


def data(kind, seed):
    ASSETS.mkdir(parents=True, exist_ok=True)
    p = ASSETS / f"tree_{kind}_{seed}_v{VERSION}.npz"
    if not p.exists():
        d = build_clump(seed) if kind.startswith("clump") else build_shrub(seed, kind == "hedge") if kind in ("shrub", "hedge") else build_grass(seed) if kind == "grass" else build_tree(kind, seed)
        np.savez(p, **d)
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def mesh_object(name, d, leaf_mat, wood_mat):
    from fab.geo import Build
    b = Build()
    q = d["lq"]; n = len(q)
    # leaves borrow half of their shading (grass: nearly all of it from the lawn it stands in) from the crown they belong to: a tree then has a light top, a dark foot and an outline instead of being one blot
    top, rad = float(d["h"]), float(d["rad"]); c = q.mean(1); z = np.clip(c[:, 2] / max(top, .1), 0, 1); uv = np.repeat(np.stack([d["tone"], z], 1)[:, None], 4, 1)
    out = (c - [0, 0, top * .46]) / [rad ** 2, rad ** 2, (top * .54) ** 2]; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9); fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    back = (fn * out).sum(1) < 0; q = np.where(back[:, None, None], q[:, ::-1], q); fn = np.where(back[:, None], -fn, fn); nn = out * .85 + fn * .55 + [0, 0, .12] if top > .9 else out * .22 + fn * .22 + [0, 0, 1.0]; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    b.add(q.reshape(-1, 3), np.repeat(nn, 4, 0), np.arange(4 * n), np.full(n, 4), leaf_mat, uv.reshape(-1, 2))
    if len(d["wf"]):
        wv, wf = d["wv"], d["wf"]
        nn = np.zeros_like(wv); fn = np.cross(wv[wf[:, 1]] - wv[wf[:, 0]], wv[wf[:, 3]] - wv[wf[:, 0]])
        for k in range(4):
            np.add.at(nn, wf[:, k], fn)
        b.add(wv, nn + 1e-9, wf.reshape(-1), np.full(len(wf), 4), wood_mat)
    return b.object(name)


if __name__ == "__main__":
    import time
    for k, ss in LIB.items():
        for s in ss:
            t = time.time(); d = data(k, s); print(k, s, "leaves", len(d["lq"]), "wood quads", len(d["wf"]), "h %.1f r %.1f" % (d["h"], d["rad"]), "%.1fs" % (time.time() - t), flush=True)
