"""Shot 3 traffic: overhead vehicles on a track graph, simulated with real limits, then sampled once per frame.

5.0-5.3 m/s on straights, 1 m/s in the 0.5 m curves, +2.0 and -3.5 m/s2, one-way lanes, safe gaps, queues behind a stopped vehicle,
branch vehicles wait for a gap before they merge. The hero follows cleanroom_plan and everybody else gives way to it.
"""
import hashlib, inspect, json, math
from pathlib import Path
import numpy as np
import numba as nb
from scipy.ndimage import gaussian_filter1d
from . import cleanroom_plan as P

CACHE = Path(__file__).resolve().parent.parent / "work" / "assets" / "cleanroom"
WB, LEN = 0.38, 0.92                        # bogie spacing, vehicle length with bumpers
A_UP, A_DN = 2.0, 3.4
SUB = 6                                     # simulation steps per frame
WARM = 200                                  # frames simulated before frame 0
R = P.R_CURVE


# --------------------------------------------------------------------------------------------------- track graph
class Net:
    """Edges of constant curvature. nxt = (straight on, branch)."""

    def __init__(self):
        self.E = []
        self.cuts = {k: [] for k in P.LANES}
        self.links = []

    def edge(self, p, h, L, k, z, lane, vlim):
        self.E.append(dict(p=np.array(p, float), h=h, L=L, k=k, z=z, lane=lane, v=vlim, nxt=[-1, -1], inc=[]))
        return len(self.E) - 1

    def link(self, a, qa, b, qb, segs, name):
        """segs: list of ('L', length) and ('A', +1 left | -1 right). a or b may be None (track that ends out of sight)."""
        self.links.append((a, qa, b, qb, segs, name))
        if a:
            self.cuts[a].append((qa, "div", len(self.links) - 1))
        if b:
            self.cuts[b].append((qb, "mrg", len(self.links) - 1))

    def build(self, y0, y1):
        self.lane_edges = {}
        div, mrg = {}, {}
        for nm, (x, d, z) in P.LANES.items():
            lo, hi = sorted((d * y0, d * y1))
            qs = [lo] + sorted({c[0] for c in self.cuts[nm] if lo < c[0] < hi}) + [hi]
            ids = []
            for a, b in zip(qs, qs[1:]):
                ids.append(self.edge((x, d * a), 0.0 if d > 0 else math.pi, b - a, 0.0, z, nm, 5.3))
            for i, j in zip(ids, ids[1:]):
                self.E[i]["nxt"][0] = j; self.E[j]["inc"].append(i)
            for q, kind, li in self.cuts[nm]:
                if lo < q < hi:
                    k = qs.index(q)
                    (div if kind == "div" else mrg)[li] = (ids[k - 1], ids[k])
            self.lane_edges[nm] = (qs, ids)
        for li, (a, qa, b, qb, segs, name) in enumerate(self.links):
            if (a and li not in div) or (b and li not in mrg):
                continue
            if a:
                x, d, z = P.LANES[a]; p, h = np.array([x, d * qa]), (0.0 if d > 0 else math.pi)
            else:
                p, h, z = np.array(segs[0][1]), segs[0][2], P.Z_LOW
            prev = div[li][0] if a else -1
            for sg in segs:
                if sg[0] == "S":
                    continue
                L, k = (sg[1], 0.0) if sg[0] == "L" else (math.pi / 2 * R, sg[1] / R)
                e = self.edge(p, h, L, k, z, name, 1.0 if k else 5.3)
                if prev >= 0:
                    self.E[prev]["nxt"][1 if (a and prev == div[li][0]) else 0] = e
                    self.E[e]["inc"].append(prev)
                p, h = self.at(e, L)
                prev = e
            if b:
                self.E[prev]["nxt"][0] = mrg[li][1]; self.E[mrg[li][1]]["inc"].append(prev)
        return self

    def at(self, e, s):
        """Point and heading at arc length s. Heading 0 = +Y, positive = to the left."""
        E = self.E[e]; h, k = E["h"], E["k"]
        if k == 0:
            return E["p"] + s * np.array([-math.sin(h), math.cos(h)]), h
        h1 = h + k * s
        return E["p"] + np.array([math.cos(h1) - math.cos(h), math.sin(h1) - math.sin(h)]) / k, h1


def track(y0=-130.0, y1=345.0):
    n = Net()
    L4x, L3x = P.LANES["L4"][0], P.LANES["L3"][0]
    gap = L4x - L3x - 2 * R
    mid = 2 * P.LANES["L3"][0] - 2 * R
    # U-turn connectors: outer to inner lane, inner to outer lane, and across the middle
    for y in LINKS["43"]:                   # L4 -> L3, left and left
        n.link("L4", y, "L3", -y, [("A", 1), ("L", gap), ("A", 1)], "x43")
    for y in LINKS["34"]:                   # L3 -> L4
        n.link("L3", -y, "L4", y, [("A", 1), ("L", gap), ("A", 1)], "x34")
    for y in LINKS["21"]:                   # L2 -> L1
        n.link("L2", y, "L1", -y, [("A", 1), ("L", gap), ("A", 1)], "x21")
    for y in LINKS["12"]:                   # L1 -> L2
        n.link("L1", -y, "L2", y, [("A", 1), ("L", gap), ("A", 1)], "x12")
    for y in LINKS["23"]:                   # L2 -> L3, right and right
        n.link("L2", y, "L3", -y, [("A", -1), ("L", mid), ("A", -1)], "x23")
    for y in LINKS["32"]:                   # L3 -> L2
        n.link("L3", -y, "L2", y, [("A", -1), ("L", mid), ("A", -1)], "x32")
    deep = 26.0
    for y in P.BAYS_R:
        c = y + P.BAY_OPEN / 2
        a, b = c - P.BAY_RAIL, c + P.BAY_RAIL
        n.link("L4", a - R, "L4", b + R, [("A", -1), ("L", deep), ("A", 1), ("L", 2 * P.BAY_RAIL - 2 * R), ("A", 1), ("L", deep), ("A", -1)], f"bayR{y:.0f}")
    for y in P.BAYS_L:
        c = y + P.BAY_OPEN / 2
        a, b = c - P.BAY_RAIL, c + P.BAY_RAIL
        n.link("L1", -(b + R), "L1", -(a - R), [("A", -1), ("L", deep), ("A", 1), ("L", 2 * P.BAY_RAIL - 2 * R), ("A", 1), ("L", deep), ("A", -1)], f"bayL{y:.0f}")
    return n.build(y0, y1)


# y positions of the connectors. Near the lens they are placed by hand, farther away they follow the bays.
LINKS = {
    "43": [9.6, 31.4, 41.0, 60.5, 88.0, 117.0, 146.0, 175.0, 204.0],
    "34": [15.0, 36.2, 54.0, 75.0, 103.0, 131.0, 160.0, 189.0, 218.0],
    "21": [7.8, 22.6, 38.4, 66.0, 95.0, 124.0, 153.0, 182.0],
    "12": [-6.6, 17.4, 34.0, 52.4, 81.0, 110.0, 139.0, 168.0, 197.0],
    "23": [6.4, 24.6, 57.0, 85.0, 114.0, 143.0],
    "32": [12.4, 44.0, 71.0, 99.0, 128.0, 157.0],
}


# --------------------------------------------------------------------------------------------------- simulation
@nb.njit(cache=True)
def _follow(gap, vj, vi):
    """Speed at which I can still stop behind a vehicle whose front is `gap` ahead of mine and moves at vj."""
    q = vj * vj + 6.8 * (gap - 0.92 - 0.40 - 0.16 * vi)
    return math.sqrt(q) if q > 0 else 0.0


@nb.njit(cache=True)
def _sim(EL, EV, NX, PA, STOP, e, s, v, vmax, choice, st_e, st_s, st_T, prot, hero, HY, HE, HS, steps, sub, warm, dt, out_e, out_s, out_p, out_v):
    n = len(e)
    pe = -np.ones(n, np.int64)
    com = np.zeros(n, np.bool_)
    dwell = np.zeros(n)
    done = np.zeros(n, np.bool_)
    b = 3.4
    nv = np.zeros(n)
    for k in range(steps):
        for i in range(n):
            if i == hero or e[i] < 0:
                continue
            va = vmax[i]
            if EV[e[i]] < va:
                va = EV[e[i]]
            if pe[i] >= 0 and s[i] < 0.42 and EV[pe[i]] < va:
                va = EV[pe[i]]
            D = EL[e[i]] - s[i]
            cur = e[i]
            # vehicles on my own edge
            for j in range(n):
                if j != i and e[j] == cur and s[j] > s[i]:
                    va = min(va, _follow(s[j] - s[i], v[j], v[i]))
            if st_e[i] == cur and not done[i] and st_s[i] >= s[i] - 0.02:
                q = st_s[i] - s[i]
                va = min(va, math.sqrt(max(0.0, 2 * b * max(0.0, q - 0.001))))
                if q < 0.01 and v[i] < 0.08:
                    dwell[i] += dt
                    va = 0.0
                    if dwell[i] > st_T[i]:
                        done[i] = True
            while D < 13.0:
                nx = NX[cur, 1] if (NX[cur, 1] >= 0 and choice[i, cur]) else NX[cur, 0]
                if nx < 0:
                    break
                # a merge node ahead: partner edge
                pa = PA[cur]
                if pa >= 0 and (com[i] or not STOP[cur]):
                    for j in range(n):
                        if e[j] == pa and (com[j] or not STOP[pa]):
                            dj = EL[pa] - s[j]
                            if dj < D:
                                va = min(va, _follow(D - dj, min(v[j], 1.0) if STOP[pa] else v[j], v[i]))
                # stop line before a merge from a branch
                if STOP[cur] and not com[i]:
                    ok = True
                    q = pa
                    hop = 0
                    off = 0.0
                    while q >= 0 and hop < 4 and ok:
                        for j in range(n):
                            if e[j] == q:
                                dj = off + EL[q] - s[j]
                                lim = 26.0 if prot[j] else 8.5
                                if dj < lim and (v[j] > 0.3 or dj < 1.6):
                                    ok = False
                        off += EL[q]
                        # follow the lane upstream
                        up = -1
                        for r in range(NX.shape[0]):
                            if NX[r, 0] == q and not STOP[r]:
                                up = r
                        q = up
                        hop += 1
                    # room after the node
                    for j in range(n):
                        if e[j] == nx and s[j] < 1.5:
                            ok = False
                    at = D - EL[cur]                      # distance to the start of this edge
                    if ok and at < 0.25:
                        com[i] = True
                    if not com[i]:
                        va = min(va, math.sqrt(max(0.0, 2 * b * max(0.0, at - 0.12))) if at > 0 else va)
                lim = EV[nx]
                va = min(va, math.sqrt(lim * lim + 2 * b * max(0.0, D - 0.03)))
                # siblings at a branch that still overlap with my path
                sib = -1
                if NX[cur, 1] >= 0:
                    sib = NX[cur, 0] if nx == NX[cur, 1] else NX[cur, 1]
                for j in range(n):
                    if j == i:
                        continue
                    if e[j] == nx or (e[j] == sib and s[j] < 1.25):
                        va = min(va, _follow(D + s[j], v[j], v[i]))
                if st_e[i] == nx and not done[i]:
                    va = min(va, math.sqrt(2 * b * max(0.0, D + st_s[i] - 0.001)))
                D += EL[nx]
                cur = nx
            if v[i] < va:
                nv[i] = min(va, v[i] + 2.0 * dt)
            else:
                nv[i] = max(va, v[i] - 5.0 * dt)
        for i in range(n):
            if e[i] < 0:
                continue
            if i == hero:
                pe[i] = HE[k, 0] if HE[k, 0] != HE[k, 1] else pe[i]
                e[i] = HE[k, 1]; s[i] = HS[k]; v[i] = HY[k]
            else:
                v[i] = nv[i]
                s[i] += v[i] * dt
                while s[i] >= EL[e[i]]:
                    c = e[i]
                    nx = NX[c, 1] if (NX[c, 1] >= 0 and choice[i, c]) else NX[c, 0]
                    if nx < 0:
                        s[i] = EL[c] - 1e-6; v[i] = 0; break
                    s[i] -= EL[c]
                    pe[i] = c; e[i] = nx
                    if STOP[c]:
                        com[i] = False
            if k >= warm:
                out_e[k - warm, i] = e[i]; out_s[k - warm, i] = s[i]; out_p[k - warm, i] = pe[i]; out_v[k - warm, i] = v[i]


def simulate(seed=0, verbose=False):
    """-> dict(pos (frames, n, 4) x y z yaw for frames 0..F1+1, loaded, ident, hero, drop (frames, n), speed)."""
    rng = np.random.default_rng(seed)
    net = track()
    E = net.E
    EL = np.array([x["L"] for x in E]); EV = np.array([x["v"] for x in E])
    NX = np.array([x["nxt"] for x in E], np.int64)
    PA = -np.ones(len(E), np.int64); STOP = np.zeros(len(E), np.bool_)
    for i, x in enumerate(E):
        if len(x["inc"]) == 2:
            a, b = x["inc"]
            PA[a], PA[b] = b, a
            for q in (a, b):
                if E[q]["k"] != 0:
                    STOP[q] = True
    dt = 1.0 / (P.FPS * SUB)
    steps = (WARM + P.CUT + P.F1 + 2) * SUB                                   # the simulation has its own clock, P.CUT frames ahead of the film
    e, s, tag = [], [], []
    frame0 = -WARM

    def lane_at(nm, y):
        x, d, z = P.LANES[nm]
        qs, ids = net.lane_edges[nm]
        k = int(np.searchsorted(qs, d * y, side="right")) - 1
        k = min(max(k, 0), len(ids) - 1)
        return ids[k], d * y - qs[k]

    hero_start = float(P.hero_y(frame0 - P.CUT))
    head = {"L1": (6, 13), "L2": (6.5, 15), "L3": (6.0, 13), "L4": (7, 15), "U1": (7.5, 17), "U2": (6.5, 15)}
    hero = -1
    for nm, (x, d, z) in P.LANES.items():
        y = -126.0 + rng.uniform(0, 8)
        ys = []
        while y < 340:
            ys.append(y); y += rng.uniform(*head[nm])
        if nm == "L4":
            ys = [q for q in ys if not hero_start - 13 < q < hero_start + 14]
            hero = len(e) + len(ys)
            ys.append(hero_start)
        for q in ys:
            a, b = lane_at(nm, q); e.append(a); s.append(b); tag.append((nm, q))
    # bay loops start with a few vehicles of their own
    for i, x in enumerate(E):
        if x["lane"].startswith("bay") and x["k"] == 0 and x["L"] > 5:
            for q in np.arange(2.5, 24, 1.0):
                if rng.random() < 0.09 and not (e and e[-1] == i and q - s[-1] < 3):
                    e.append(i); s.append(q); tag.append(("bay", q))
    n = len(e)
    e, s = np.array(e, np.int64), np.array(s, float)
    v = np.array([5.0 if t[0] != "bay" else 2.0 for t in tag])
    vmax = rng.uniform(4.95, 5.3, n)
    choice = np.zeros((n, len(E)), np.bool_)
    for k in range(len(E)):
        if NX[k, 1] >= 0:
            p = {"L1": 0.16, "L2": 0.14, "L3": 0.15, "L4": 0.17}.get(E[k]["lane"], 0)
            choice[:, k] = rng.random(n) < p
    # the hero and everyone who will be near the hero on its lane go straight on
    choice[hero] = False
    prot = np.zeros(n, np.bool_); prot[hero] = True
    for i, t in enumerate(tag):
        if t[0] == "L4" and hero_start < t[1] < hero_start + 62:
            choice[i] = False; vmax[i] = 5.3; prot[i] = True
        if t[0] == "L4" and hero_start - 16 < t[1] < hero_start:
            choice[i] = False
    st_e, st_s, st_T = -np.ones(n, np.int64), np.zeros(n), np.zeros(n)
    stops = []
    for nm, y, i_near, T in STOPS:
        cand = [i for i, t in enumerate(tag) if t[0] == nm]
        d = P.LANES[nm][1]
        # the vehicle that would pass there at the wanted frame if it cruised all the time
        want = y - d * 5.1 * (WARM + i_near) / P.FPS
        i = min(cand, key=lambda q: abs(tag[q][1] - want))
        if i == hero:
            continue
        st_e[i], st_s[i] = lane_at(nm, y); st_T[i] = T; choice[i] = False
        stops.append((i, y))
    for i, t in enumerate(tag):                           # some vehicles in the bays stand and work
        if t[0] == "bay" and rng.random() < 0.55:
            st_e[i], st_s[i], st_T[i] = e[i], min(s[i] + rng.uniform(1, 12), EL[e[i]] - 1), 99
    HF = np.arange(steps) / SUB + frame0
    hy = P.hero_y(HF - P.CUT)
    HE = np.zeros((steps, 2), np.int64); HS = np.zeros(steps)
    for k in range(steps):
        HE[k, 1], HS[k] = lane_at("L4", hy[k])
        HE[k, 0] = HE[k - 1, 1] if k and HE[k - 1, 1] != HE[k, 1] else HE[k, 1]
    HV = np.gradient(hy) * SUB * P.FPS
    ns = steps - WARM * SUB
    oe, os_, op, ov = (np.zeros((ns, n), t) for t in (np.int64, float, np.int64, float))
    _sim(EL, EV, NX, PA, STOP, e, s, v, vmax, choice, st_e, st_s, st_T, prot, hero, HV, HE, HS, steps, SUB, WARM * SUB, dt, oe, os_, op, ov)
    P0 = np.array([x["p"] for x in E]); H0 = np.array([x["h"] for x in E]); K0 = np.array([x["k"] for x in E]); Z0 = np.array([x["z"] for x in E])

    def pt(ed, sv):
        h, k = H0[ed], K0[ed]
        h1 = h + k * sv
        kk = np.where(k == 0, 1, k)
        st = np.stack([-np.sin(h) * sv, np.cos(h) * sv], -1)
        ar = np.stack([(np.cos(h1) - np.cos(h)) / kk, (np.sin(h1) - np.sin(h)) / kk], -1)
        return P0[ed] + np.where((k == 0)[..., None], st, ar)
    fr = pt(oe, os_)
    back = os_ - WB
    use_prev = (back < 0) & (op >= 0)
    rr = np.where(use_prev[..., None], pt(np.maximum(op, 0), EL[np.maximum(op, 0)] + back), pt(oe, back))
    mid = (fr + rr) / 2
    dvec = fr - rr
    yaw = np.unwrap(np.arctan2(-dvec[..., 0], dvec[..., 1]), axis=0)
    sg = 0.075 * P.FPS * SUB
    mid = gaussian_filter1d(mid, sg, axis=0, mode="nearest")
    yaw = gaussian_filter1d(yaw, sg, axis=0, mode="nearest")
    vel = gaussian_filter1d(ov, sg, axis=0, mode="nearest")
    at = (np.arange(0, P.F1 + 2) + P.CUT) * SUB
    pos = np.zeros((len(at), n, 4), np.float32)
    pos[..., :2] = mid[at]; pos[..., 2] = Z0[oe[at]]; pos[..., 3] = yaw[at]
    pos[:, hero, 0] = P.HERO_X; pos[:, hero, 1] = P.hero_y(np.arange(0, P.F1 + 2)); pos[:, hero, 3] = 0
    # the express lanes touch nothing else, so each can be slid as a whole: one vehicle of each crosses under the lens as we fall
    for nm, f in (("U2", 8.5), ("U1", 5.5)):
        m = np.array([t[0] == nm for t in tag]); q = pos[int(f)][:, 1] * 0.5 + pos[int(f) + 1][:, 1] * 0.5
        i = np.where(m)[0][np.argmin(np.abs(q[m] - P.Y_IN))]; pos[:, m, 1] += P.Y_IN - q[i]
    # single vehicles that would hide the hero or push into the lens beside it run a little ahead of the simulation, or behind it: same rail, same speed, frames
    fr0 = np.arange(0, P.F1 + 2, dtype=float)
    for i, keys in AHEAD.items():
        kf, kv = np.array(sorted(keys.items()), float).T
        clock = fr0 + P.CUT; j = np.clip(np.searchsorted(kf, clock, "right") - 1, 0, len(kf) - 2)
        df = kv[j] + (kv[j + 1] - kv[j]) * P.smooth((clock - kf[j]) / (kf[j + 1] - kf[j]))
        q, t = pos[:, i].astype(float), fr0 + df
        for c in range(4):
            e = q[-1, c] - q[-2, c]; a = q[1, c] - q[0, c]
            pos[:, i, c] = np.interp(t, fr0, q[:, c]) + np.maximum(t - fr0[-1], 0) * e + np.minimum(t, 0) * a
    loaded = rng.random(n) < 0.66
    loaded[hero] = True
    # hoisting while standing over a port
    drop = np.zeros((len(at), n), np.float32)
    for i, y in stops:
        sp = vel[at, i]
        arr = np.where((sp < 0.02) & (np.abs(pos[:, i, 1] - y) < 0.05))[0]
        if len(arr):
            phase = 40.0 if arr[0] == 0 else 0.0
            f = np.arange(len(at), dtype=float)
            t = np.clip((f - arr[0] + phase - 10) / 100.0, 0, 1)
            drop[:, i] = P.LIFT * P.smooth(t)
            loaded[i] = True
    drop[:, hero] = P.hero_drop(np.arange(0, P.F1 + 2))
    ident = rng.permutation(900)[:n] + 100
    if verbose:
        print(f"{n} vehicles, {len(E)} edges, hero {hero}, stops {stops}")
    return dict(pos=pos, loaded=loaded, ident=ident, hero=hero, drop=drop, speed=vel[at].astype(np.float32), tag=np.array([t[0] for t in tag]))


class Loop:
    """A closed oval of rail behind the scanner, on its own. Vehicles are time-shifted copies of one periodic run, so they can never meet."""

    def __init__(self, x0=11.2, x1=13.8, y0=23.2, y1=45.0, z=P.Z_LOW):
        n = Net(); self.E = n.E; w = x1 - x0 - 2 * R; h = 0.0; p = (x0, y0)
        for L, k in ((y1 - y0, 0), (math.pi / 2 * R, -1 / R), (w, 0), (math.pi / 2 * R, -1 / R)) * 2:
            e = n.edge(p, h, L, k, z, "oval", 1.0 if k else 5.0); p, h = n.at(e, L)
        m = len(self.E)
        for i, e in enumerate(self.E):
            e["nxt"][0] = (i + 1) % m; e["inc"].append((i - 1) % m)
        self.at, self.cuts = n.at, {}
        # speed along the oval: 1 m/s in the curves and between them, 5 on the long sides, limited by +2 / -3.5 m/s2
        S = np.cumsum([0] + [e["L"] for e in self.E]); self.S = S
        s = np.linspace(0, S[-1], 8001); v = np.full(len(s), 4.8)
        for i, e in enumerate(self.E):
            if e["L"] < 3:
                v[(s >= S[i] - .05) & (s <= S[i + 1] + .3)] = 1.0
        ds = s[1]
        for _ in range(2):
            for i in range(len(s)):
                v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * 1.9 * ds))
            for i in range(len(s) - 1, -1, -1):
                v[i] = min(v[i], math.sqrt(v[(i + 1) % len(s)] ** 2 + 2 * 3.3 * ds))
        t = np.r_[0, np.cumsum(ds / ((v[1:] + v[:-1]) / 2))]; self.T = t[-1]
        self.s_of_t = lambda q: np.interp(np.mod(q, self.T), t, s)

    def pt(self, s):
        s = np.mod(s, self.S[-1]); i = np.clip(np.searchsorted(self.S, s, "right") - 1, 0, len(self.E) - 1)
        out = np.zeros((len(s), 2))
        for k in range(len(s)):
            out[k] = self.at(int(i[k]), float(s[k] - self.S[i[k]]))[0]
        return out

    def run(self, n=7, seed=2):
        """-> list of (frames, 4) x y z yaw arrays, and loaded flags."""
        r = np.random.default_rng(seed); fr = (np.arange(0, P.F1 + 2) + P.CUT) / P.FPS; res = []
        gap = self.T / n; ph = gap * np.arange(n) + r.uniform(-.18, .18, n) * gap
        for q in ph:
            s = gaussian_filter1d(np.unwrap(self.s_of_t(fr + q) / self.S[-1] * 2 * math.pi) / (2 * math.pi) * self.S[-1], 1.4, mode="nearest")
            a, b = self.pt(s), self.pt(s - WB); d = a - b; yaw = np.unwrap(np.arctan2(-d[:, 0], d[:, 1]))
            res.append(np.c_[(a + b) / 2, np.full(len(fr), P.Z_LOW), gaussian_filter1d(yaw, 1.2, mode="nearest")])
        return res, r.random(n) < .7


# vehicle number -> {frame of the simulation: frames it is ahead of it}
AHEAD = {107: {0: -10, 999: -10}, 108: {0: 24, 999: 24}, 59: {0: 9, 999: 9}, 152: {0: 13, 999: 13}, 12: {0: -11, 150: -11, 195: -3, 999: -3}, 55: {0: -11, 150: -11, 195: -3, 999: -3}, 103: {28: 6, 56: 22, 112: 22, 165: 2}}

# lane, y of the port, frame at which it should arrive there, seconds it stands
STOPS = [("L1", 13.0, 20, 5.5), ("L1", 47.5, 60, 60), ("L4", 110.0, 30, 5.0), ("L1", 88.0, 90, 60)]


def collisions(d):
    """Smallest free distance between any two vehicle bodies on the same level, per frame."""
    pos = d["pos"]; worst = (9e9, None)
    hits = []
    for f in range(len(pos)):
        p = pos[f]
        dx = p[:, None, 0] - p[None, :, 0]; dy = p[:, None, 1] - p[None, :, 1]; dz = np.abs(p[:, None, 2] - p[None, :, 2])
        i, j = np.where((np.triu(np.ones(dx.shape, bool), 1)) & (np.hypot(dx, dy) < 1.05) & (dz < 0.5))
        for a, b in zip(i, j):
            g = obb_gap(p[a], p[b])
            if g < worst[0]:
                worst = (g, (f, int(a), int(b)))
            if g <= 0:
                hits.append((f, int(a), int(b), float(g)))
    return worst, hits


def obb_gap(a, b, hx=0.225, hy=0.45):
    """Separating-axis distance between two vehicle footprints (negative = overlap)."""
    def ax(t):
        return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    A, B = ax(a[3]), ax(b[3]); d = np.array([b[0] - a[0], b[1] - a[1]])
    g = -9
    for u in (*A, *B):
        ra = hx * abs(A[0] @ u) + hy * abs(A[1] @ u); rb = hx * abs(B[0] @ u) + hy * abs(B[1] @ u)
        g = max(g, abs(d @ u) - ra - rb)
    return g


SEED = 0


def load(seed=None):
    """Simulation result, cached on disk under a hash of the code that made it."""
    seed = SEED if seed is None else seed
    key = hashlib.md5((inspect.getsource(P) + Path(__file__).read_text() + str(seed)).encode()).hexdigest()[:12]
    p = CACHE / f"traffic_{key}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["hero"] = int(d["hero"])
        return d
    d = simulate(seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("traffic_*.npz"):
        old.unlink()
    np.savez_compressed(p, **d)
    return d
