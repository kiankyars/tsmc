"""Shot 3 rails: twin C-section beams swept along every edge of the traffic graph, real switches (gap + pointed nose), hangers, cables, tags."""
import math
import numpy as np
from . import cleanroom_plan as P, cleanroom_traffic as T
from .cleanroom_kit import B, LIB, instances, place, rrect

A, C, WALL = 0.210, 0.078, 0.172            # outer face, slot edge, inside of the side wall
HT, LIP = 0.155, 0.020                      # height of a beam, thickness of the running lip
R = P.R_CURVE
JOINT = 3.6
Y1 = math.sqrt(4 * R * A)                   # where the two beams of a switch have parted completely
T1 = math.acos((R - A) / (R + A))
YN = math.sqrt(4 * R * C)                   # tip of the nose
TN = math.acos((R - C) / (R + C))

# closed section of the right-hand beam, counter-clockwise seen along the direction of travel (x right, z up)
SEC = np.array([(C, .003), (C + .003, 0), (.206, 0), (A, .004), (A, .038), (.2045, .0415), (.2045, .0505), (A, .054), (A, .101), (.2045, .1045), (.2045, .1135), (A, .117), (A, .151), (.206, HT), (.176, HT), (WALL, .151),
                (WALL, .100), (.166, .097), (.166, .088), (WALL, .085), (WALL, .024), (.168, LIP), (C + .003, LIP), (C, LIP - .003)])
V_AROUND = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[SEC, SEC[:1]], axis=0), axis=1))]
UPPER = SEC                                  # same section everywhere


def path_points(E, s0, s1, off, step=math.radians(5.0)):
    """Points and right-hand normals along an edge, shifted `off` to the right of travel."""
    k = E["k"]
    n = 2 if k == 0 else max(2, int(math.ceil((s1 - s0) * abs(k) / step)) + 1)
    s = np.linspace(s0, s1, n)
    h = E["h"] + k * s
    if k == 0:
        c = E["p"] + s[:, None] * np.array([-math.sin(E["h"]), math.cos(E["h"])])
    else:
        c = E["p"] + np.stack([np.cos(h) - math.cos(E["h"]), np.sin(h) - math.sin(E["h"])], 1) / k
    rt = np.stack([np.cos(h), np.sin(h)], 1)
    return c + rt * off, rt, s


def sweep(b, E, s0, s1, side, mat, sec=SEC, u0=0.0):
    """One beam. side = +1 right, -1 left of travel."""
    if s1 - s0 < 1e-3:
        return
    c, rt, s = path_points(E, s0, s1, 0.0)
    z = E["z"]
    Q = sec if side > 0 else (sec * [-1, 1])[::-1]
    rings = c[:, None, :] + rt[:, None, :] * Q[None, :, 0:1]
    rings = np.concatenate([rings, np.broadcast_to(z + Q[None, :, 1:2], (len(c), len(Q), 1))], 2)
    va = V_AROUND[:-1] if side > 0 else V_AROUND[:-1][::-1]
    # section counter-clockwise looking along travel gives inward normals, so run it backwards
    b.loft(rings[:, ::-1], mat, 28, True, True, True, uv=(s + u0, va[::-1].copy()))


def frog(b, node, h, side, z, mat, forward=True):
    """The pointed nose of a switch. node = where the curve leaves the straight, h = heading, side = +1 branch to the right.
    forward False: a merge, the same thing seen the other way round."""
    t = np.linspace(TN, T1, 9)
    arc = np.stack([R - (R + C) * np.cos(t), (R + C) * np.sin(t)], 1)
    tip = np.array([[C, YN]])
    poly = np.r_[tip + [[0.004, 0.012]], arc[1:], [[A, Y1]], [[C, Y1]]]
    fy = 1.0 if forward else -1.0
    f = np.array([-math.sin(h), math.cos(h)]); r = np.array([math.cos(h), math.sin(h)])
    q = np.asarray(node)[None] + poly[:, 0:1] * side * r + poly[:, 1:2] * fy * f
    a = np.roll(q, -1, 0)
    if (q[:, 0] * a[:, 1] - a[:, 0] * q[:, 1]).sum() < 0:
        q = q[::-1]
    from .cleanroom_kit import inset
    b.body(q, [(z, .0025), (z + .0025, 0), (z + LIP - .002, 0), (z + LIP, .002)], mat, True, True, 25)


def rails(net, ylim=(-30.0, 250.0), name="rails"):
    """All beams as two meshes (near and far have the same section)."""
    L = LIB; b = B(); g = B()
    E = net.E
    hang = []                                # hanger positions: x, y, yaw, z
    for i, e in enumerate(E):
        L0 = e["L"]
        ends = np.array([net.at(i, 0.0)[0], net.at(i, L0)[0]])
        if ends[:, 1].max() < ylim[0] or ends[:, 1].min() > ylim[1]:
            continue
        s_lo, s_hi = 0.0, L0
        if e["k"] == 0 and e["lane"] in P.LANES:                     # clip long lanes to the part we can see
            d = 1 if math.cos(e["h"]) > 0 else -1
            y0 = e["p"][1]; a, c = sorted(((ylim[0] - y0) * d, (ylim[1] - y0) * d))
            s_lo, s_hi = max(0.0, a), min(L0, c)
            if s_hi <= s_lo:
                continue
        # trims per side (+1 right, -1 left) at both ends
        t0, t1 = {1: s_lo, -1: s_lo}, {1: s_hi, -1: s_hi}
        for p in e["inc"]:
            sib = [q for q in E[p]["nxt"] if q >= 0]
            if len(sib) == 2:
                br = E[E[p]["nxt"][1]]; side = -1 if br["k"] > 0 else 1
                if e["k"] == 0 and i == E[p]["nxt"][0]:
                    t0[side] = max(s_lo, Y1)
                    if s_lo == 0:
                        frog(b, e["p"], e["h"], side, e["z"], L["steelx"], True)
                elif i == E[p]["nxt"][1]:
                    t0[-side] = R * T1
        for nx in e["nxt"]:
            if nx >= 0 and len(E[nx]["inc"]) == 2:
                oth = [q for q in E[nx]["inc"] if q != i][0]
                arc = e if e["k"] else E[oth]
                side = -1 if arc["k"] > 0 else 1
                if e["k"] == 0 and arc is not e:
                    t1[side] = min(s_hi, L0 - Y1)
                    if s_hi == L0:
                        frog(b, net.at(i, L0)[0], e["h"], side, e["z"], L["steelx"], False)
                elif arc is e:
                    t1[-side] = L0 - R * T1
        for side in (-1, 1):
            a, c = t0[side], t1[side]
            if c - a < .002:
                continue
            if e["k"] == 0:
                cuts = np.arange(math.ceil((a + .3) / JOINT) * JOINT, c - .3, JOINT)
                q = np.r_[a, cuts, c]
                for s0, s1 in zip(q[:-1], q[1:]):
                    sweep(b, e, s0 + (.0008 if s0 > a else 0), s1 - (.0008 if s1 < c else 0), side, L["rail"])
                if len(cuts):                                        # joint plates with four bolts
                    ctr, rt, _ = path_points(e, 0, 1, 0)
                    f = np.array([-math.sin(e["h"]), math.cos(e["h"])]); r = np.array([math.cos(e["h"]), math.sin(e["h"])])
                    pc = e["p"] + cuts[:, None] * f + side * r * (A + .0015)
                    g.boxes(np.c_[pc, np.full(len(pc), e["z"] + .0775)], [[.0035, .16, .036]], L["alu"], .001, rotz=e["h"])
                    for dy in (-.06, -.025, .025, .06):
                        qv = pc + f * dy
                        g.cyls(np.c_[qv, np.full(len(qv), e["z"] + .0775)], np.c_[qv + side * r * .005, np.full(len(qv), e["z"] + .0775)], .0055, L["zinc"], 8)
            else:
                sweep(b, e, a, c, side, L["rail"])
        # power and signal carrier inside the slot, seen as a dark line from below, and a tray on top
        for side in (-1, 1):
            if e["k"] == 0:
                sweep_box(g, e, s_lo + (.45 if e["inc"] and s_lo == 0 else 0), s_hi - .0, side * .1585, .015, .046, .080, L["black"])
                sweep_box(g, e, s_lo + (.45 if e["inc"] and s_lo == 0 else 0), s_hi - .0, side * .1505, .003, .057, .0645, L["hvline"])
            else:
                sweep_box(g, e, .02, L0 - .02, side * .1585, .015, .046, .080, L["black"])
        # hangers
        if e["k"] == 0:
            n0 = (s_hi - s_lo)
            if n0 > .9:
                f = np.array([-math.sin(e["h"]), math.cos(e["h"])])
                if e["lane"] in P.LANES:                             # on the 1.2 m ceiling grid
                    d = 1 if math.cos(e["h"]) > 0 else -1
                    y0, y1 = sorted((e["p"][1] + d * s_lo, e["p"][1] + d * s_hi))
                    ys = np.arange(math.ceil((y0 + .02 - .2) / 1.2) * 1.2 + .2, y1, 1.2)
                    hang += [(e["p"][0], y, 0.0, e["z"]) for y in ys]
                else:
                    m = max(1, int(round(n0 / 1.2))); s = (np.arange(m) + .5) * n0 / m
                    hang += [(*(e["p"] + q * f), e["h"], e["z"]) for q in s]
    beams = b.object(name); extra = g.object(name + "_parts")
    return np.array(hang), beams, extra


def sweep_box(b, E, s0, s1, off, w, z0, z1, mat):
    if s1 - s0 < .05:
        return
    c, rt, s = path_points(E, s0, s1, off)
    sec = np.array([(-w / 2, z0), (-w / 2, z1), (w / 2, z1), (w / 2, z0)])
    rings = c[:, None, :] + rt[:, None, :] * sec[None, :, 0:1]
    rings = np.concatenate([rings, np.broadcast_to(E["z"] + sec[None, :, 1:2], (len(c), 4, 1))], 2)
    b.loft(rings, mat, 20, True, True, True)


def yoke(rod, brace=False, low=False):
    """Cross arm over the rail with threaded rods up to the ceiling. Origin at rail underside, x across."""
    L = LIB; b = B(); z = HT + .004
    b.box(-.285, .285, -.0205, .0205, z, z + .041, L["zinc"], .002)                     # strut channel
    b.box(-.275, .275, -.0110, .0110, z + .0405, z + .0416, L["void"], .0)
    for s in (-1, 1):
        x = s * .245
        b.cyls([[x, 0, z - .035]], [[x, 0, rod]], .0058, L["zinc"], 8)
        for q in (z - .012, z + .050):
            b.cyls([[x, 0, q]], [[x, 0, q + .010]], .0125, L["zinc"], 6)
        b.boxes([[x, 0, z + .046]], [[.044, .040, .005]], L["zinc"], .001)
        b.boxes([[s * .191, 0, z - .003]], [[.036, .060, .008]], L["alu"], .0015)
        b.cyls([[s * .191, dy, z + .0] for dy in (-.018, .018)], [[s * .191, dy, z + .012] for dy in (-.018, .018)], .006, L["zinc"], 6)
        if rod - z > .5:
            b.cyls([[x, 0, rod - .012]], [[x, 0, rod - .001]], .013, L["zinc"], 6); b.boxes([[x, 0, rod - .003]], [[.075, .055, .006]], L["alu"], .001)
    b.box(-.030, .030, -.016, .016, z - .012, z, L["black"], .001)                       # carries the upper guide
    if brace:
        b.cyls([[-.245, 0, z + .06]], [[.245, 0, rod - .05]], .0045, L["zinc"], 6)
        b.cyls([[.245, .012, z + .06]], [[-.245, .012, rod - .05]], .0045, L["zinc"], 6)
    return b


def clip(kind):
    """Small things on the outside of a beam: cable clip, tag, sensor box. Origin on the outer face, +x outward."""
    L = LIB; b = B()
    if kind == 0:
        b.box(0, .012, -.016, .016, .060, .096, L["white3"], .002); b.tube([[.012, -.6, .078], [.012, .6, .078]], .0045, L["lgrey"], 6)
    elif kind == 1:
        b.box(0, .0015, -.040, .040, .062, .094, L["yellow"], .0003); b.box(.0014, .0018, -.030, .030, .070, .086, L["void"], 0)
    elif kind == 2:
        b.box(0, .0015, -.030, .030, .064, .092, L["redbtn"], .0003)
    elif kind == 3:
        b.box(0, .036, -.045, .045, .030, .125, L["black"], .003); b.boxes([[.0362, .02, .1], [.0362, .005, .1]], [[.001, .005, .005]], L["led_g"], 0)
        b.tube([[.018, .0, .125], [.018, .0, .20], [-.03, .02, .22]], .004, L["rubber"], 6, fillet=.02)
    elif kind == 4:
        b.box(0, .0015, -.028, .028, .064, .092, L["white3"], .0003); b.box(.0014, .0018, -.020, .020, .071, .085, L["navy"], 0)
    return b


def build(seed=3):
    """Everything on and above the rails. -> net"""
    net = T.track()
    hang, _, _ = rails(net)
    oval = T.Loop(); hang = np.r_[hang, rails(oval, name="oval")[0]]
    r = np.random.default_rng(seed)
    # hangers, one instancer per tier and ceiling
    near = np.abs(hang[:, 0]) < P.X_SOFFIT
    up = hang[:, 3] > 5.5
    for nm, m, rod in (("low", near & ~up, P.Z_CEIL - P.Z_LOW), ("bay", ~near, P.Z_BAY - P.Z_LOW), ("up", up, P.Z_CEIL - P.Z_UP)):
        q = hang[m]
        if not len(q):
            continue
        src = [yoke(rod).object(f"yoke_{nm}0")] + ([yoke(rod, True).object(f"yoke_{nm}1")] if nm == "low" else [])
        idx = (r.random(len(q)) < .16).astype(int) if len(src) > 1 else None
        instances(f"yokes_{nm}", src, np.c_[q[:, :2], q[:, 3]], np.c_[np.zeros((len(q), 2)), q[:, 2]], index=idx)
    # small parts along the lanes
    pos, rot, idx = [], [], []
    for nm, (x, d, z) in P.LANES.items():
        for s in (-1, 1):
            y = -20.0
            while y < 150:
                y += r.choice([.6, 1.2, 1.8, 2.4]) if y < 60 else 3.6
                k = r.choice([0, 0, 0, 1, 2, 3, 4], p=[.2, .15, .15, .12, .08, .12, .18])
                if any(abs(y - q) < .75 for q, *_ in net.cuts[nm]) or any(abs(y + q) < .75 for q, *_ in net.cuts[nm]):
                    continue
                pos.append((x + s * A, y, z)); rot.append((0, 0, 0 if s > 0 else math.pi)); idx.append(k)
    instances("rail_clips", [clip(k).object(f"clip{k}") for k in range(5)], pos, rot, index=idx)
    return net
