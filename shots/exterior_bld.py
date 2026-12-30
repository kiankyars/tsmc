"""Buildings: fab blocks with barcode walls, curved office with lit rooms, teal slab, crescent canopy and arcade, bridges."""
import math
import numpy as np
from fab.geo import Build, rrect
from . import exterior_plan as P
from .exterior_lean import Lean, lean

D2R = math.pi / 180


def pol(r, deg, z=None):
    a = np.radians(deg)
    q = np.stack([r * np.cos(a), r * np.sin(a)], -1)
    return q if z is None else np.concatenate([q, np.full((*q.shape[:-1], 1), z)], -1)


def wall_quads(b, p, q, z0, z1, mat):
    """Vertical quads from p to q (n,2). Outside is to the right of p->q."""
    p, q = np.asarray(p, float).reshape(-1, 2), np.asarray(q, float).reshape(-1, 2)
    n = len(p); z0, z1 = np.broadcast_to(z0, (n,)), np.broadcast_to(z1, (n,))
    c = np.stack([np.c_[p, z0], np.c_[q, z0], np.c_[q, z1], np.c_[p, z1]], 1)
    b.quads(c, mat)


# ------------------------------------------------------------------------------------------------- windows
def ribbon(bs, bi, T, path, z0, z1, seed, floor=None, ceil=None, depth=7.5, glass="glass", frame="char", on=.74, warm=.10, level=1.15, rooms=(4, 14), transom=.36, mull=.07, desks=True, every=1):
    """Lit rooms behind a strip of glass. path (n,2) in window modules, outside on the right-hand side."""
    rng = np.random.default_rng(seed)
    path = np.asarray(path, float); n = len(path) - 1
    d = np.diff(path, axis=0); ln = np.linalg.norm(d, axis=1, keepdims=True); d = d / ln; ln = ln[:, 0]
    nv = np.stack([d[:, 1], -d[:, 0]], 1)                                       # outward
    vn = np.zeros((n + 1, 2)); vn[:-1] += nv; vn[1:] += nv; vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    fl = z0 - .95 if floor is None else floor; ce = z1 + .35 if ceil is None else ceil
    gl = path - vn * .16
    wall_quads(bs, gl[:-1], gl[1:], z0, z1, T[glass])
    # mullions and transoms
    k = np.arange(0, n + 1, every)
    ang = np.arctan2(vn[k][:, 1], vn[k][:, 0])
    c = path[k] - vn[k] * .10
    bs.boxes(np.c_[c, np.full(len(k), (z0 + z1) / 2)], np.tile([.14, mull, z1 - z0], (len(k), 1)), T[frame], .006, rotz=ang)
    mid = (path[:-1] + path[1:]) / 2 - nv * .10; an = np.arctan2(nv[:, 1], nv[:, 0])
    for zz, h in ((z0, .08), (z1, .08)) + (((z0 + (z1 - z0) * (1 - transom), .05),) if transom else ()):
        bs.boxes(np.c_[mid, np.full(n, zz)], np.c_[np.full(n, .13), ln + .02, np.full(n, h)], T[frame], .005, rotz=an)
    # structure: a column every fifth or sixth window just behind the glass, a broader mullion in front of it
    kc = np.arange(2, n, 6 if ln.mean() < 1.6 else 4)
    if desks and len(kc): cc = path[kc] - vn[kc] * 1.05; bs.boxes(np.c_[cc, np.full(len(kc), (fl + ce) / 2)], [[.62, .62, ce - fl]], T["mgrey"], .02, rotz=np.arctan2(vn[kc][:, 1], vn[kc][:, 0])); bs.boxes(np.c_[path[kc] - vn[kc] * .08, np.full(len(kc), (z0 + z1) / 2)], [[.18, .20, z1 - z0]], T[frame], .006, rotz=np.arctan2(vn[kc][:, 1], vn[kc][:, 0]))
    # rooms
    i = 0; quads, uv = [], []
    def quad(a, b, c_, d_, lv, tm):
        quads.append([a, b, c_, d_]); uv.append([(lv, tm)] * 4 if np.isscalar(lv) else [(x, tm) for x in lv])
    v3 = lambda p2, z: (p2[0], p2[1], z)
    while i < n:
        m = int(rng.integers(rooms[0], rooms[1])); j = min(n, i + m)
        if n - j < rooms[0] // 2: j = n
        u = rng.random(); lit = rng.random() < on
        lv = level * rng.uniform(.70, 1.25) if lit else level * rng.choice([.015, .03, .10], p=[.5, .3, .2])
        tm = float(np.clip(rng.normal(.28, .08), .05, .5)) if rng.random() > warm else float(rng.uniform(.6, .85))
        dp = depth * rng.uniform(.62, 1.0)
        A, B = path[i:j], path[i + 1:j + 1]; NA, NB = vn[i:j], vn[i + 1:j + 1]
        for q in range(j - i):
            a0, b0 = A[q] - NA[q] * .3, B[q] - NB[q] * .3; a1, b1 = A[q] - NA[q] * dp, B[q] - NB[q] * dp
            am, bm = A[q] - NA[q] * dp * .5, B[q] - NB[q] * dp * .5
            g = .92 + .16 * rng.random(); pool = 1.35 if (i + q) % 2 == 0 else .62                                      # a pool of light under every lamp, darker carpet between them
            quad(v3(a0, fl), v3(b0, fl), v3(bm, fl), v3(am, fl), (lv * .30, lv * .30, lv * .52 * pool, lv * .52 * pool), tm)       # carpet
            quad(v3(am, fl), v3(bm, fl), v3(b1, fl), v3(a1, fl), (lv * .52 * pool, lv * .52 * pool, lv * .34, lv * .34), tm)
            quad(v3(a1, fl), v3(b1, fl), v3(b1, ce), v3(a1, ce), (lv * .62 * g, lv * .62 * g, lv * 1.05 * g, lv * 1.05 * g), tm)      # back wall
            quad(v3(b0, ce), v3(a0, ce), v3(a1, ce), v3(b1, ce), lv * .52, tm)                                         # ceiling
            if lit and (i + q) % 2 == 0:                                                                             # linear lamps under it
                for t in (.24, .55, .84):
                    if t * depth > dp: continue
                    e0, e1 = A[q] - NA[q] * dp * t, B[q] - NB[q] * dp * t; w = (e1 - e0); s0, s1 = e0 + w * .12, e0 + w * .88; h = NA[q] * .10
                    quad(v3(s1 + h, ce - .05), v3(s0 + h, ce - .05), v3(s0 - h, ce - .05), v3(s1 - h, ce - .05), lv * 9.0, tm)
        # side partitions
        for e, s in ((i, 1), (j, -1)):
            a, b_ = path[e] - vn[e] * .3, path[e] - vn[e] * dp
            aa, bb = (a, b_) if s > 0 else (b_, a)
            quad(v3(aa, fl), v3(bb, fl), v3(bb, ce), v3(aa, ce), lv * rng.uniform(.5, .8), tm)
        # furniture: desk runs, screens, cupboards
        if desks and lit:
            for t in (.22, .50, .78):
                if rng.random() < .2: continue
                for q in range(i, j):
                    if rng.random() < .28: continue
                    c0 = (path[q] + path[q + 1]) / 2 - nv[q] * dp * t; a_ = math.atan2(nv[q][1], nv[q][0])
                    ca, sa = math.cos(a_), math.sin(a_); hx, hy = .38, ln[q] * .40
                    cs = [(c0[0] + sx * hx * ca - sy * hy * sa, c0[1] + sx * hx * sa + sy * hy * ca) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    top = fl + .74; L = lv * rng.choice([.30, .62, 1.25], p=[.30, .40, .30]) * rng.uniform(.9, 1.1)
                    quads.append([v3(x, top) for x in cs]); uv.append([(L, tm)] * 4)
                    for r_, s_ in ((0, 1), (1, 2)):
                        quads.append([v3(cs[r_], fl), v3(cs[s_], fl), v3(cs[s_], top), v3(cs[r_], top)]); uv.append([(L * .3, tm)] * 4)
                    if rng.random() < .55:
                        o = c0 + np.array([ca, sa]) * rng.uniform(-.1, .1); w = .28
                        quads.append([v3((o[0] + sa * w, o[1] - ca * w), top + .08), v3((o[0] - sa * w, o[1] + ca * w), top + .08), v3((o[0] - sa * w, o[1] + ca * w), top + .42), v3((o[0] + sa * w, o[1] - ca * w), top + .42)])
                        uv.append([(lv * rng.choice([.05, .9]), .02)] * 4)
        # roller blinds, set by whoever sits there
        q = i
        while q < j:
            w = int(rng.integers(1, 4)); drop = 0 if rng.random() < .60 else rng.choice([.25, .4, .55, .75, 1.0], p=[.25, .25, .2, .15, .15])
            for e in range(q, min(j, q + w)):
                if drop > 0:
                    a, b_ = path[e] - vn[e] * .24, path[e + 1] - vn[e + 1] * .24
                    zb = z1 - (z1 - z0) * drop; L = lv * rng.uniform(.34, .55)
                    quad(v3(a, zb), v3(b_, zb), v3(b_, z1), v3(a, z1), (L * .8, L * .8, L * 1.2, L * 1.2), tm)
            q += w
        i = j
    bi.quads(np.array(quads), T["room"], np.array(uv))


def line_path(p, q, module=1.5):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(1, int(round(np.linalg.norm(q - p) / module)))
    return p + (q - p) * np.linspace(0, 1, n + 1)[:, None]


def arc_path(r, a0, a1, module=1.5):
    n = max(2, int(round(abs(a1 - a0) * D2R * r / module)))
    return pol(r, np.linspace(a0, a1, n + 1))


# --------------------------------------------------------------------------------------------------- fabs
NUMBERS = dict(M="53", E1="55", E2="51", E3="57", E4="52", W1="58", N2="60", N3="61")


def number_sign(b, T, p, d, n, s, z, num, out):
    """Plain dark square with white numerals on an otherwise blank patch of wall."""
    a = math.atan2(d[1], d[0]); c = p + d * s + n * out; b.boxes([[*(c + n * .08), z]], [[4.2, .16, 4.2]], T["char"], .02, rotz=a)
    LAMPS.append((*(c + n * 2.3), z - 5.0, n[0], n[1], "sign")); b.boxes([[*(c + n * 1.25), z - 5.12]], [[.10, 2.4, .08]], T["grey"], .01, rotz=a)         # a small floodlight on an arm below the sign
    q = c + n * .172; w = d * 1.9; b.quads([[(*(q - w), z - 1.9), (*(q + w), z - 1.9), (*(q + w), z + 1.9), (*(q - w), z + 1.9)]], T["no" + num], np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]]))


LED = .34                                               # the lower storeys stand this much in front of the upper ones: a shadow joint, no ledge
# what each fab wears: joints between the bands (m), stripe tones in use, how much of a wall is striped, longest group
SKINS = dict(M=((2.0, 9.4, 20.6), ("char", "slate", "lgrey"), .52, 9), E1=((2.0, 12.2, 20.6), ("brown", "slate", "lgrey"), .44, 12), E2=((2.0, 9.4, 20.6), ("char", "lgrey"), .50, 7), E3=((2.0, 7.6, 20.6), ("slate", "char", "brown"), .40, 8),
             E4=((2.0, 11.0, 20.6), ("lgrey", "slate"), .55, 10), W1=((2.0, 10.6, 20.6), ("slate", "char", "brown", "lgrey"), .48, 11), N2=((2.0, 9.4, 20.6), ("char", "brown"), .46, 8), N3=((2.0, 12.2, 20.6), ("slate", "lgrey", "char"), .50, 9))


def barcode(rng, L, tones, fill, longest, keep=()):
    """One band of a striped wall -> [(start, width, tone)]. Everything sits on the one-metre panel: stripes are one or two panels wide, a group has one tone,
    a neighbour may join on in the next tone, and then the wall stays blank for a long stretch. keep = stretches that must stay blank."""
    out = []; s = float(rng.integers(1, 5)) if rng.random() < .55 else float(rng.integers(12, 46)); last = None
    while s < L - 5:
        start = s
        for part in range(int(rng.choice([1, 2, 3], p=[.36, .48, .16]))):
            tone = rng.choice([q for q in tones if q != last]); last = tone; n = int(rng.integers(3, longest + 1)); wide = rng.random() < .5
            for i in range(n):
                w = 2.0 if wide else 1.0; wide = (not wide) if rng.random() < .72 else wide; gap = float(rng.choice([1.0, 1.0, 2.0], p=[.4, .3, .3]))
                if s + w < L - 1 and not any(s < k1 and s + w > k0 for k0, k1 in keep): out.append((s, w, tone))
                s += w + gap
        s += max(8.0, round((s - start) * (1 - fill) / fill * rng.uniform(.55, 1.5)))
    return out


def fab_walls(b, bi, T, blk, seed, ledge=(True, True), skip=()):
    """Four walls. Bands of stripes between level joints, plinth, docks, doors, stair cores with lit slits."""
    b.__class__ = Build if blk is P.FABS["M"] else Lean                               # the building of the dive keeps its bevels
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1), H = blk["x"], blk["y"], blk["z"]
    top = H + 1.15; joints, tones, fill, longest = SKINS.get(blk["name"], SKINS["M"])
    sides = dict(S=((x0, y0), (x1, y0)), E=((x1, y0), (x1, y1)), N=((x1, y1), (x0, y1)), W=((x0, y1), (x0, y0)))
    b.quads([[(x0, y0, H - .6), (x1, y0, H - .6), (x1, y1, H - .6), (x0, y1, H - .6)]], T["concrete"])
    for nm, (p, q) in sides.items():
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([d[1], -d[0]]); a = math.atan2(d[1], d[0])
        led = LED
        def boxes(s0, s1, z0, z1, mat, out=0.0, thick=.06, ch=.01):
            s0, s1, z0, z1 = np.broadcast_arrays(np.atleast_1d(s0).astype(float), s1, z0, z1)
            c = p + d * ((s0 + s1) / 2)[:, None] + n * (out - thick / 2 + .001)
            b.boxes(np.c_[c, (z0 + z1) / 2], np.c_[s1 - s0, np.full(len(s0), thick), z1 - z0], T[mat], ch, rotz=a)
        zl = joints[-1]
        # base walls
        b.quads([[(*p, zl), (*q, zl), (*q, top), (*p, top)]], T["white"])
        pl, ql = p + n * led - d * led, q + n * led + d * led
        b.quads([[(*pl, 1.3), (*ql, 1.3), (*ql, zl), (*pl, zl)]], T["white"])
        b.quads([[(*pl, -.2), (*ql, -.2), (*ql, 1.3), (*pl, 1.3)]], T["concrete"])
        b.quads([[(*pl, zl), (*ql, zl), (*q, zl), (*p, zl)]], T["wsteel"])
        boxes(0, L, top - .02, top + .22, "wsteel", .10, .42, .03)                 # coping
        boxes(0, L, zl + .02, zl + .15, "dark", .012, .02, 0)
        for zj in joints[1:-1]: boxes(-led, L + led, zj - .055, zj + .055, "dark", led + .012, .02, 0)
        # stripes, band by band, cut level at the joints
        sign = (L - 17 if nm == "S" else 24) if blk["name"] in NUMBERS and nm in "SW" else None; ends = [(-1, 8), (L - 8, L + 1)] if nm in "SN" else []
        for bi_ in range(3):
            z0, z1, out = ((zl + .17, top - .24, .03), (joints[1] + .06, zl - .02, led + .03), (joints[0], joints[1] - .06, led + .03))[bi_]
            sr = barcode(rng, L, tones, fill * (1.0, .92, .80)[bi_], longest, ends + ([(sign - 8, sign + 8)] if sign and bi_ == 0 else []))
            for mt in set(q[2] for q in sr): s_ = np.array([q[0] for q in sr if q[2] == mt]); w_ = np.array([q[1] for q in sr if q[2] == mt]); boxes(s_, s_ + w_, z0, z1, mt, out, .05, 0)
        if sign: number_sign(b, T, p, d, n, sign, top - 6.4, NUMBERS[blk["name"]], .16)
        # dark corner returns and stair cores with narrow lit windows
        for s in ([0.0, L - 7.0] if nm in "SN" else [L * rng.uniform(.38, .62)]):
            if nm in "SN":
                boxes(s, s + 7.0, .2, top - .3, "char", .10 + led, .12)
                sx = s + (5.4 if s > 0 else 1.6)
            else:
                c = p + d * (s + 4) + n * (led + 1.3)
                b.boxes([[*c, (top + 2.4) / 2]], [[8.4, 5.4 + led, top + 2.4]], T["dgrey"], .04, rotz=a); sx = s + 4
            o = led + (4.05 + led / 2 if nm in "EW" else .12)
            for k in range(int(H // 5.4)):
                z = 3.2 + k * 5.4
                lv = rng.choice([1.5, 1.2, .5, .03], p=[.5, .2, .15, .15])
                c = p + d * sx + n * (o + .03); w = d * .42
                bi.quads([[(*(c - w), z), (*(c + w), z), (*(c + w), z + 3.0), (*(c - w), z + 3.0)]], T["room"], np.array([[(lv * .7, .3), (lv * .7, .3), (lv, .3), (lv, .3)]]))
                boxes(sx - .5, sx + .5, [z - .1, z + 3.0, z + 1.45], [z, z + 3.1, z + 1.52], "wsteel", o + .10, .10)
        # ground level: doors, docks, louvres, wall lamps
        s = rng.uniform(8, 16)
        def apron(s0, s1, y1, mat):                                                  # paving from the wall down to the footpath or the road
            if blk["name"] == "M" and nm == "S":
                xa, xb, y0_ = p[0] + s0, p[0] + s1, p[1] - led; b.quads([[(xa, y1, .094), (xb, y1, .094), (xb, y0_, .094), (xa, y0_, .094)]], T[mat]); APRONS.append((xa, xb, y1, y0_))
        while s < L - 14:
            k = rng.random()
            if k < .30:
                w = rng.uniform(3.6, 4.4); boxes(s, s + w, .1, 4.4, "mgrey", led + .06, .08); boxes(s - .4, s + w + .4, 4.7, 4.95, "wsteel", led + 1.5, 1.5)
                yield_lamp(blk, p + d * (s + w / 2) + n * (led + .9), 4.55, n); apron(s - 1.6, s + w + 1.6, 189.75, "concrete")
                if blk["name"] == "M" and nm == "S": DOCKS.append((p[0] + s + w / 2, p[1] - led, w))
            elif k < .55:
                w = rng.uniform(4, 9); boxes(s, s + w, 1.6, 4.2, "char", led + .05, .08)
                zz = np.arange(1.7, 4.2, .24); boxes(np.full(len(zz), s + .1), np.full(len(zz), s + w - .1), zz, zz + .06, "grey", led + .10, .08, .004)
            elif k < .85:
                boxes(s, s + 1.05, .1, 2.35, "grey", led + .06, .08); w = 1.05; boxes(s - .2, s + 1.25, 2.6, 2.7, "wsteel", led + .7, .7)
                yield_lamp(blk, p + d * (s + .5) + n * (led + .46), 2.52, n, "door"); apron(s - .45, s + 1.5, 193.9, "pavers")
            else:
                w = 0
            s += w + rng.uniform(7, 19)


LAMPS = []                                              # (x, y, z, nx, ny, kind) collected for the light rig
APRONS, DOCKS = [], []                                  # paving in front of doors (x0, x1, y0, y1) and dock doors (x, y, width), south wall of the landing fab


def yield_lamp(blk, c, z, n, kind="wall"):
    LAMPS.append((c[0], c[1], z, n[0], n[1], kind))


def patch_walls(b, bi, T, blk, seed):
    """Another company's fab: dark plinth, white skin cut by slim dark slots, some hanging from the top edge, some standing on the plinth."""
    b.__class__ = Build if blk is P.FABS["M"] else Lean                               # the building of the dive keeps its bevels
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1), H = blk["x"], blk["y"], blk["z"]; top = H + 1.2; zp = 8.8
    for (p, q) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([d[1], -d[0]]); a = math.atan2(d[1], d[0])
        b.quads([[(*p, -.2), (*q, -.2), (*q, zp), (*p, zp)]], T["dark"]); b.quads([[(*p, zp), (*q, zp), (*q, top), (*p, top)]], T["white"])
        S, W, Z0, Z1 = [], [], [], []; s = 1.6
        while s < L - 2.5:
            w = rng.choice([.6, .9, 1.3], p=[.3, .45, .25]); r = rng.random()
            z0, z1 = (top - rng.uniform(5, 17), top - .6) if r < .40 else (zp + .1, zp + rng.uniform(4, 15)) if r < .78 else (lambda c, h: (c - h, c + h))(rng.uniform(15, top - 6), rng.uniform(2, 4))
            S.append(s + w / 2); W.append(w); Z0.append(z0); Z1.append(z1); s += w + rng.choice([.8, 1.3, 2.3, 5.0], p=[.38, .34, .20, .08])
        S, W, Z0, Z1 = map(np.array, (S, W, Z0, Z1)); c = p + d * S[:, None] + n * .02
        b.boxes(np.c_[c, (Z0 + Z1) / 2], np.c_[W, np.full(len(S), .10), Z1 - Z0], T["char"], .01, rotz=a)
        c = p + d * (L / 2) + n * .12; b.boxes([[*c, zp + .1]], [[L + .3, .3, .22]], T["wsteel"], .03, rotz=a); b.boxes([[*c, top + .1]], [[L + .3, .4, .22]], T["wsteel"], .03, rotz=a)
        for k in range(int(L // 38)): e = p + d * (19 + 38 * k) + n * .9; LAMPS.append((e[0], e[1], 5.2, n[0], n[1], "wall"))
    b.quads([[(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H)]], T["deck"])


# ------------------------------------------------------------------------------------------------- slab and curved office
def slab(b, bi, T):
    """Teal-glazed office slab in the foreground: charcoal skin with window runs, silver bands on the right half."""
    lean(b)
    (x0, x1), (y0, y1), H = P.SLAB["x"], P.SLAB["y"], P.SLAB["z"]
    st = 4.2; n = 6; top = H + 1.3; dy = y0 + 178.0
    R = 171.0                                                       # north face is hollowed around the pond
    ang = np.linspace(math.atan2(-math.sqrt(R * R - x0 * x0), x0), math.atan2(-math.sqrt(R * R - x1 * x1), x1), 60)
    north = np.c_[R * np.cos(ang), R * np.sin(ang)]
    out = np.concatenate([[[x0, y0], [x1, y0]], north[::-1]])                                        # ccw
    b.quads([[(x0, y0, 0), (x1, y0, 0), (x1, y0, .9), (x0, y0, .9)]], T["concrete"])
    m = 1.5
    sx = lambda k: x0 + k * m
    N = int(round((x1 - x0) / m))
    rngs = lambda k: [(4, 16), (18, 25)] if k >= 2 else [(9, 18)]
    split = 33
    for k in range(n):
        z = .4 + k * st; s0, s1 = z + 1.05, z + 3.15
        runs = [(a, c, "char") for a, c in rngs(k)] if k else [(6, 28, "char")]
        if k >= 3: runs += [(split + 3, N - 1, "silver")]
        elif k: runs += [(split + 17, split + 25, "silver"), (split + 28, split + 33, "silver")] if k == 2 else [(split + 17, split + 24, "silver")]
        runs += [(split, split + 2, "strip")]
        for a, c, kind in runs:
            zz0, zz1 = (z + .15, z + st - .1) if kind == "strip" else (s0, s1)
            ribbon(b, bi, T, line_path((sx(a), y0), (sx(c), y0), m), zz0, zz1, 100 + k * 17 + a, floor=z, glass="teal", frame="silver" if kind == "silver" else "char", on=.72, level=1.0)
        # skin around the window runs
        cur = 0
        for a, c, kind in sorted(runs):
            mat = lambda i: "dark" if i < split else "silver"
            for u0, u1 in ((cur, a),):
                if u1 > u0:
                    for v0, v1 in ((u0, min(u1, split)), (max(u0, split), u1)):
                        if v1 > v0: b.quads([[(sx(v0), y0, z), (sx(v1), y0, z), (sx(v1), y0, z + st), (sx(v0), y0, z + st)]], T[mat((v0 + v1) / 2)])
            if kind != "strip":
                for zz0, zz1 in ((z, s0), (s1, z + st)): b.quads([[(sx(a), y0, zz0), (sx(c), y0, zz0), (sx(c), y0, zz1), (sx(a), y0, zz1)]], T[mat(a)])
            cur = c
        if cur < N: b.quads([[(sx(cur), y0, z), (sx(N), y0, z), (sx(N), y0, z + st), (sx(cur), y0, z + st)]], T["silver"])
        # east end and pond side
        ribbon(b, bi, T, line_path((x1, y0 + 8), (x1, y0 + 26), m), s0, s1, 300 + k, floor=z, glass="teal", frame="silver", level=1.0)
        for u0, u1, zz0, zz1 in ((0, 8, z, z + st), (26, north[-1][1] - y0, z, z + st), (8, 26, z, s0), (8, 26, s1, z + st)):
            b.quads([[(x1, y0 + u0, zz0), (x1, y0 + u1, zz0), (x1, y0 + u1, zz1), (x1, y0 + u0, zz1)]], T["silver"])
        if k:
            ribbon(b, bi, T, north[::-1][2:-2], s0, s1, 400 + k, floor=z, glass="teal", frame="char", level=1.0)
            for zz0, zz1 in ((z, s0), (s1, z + st)): wall_quads(b, north[::-1][:-1], north[::-1][1:], zz0, zz1, T["dgrey"])
        else: wall_quads(b, north[::-1][:-1], north[::-1][1:], z, z + st, T["dgrey"])
        b.quads([[(x0, north[0][1], z), (x0, y0, z), (x0, y0, z + st), (x0, north[0][1], z + st)]], T["dark"])
    z = .4 + n * st
    from . import exterior_detail as detail
    detail.slab_top(b, bi, T, out, north, z, dy)
    # facade: a slim fin on every joint of the left half, on every second one of the right half
    k = np.r_[np.arange(0, split + 1), np.arange(split + 2, N + 1, 2)]; b.boxes(np.c_[sx(k), np.full(len(k), y0 - .09), np.full(len(k), (z + .9) / 2)], [[.07, .18, z - .9]], T["silver"], 0)
    for k in range(1, n + 1): b.boxes([[(x0 + x1) / 2, y0 - .05, .4 + k * st]], [[x1 - x0, .12, .14]], T["mgrey"], 0)
    return z + .15


def pv_row(b, T, x0, x1, y, z, w=1.9, tilt=9, h=.45, axis=0):
    """One row of solar modules on rails."""
    t = math.radians(tilt); dy, dz = w * math.cos(t), w * math.sin(t)
    def f(s, v, zz): return (s, v, zz) if axis == 0 else (v, s, zz)
    b.quads([[f(x0, y, z + h), f(x1, y, z + h), f(x1, y + dy, z + h + dz), f(x0, y + dy, z + h + dz)][::1 if axis == 0 else -1]], T["pv"], np.array([[(0, 0), (x1 - x0, 0), (x1 - x0, w), (0, w)][::1 if axis == 0 else -1]]))
    c0 = [f(x0, y, z + h - .04), f(x1, y, z + h - .04), f(x1, y + dy, z + h + dz - .04), f(x0, y + dy, z + h + dz - .04)]
    b.quads([c0[::-1] if axis == 0 else c0], T["grey"])
    s = np.arange(x0 + .5, x1, 2.5)
    for yy, hh in ((y + .2, h), (y + dy - .2, h + dz)):
        c = np.array([f(q, yy, z + hh / 2) for q in s]); b.boxes(c, [[.07, .07, hh]], T["rack"], .004)
    b.boxes([f((x0 + x1) / 2, y + dy / 2, z + .06)], [f(x1 - x0, .3, .12) if axis == 0 else (.3, x1 - x0, .12)], T["concrete"], .02)


def ac_unit(b, T, x, y, z, s=1.0, rot=0.0):
    """Packaged cooler: louvred casing, fan rings, feet."""
    b.boxes([[x, y, z + .95 * s]], [[2.4 * s, 2.2 * s, 1.5 * s]], T["wsteel"], .04, rotz=rot)
    b.boxes([[x + dx * s, y, z + .1 * s] for dx in (-.9, .9)], [[.12 * s, 2.2 * s, .2 * s]], T["grey"], .01, rotz=rot)
    for dx in (-.58, .58):
        b.cyls([[x + dx * s, y, z + 1.70 * s]], [[x + dx * s, y, z + 1.95 * s]], .48 * s, T["wsteel"], 20, False); b.cyls([[x + dx * s, y, z + 1.72 * s]], [[x + dx * s, y, z + 1.76 * s]], .46 * s, T["black"], 20)
    zz = np.arange(.35, 1.6, .16) * s
    b.boxes(np.c_[np.full(len(zz), x), np.full(len(zz), y - 1.11 * s), z + zz], [[2.1 * s, .05, .05]], T["grey"], .004)


def office(b, bi, T):
    """Curved office block behind the pond: ribbon-window bar with a solid west end, two lower terraces with planted roofs."""
    st = 4.4
    def block(r0, r1, a0, a1, n, z0, seed, glaz=(1.0, 3.05), skin="silver", glass="glass", frame="char", ends=True, level=.58, on=.72, roof="deck", para=1.2, cap="wsteel", back=True, mod=1.5):
        inner, outer = arc_path(r0, a1, a0, mod), arc_path(r1, a0, a1, mod)                  # both ccw round the solid
        zt = z0 + n * st
        for k in range(n):
            z = z0 + k * st
            for w, pth, sd in ((0, inner, seed), (1, outer, seed + 50)):
                if w and not back: continue
                ribbon(b, bi, T, pth, z + glaz[0], z + glaz[1], sd + k, floor=z + .05, glass=glass, frame=frame, level=level, on=on if not w else .5)
                wall_quads(b, pth[:-1], pth[1:], z, z + glaz[0], T[skin]); wall_quads(b, pth[:-1], pth[1:], z + glaz[1], z + st, T[skin])
            if ends:
                for a, s in ((a0, 1), (a1, -1)):
                    p, q = pol(r0, a), pol(r1, a); p, q = (p, q) if s > 0 else (q, p)
                    L = np.linalg.norm(q - p); d = (q - p) / L
                    e0, e1 = 2.5, L - 3.0
                    ribbon(b, bi, T, line_path(p + d * e0, p + d * e1), z + glaz[0], z + glaz[1], seed + 90 + k, floor=z + .05, glass=glass, frame=frame, level=level)
                    for u0, u1, zz0, zz1 in ((0, e0, z, z + st), (e1, L, z, z + st), (e0, e1, z, z + glaz[0]), (e0, e1, z + glaz[1], z + st)): wall_quads(b, p + d * u0, p + d * u1, zz0, zz1, T[skin])
        out = np.concatenate([inner, outer])
        nx = np.roll(out, -1, 0)
        wall_quads(b, out, nx, zt, zt + para, T[skin])
        dd = nx - out; ln = np.linalg.norm(dd, axis=1, keepdims=True); ok = ln[:, 0] > 1e-6; dd = dd / np.maximum(ln, 1e-6); nn = np.stack([-dd[:, 1], dd[:, 0]], 1) * .4
        i0, i1 = out + nn, nx + nn
        wall_quads(b, i1[ok], i0[ok], zt, zt + para, T[skin])
        b.quads(np.stack([np.c_[out, np.full(len(out), zt + para)], np.c_[nx, np.full(len(out), zt + para)], np.c_[i1, np.full(len(out), zt + para)], np.c_[i0, np.full(len(out), zt + para)]], 1)[ok], T[cap])
        A, B = arc_path(r0, a0, a1, 3.0), arc_path(r1, a0, a1, 3.0); m = min(len(A), len(B)); A, B = pol(r0, np.linspace(a0, a1, m)), pol(r1, np.linspace(a0, a1, m))
        b.quads(np.stack([np.c_[A[1:], np.full(m - 1, zt + .1)], np.c_[A[:-1], np.full(m - 1, zt + .1)], np.c_[B[:-1], np.full(m - 1, zt + .1)], np.c_[B[1:], np.full(m - 1, zt + .1)]], 1), T[roof])
        return zt + .1
    zA = block(123, 151, 66, 114, 8, 0, 500, skin="silver", ends=True, para=2.6, cap="char")
    # solid west end with a few slots of light
    for rr, s in ((121.6, 1), (152.4, -1)):
        pth = arc_path(rr, 126, 113, 1.2) if s > 0 else arc_path(rr, 113, 126, 1.2); wall_quads(b, pth[:-1], pth[1:], 0, 38.6, T["dgrey"])
    for a, s in ((126, -1), (113, 1)):
        p, q = pol(121.6, a), pol(152.4, a); p, q = (q, p) if s < 0 else (p, q); wall_quads(b, p, q, 0, 38.6, T["dgrey"])
    m = 14; aa = np.linspace(113, 126, m); A, B = pol(121.6, aa), pol(152.4, aa)
    b.quads(np.stack([np.c_[A[1:], np.full(m - 1, 38.6)], np.c_[A[:-1], np.full(m - 1, 38.6)], np.c_[B[:-1], np.full(m - 1, 38.6)], np.c_[B[1:], np.full(m - 1, 38.6)]], 1), T["deck"])
    rng = np.random.default_rng(8)
    for a, z, h, lv in ((115.3, 8.8, 3.3, .95), (117.4, 17.6, 7.7, .80), (120.9, 4.4, 5.5, .70), (123.4, 24.2, 9.9, .88)):          # four narrow slots, each as tall as the room behind it
        c, d, nn = pol(121.5, a), pol(1.0, a + 90), -pol(1.0, a); w = d * .36
        bi.quads([[(*(c + w), z), (*(c - w), z), (*(c - w), z + h), (*(c + w), z + h)]], T["room"], np.array([[(lv * .75, .3), (lv * .75, .3), (lv, .3), (lv, .3)]]))
        an = math.atan2(nn[1], nn[0]); b.boxes([[*(c + nn * .03), z_] for z_ in np.r_[np.arange(z, z + h, 1.1), z + h]], [[.10, .80, .07 if h < 4 else .09]], T["char"], 0, rotz=an); b.boxes([[*(c + nn * .06 + s * w * 1.12), z + h / 2] for s in (-1, 1)], [[.22, .09, h + .2]], T["silver"], .01, rotz=an)
    for k in range(8):                                                       # west face: glazed stair landings
        z = k * 4.4; p, q = pol(152.4, 126.02), pol(121.6, 126.02); d = (q - p) / np.linalg.norm(q - p)
        ribbon(b, bi, T, line_path(p + d * 3, p + d * 10.5) + np.array([-.25, -.2]), z + 1.0, z + 3.2, 700 + k, floor=z, level=.62, desks=False, on=.80)
    zB = block(117, 141, 50, 90, 5, 0, 540, skin="white", para=1.1, roof="sedum", back=False)
    zC = block(112.5, 131, 37, 97, 3, 0, 560, glaz=(.5, 3.9), skin="char", frame="black", para=1.0, roof="sedum", back=False, level=.64, on=.80, cap="wsteel")
    # roof of the main bar: PV fans and plant
    for r in (127, 130.2, 145.5):
        for a in np.arange(68.5, 111, 3.3):
            c = pol(r, a); t = math.radians(a - 90); q = np.array([[-3.1, -.95, .5], [3.1, -.95, .5], [3.1, .95, .78], [-3.1, .95, .78]]); R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            qq = np.c_[q[:, :2] @ R.T + c, q[:, 2] + zA]; b.quads([qq], T["pv"], np.array([[(0, 0), (6.2, 0), (6.2, 1.9), (0, 1.9)]]))
    for a0, a1 in ((70, 88), (92, 108)):
        pth = np.concatenate([arc_path(134, a1, a0, 3), arc_path(142.5, a0, a1, 3)]); nx = np.roll(pth, -1, 0); wall_quads(b, pth, nx, zA, zA + 3.6, T["silver"])
        m = 12; aa = np.linspace(a0, a1, m); A, B = pol(134, aa), pol(142.5, aa); z = zA + 3.6
        b.quads(np.stack([np.c_[A[1:], np.full(m - 1, z)], np.c_[A[:-1], np.full(m - 1, z)], np.c_[B[:-1], np.full(m - 1, z)], np.c_[B[1:], np.full(m - 1, z)]], 1), T["deck"])
        for a in np.linspace(a0 + 2, a1 - 2, 4): c = pol(138, a); ac_unit(b, T, c[0], c[1], z, .9, math.radians(a))
    from . import exterior_detail as detail
    detail.office_top(b, bi, T, zA, LAMPS)
    return zA, zB, zC


# ------------------------------------------------------------------------------------------------------- canopy
CANOPY = dict(a0=-64.0, a1=114.0, tiers=((80.5, 93.5, 5.7, 7.0), (91.5, 110.5, 8.6, 10.0)))
ARC_R, ROAD_IN, ROAD_OUT = 79.0, 82.0, 106.0
BOWL = -5.2                                                         # pond surface; the arrival road is at 0


def canopy(b, bi, T, lights):
    """Two-tier crescent of glass and solar cells over the arrival road, lit from below. Arcade underneath, facing the water."""
    rng = np.random.default_rng(4)
    a0, a1 = CANOPY["a0"], CANOPY["a1"]
    for k, (r0, r1, z0, z1) in enumerate(CANOPY["tiers"]):
        rm = (r0 + r1) / 2; n = int((a1 - a0) * D2R * rm / 3.0); A = np.linspace(a0, a1, n + 1)
        zf = lambda r: z0 + (z1 - z0) * (r - r0) / (r1 - r0)
        # glass sheets, one per bay, with the glow of the lit road behind them
        nr = 4 if k == 0 else 6; rr = np.linspace(r0, r1, nr + 1)
        q = []
        for i in range(n):
            for j in range(nr):
                g = .035
                aa, ab = A[i] + math.degrees(g / rm), A[i + 1] - math.degrees(g / rm); ra, rb = rr[j] + g, rr[j + 1] - g
                q.append([(*pol(ra, aa), zf(ra)), (*pol(rb, aa), zf(rb)), (*pol(rb, ab), zf(rb)), (*pol(ra, ab), zf(ra))])
        b.quads(np.array(q), T["frit"])
        # steel: radial ribs, ring beams, edge gutters
        ribs = [(*pol(r0 - .3, a), zf(r0 - .3) - .22) for a in A], [(*pol(r1 + .3, a), zf(r1 + .3) - .22) for a in A]
        p, q_ = np.array(ribs[0]), np.array(ribs[1]); c = (p + q_) / 2; d = q_ - p; L = np.linalg.norm(d, axis=1)
        for i in range(n + 1): b.boxes([c[i]], [[L[i], .14, .34]], T["wsteel"], .012, rot=_frame(d[i]))
        for r in rr:
            pp = np.c_[pol(r, A), np.full(n + 1, zf(r) - (.10 if r not in (rr[0], rr[-1]) else .06))]; c = (pp[1:] + pp[:-1]) / 2; d = np.diff(pp, axis=0); L = np.linalg.norm(d, axis=1)
            b.boxes(c, np.c_[L + .05, np.full(n, .10 if r not in (rr[0], rr[-1]) else .26), np.full(n, .16 if r not in (rr[0], rr[-1]) else .34)], T["wsteel"], .01, rotz=np.arctan2(d[:, 1], d[:, 0]))
        # cells: groups that get longer towards the south-east, as on the real one
        s = a1 - 1.6
        while s > a0 + 2:
            w = np.interp(s, [a0, 20, a1], [15.0, 9.0, 3.6]) * rng.uniform(.95, 1.05); e = max(s - w, a0 + .8); m = max(1, int((s - e) * D2R * rm / 2.02)); aa = np.linspace(e, s, m + 1)
            for ra, rb in (((r0 + 1.6, r1 - 1.6),) if k == 0 else ((r0 + 2.0, rm - .35), (rm + .35, r1 - 2.0))):
                for i in range(m):
                    g = math.degrees(.02 / rm); L_, W_ = (aa[i + 1] - aa[i]) * D2R * rm, rb - ra
                    b.quads([[(*pol(ra, aa[i] + g), zf(ra) + .05), (*pol(rb, aa[i] + g), zf(rb) + .05), (*pol(rb, aa[i + 1] - g), zf(rb) + .05), (*pol(ra, aa[i + 1] - g), zf(ra) + .05)]], T["pv"], np.array([[(0, 0), (W_, 0), (W_, L_), (0, L_)]]))
            s = e - np.interp(s, [a0, 20, a1], [1.6, 1.8, 2.3])
        # columns
        for a in np.arange(a0 + 3, a1, 8.2 if k == 0 else 7.4):
            for r in ((r0 + 2.4,) if k == 0 else (r0 + 3.2, r1 - 2.6)):
                c = pol(r, a); b.cyls([[*c, 0]], [[*c, zf(r) - .3]], .20, T["wsteel"], 14, False); b.cyls([[*c, 0]], [[*c, .5]], .32, T["concrete"], 14)
        # luminaires under the glass
        for a in np.arange(a0 + 2, a1 - 1, 2.6):
            for r in ((87.0,) if k == 0 else (97.5, 104.5)):
                c, t = pol(r, a), pol(1.0, a + 90); u = pol(1.0, a); z = zf(r) - .42; w, h = t * 1.25, u * .09
                b.quads([[(*(c + w - h), z), (*(c - w - h), z), (*(c - w + h), z), (*(c + w + h), z)]], T["ledw"])
    # outer edge: round columns that fork into two leaning struts, a warm line of light under every strut and along the beam between them
    z1o = 10.0; f = lambda r: 8.6 + 1.4 * (r - 91.5) / 19.0; ao = np.arange(a0 + 1.6, a1 - 26, 3.42)
    for k, a in enumerate(ao):
        u, c = pol(1.0, a), pol(106.9, a); b.cyls([[*c, 0]], [[*c, 4.4]], .27, T["wsteel"], 18, False); b.cyls([[*c, 0]], [[*c, .42]], .40, T["concrete"], 18)
        for dr in (-3.4, 3.0): e = c + u * dr; b.cyls([[*c, 4.2]], [[*e, f(106.9 + dr) - .30]], .17, T["timberc"], 10, r1=.12); g0, g1 = np.array([*(c + u * dr * .16), 4.72]), np.array([*(c + u * dr * .92), f(106.9 + dr * .92) - .66]); w = np.array([*(pol(1.0, a + 90) * .05), 0]); q = np.array([g0 - w, g1 - w, g1 + w, g0 + w]); b.quads([q, q[::-1] - [0, 0, .004]], T["ledw"])
    pp = np.c_[pol(103.5, ao), np.full(len(ao), f(103.5) - .34)]; d = np.diff(pp, axis=0); L = np.linalg.norm(d, axis=1); b.boxes((pp[1:] + pp[:-1]) / 2, np.c_[L + .1, np.full(len(L), .22), np.full(len(L), .40)], T["timberc"], .01, rotz=np.arctan2(d[:, 1], d[:, 0]))
    # a glazed gallery between the road and the water: lobby, bays with people working late, dark ones between them
    g0, g1 = a0 + 9, a1 - 15
    for r, pth, sd in ((87.3, arc_path(87.3, g0, g1, 1.7), 930), (83.5, arc_path(83.5, g1, g0, 1.7), 960)):
        ribbon(b, bi, T, pth, .42, 3.45, sd, floor=.20, ceil=3.72, depth=3.5, glass="glass", frame="char", on=.66, warm=.55, level=.62, rooms=(3, 9), transom=.22, mull=.09, every=1); wall_quads(b, pth[:-1], pth[1:], 0, .42, T["dgrey"]); wall_quads(b, pth[:-1], pth[1:], 3.45, 4.02, T["silver"])
    aa = np.linspace(g0, g1, 90); m = len(aa); lid = lambda ra, rb, z, mt: b.quads(np.stack([np.c_[pol(ra, aa[:-1]), np.full(m - 1, z)], np.c_[pol(rb, aa[:-1]), np.full(m - 1, z)], np.c_[pol(rb, aa[1:]), np.full(m - 1, z)], np.c_[pol(ra, aa[1:]), np.full(m - 1, z)]], 1), T[mt]); lid(83.5, 87.3, 4.02, "deck")
    for a in (g0, g1): p_, q_ = pol(83.5, a), pol(87.3, a); p_, q_ = (p_, q_) if a == g0 else (q_, p_); wall_quads(b, p_, q_, 0, 4.02, T["dgrey"])
    # real light: one warm pool per bay, darker road between them
    for i, a in enumerate(np.arange(a0 + 4, a1 - 2, 6.84)):
        lights.append(dict(kind="AREA", loc=(*pol(96.4, a), 6.2), size=(3.4, 1.2), power=640 * (1.0, .72, .88, .6)[i % 4], color=(1, .76, .48), rotz=math.radians(a + 90)))
    for i, a in enumerate(ao[1::3]): lights.append(dict(kind="AREA", loc=(*pol(106.6, a), 4.3), size=(.9, .5), power=190 * (1.0, .7, .85)[i % 3], color=(1, .74, .45), rotz=math.radians(a + 90)))
    # arcade below the road, open to the water
    n = int((a1 - a0) * D2R * ARC_R / 6.2); A = np.linspace(a0 + 2, a1 - 2, n + 1); F = BOWL + .75
    c = pol(ARC_R + .42, A); b.cyls(np.c_[c, np.full(n + 1, F)], np.c_[c, np.full(n + 1, -.55)], .36, T["concrete"], 20, False)
    for z0, z1, r, mat in ((-.62, .95, ARC_R - .25, "concrete"),):
        pp = arc_path(r, a1 - .5, a0 + .5, 2.5); wall_quads(b, pp[:-1], pp[1:], z0, z1, T[mat]); pq = arc_path(r + .35, a0 + .5, a1 - .5, 2.5); wall_quads(b, pq[:-1], pq[1:], .02, z1, T[mat])
        m = len(pp); r2 = pol(r + .35, np.linspace(a1 - .5, a0 + .5, m)); b.quads(np.stack([np.c_[pp[:-1], np.full(m - 1, z1)], np.c_[pp[1:], np.full(m - 1, z1)], np.c_[r2[1:], np.full(m - 1, z1)], np.c_[r2[:-1], np.full(m - 1, z1)]], 1), T["wsteel"])
    aa = np.linspace(a0 + 1, a1 - 1, 90); m = len(aa)
    ring = lambda ra, rb, z, mat, up=1: b.quads(np.stack([np.c_[pol(ra, aa[:-1]), np.full(m - 1, z)], np.c_[pol(rb, aa[:-1]), np.full(m - 1, z)], np.c_[pol(rb, aa[1:]), np.full(m - 1, z)], np.c_[pol(ra, aa[1:]), np.full(m - 1, z)]], 1)[:, ::up], T[mat])
    ring(ARC_R - .8, 86.0, F, "pavers"); ring(ARC_R, 86.0, -.62, "white", -1)
    ribbon(b, bi, T, arc_path(85.6, a1 - 2, a0 + 2, 2.0), F + .1, -.75, 900, floor=F + .02, ceil=-.70, depth=6.5, glass="glass", frame="wsteel", on=.80, warm=.90, level=.70, rooms=(3, 9), transom=.25, mull=.10)
    q = []; uv = []
    for a in np.arange(a0 + 4, a1 - 3, 3.2):
        c, t, u = pol(82.2, a), pol(.9, a + 90), pol(.10, a); bi.quads([[(*(c + t - u), -.68), (*(c - t - u), -.68), (*(c - t + u), -.68), (*(c + t + u), -.68)]], T["room"], np.array([[(9, .8)] * 4]))
    for i, a in enumerate(np.arange(a0 + 5, a1 - 3, 4.8)): lights.append(dict(kind="AREA", loc=(*pol(80.9, a), -.98), size=(3.4, .5), power=270 * (1.0, .8, .92, .7, .97)[i % 5], color=(1, .76, .47), rotz=math.radians(a + 90), tilt=math.radians(50)))      # thrown out between the columns, six metres onto the grass
    for i, a in enumerate(np.arange(a0 + 6, a1 - 4, 7.2)): lights.append(dict(kind="AREA", loc=(*pol(81.6, a), -.85), size=(2.6, 1.0), power=250 * (1.0, .7, .9, .55)[i % 4], color=(1, .74, .45), rotz=math.radians(a + 90)))


def _frame(d):
    x = np.asarray(d, float); x = x / np.linalg.norm(x); y = np.cross([0, 0, 1.0], x); y /= np.linalg.norm(y); z = np.cross(x, y)
    return np.stack([x, y, z], 1)


# ------------------------------------------------------------------------------------------------------ bridges
def bridge(b, bi, T, p, q, w, z0, z1, seed, skin="dark", legs=0):
    """Enclosed link at upper level: ribbon glass on both sides, pipes on its roof."""
    p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([d[1], -d[0]]); a = math.atan2(d[1], d[0])
    for s in (1, -1):
        u, v = (p + n * w / 2, q + n * w / 2) if s > 0 else (q - n * w / 2, p - n * w / 2)
        k = max(1, int((z1 - z0) // 4.4)); st = (z1 - z0) / k
        for i in range(k):
            z = z0 + i * st
            ribbon(b, bi, T, line_path(u, v, 2.0), z + 1.1, z + 2.6, seed + i * 3 + s, floor=z + .2, depth=w * .6, frame="char", on=.85, level=.9, desks=False)
            wall_quads(b, u, v, z, z + 1.1, T[skin]); wall_quads(b, u, v, z + 2.6, z + st, T[skin])
        wall_quads(b, u, v, z1, z1 + .9, T[skin])
    c = (p + q) / 2
    b.boxes([[*c, z1 + .05]], [[L, w - .1, .1]], T["deck"], 0, rotz=a); b.boxes([[*c, z0 - .2]], [[L, w, .4]], T["grey"], .02, rotz=a)
    for s in (1, -1): b.boxes([[*(c + n * s * (w / 2 - .1)), z1 + .95]], [[L, .3, .12]], T["wsteel"], .02, rotz=a)
    for k, off in enumerate((-.24, -.1, .06, .2)): b.cyls([[*(p + n * w * off), z1 + .55]], [[*(q + n * w * off), z1 + .55]], .18 - .02 * k, T["galv"], 12)
    for t in np.linspace(0, 1, legs + 2)[1:-1]:
        for s in (1, -1): b.boxes([[*(p + d * L * t + n * s * (w / 2 - .8)), z0 / 2]], [[1.1, 1.1, z0]], T["concrete"], .05, rotz=a)
