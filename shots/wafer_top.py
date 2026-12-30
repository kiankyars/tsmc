"""Shot 6: the last metal we fall onto. One plan of straps, bars and pads feeds both the painted chip and, for the last
frames, real copper: rounded slabs with liner, crystal grains and depth. In the middle the plan is the next shot's own
layout, so the dissolve lands on the same metal; outside it is continued with the same habits.

Plan coordinates: um from the landing point, x to the right of the last frame, y up; z = 0 on top of the straps.
"""
import functools, hashlib, inspect, math, re
import numpy as np

HX, HY = 520.0, 232.0                                           # half size of the patch that turns into real metal
P15, W15, T15 = 4.30, 2.05, .80
P14, W14, T14 = .82, .42, .80
Z14 = -1.48                                                     # top of the bars
Z13 = -2.93                                                     # top of the thin wires below
ROWS = 30                                                       # straps from one row of pads to the next
PAD_R = 23.0
LAND = 1.30                                                     # size of the thin round plate under a bump, in shares of its radius
TALL = .74                                                      # height of a bump, in shares of its radius
LIGHT = (-.34, .94)                                             # the way to the low light of the landing, seen from above
NEXT = (.920, .505, .370)                                       # the next shot's copper
PAD0 = (-58.0, -44.0)                                           # one pad of the staggered grid: low and to the left of the landing point, never two of them side by side like eyes. Its row sits on the strap nearest to this.


# ------------------------------------------------------------------ the next shot's layout
@functools.lru_cache(None)
def _neighbour():
    """-> dict(y15, straps (n, 4): yc, x0, x1, width factor; bars (n, 4): xc, y0, y1, factor; thin (n, 4): yc, x0, x1, width um) or None"""
    try:
        from shots import wafer_next
        w = wafer_next.wiring()
        seed = int(re.search(r"default_rng\((\d+)\)", inspect.getsource(w.build)).group(1))
        S, _ = w.layout(np.random.default_rng(seed))
        x1, y1, _ = w.cam(1.0)["loc"]
        a, b, c = S[15], S[14], S[13]
        s = np.c_[a.u - x1, -(a.v1 - y1), -(a.v0 - y1), a.w]
        q = np.c_[-(b.u - y1), b.v0 - x1, b.v1 - x1, b.w]
        t = np.c_[c.u - x1, -(c.v1 - y1), -(c.v0 - y1), c.w * w.LV[13].wt]
        if abs(w.LV[15].pitch - P15) > 1e-6 or abs(w.LV[14].pitch - P14) > 1e-6:
            raise ValueError("other pitches")
        return dict(y15=float((w.X15 - x1) % P15), straps=s, bars=q, thin=t)
    except Exception as e:
        print("[wafer] top metal without the next shot's layout:", e)
        return None


def y15():
    n = _neighbour()
    return n["y15"] if n else 2.70


# ------------------------------------------------------------------ pads
def pad_y():
    """Height of row 0: the middle of a strap, so that every pad sits in the rhythm of the straps in the same way."""
    return y15() + round((PAD0[1] - y15()) / P15) * P15


def pad_grid(x0, x1, y0, y1, px=150.0, py=ROWS * P15, ox=PAD0[0], oy=None):
    """Staggered rows. -> i, j, x, y"""
    out = []
    oy = pad_y() if oy is None else oy
    for j in range(int(math.ceil((y0 - oy) / py)), int(math.floor((y1 - oy) / py)) + 1):
        o = ox + (j % 2) * px / 2
        for i in range(int(math.ceil((x0 - o) / px)), int(math.floor((x1 - o) / px)) + 1):
            out.append((i, j, o + i * px, oy + j * py))
    return out


def bus(k):
    """Straps are not all alike: broad ones carry the bumps and run half way between them, others are twice as wide as usual, and fine ones fill the
    rest in fives. For strap number k: the middle (in rows, may be a half) and the count of the rows that are joined there, or None for a fine one."""
    k0 = round((pad_y() - y15()) / P15)
    for c, n in ((0.0, 3), (7.5, 2), (15.0, 3), (22.5, 2)):
        d = (k - k0 - c + ROWS / 2) % ROWS - ROWS / 2
        if abs(d) < n / 2:
            return k - d, n
    return None


def dummy(k):
    """The middle one of every five fine rows is no strap but a row of small squares, put there only to keep the polish even."""
    return (k - round((pad_y() - y15()) / P15)) % ROWS in (4, 11, 19, 26)


FORK = 60.0                                                     # so far from the landing point the straps stay single: the next shot's own


# ------------------------------------------------------------------ the plan
@functools.lru_cache(None)
def plan():
    n = _neighbour()
    rng = np.random.default_rng(77)
    Y = y15()
    S = []
    IN = 47.9
    CUT = (-HX - 40, -377.0, 380.0, HX + 40)                    # straps run unbroken from one block border to the next
    def lay(k, yc, a, b, w=1.0, solid=False):
        """One row from a to b: cut at the block borders."""
        if dummy(k) and not solid:
            x = (np.arange(math.ceil((a + 1.2) / P15 - .5), math.floor((b - 1.2) / P15 - .5) + 1) + .5) * P15
            x = x[np.all([np.abs(x - q) > 1.9 for q in CUT], 0)]
            S.extend([yc, v - W15 / 2, v + W15 / 2, w] for v in x)
            return
        parts = [(a, b)]
        for q in CUT[1:-1]:
            parts = [r for u, v in parts for r in (((u, q - .45), (q + .45, v)) if u + 2 < q < v - 2 else ((u, v),))]
        S.extend([yc, u, v, w] for u, v in parts)
    rows = range(int(math.ceil((-HY - Y) / P15)), int(math.floor((HY - Y) / P15)) + 1)
    for k in rows:
        yc = Y + k * P15
        near = n["straps"][np.abs(n["straps"][:, 0] - yc) < 1.2] if n and abs(yc) < 35 else np.zeros((0, 4))
        END, wide = HX + 40, bus(k)
        if wide:
            yb, wb, first = Y + wide[0] * P15, (W15 + (wide[1] - 1) * P15) / W15, k - wide[0] < -(wide[1] - 1) / 2 + .1
        if len(near) == 0:
            if not wide:
                lay(k, yc, -END, END)
            elif first:
                lay(k, yb, -END, END, wb)
            continue
        if wide:                                                # out there the rows are joined to one broad strap
            if first:
                lay(k, yb, -END, -FORK, wb); lay(k, yb, FORK, END, wb)
            END = FORK
        near = near.copy()
        far = np.zeros(len(near), bool)
        for side in (1, -1):
            c = 2 if side > 0 else 1
            e = side * near[:, c] > IN
            if e.any() and near[e, 3].max() > .9:               # a full strap leaves the known middle: it simply goes on
                near[e, c] = side * END
                far |= e
                continue
            x = (side * near[:, c]).max()
            if e.any():
                x = min(48.0 + rng.uniform(6, 40), END - 2)
                near[e, c] = side * x
            lay(k, yc, *sorted((side * (x + rng.uniform(.7, 1.1)), side * END)))
        S += near[~far].tolist()
        for q in near[far]:
            lay(k, *q, solid=True)
    S = np.array(S)
    pads = [q for q in pad_grid(-HX - 60, HX + 60, -HY - 60, HY + 60) if q[:2] not in GONE]
    # bars
    B = []
    kx = np.arange(int(-HX / P14) - 1, int(HX / P14) + 2)
    for k in kx:
        xc = -(k + .5) * P14
        if abs(xc) > HX:
            continue
        near = n["bars"][np.abs(n["bars"][:, 0] - xc) < .2] if n else np.zeros((0, 4))
        power = k % 4 in (0, 3)
        w = 1.06 if power else 1.0
        def run(a, b):
            y = a
            while y < b:
                L = rng.uniform(24, 110) if abs(xc) > 60 else rng.uniform(9, 46)
                e = y + L if y + L < b - 6 else b
                B.append([xc, y, e, w]); y = e + rng.uniform(.35, .7)
        if len(near):
            near = near[(near[:, 1] < HY) & (near[:, 2] > -HY)]
            B += near.tolist()
            run(-HY - 6, near[:, 1].min() - .5); run(near[:, 2].max() + .5, HY + 6)
        else:
            run(-HY - rng.uniform(4, 40), HY + 6)
    B = np.array(B)
    return dict(straps=S, bars=B, thin=_thin(n), pads=np.array([q[2:] for q in pads]), y15=Y)


def _thin(n, reach=36.0):
    """Lowest wires we can see: routed one by one in the middle (the next shot's own), carried on around it and thinning out block by block."""
    from shots.wafer_paint import h01
    t = n["thin"] if n else np.zeros((0, 4))
    p, box = .147, (-7.0, 7.0, -4.95, 10.95)
    o = 0.0
    if len(t):
        q = t[t[:, 3] < .1, 0] % p
        o = float(np.median(q[np.abs(q - q[np.argmax((np.abs(q[:, None] - q[None]) < .004).sum(1))]) < .004]))
    rng = np.random.default_rng(405)
    y = o + p * np.arange(int(-64 / p), int(70 / p))
    L = np.exp(rng.normal(math.log(.42), .75, (len(y), 260))).clip(.15, 5)
    g = np.where(rng.random(L.shape) < .82, .045, rng.uniform(.15, 1.2, L.shape))
    a = -80 - rng.uniform(0, 3, (len(y), 1)) + np.cumsum(L + g, 1) - L
    b, y = a + L, np.broadcast_to(y[:, None], L.shape)
    x = (a + b) / 2
    d = np.hypot(np.maximum(np.maximum(box[0] - x, x - box[1]), 0), np.maximum(np.maximum(box[2] - y, y - box[3]), 0))
    block = lambda w, h, k: h01(np.floor(x / w).astype(np.int64), np.floor(y / h).astype(np.int64), k)
    ok = (d > .03) & (.45 * block(1.26, 2.1, 7) + .55 * block(6.3, 4.2, 8) < 1.02 * np.exp(-(d / reach) ** 1.4))
    return np.concatenate([t, np.stack([y[ok], a[ok], b[ok], np.full(int(ok.sum()), .074)], 1)])


GONE = {(-2, 1), (2, -1)}                                       # places without a pad
EDGE, LIT, DIM = .34, 1.55, .42                                 # width of a strap's shoulders, um, and how much light each keeps


class _Plain:
    """The few calls of wafer_nodes.Tree that `shade` needs, on arrays."""
    max, min, sqrt = staticmethod(np.maximum), staticmethod(np.minimum), staticmethod(np.sqrt)
    exp = staticmethod(np.exp)

    @staticmethod
    def ramp(x, a, b):
        q = np.clip((x - a) / (b - a), 0, 1)
        return q * q * (3 - 2 * q)


def shade(t, dx, dy, r):
    """Share of the light left on the ground beside a bump: a soft shadow that leans away from the low light, and the dark at its foot. dx, dy from its middle, um."""
    s = t.min(t.max(dx * -LIGHT[0] + dy * -LIGHT[1], 0.0), r * 1.15)
    ex, ey = dx + s * LIGHT[0], dy + s * LIGHT[1]
    soft = s * .42 + 2.4
    k = t.ramp((t.sqrt(ex * ex + ey * ey) - r) / soft, 1.0, -1.0) * (1.0 - s * (.42 / r))
    foot = t.exp(t.max(t.sqrt(dx * dx + dy * dy) - r, 0.0) * -.17)
    return (1.0 - k * .54) * (1.0 - foot * .32)


@functools.lru_cache(None)
def tones():
    """No two straps are polished alike: a brightness for each, by its number from the landing point."""
    n = 8192
    return .86 + .26 * np.random.default_rng(15).random(n), n // 2


def key():
    p = plan()
    h = hashlib.sha1()
    for k in ("straps", "pads"):
        h.update(np.round(p[k], 3).astype(np.float32).tobytes())
    return h.hexdigest()[:10]


# ------------------------------------------------------------------ the painter's side
def paint_straps(c, lx, ly, x0, x1, y0, y1, w, cu, liner, a=1.0):
    """Straps of the plan inside the box x0..y1 (um in the field; lx, ly = landing point there)."""
    S = plan()["straps"]
    k = w / W15
    X0, X1, Y0, Y1 = max(x0, c.x0 - 2) - lx, min(x1, c.x1 + 2) - lx, max(y0, c.y0 - 2) - ly, min(y1, c.y1 + 2) - ly
    m = (S[:, 1] < X1) & (S[:, 2] > X0) & (S[:, 0] > Y0 - 1.1) & (S[:, 0] < Y1 + 1.1)
    lin = .13
    for yc, a0, a1, wf in S[m]:
        h = W15 * wf * k / 2
        b0, b1 = max(a0, x0 - lx) + lx, min(a1, x1 - lx) + lx
        v0, v1 = max(yc - h, y0 - ly) + ly, min(yc + h, y1 - ly) + ly
        if b1 <= b0 or v1 <= v0:
            continue
        c.rect(b0, b1, v0, v1, liner, a=a)
        u0, u1 = b0 + (lin if a0 > x0 - lx else 0), b1 - (lin if a1 < x1 - lx else 0)
        c.rect(u0, u1, v0 + lin, v1 - lin, cu, a=a)
        if v1 - v0 > 1.2:                                       # rounded shoulders: one takes the low light, the other turns away from it
            c.rect(u0, u1, v1 - lin - EDGE, v1 - lin, cu * LIT, a=a)
            c.rect(u0, u1, v0 + lin, v0 + lin + EDGE, cu * DIM, a=a)


# ------------------------------------------------------------------ real metal
def slabs(b, xc, yc, lx, ly, z1, t, rc, lin, taper, dish, horn, top, rim, side, narc=2):
    """Many damascene wires in one go, with the cross-section they have in the next shot: tapered sides, a dark liner standing a hair
    proud, and copper that is dished by the polish and climbs to the liner in a small lip. That lip draws the bright line along each edge."""
    n = len(xc)
    if n == 0:
        return
    xc, yc, lx, ly = (np.broadcast_to(np.asarray(v, float), (n,)) for v in (xc, yc, lx, ly))
    ang = np.radians(np.concatenate([np.linspace(0, 90, narc + 1) + 90 * q for q in range(4)]))
    sx, sy = np.repeat([1, -1, -1, 1], narc + 1), np.repeat([1, 1, -1, -1], narc + 1)
    m = len(ang)
    half = np.minimum(lx, ly)[:, None] / 2
    r = np.minimum(rc, half * .98)
    cx, cy = xc[:, None] + sx * (lx[:, None] / 2 - r), yc[:, None] + sy * (ly[:, None] / 2 - r)
    ca, sa = np.cos(ang)[None], np.sin(ang)[None]
    def ring(off, z, lean):
        """off: how far outside the wire's edge; lean: outward tilt of the normal in degrees."""
        rr = np.maximum(r + off, r * .05)
        P = np.stack([cx + ca * rr, cy + sa * rr, np.full((n, m), z)], -1)
        h, v = math.sin(math.radians(lean)), math.cos(math.radians(lean))
        N = np.stack([np.broadcast_to(ca * h, (n, m)), np.broadcast_to(sa * h, (n, m)), np.full((n, m), v)], -1)
        return P, N
    across = lambda P: np.stack([(P[..., 1] - yc.reshape(-1, *[1] * (P.ndim - 2))) / (ly.reshape(-1, *[1] * (P.ndim - 2)) / 2), np.broadcast_to(ly.reshape(-1, *[1] * (P.ndim - 2)) * 500.0, P.shape[:-1])], -1).reshape(-1, 2)     # for the shader: -1..1 across the wire, and half its width in um
    def bands(rings, mat):
        P = np.stack([q[0] for q in rings], 1); N = np.stack([q[1] for q in rings], 1)     # n, rows, m, 3
        k = len(rings)
        i = np.arange(m); j = (i + 1) % m
        f = np.concatenate([np.stack([a * m + i, a * m + j, (a + 1) * m + j, (a + 1) * m + i], 1) for a in range(k - 1)])
        F = (f[None] + (np.arange(n) * k * m)[:, None, None]).reshape(-1)
        b.add(P.reshape(-1, 3), N.reshape(-1, 3), F, np.full(n * len(f), 4), mat, across(P)[F])
    inner = -(half - .78 * (half - lin))                        # where the flat middle of the face ends
    crest, lip, flat = (-lin, z1 - .9 * horn, -51), (-1.25 * lin, z1 - .25 * dish - horn, -23), (inner, z1 - .8 * dish - horn, 0)
    bands([ring(-taper, z1 - t, 90), ring(0, z1 - .9 * lin, 84)], side)
    bands([ring(0, z1 - .9 * lin, 84), ring(-.02 * lin, z1 - .25 * lin, 66), ring(-.30 * lin, z1, 19), ring(-.82 * lin, z1 - .1 * horn, -31), ring(*crest)], rim)
    bands([ring(*crest), ring(*lip), ring(*flat)], top)
    P, N = ring(*flat)
    F = (np.arange(m)[None] + (np.arange(n) * m)[:, None]).reshape(-1)
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), F, np.full(n, m), top, across(P)[F])


def land(a, b, f0=112, f1=125):
    """A number that goes from a to b while we come down."""
    from shots import wafer_time as T
    return lambda f: a + (b - a) * float(T.smooth(f, f0, f1))


@functools.lru_cache(None)
def _origin():
    """The landing point in the next shot's coordinates (um), top of the straps: its crystals are ours, grain for grain."""
    try:
        from shots import wafer_next
        w = wafer_next.wiring()
        x, y, _ = w.cam(1.0)["loc"]
        return float(x), float(y), float(w.Z_TOP)
    except Exception:
        return 0.0, 0.0, 0.0


@functools.lru_cache(None)
def recipe(n):
    """How the next shot makes the copper of its level n: ours must be the same when the two are dissolved."""
    r = dict(grain={15: .66, 14: .36}[n], base=NEXT, tilt=.075, tone=.10, twin=.20, thin=None, rough=(.09, .24), warp=.45, side_rough=.36, liner=(.17, .155, .145))
    try:
        from shots import wafer_next
        w = wafer_next.wiring()
        r["base"] = tuple(float(v) for v in re.search(r"cu, co = np\.array\(\[([^\]]+)\]", inspect.getsource(w.build)).group(1).split(","))
        if hasattr(w, "TOP_ALL"):
            new = {**w.TOP_ALL, **w.TOP[n]}
            r.update({k: new[k] for k in r if k in new}); r["thin"] = bool(new.get("thin", False))
    except Exception as e:
        print("[wafer] copper by our own recipe:", e)
    return r


def shutter():
    """The next shot's shutter: ours must be the same where the two are dissolved."""
    try:
        from shots import wafer_next
        w = wafer_next.wiring()
        return float(re.search(r"motion_blur_shutter\s*=\s*([.\d]+)", inspect.getsource(w)).group(1))
    except Exception:
        return .30


def copper(name, n, base=(.913, .539, .429), sides=False, tilt=None, dark=1.0, veil=None, strap=False, trace=0.0):
    """Polished copper: crystals under a micron across with crooked borders, some with straight twin bands, each a hair off level.
    Same recipe and same coordinates as in the next shot. tilt and dark may be functions of the frame."""
    from shots.wafer_nodes import Tree, S
    from shots import wafer_time as T
    q = recipe(n)
    grain, rough, tone, twin, warp = q["grain"], q["rough"], q["tone"], q["twin"], q["warp"]
    tilt = q["tilt"] if tilt is None else tilt
    b0, b1 = {None: (.14, .36), False: (.10, .28), True: (.05, .11)}[q["thin"]]
    m, t = Tree.material(name)
    key = lambda nm, v: t.value(nm, v, (T.F0, T.F1)) if callable(v) else v
    geo = t.N.new("ShaderNodeNewGeometry")
    ox, oy, oz = _origin()
    x, y, z = t.xyz(t.vm("SCALE", S(t, geo.outputs["Position"]), scale=1000.0))
    P = t.vec(y + ox, oy - x, z + oz)
    coming = t.value("still coming down", land(1.0, 0.0, 113, 123), (T.F0, T.F1))      # what follows is for the way down only: the next shot's copper is flat and stands alone
    shadow = 1.0 - (1.0 - pad_shade(t, x, y)) * coming
    N = S(t, geo.outputs["Normal"])
    crook = t.node("ShaderNodeTexNoise", out=1, Vector=P, Scale=.9 / grain, Detail=1.0)
    Pg = t.vm("ADD", P, t.vm("SCALE", t.vm("SUBTRACT", crook, (.5, .5, .5)), scale=warp * grain))
    c = t.node("ShaderNodeTexVoronoi", out=1, props=dict(voronoi_dimensions="3D", feature="F1"), Vector=Pg, Scale=1.0 / grain)
    cx, cy, cz = t.xyz(c)
    d = t.vm("NORMALIZE", t.vm("SUBTRACT", c, (.5, .5, .5)))
    s = t.vm("DOT_PRODUCT", P, d) * (1.0 / (grain * twin * 2.6)) + cx * 17.0
    band = (t.fract(s) < b0 + cy * b1) * (cz > .38)
    o = cz * .72 + band * .30
    k = (1.0 - tone * .75) + o * (tone * 1.5)
    base = t.mixc(t.value("own colour to next", land(0.0, 1.0), (T.F0, T.F1)), base, q["base"])
    col = t.scale(base, k * key("dark", dark))
    r = rough[0] + (cx * .7 + band * .3) * (rough[1] - rough[0])
    nx, ny, nz = t.xyz(t.vm("ADD", t.vm("SUBTRACT", c, (.5, .5, .5)), t.vm("SCALE", t.vm("SUBTRACT", t.vec(cy, cz, cx), (.5, .5, .5)), scale=band * .8)))
    N = t.vm("ADD", N, t.vm("SCALE", t.vec(-ny, nx, nz), scale=key("tilt", tilt)))
    if strap:                                                   # rounded shoulders, and no two straps polished alike
        v, hw, _ = t.xyz(t.node("ShaderNodeTexCoord", out=2))
        N = t.vm("ADD", N, t.vec(0.0, v * t.ramp((1.0 - abs(v)) * hw, .52, .04) * coming * .62, 0.0))
        tab, mid = tones()
        from shots.wafer_optics import _table
        row = t.floor((y - v * hw - y15()) / P15 + .75)
        a, _ = t.image(_table("wafer strap tones", np.repeat(tab[None, mid - 128:mid + 128, None], 3, 2)), (row + 128.5) / 256.0, .5, "Closest")
        shadow = shadow * t.mix(coming, 1.0, t.xyz(a)[0])
    nrm = t.vm("NORMALIZE", N)
    sh = t.glossy(t.scale(col, shadow), q["side_rough"] if sides else r, nrm)
    if trace:
        from shots.wafer_optics import rainbow
        sh = t.add_shader(sh, t.emission(t.scale(rainbow(t, x * 1e-3, y * 1e-3, S(t, geo.outputs["Incoming"])), pad_shade(t, x, y) * trace)))
    if veil is not None:                                        # the faint blue of the glass above it
        sh = t.add_shader(sh, t.emission(veil, t.value("veil", land(0.0, 1.0), (T.F0, T.F1))))
    t.out(sh)
    return m


def pad_shade(t, x, y):
    """`shade` of the nearest bump, um from the landing point."""
    px, py = 150.0, ROWS * P15
    b = (y - pad_y()) / py + .5
    j = t.floor(b)
    a = (x - PAD0[0]) / px - t.fract(j * .5 + .001) + .5 + .001
    i = t.floor(a)
    s = shade(t, (a - i - .5) * px, (b - j - .5) * py, PAD_R)
    for gi, gj in GONE:
        s = t.max(s, (abs(i - gi) < .5) * (abs(j - gj) < .5))
    return s


def bump_copper(name, fade, base=(.945, .575, .440), grain=1.7):
    """Plated copper of a bump: satin, fine crystals, a little darker and browner down the side."""
    from shots.wafer_nodes import Tree, S
    m, t = Tree.material(name)
    geo = t.N.new("ShaderNodeNewGeometry")
    P = t.vm("SCALE", S(t, geo.outputs["Position"]), scale=1000.0)
    _, _, z = t.xyz(P)
    c = t.node("ShaderNodeTexVoronoi", out=1, props=dict(voronoi_dimensions="3D", feature="F1"), Vector=P, Scale=1.0 / grain)
    cx, cy, cz = t.xyz(c)
    big = t.node("ShaderNodeTexNoise", Vector=P, Scale=.055, Detail=2.0)
    nrm = t.vm("NORMALIZE", t.vm("ADD", S(t, geo.outputs["Normal"]), t.vm("SCALE", t.vm("SUBTRACT", c, (.5, .5, .5)), scale=.075)))
    x, y, _ = t.xyz(P)
    plate = t.ramp(z, 1.5, .9)
    k = (.86 + cz * .20) * (.90 + big * .20) * t.mix(plate, t.ramp(z, -1.0, 9.0, .55, 1.0), pad_shade(t, x, y))
    _, _, up = t.xyz(S(t, geo.outputs["Normal"]))
    sh = t.glossy(t.scale(base, k), t.mix(t.ramp(up, .72, .15) * (1.0 - plate), .17 + cx * .08, .62), nrm)      # the side is matt: a clear image of the straps in it would read as teeth
    t.out(t.mix_shader(t.value("fade", fade[0], fade[1]), t.node("ShaderNodeBsdfTransparent"), sh))
    return m


def bump_mesh(mat, r=PAD_R, seg=72):
    """A plated pillar: straight side, round shoulder, slightly domed top. Turned round its axis, with true normals."""
    from fab.geo import Build
    b = Build()
    h, c, lean = TALL * r, .24 * r, math.radians(11.0)          # height, radius of the shoulder, slope of the dome where the shoulder begins
    re = r - c + c * math.sin(lean); Rs = re / math.sin(lean)
    zs = h - (Rs - Rs * math.cos(lean)) - c * math.cos(lean)    # height of the shoulder's centre
    f = LAND * r                                                # the land it stands on: a thin round plate with a clean edge, so that no strap ends at the bump itself
    q = [(f, -.3, 90.0), (f, .15, 90.0), (f - .22, .50, 45.0), (f - .75, .70, 6.0), (f - 1.6, .70, 0.0), (r + 1.3, .70, 0.0), (r + .45, .95, 32.0), (r, 1.9, 90.0)]
    q += [(r, zs * .5, 90.0)] + [(r - c + c * math.cos(math.radians(a)), zs + c * math.sin(math.radians(a)), 90.0 - a) for a in np.linspace(0, 79.0, 10)]
    q += [(Rs * math.sin(a), h - Rs + Rs * math.cos(a), math.degrees(a)) for a in lean * np.array((.75, .5, .25, .04))]
    an = 2 * math.pi * np.arange(seg) / seg
    R, Z, L = (np.array(v) for v in zip(*q)); L = np.radians(L)
    P = np.stack([R[:, None] * np.cos(an), R[:, None] * np.sin(an), np.repeat(Z[:, None], seg, 1)], -1) * 1e-3
    N = np.stack([np.sin(L)[:, None] * np.cos(an), np.sin(L)[:, None] * np.sin(an), np.repeat(np.cos(L)[:, None], seg, 1)], -1)
    i = np.arange(seg); j = (i + 1) % seg; n = len(q)
    F = np.concatenate([np.stack([a * seg + i, a * seg + j, (a + 1) * seg + j, (a + 1) * seg + i], 1) for a in range(n - 1)])
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), F.reshape(-1), np.full(len(F), 4), mat)
    b.add(P[-1], N[-1], np.arange(seg), [seg], mat)
    return b.object("bump")


def build(sites, open_from=107):
    """The metal under the hole that opens in the painted chip, plus the pads that stand on it. Units mm."""
    import bpy
    from fab.geo import Build, instances
    from shots.wafer_nodes import Tree, S
    from shots import wafer_time as T
    p = plan()
    # the lower level sits deep in glass: first as strong as in the painted chip, in the end as in the next shot. The crystals wake while we are still falling.
    wake = lambda n: land(recipe(n)["tilt"] * .6, recipe(n)["tilt"], 110, 118)
    cu15, cu14 = copper("top strap", 15, tilt=wake(15), dark=land(.92, 1.0), strap=True, trace=.62), copper("bar", 14, tilt=wake(14), dark=land(.22, .76, 111, 121), veil=(.001, .002, .0038), trace=1.0)
    s15, s14 = copper("strap side", 15, sides=True, dark=.9), copper("bar side", 14, sides=True, dark=.42)
    rim, t = Tree.material("liner"); t.out(t.glossy(recipe(15)["liner"], .42))
    obs = []
    b = Build()
    q = p["straps"]
    u = 1e-3
    slabs(b, (q[:, 1] + q[:, 2]) / 2 * u, q[:, 0] * u, (q[:, 2] - q[:, 1]) * u, W15 * q[:, 3] * u, 0.0, T15 * u, .28 * u, .022 * u, .06 * u, .018 * u, .008 * u, cu15, rim, s15, 3)
    q = p["bars"]
    near = (np.abs(q[:, 0]) < 70) & (q[:, 1] < 40) & (q[:, 2] > -40)
    for g, na in ((near, 2), (~near, 1)):
        k = q[g]
        slabs(b, k[:, 0] * u, (k[:, 1] + k[:, 2]) / 2 * u, W14 * k[:, 3] * u, (k[:, 2] - k[:, 1]) * u, Z14 * u, T14 * u, .15 * u, .014 * u, .03 * u, .010 * u, .005 * u, cu14, rim, s14, na)
    obs.append(b.object("top metal"))
    # thin wires far below, and the blue dark they float in
    q = p["thin"]
    thin, t = Tree.material("thin wire")
    up = t.value("deep", lambda f: float(T.smooth(f, 107, 121)), (T.F0, T.F1))       # not there when the copper opens (the painted chip has none), then they come up smoothly, so that nothing pops in
    t.out(t.add_shader(t.glossy(t.scale((.90, .52, .37), up), .30), t.emission((.006, .010, .018), up)))
    b = Build()
    if len(q):
        x0, x1, y0, y1 = q[:, 1] * u, q[:, 2] * u, (q[:, 0] - q[:, 3] / 2) * u, (q[:, 0] + q[:, 3] / 2) * u
        z = np.full(len(q), Z13 * u)
        b.quads(np.stack([np.c_[x0, y0, z], np.c_[x1, y0, z], np.c_[x1, y1, z], np.c_[x0, y1, z]], 1), thin)
    floor, t = Tree.material("deep")
    geo = t.N.new("ShaderNodeNewGeometry")
    P = t.vm("SCALE", S(t, geo.outputs["Position"]), scale=1000.0)
    x, y, _ = t.xyz(P)
    n1 = t.node("ShaderNodeTexNoise", props=dict(noise_dimensions="2D"), Vector=t.vec(x * .35, y * .35), Scale=1.0, Detail=3.0)
    row = t.fract(x / .147); cell = t.node("ShaderNodeTexWhiteNoise", props=dict(noise_dimensions="2D"), Vector=t.vec(t.floor(x / .147), t.floor(y / 1.6)))
    wire = (row < .5) * (cell > .45)
    t.out(t.emission(t.mixc(wire * .5, (.0045, .0105, .024), (.030, .024, .030)), .5 + n1))
    z = (Z13 - .22) * u
    b.quads([[[-HX * u, -HY * u, z], [HX * u, -HY * u, z], [HX * u, HY * u, z], [-HX * u, HY * u, z]]], floor)
    obs.append(b.object("lower wires"))
    for o in obs:
        for f, h in ((T.F0 - 1, True), (open_from, False)):
            o.hide_render = h; o.keyframe_insert("hide_render", frame=f)
    # pads
    face = bump_copper("bump", (lambda f: float(T.smooth(f, 89, 97)), (T.F0, T.F1)))
    src = {r: bump_mesh(face, r) for r in sorted({round(s[2], 2) for s in sites})}
    names = list(src)
    P = np.array([(s[0] * u, s[1] * u, 0.0) for s in sites])
    idx = np.array([names.index(round(s[2], 2)) for s in sites])
    o = instances("pads", [src[r] for r in names], P, None, None, idx)
    for f, h in ((T.F0 - 1, True), (89, False)):
        o.hide_render = h; o.keyframe_insert("hide_render", frame=f)
