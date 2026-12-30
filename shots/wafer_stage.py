"""Shot 6: hardware. The wafer, its table and mirror block (still in this shot's frame) and the machine above them,
which is parented to one empty and slides over the wafer as the stage steps. Unit: 1 mm, wafer surface at z = 0."""
import math
import numpy as np
import bpy
from fab.geo import Build, instances, rrect, inset
from fab.mats import pbr, emitter, srgb
from shots import wafer_time as T

CX, CY = T.CENTRE
NOTCH = 0.0                                                     # at three o'clock, in clear view from frame 16 to 46


# ------------------------------------------------------------------ wafer
def outline(R=T.R_WAFER, extra=0.0):
    """Wafer edge, counter-clockwise, with its 1 mm notch: 90 degree opening, rounded root and soft lips."""
    near = np.linspace(-3.2, 3.2, 161) / R
    far = np.linspace(3.2 / R, 2 * math.pi - 3.2 / R, 1400)[1:-1]
    th = np.concatenate([near, far])
    x = np.where(np.abs(np.arange(len(th)) - 80) <= 80, th * R, 1e3)
    v = 1.0 - (np.sqrt(x * x + .62 ** 2) - .62)
    s = .10
    d = np.where(np.abs(x) < 50, s * np.logaddexp(0, v / s), 0)
    rr = R - d + extra
    return np.c_[CX + rr * np.cos(th + NOTCH), CY + rr * np.sin(th + NOTCH)]


def wafer(top, edge):
    """Flat front as rings that shrink toward the landing point (keeps single precision exact there), then the bevel."""
    o = outline(extra=-.30)
    n = len(o)
    b = Build()
    k = np.r_[1.0, .8, .6, .4, .25, .15, .09, .05, .028, .015, .008, .004, .002, .001, .0005, .00025, .00012]
    V = np.concatenate([np.c_[o * s, np.zeros(n)] for s in k] + [np.zeros((1, 3))])
    i = np.arange(n); j = (i + 1) % n
    L, Tt = [], []
    for a in range(len(k) - 1):
        L.append(np.stack([a * n + i, a * n + j, (a + 1) * n + j, (a + 1) * n + i], 1).ravel()); Tt.append(np.full(n, 4))
    a = len(k) - 1
    L.append(np.stack([a * n + i, a * n + j, np.full(n, (a + 1) * n)], 1).ravel()); Tt.append(np.full(n, 3))
    b.add(V, np.tile([0, 0, 1.0], (len(V), 1)), np.concatenate(L), np.concatenate(Tt), top)
    ob = b.object("wafer")
    # bevel: 0.30 mm wide, 0.09 deep, round apex, underside
    prof = [(-.30, 0.0), (-.22, -.012), (-.13, -.040), (-.06, -.085), (-.018, -.17), (0.0, -.30), (0.0, -.48), (-.018, -.60), (-.06, -.69), (-.15, -.75), (-.32, -.775), (-9.0, -.775)]
    b = Build()
    R = [np.c_[outline(extra=e), np.full(n, z)] for e, z in prof]
    P = np.array(R)                                             # (rows, n, 3)
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1); dv = np.gradient(P, axis=0)
    N = np.cross(du, dv); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    N[0] = (0, 0, 1)
    if (N[5, :, :2] * (P[5, :, :2] - [CX, CY])).sum() < 0:
        N = -N; N[0] = (0, 0, 1)
    m = len(prof)
    q = np.concatenate([np.stack([(r + 1) * n + i, (r + 1) * n + j, r * n + j, r * n + i], 1) for r in range(m - 1)])
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), q.ravel(), np.full(len(q), 4), edge)
    b.object("wafer edge")
    return ob


def edge_glass(cam, lamps):
    """The polished, rounded edge of the wafer: dark silicon, and a thin bright glint from each lamp that travels along it as we move."""
    from shots.wafer_nodes import Tree, S
    from shots import wafer_time as T
    m, t = Tree.material("wafer edge")
    geo = t.N.new("ShaderNodeNewGeometry")
    x, y, _ = t.xyz(S(t, geo.outputs["Position"]))
    x, y = x - CX, y - CY
    r = t.sqrt(x * x + y * y)
    out = None
    def way(f, k):
        """Where on the rim a lamp is mirrored to us: it lies toward the middle between the way to the lens and the way to the lamp."""
        L, M = lamps[k], T.machine(f)
        c = np.array([CX, CY, 0.0]); p = np.array([M[0] + L.at, np.clip(CY, M[1] + L.a, M[1] + L.b), L.z]) if L.axis == "y" else np.array([np.clip(CX, M[0] + L.a, M[0] + L.b), M[1] + L.at, L.z])
        h = sum(v / np.linalg.norm(v) for v in (p - c, np.asarray(cam(f)["loc"]) - c))
        return h[:2] / np.linalg.norm(h[:2])
    fs = np.arange(T.F0 - 1, T.F1 + 2)
    for k, (wide, level, col) in enumerate(((.30, 5.0, (1.0, .95, .88)), (.42, 3.2, (.86, .92, 1.0)))):
        q = np.array([way(float(f), k) for f in fs]); g = np.exp(-.5 * (np.arange(-12, 13) / 4.0) ** 2); g /= g.sum()
        q = np.stack([np.convolve(np.pad(q[:, i], 12, mode="edge"), g, "valid") for i in (0, 1)], 1); q /= np.linalg.norm(q, axis=1, keepdims=True)
        a, b = (t.value(f"glint {k} {n}", lambda f, i=i: q[int(np.clip(round(f) - fs[0], 0, len(fs) - 1)), i], (T.F0, T.F1)) for i, n in enumerate("xy"))
        near = (x * a + y * b) / r
        c = t.scale(col, t.m("EXPONENT", (1.0 - near) * (-1.0 / (wide * wide / 2))) * level)
        out = c if out is None else t.addc(out, c)
    nz = t.xyz(S(t, geo.outputs["Normal"]))[2]
    out = t.scale(out, t.ramp(nz, .30, .62) * t.ramp(nz, .999, .93) * t.value("lit", lambda f: float(T.smooth(f, 8, 20)), (T.F0, T.F1)))
    t.out(t.add_shader(t.glossy((.36, .38, .44), .06), t.emission(out)))
    m.cycles.emission_sampling = "NONE"
    return m


# ------------------------------------------------------------------ around the wafer
def stage():
    si = pbr("silicon", (.345, .369, .426), .03, 1.0, breakup=0, tint_var=0)
    sic = pbr("block", "#090a0c", .15, .0, breakup=.045, scale=.012, ior=2.6, tint_var=.03)          # polished silicon carbide: 20 % reflection
    sat = pbr("ground ceramic", "#1a1c20", .30, 0, breakup=.06, scale=.05, ior=2.3)
    ink = pbr("engraving", "#8f959d", .55, 0, breakup=0, tint_var=0)
    hole_ = pbr("hole", "#020203", .6, 0, breakup=0, tint_var=0, spec=.1)
    mir = pbr("mirror coat", (.80, .82, .84), .012, 1.0, breakup=.004, tint_var=0)
    chrome = pbr("sensor chrome", (.55, .56, .58), .06, 1.0, breakup=.02)
    gold = pbr("gold", (.95, .66, .32), .16, 1.0, breakup=.04)
    steel = pbr("steel", (.52, .53, .55), .22, 1.0, breakup=.07, scale=.08)
    black = pbr("anodised", "#101114", .42, .0, breakup=.08, scale=.05)
    hose = pbr("hose", "#1d2a3c", .35, 0, breakup=.06, scale=.1)
    dark = pbr("glass dark", "#05060a", .03, 0, breakup=0, coat=1.0, coat_rough=.0)
    base = pbr("base plate", (.30, .31, .33), .16, 1.0, breakup=.05, scale=.01)
    cover = pbr("cover ring", "#0b0c0f", .07, .0, breakup=.03, scale=.012, ior=2.5, tint_var=.02)
    z0 = -.785                                                  # burl tops
    b = Build()
    # wafer table: sealing rim, burl field showing beyond the wafer, outer lip
    b.lathe([(151.6, z0 - 2.0), (151.6, z0 - .35), (140, z0 - .35)], sat, segs=360, center=(CX, CY, 0))
    # cover ring: flush with the wafer, polished like it, with a rounded lip on either side of a dark gap
    lip = lambda r0, s, z: [(r0, z - 1.6), (r0, z - .42), (r0 + s * .05, z - .20), (r0 + s * .16, z - .07), (r0 + s * .32, z - .015), (r0 + s * .5, z)]
    b.lathe(lip(150.95, 1, -.03)[::-1], steel, segs=720, center=(CX, CY, 0))
    b.lathe([(164.3, -.03), (151.45, -.03)], cover, segs=360, center=(CX, CY, 0))
    b.lathe(lip(164.8, -1, -.03), steel, segs=720, center=(CX, CY, 0))
    b.object("table")
    # burls
    p = 2.5
    g = np.arange(-66, 67) * p
    X, Y = np.meshgrid(g, g)
    R = np.hypot(X, Y)
    m = (R > 143) & (R < 150.9)
    pts = np.c_[X[m] + CX, Y[m] + CY, np.full(m.sum(), z0 - .35)]
    bb = Build(); bb.cyls([[0, 0, 0]], [[0, 0, .35]], .30, sat, segs=14, r1=.24); src = bb.object("burl")
    instances("burls", src, pts)
    # mirror block: polished top with a real chamfer, mirror coated sides
    b = Build()
    S = 452.0
    zt = -1.2
    pol = rrect(S, S, 7, 5, CX, CY)
    circ = lambda R, n=288: np.c_[CX + R * np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)), CY + R * np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))]
    ring_plate(b, inset(pol, 1.5), circ(166.7), zt, sic)
    b.lathe([(166.7, zt), (166.0, zt - .7), (166.0, zt - 4)], steel, segs=360, center=(CX, CY, 0))
    prism_side(b, pol, -64, zt - 1.5, mir); prism_bevel(b, pol, zt - 1.5, zt, 1.5, mir)
    line = lambda d, w, m, dz=.015: strip(b, inset(pol, d), inset(pol, d + w), zt + dz, m)
    line(7.0, .35, ink); line(8.6, .9, hole_)
    # scale strips with ticks along all four sides
    for k in range(4):
        c, q = (1, 0, -1, 0)[k], (0, 1, 0, -1)[k]
        R = lambda u, v, w=0.0: (CX + c * u - q * v, CY + q * u + c * v)
        def plate_(u0, u1, v0, v1, z_, m):
            b.quads([[(*R(u0, v0), z_), (*R(u1, v0), z_), (*R(u1, v1), z_), (*R(u0, v1), z_)]], m)
        plate_(208.0, 214.5, -150, 150, zt + .05, chrome)
        v = np.arange(-149, 150, 2.0)
        L = np.where(np.round((v + 149) / 2) % 5 == 0, 4.6, 2.6)
        b.quads([[(*R(208.6, y - .16), zt + .07), (*R(208.6 + l, y - .16), zt + .07), (*R(208.6 + l, y + .16), zt + .07), (*R(208.6, y + .16), zt + .07)] for y, l in zip(v, L)], hole_)
                                                                # the strips are wrung on, and the block is one piece of glass ceramic: no screws, no holes
    for (x, y, rot, txt, h) in ((-196, -219.5, 0, "WS2  0417-03", 4.2), (150, -219.5, 0, "TIS 2", 4.2), (219.5, -186, 90, "+X", 5.0), (-150, 215.5, 0, "+Y  300.000", 4.2), (-215.5, 150, 90, "REF 4", 4.2)):
        label(txt, CX + x, CY + y, zt + .03, h, math.radians(rot), ink)
    # sensors at the corners
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        x, y = CX + sx * 184, CY + sy * 184
        b.cyls([[x, y, zt - .5]], [[x, y, zt + .10]], 9.6, steel, segs=64)      # a round window, flush with the block, in a thin polished rim
        b.cyls([[x, y, zt - .5]], [[x, y, zt + .14]], 8.7, dark, segs=64)
    # carrier under the block
    b.box(CX - 262, CX + 262, CY - 262, CY + 262, -92, -66, black, 3)
    for s in (-1, 1):
        b.box(CX - 262, CX + 262, CY + s * 250 - 12, CY + s * 250 + 12, -66, -30, black, 2)
        b.box(CX + s * 250 - 12, CX + s * 250 + 12, CY - 238, CY + 238, -66, -30, black, 2)
        for q in np.linspace(-220, 220, 12):
            b.cyls([[CX + q, CY + s * 250, -30]], [[CX + q, CY + s * 250, -28.6]], 3.4, black, segs=18)
            b.cyls([[CX + s * 250, CY + q, -30]], [[CX + s * 250, CY + q, -28.6]], 3.4, black, segs=18)
        for k in range(3):                                      # cooling lines along the carrier
            y = CY + s * (236 - 7 * k)
            b.tube([[CX - 230, y, -52], [CX - 230, y, -40], [CX + 230, y, -40], [CX + 230, y, -52]], 2.4, hose if k else steel, segs=12, fillet=6)
    cable_slab(b, steel, black)
    # the floor belongs to the machine, so the stage visibly travels over it: polished magnet covers, 120 mm tiles
    f = Build()
    gx, gy = np.meshgrid(np.arange(-10, 11) * 120.0, np.arange(-8, 14) * 120.0)
    f.boxes(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -150.0)], [[118.0, 118.0, 12]], base, 1.2)
    f.box(-1300, 1300, -1000, 1700, -170, -157, black, 0)
    f.object("floor")
    b.object("stage")
    return si


def cable_slab(b, steel, black):
    """Flat ribbon cables that feed the moving stage: ribbed jackets, two of them amber, sagging from the carrier to the floor."""
    from scipy.interpolate import CubicSpline
    jacket = pbr("ribbon", "#0e1014", .34, 0, breakup=.07, scale=.03)
    kapton = pbr("kapton", "#43260e", .26, 0, breakup=.06, scale=.03)
    q = np.array([(-252, -50), (-300, -47), (-352, -51), (-420, -76), (-490, -114), (-570, -134), (-700, -138), (-960, -138)], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    c = CubicSpline(d, q)(np.linspace(0, d[-1], 64))
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    w, pitch = 26.0, 2.0
    v = np.linspace(0, w, int(w / pitch) * 8 + 1)
    rib = np.abs(np.sin(np.pi * v / pitch)) ** .6 * .8
    for layer, lift in enumerate((0.0, 9.0)):
        for k in range(5):
            y0 = CY + 12 + 29.5 * k + 6 * layer
            off = lift + rib[None] - .7 * layer * np.sin(np.linspace(0, 9, 64) + k)[:, None]
            X, Z = CX + c[:, :1] - t[:, 1:] * off, c[:, 1:] + t[:, :1] * off
            b.grid(X, np.broadcast_to(y0 + v[None], X.shape).copy(), Z, kapton if (k + 2 * layer) % 5 in (1,) else jacket)
    for x, z in ((-272, -49), (-338, -49.5)):                   # clamps
        b.box(CX + x - 6, CX + x + 6, CY + 4, CY + 172, z + 12.5, z + 17.5, black, .8)
        b.box(CX + x - 6, CX + x + 6, CY + 4, CY + 172, z - 8, z - 2.5, black, .8)
        for y in (CY + 7, CY + 88, CY + 169):
            b.cyls([[CX + x, y, z + 17.4]], [[CX + x, y, z + 19.6]], 2.6, steel, segs=20)


def ring_plate(b, poly, hole, z, mat):
    """Flat plate with a round hole: join each hole point to the outline."""
    c = hole.mean(0)
    P = np.asarray(poly)
    a = np.arctan2(hole[:, 1] - c[1], hole[:, 0] - c[0])
    # outline points at the same angles
    Q = []
    E = np.roll(P, -1, 0) - P
    for t in a:
        d = np.array([math.cos(t), math.sin(t)])
        den = d[0] * E[:, 1] - d[1] * E[:, 0]
        w = P - c
        s = (w[:, 0] * E[:, 1] - w[:, 1] * E[:, 0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        ok = (s > 0) & (u >= -1e-6) & (u <= 1 + 1e-6)
        Q.append(c + d * s[ok].min())
    Q = np.array(Q); n = len(hole)
    i = np.arange(n); j = (i + 1) % n
    zz = np.full(n, z)
    q = np.stack([np.c_[hole[i], zz], np.c_[Q[i], zz], np.c_[Q[j], zz], np.c_[hole[j], zz]], 1)
    b.quads(q, mat)


def strip(b, P, Q, z, mat):
    """Flat band between two outlines with the same number of points."""
    n = len(P); i = np.arange(n); j = (i + 1) % n; zz = np.full(n, z)
    b.quads(np.stack([np.c_[P[i], zz], np.c_[P[j], zz], np.c_[Q[j], zz], np.c_[Q[i], zz]], 1), mat)


def label(text, x, y, z, size, rot, mat):
    """Engraved and paint-filled lettering, lying flat."""
    cu = bpy.data.curves.new("label " + text, "FONT"); cu.body = text; cu.size = size * 1.4; cu.space_character = 1.15
    o = bpy.data.objects.new("label " + text, cu); bpy.context.scene.collection.objects.link(o)
    o.location = (x, y, z); o.rotation_euler = (0, 0, rot); cu.materials.append(mat)
    return o


def prism_side(b, P, z0, z1, mat):
    n = len(P); i = np.arange(n); j = (i + 1) % n
    b.quads(np.stack([np.c_[P[i], np.full(n, z0)], np.c_[P[j], np.full(n, z0)], np.c_[P[j], np.full(n, z1)], np.c_[P[i], np.full(n, z1)]], 1), mat)


def prism_bevel(b, P, z0, z1, w, mat):
    n = len(P); i = np.arange(n); j = (i + 1) % n
    Q = P; I = inset(P, w)
    b.quads(np.stack([np.c_[Q[i], np.full(n, z0)], np.c_[Q[j], np.full(n, z0)], np.c_[I[j], np.full(n, z1)], np.c_[I[i], np.full(n, z1)]], 1), mat)


# ------------------------------------------------------------------ the machine above
def machine(lamps):
    """Everything that moves with the light: housing, last mirror, tubes of light, sensor heads. Mostly seen as reflections."""
    fr = (T.F0, T.F1)
    e = bpy.data.objects.new("machine", None); bpy.context.scene.collection.objects.link(e)
    for f in range(fr[0] - 1, fr[1] + 2):
        e.location = (*T.machine(f), 0.0); e.keyframe_insert("location", frame=f)
    steel = pbr("m steel", (.42, .43, .46), .24, 1.0, breakup=.08, scale=.02)
    black = pbr("m black", "#0d0e12", .38, 0, breakup=.08, scale=.02)
    grey = pbr("m grey", "#3a3d44", .45, 0, breakup=.08, scale=.01)
    pipe = pbr("m pipe", (.26, .27, .30), .36, 1.0, breakup=.05, scale=.05)
    cab = pbr("m cable", "#0b0c10", .5, 0, breakup=.05)
    kids = []
    b = Build()
    Yw = 1560
    # housing: back wall with ribs, side walls, roof
    b.box(-1300, 1300, Yw, Yw + 20, -170, 1500, grey, 2)
    for x in np.arange(-1200, 1201, 300):
        b.box(x - 14, x + 14, Yw - 40, Yw, -170, 1500, black, 4)
    for z in (100, 430, 760, 1090):
        b.box(-1300, 1300, Yw - 46, Yw, z - 16, z + 16, black, 4)
    for s in (-1, 1):
        b.box(s * 1300 - 10, s * 1300 + 10, -900, Yw, -170, 1500, black, 2)
        for y in np.arange(-800, Yw, 230):
            b.box(s * 1280 - 12, s * 1280 + 12, y - 12, y + 12, -170, 1500, grey, 4)
    b.box(-1300, 1300, -900, Yw, 1480, 1500, black, 2)
    # beams carrying the lamps and the optics
    for y in (-520, 640):
        b.box(-1300, 1300, y - 34, y + 34, 700, 800, grey, 6)
        for x in np.arange(-1200, 1201, 120):
            b.cyls([[x, y - 34.5, 750]], [[x, y - 41, 750]], 8, steel, segs=20)
    for x in (-620, 620):
        b.box(x - 28, x + 28, -900, Yw, 720, 800, grey, 6)
    underside(b, dict(steel=steel, black=black, grey=grey, pipe=pipe, cab=cab))
    # cable looms and pipes on the back wall
    r = np.random.default_rng(4)
    for k in range(40):
        x = -1180 + 60 * k + r.uniform(-14, 14)
        z = r.choice([430, 760, 1090])
        d = r.uniform(-60, 60)
        b.tube([[x, Yw - 60, -160], [x, Yw - 60, z - 40], [x + d, Yw - 60, z + 40], [x + d, Yw - 60, 1470]], r.uniform(4, 12), (cab, pipe, cab, grey)[k % 4], segs=12, fillet=30)
    for k in range(9):
        b.box(-1160 + 280 * k, -1010 + 280 * k, Yw - 90, Yw - 46, 500, 640, black, 5)
        b.box(-1140 + 280 * k, -1030 + 280 * k, Yw - 94, Yw - 88, 530, 615, grey, 2)
    ob = b.object("housing"); kids.append(ob)
    # lamps
    for i, L in enumerate(lamps):
        m = tube_mat(i, L)
        b = Build()
        r_ = L.tube / 2
        p0, p1 = ((L.at, L.a, L.z), (L.at, L.b, L.z)) if L.axis == "y" else ((L.a, L.at, L.z), (L.b, L.at, L.z))
        b.cyls([p0], [p1], r_, m, segs=20)
        kids.append(b.object(f"tube {i}"))
        b = Build()                                             # its reflector and end caps
        d = 24
        if L.axis == "y":
            b.box(L.at - d, L.at + d, L.a - 20, L.b + 20, L.z + r_ + 6, L.z + r_ + 26, black, 3)
        else:
            b.box(L.a - 20, L.b + 20, L.at - d, L.at + d, L.z + r_ + 6, L.z + r_ + 26, black, 3)
        for p in (p0, p1):
            b.cyls([p], [np.add(p, (0, 8, 0) if L.axis == "y" else (8, 0, 0))], r_ * 1.7, pipe, segs=24)
        kids.append(b.object(f"tube holder {i}"))
    for o in kids + [bpy.data.objects["floor"]]:
        o.parent = e
    return e


def tube_mat(i, L):
    from shots.wafer_nodes import Tree
    m, t = Tree.material(f"tube {i}")
    t.out(t.emission(tuple(L.color), t.value("glare", lambda f: L.glare * L.fade(f), (T.F0, T.F1))))
    return m


def underside(b, M):
    """What hangs over the wafer and looks back out of it: the last mirror's mount, the measuring frame with its pockets,
    sensor heads, hoses. z = 436..560."""
    steel, black, grey, pipe, cab = (M[k] for k in ("steel", "black", "grey", "pipe", "cab"))
    cer = pbr("m ceramic", "#8d9096", .50, 0, breakup=.07, scale=.02, tint_var=.05)
    dk = pbr("m dark ceramic", "#33363c", .42, 0, breakup=.08, scale=.02)
    gold = pbr("m gold", (.95, .66, .32), .18, 1.0, breakup=.04)
    glass = pbr("m glass", "#05060a", .02, 0, breakup=0, coat=1.0, coat_rough=0)
    amber = pbr("m kapton", "#4a2a10", .30, 0, breakup=.06, scale=.05)
    r = np.random.default_rng(9)
    # mirror mount: baffle cone, two flanges, bolt circles
    b.lathe([(206, 560), (214, 500), (226, 452), (230, 446)], black, segs=200)
    b.lathe([(230, 446), (232, 438), (236, 436), (262, 436), (264, 438), (264, 442), (270, 442), (270, 437), (298, 437), (301, 440), (301, 462)], steel, segs=240)
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    b.cyls(np.c_[249 * np.cos(a), 249 * np.sin(a), np.full(48, 436)], np.c_[249 * np.cos(a), 249 * np.sin(a), np.full(48, 430.5)], 4.2, pipe, segs=6)
    b.cyls(np.c_[249 * np.cos(a), 249 * np.sin(a), np.full(48, 436.2)], np.c_[249 * np.cos(a), 249 * np.sin(a), np.full(48, 435)], 6.4, pipe, segs=20)
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False) + .07
    b.cyls(np.c_[284 * np.cos(a), 284 * np.sin(a), np.full(24, 437)], np.c_[284 * np.cos(a), 284 * np.sin(a), np.full(24, 429)], 6.5, black, segs=20)
    for k in range(3):                                          # flexures that carry the mount
        t = 2 * math.pi * k / 3 + .5
        c, q = math.cos(t), math.sin(t)
        for o in (-26, 26):
            b.cyls([[c * 292 - q * o, q * 292 + c * o, 452]], [[c * 372 - q * o * .3, q * 372 + c * o * .3, 446]], 6, pipe, segs=16)
        b.boxes([[c * 380, q * 380, 446]], [[44, 62, 26]], steel, 2.5, rotz=t)
    # measuring frame: a thick ceramic plate with a round opening and milled pockets, built from ribs so the pockets are real
    zf, th = 456.0, 64.0
    b.lathe([(312, zf), (356, zf), (356, zf + 14)], cer, segs=240); b.lathe([(312, zf + th), (312, zf)], dk, segs=240)
    lip = 9.0
    for sx in (-1, 1):                                          # long rails left and right, short ones front and back
        b.box(sx * 430 - 26, sx * 430 + 26, -560, 620, zf, zf + th, cer, 3)
        b.box(sx * 640 - 30, sx * 640 + 30, -560, 620, zf, zf + th, cer, 3)
        for y in np.arange(-520, 621, 114):
            b.box(sx * 456, sx * 610, y - lip, y + lip, zf + 1, zf + th, cer, 2)
            for u in (.25, .75):
                b.cyls([[sx * (456 + 154 * u), y, zf + 1]], [[sx * (456 + 154 * u), y, zf - 3]], 4.6, steel, segs=18)
        b.box(sx * 456, sx * 610, -560, 620, zf + 26, zf + 32, dk, 0)
    for sy in (-1, 1):
        b.box(-404, 404, sy * 432 - 26, sy * 432 + 26, zf, zf + th, cer, 3)
        b.box(-404, 404, sy * 590 - 30, sy * 590 + 30, zf, zf + th, cer, 3)
        for x in np.arange(-342, 343, 114):
            b.box(x - lip, x + lip, *sorted((sy * 456, sy * 562)), zf + 1, zf + th, cer, 2)
        b.box(-404, 404, *sorted((sy * 456, sy * 562)), zf + 26, zf + 32, dk, 0)
    q = np.linspace(0, 2 * math.pi, 192, endpoint=False)       # ceiling behind the open corners
    ring_plate(b, np.array([(404, -406), (404, 406), (-404, 406), (-404, -406)], float), np.c_[314 * np.cos(q), 314 * np.sin(q)], zf + 36, dk)
    # rows of screws along the rails
    for sx in (-1, 1):
        for y in np.arange(-540, 611, 46):
            b.cyls([[sx * 430, y, zf]], [[sx * 430, y, zf - 3.2]], 3.6, steel, segs=18)
    # interferometer heads and gauges in the open corners
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * 345, sy * 345
            b.boxes([[x, y, zf + 4]], [[92, 74, 44]], black, 3, rotz=.0)
            b.boxes([[x - sx * 12, y, zf - 19]], [[52, 52, 6]], steel, 1.2)
            b.cyls([[x - sx * 12, y, zf - 22]], [[x - sx * 12, y, zf - 24]], 17, glass, segs=48)
            b.lathe([(17, 0), (17, -3), (21, -3), (21, 0)], gold, segs=48, center=(x - sx * 12, y, zf - 22))
            for k in range(3):
                b.cyls([[x + sx * 34, y - 22 + 22 * k, zf - 18]], [[x + sx * 34, y - 22 + 22 * k, zf - 34]], 5.2, gold if k == 1 else steel, segs=20)
                b.tube([[x + sx * 34, y - 22 + 22 * k, zf - 32], [x + sx * 34, y - 22 + 22 * k, zf - 48], [x + sx * 64, y - 22 + 22 * k, zf - 50], [x + sx * 66, y + sy * 60, zf - 20], [x + sx * 66, y + sy * 78, zf + 30]], 2.6, cab, segs=10, fillet=13)
    # slanted level sensors
    for s in (-1, 1):
        b.cyls([[s * 560, 96, 420]], [[s * 392, 67, 296]], 25, steel, segs=48)
        b.cyls([[s * 392, 67, 296]], [[s * 378, 64.6, 285.6]], 20, black, segs=48)
        b.cyls([[s * 378.2, 64.7, 285.8]], [[s * 377.6, 64.6, 285.3]], 15, glass, segs=48)
        b.cyls([[s * 478, 82, 359.5]], [[s * 466, 80, 350.6]], 31, pipe, segs=48)
        b.box(s * 560 - 40, s * 560 + 40, 60, 134, 410, 458, dk, 4)
    # hoses that loop along the frame, held by clips; flat amber sensor cables
    for k, (y0, rr) in enumerate(((-486, 7.5), (-506, 5.5), (492, 7.5), (512, 5.0), (530, 4.0))):
        x = np.linspace(-600, 600, 25)
        z = zf - 9 - 5 * np.abs(np.sin(x / 100 * math.pi / 2 + k)) ** .7
        b.tube(np.c_[x, y0 + 2.5 * np.sin(x / 71 + k), z], rr, (cab, pipe, cab, cab, amber)[k], segs=12)
    for y in (-496, 510):
        for x in np.arange(-550, 551, 100):
            b.box(x - 7, x + 7, y - 30, y + 30, zf - 4, zf + 1, steel, 1)
    for s in (-1, 1):
        for k in range(4):
            b.box(s * 404 - 4.5 + 11 * k - 16, s * 404 + 4.5 + 11 * k - 16, -330, 330, zf - 1.4 - .3 * k, zf - .6 - .3 * k, amber if k % 2 == 0 else black, .2)
        for y in np.arange(-300, 301, 100):
            b.box(s * 404 - 26, s * 404 + 30, y - 6, y + 6, zf - 4.5, zf - 1.2, steel, .8)
    # small boxes with labels and one status light
    for k in range(7):
        x = -300 + 100 * k
        b.boxes([[x, 590, zf - 11]], [[62, 40, 22]], dk if k % 2 else black, 2.5)
        b.cyls([[x - 18, 590, zf - 22]], [[x - 18, 590, zf - 23]], 2.2, gold, segs=16)
