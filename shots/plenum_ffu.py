"""Plenum: the fan filter unit, blank panel, ceiling grid and hangers. Each part is built once around its own origin and instanced."""
import math
import numpy as np
from fab.geo import Build, rrect
from shots.plenum_move import Z_LEDGE, Z_TOP, Z_GUARD, Z_FILTER, Z_STRUT, Z_CAP

FH = .582           # half width of the filter frame
CH = .560           # half width of the housing at its foot
CT = .415           # half width of its flat top; sloping shoulders in between
Z_SH = .190         # where the shoulders start
UP = Z_TOP - .335   # the wheel hangs from the lid
R_EYE = .146        # throat of the inlet ring
R_RING = .222       # outer rim of the inlet ring


# ------------------------------------------------------------------------------------------------ helpers
def ring_pts(r, n, z=0.0, c=(0, 0)):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)], 1)


def walls(b, poly, z0, z1, mat, inward=False):
    p = np.asarray(poly, float); q = np.roll(p, -1, 0); n = len(p)
    c = np.stack([np.c_[p, np.full(n, z0)], np.c_[q, np.full(n, z0)], np.c_[q, np.full(n, z1)], np.c_[p, np.full(n, z1)]], 1)
    b.quads(c[:, ::-1] if inward else c, mat)


def screws(b, pts, r, h, mat, segs=8, washer=0.0):
    """Pan heads (pointing up) at pts."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if washer:
        b.cyls(pts, pts + [0, 0, .0009], washer, mat, segs=segs + 4)
    b.cyls(pts, pts + [0, 0, h], r, mat, segs=segs, r1=r * .72)


def sheet_with_hole(b, half, r, z, crown, mat, segs=96, lip=.016):
    """Square top sheet with a round opening, cross-broken (four very flat facets) and hemmed down at the edges."""
    a = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    k = 1 / np.maximum(np.abs(c), np.abs(s))
    e = half - .0025
    rad = [np.stack([r * c, r * s], 1)]
    for t in (.35, .7, 1.0):
        rad.append(rad[0] * (1 - t) + np.stack([e * k * c, e * k * s], 1) * t)
    h = lambda p: z + crown * (1 - np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1])) / half)
    for p, q in zip(rad, rad[1:]):
        P, Q = np.c_[p, h(p)], np.c_[q, h(q)]
        b.quads(np.stack([P, Q, np.roll(Q, -1, 0), np.roll(P, -1, 0)], 1), mat)
    o, i = rrect(2 * half, 2 * half, .003, n=2), rrect(2 * e, 2 * e, .0015, n=2)
    n = len(o)
    A, B_ = np.c_[i, np.full(n, z)], np.c_[o, np.full(n, z - .0025)]
    b.quads(np.stack([A, B_, np.roll(B_, -1, 0), np.roll(A, -1, 0)], 1), mat)
    walls(b, o, z - lip, z - .0025, mat)


def decal(b, rect, cx, cy, w, h, z, mat, rot=0, t=.0004):
    """Printed plate lying flat, rot in quarter turns."""
    u0, v0, u1, v1 = rect
    p = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    a = rot * math.pi / 2
    p = p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    c = np.c_[p + [cx, cy], np.full(4, z + t)]
    b.quads([c], mat, uv=[[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])


def wall_decal(b, rect, c, right, up, w, h, mat):
    u0, v0, u1, v1 = rect
    c, r, u = np.asarray(c, float), np.asarray(right, float), np.asarray(up, float)
    q = [c - r * w / 2 - u * h / 2, c + r * w / 2 - u * h / 2, c + r * w / 2 + u * h / 2, c - r * w / 2 + u * h / 2]
    b.quads([q], mat, uv=[[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])


def soft_cable(p0, p1, sag=0.0, side=0.0, n=60, wob=0.0, rng=None, floor=None, stiff=.045):
    """Cable lying between two points: bows sideways, sags, rests on whatever is below and bridges steps like a stiff cord."""
    t = np.linspace(0, 1, n)[:, None]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    p = p0 * (1 - t) + p1 * t
    w = 4 * t * (1 - t)
    d = p1 - p0; L = np.linalg.norm(d); s = np.array([-d[1], d[0], 0.0]); s /= max(np.linalg.norm(s), 1e-9)
    p = p + s * side * w
    if wob and rng is not None:
        ph = rng.uniform(0, 6.28, 4)
        p = p + w ** .5 * wob * (s * np.sin(t * 7 + ph[0]) + s * .5 * np.sin(t * 13 + ph[1]))
    if floor is None:
        p[:, 2:] -= sag * w
        return p
    f = floor(p)
    z = np.maximum(p[:, 2] - sag * w[:, 0], f)
    g = max(1.0, stiff / (L / (n - 1)))
    k = np.exp(-.5 * (np.arange(-int(3 * g), int(3 * g) + 1) / g) ** 2); k /= k.sum()
    m = len(k) // 2
    for _ in range(40):                                          # relax: smooth, then push back out of the floor
        q = np.convolve(np.r_[np.full(m, z[0]), z, np.full(m, z[-1])], k, "valid")
        z = np.maximum(.5 * z + .5 * q - .0004, f); z[0], z[-1] = p0[2], p1[2]
    for _ in range(3):
        z[1:-1] = .25 * z[:-2] + .5 * z[1:-1] + .25 * z[2:]
    p[:, 2] = z
    return p


def lid_height(p, r=0.0):
    """Top surface under a cable: housing tops and filter-frame ledges of the units along y."""
    m = np.maximum(np.abs((p[:, 0] + .6) % 1.2 - .6), np.abs((p[:, 1] + .6) % 1.2 - .6))
    return np.interp(m, [CT + .004 + r, CT + .010 + r, CH + .004 + r, CH + .006 + r], [Z_TOP + .003, Z_TOP - .012, Z_SH, Z_LEDGE + .012]) + r


def lid_height_skip(p, r=0.0):
    """The same with a flat blank panel in the next cell."""
    f = lid_height(p, r)
    return np.where(np.abs(p[:, 1] - 1.2) < .585, Z_LEDGE + .015 + r, f)


# ------------------------------------------------------------------------------------------------ the unit
def frame_part(b, M, lod=0):
    """Filter frame: four anodised rails with mitred corners, gel-seal clamps on the ledge."""
    m = M["frame"]
    w = FH - CH + .02
    xc = FH - w / 2
    ch = .0018 if lod < 2 else 0.0008
    b.boxes([[-xc, 0, Z_LEDGE / 2], [xc, 0, Z_LEDGE / 2]], [[w, 2 * FH, Z_LEDGE]], m, ch)
    b.boxes([[0, -xc, Z_LEDGE / 2], [0, xc, Z_LEDGE / 2]], [[2 * (FH - w) - .0012, w, Z_LEDGE]], m, ch)


def unit(M, lod=0, variant=0, seed=0, skip=False):
    """One 1.2 x 1.2 m fan filter unit (without its impeller). lod 0: within arm's reach, 1: mid field, 2: distance.
    skip: the next cell along y is a blank panel, so the leads run across it to the unit after that."""
    rng = np.random.default_rng(100 + seed)
    R = M["_rect"]
    b = Build()
    frame_part(b, M, lod)
    cowl = M["cowl"]
    # housing: a low upright foot, a hem, four sloping shoulders, and the lid over them like a cap
    k = 3 if lod == 0 else 1
    ring = lambda h, r, z: np.c_[rrect(2 * h, 2 * h, r, n=k), np.full(len(rrect(2 * h, 2 * h, r, n=k)), z)]
    L_ = [ring(CH, .005, Z_LEDGE), ring(CH, .005, Z_SH), ring(CH - .004, .004, Z_SH + .0015), ring(CT - .004, .004, Z_TOP - .010)]
    for P, Q in zip(L_, L_[1:]):
        b.quads(np.stack([P, np.roll(P, -1, 0), np.roll(Q, -1, 0), Q], 1), cowl)
    sheet_with_hole(b, CT, .205, Z_TOP, .0045, cowl, segs=96 if lod == 0 else 48 if lod == 1 else 32)
    if lod < 2:                                                        # folded seam up each hip
        for sx in (-1, 1):
            for sy in (-1, 1):
                f = lambda t: [sx * (CH - .004 + (CT - CH) * t), sy * (CH - .004 + (CT - CH) * t), Z_SH + (Z_TOP - .010 - Z_SH) * t]
                b.cyls([f(.01)], [f(.99)], .0042, cowl, segs=8 if lod == 0 else 4)
    # inlet ring
    prof = [(.2225, Z_TOP - .002), (R_RING, Z_TOP + .0055), (.2200, Z_TOP + .0062), (.2080, Z_TOP + .0060), (.1990, Z_TOP + .0042), (.1880, Z_TOP - .0015), (.1770, Z_TOP - .0105),
            (.1670, Z_TOP - .0225), (.1590, Z_TOP - .0370), (.1530, Z_TOP - .0520), (.1490, Z_TOP - .0680), (R_EYE, Z_TOP - .0850)]
    if lod == 2:
        prof = [prof[k] for k in (0, 1, 3, 5, 7, 11)]
    b.lathe(prof, M["bell"], segs=[128, 56, 28][lod], sharp=40)
    # guard
    if lod < 2:
        rr = np.arange(.0235, .214, .0135) if lod == 0 else np.arange(.0310, .214, .027)      # the lens passes between two of them
        zc = lambda r: Z_GUARD + .010 * (1 - (r / .214) ** 2)
        for r in rr:
            b.tube(ring_pts(r, 216 if lod == 0 else 36, zc(r)), .00125 if lod == 0 else .0016, M["wire"], segs=8 if lod == 0 else 4, closed=True)
        for k in range(6):                                              # spokes stop at the inner ring, the centre is open. None runs along y: there the lens goes through
            a = math.radians(60 * k)
            t = np.linspace(rr[0] - .001, .214, 9)
            b.tube(np.stack([t * math.cos(a), t * math.sin(a), zc(t) - .0030], 1), .0019, M["wire"], segs=10 if lod == 0 else 6)
        if lod == 0:
            for k in range(6):
                a = math.radians(60 * k); c = np.array([math.cos(a), math.sin(a)])
                q = c * .2125
                b.boxes([[q[0], q[1], Z_TOP + .0095]], [[.026, .013, .0052]], M["wire"], .0012, rotz=a)
                screws(b, [[*(c * .2125), Z_TOP + .012]], .0042, .0026, M["zinc"], segs=8)
    # screws around the lid and along the flange, corner gussets
    if lod == 0:
        t = np.linspace(-.37, .37, 6)
        e = CT - .014
        zt = Z_TOP + .0045 * (1 - e / CT)
        P = [(x, s * e, zt) for x in t for s in (-1, 1)] + [(s * e, y, zt) for y in t for s in (-1, 1)]
        screws(b, P, .0042, .0024, M["zinc"], washer=.0062)
        d = np.array([CT - CH, Z_TOP - .010 - Z_SH]); q = np.hypot(*d); nx, nz = d[1] / q, -d[0] / q                # shoulder normal: outward, up
        def on(side, u, t, h=0.0):
            """Point on shoulder `side` (0 +x, 1 +y, 2 -x, 3 -y), u along it, t from foot to lid, h above the sheet."""
            o, z = CH - .004 + d[0] * t + nx * h, Z_SH + .0015 + d[1] * t + nz * h
            c, s_ = [(1, 0), (0, 1), (-1, 0), (0, -1)][side]
            return [c * o - s_ * u, s_ * o + c * u, z]
        A, B_ = [], []
        for k in range(4):
            for u in np.linspace(-.50, .50, 7):
                A.append(on(k, u, .07)); B_.append(on(k, u, .07, .0024))
            for t in (.22, .40, .58, .76):                              # rivets beside the hips
                w = CH - .004 + d[0] * t - .022
                A.append(on(k, w, t)); B_.append(on(k, w, t, .0018))
        b.cyls(A, B_, .0044, M["zinc"], segs=8, r1=.0030)
        for k in (0, 3):                                                # flow arrow plates on two shoulders
            rt = {0: [0, -1.0, 0], 3: [-1.0, 0, 0]}[k]
            c = np.array(on(k, -.17 if k == 3 else .17, .42, .0008)); up = np.array(on(k, 0, .9)) - np.array(on(k, 0, .1)); up /= np.linalg.norm(up)
            nn = np.array(on(k, 0, .5, 1.0)) - np.array(on(k, 0, .5)); rt = np.cross(up, nn)
            wall_decal(b, R["flow"], c, rt, up, .16, .04, M["sticker"])
    if lod < 2:
        # clamps that press the housing on the filter
        P = np.array([(x, s * (CH + .010)) for x in (-.30, .30) for s in (-1, 1)] + [(s * (CH + .010), y) for y in (-.30, .30) for s in (-1, 1)])
        rot = np.array([0] * 4 + [math.pi / 2] * 4)
        b.boxes(np.c_[P, np.full(8, Z_LEDGE + .009)], [[.046, .019, .018]], M["zinc"], .002, rotz=rot)
        if lod == 0:
            screws(b, np.c_[P, np.full(8, Z_LEDGE + .018)], .0058, .0055, M["zinc"], segs=6, washer=.0080)
        # bow handles
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * .300, sy * .372
                p = [[x - .055, y, Z_TOP + .001], [x - .055, y, Z_TOP + .034], [x + .055, y, Z_TOP + .034], [x + .055, y, Z_TOP + .001]]
                b.tube(p, .0042, M["black"], segs=8 if lod == 0 else 5, fillet=.012)
                if lod == 0:
                    b.cyls([[x - .055, y, Z_TOP], [x + .055, y, Z_TOP]], [[x - .055, y, Z_TOP + .004], [x + .055, y, Z_TOP + .004]], .0095, M["black"], segs=12)
    # control box
    cx, cy = .335, .02
    if lod < 2:
        b.boxes([[cx, cy, Z_TOP + .034]], [[.104, .236, .062]], M["white"], .004)
        b.boxes([[cx, cy, Z_TOP + .0665]], [[.098, .230, .003]], M["white"], .0012)
        if lod == 0:
            screws(b, [(cx + sx * .043, cy + sy * .108, Z_TOP + .068) for sx in (-1, 1) for sy in (-1, 1)], .0036, .0018, M["zinc"])
            decal(b, R["port"], cx + .004, cy - .030, .150, .0375, Z_TOP + .068, M["sticker"], rot=1)
            b.cyls([[cx - .0051, cy + q, Z_TOP + .0680] for q in (.0048, .0266)], [[cx - .0051, cy + q, Z_TOP + .0700] for q in (.0048, .0266)], .0030, M["black"], segs=12)
            # glands and sockets at both ends
            for s in (-1, 1):
                y = cy + s * .118
                b.cyls([[cx + .022, y, Z_TOP + .034]], [[cx + .022, y + s * .016, Z_TOP + .034]], .0125, M["black"], segs=6)
                b.cyls([[cx + .022, y + s * .016, Z_TOP + .034]], [[cx + .022, y + s * .028, Z_TOP + .034]], .0105, M["black"], segs=14, r1=.008)
                b.boxes([[cx - .022, y + s * .004, Z_TOP + .030]], [[.020, .016, .018]], M["black"], .0015)
        b.cyls([[cx - .0051, cy - .0168, Z_TOP + .0675]], [[cx - .0051, cy - .0168, Z_TOP + .0708]], .0029 if lod == 0 else .005, M["led"], segs=10)
        # printed plates
        if lod == 0:                                                    # two capped nozzles for the smoke test, on the lid
            for x in (-.335, -.295):
                b.cyls([[x, .175, Z_TOP], [x, .175, Z_TOP + .004]], [[x, .175, Z_TOP + .004], [x, .175, Z_TOP + .020]], .0105, M["zinc"], segs=14)
                b.cyls([[x, .175, Z_TOP + .012]], [[x, .175, Z_TOP + .026]], .0085, M["black"], segs=14, r1=.0075)
        z = Z_TOP + .0045 * (1 - .33 / CT) + .0003
        decal(b, R["plate"], -.338, -.045, .128, .080, z, M["sticker"])
        decal(b, R["warn"], -.338, .045, .110, .055, z, M["sticker"])
        decal(b, (0, 0, 1, 1), .235, -.300, .150, .056, z + .0002, M["uid"])
        # power whip and data line to the next unit up the row
        s = [(.030, .050), (-.045, .035), (.055, -.030), (.0, .06)][variant % 4] if not skip else (-.095, .055)
        run, flo, np_ = (2.4, lid_height_skip, 130) if skip else (1.2, lid_height, 80)
        th = lambda q: q if lod == 0 else q[::3]
        p = soft_cable([cx + .022, cy + .146, Z_TOP + .034], [cx + .022, run + cy - .146, Z_TOP + .034], sag=(.12 + .05 * rng.random()) * (3 if skip else 1), side=s[0], n=np_, wob=.014, rng=rng, floor=lambda q: flo(q, .0072))
        b.tube(th(p), .0072, M["rubber"], segs=10 if lod == 0 else 5)
        if variant % 4 == 3:                                      # a spare coil tied off on the lid
            a = np.linspace(0, 5 * math.pi, 60)
            c = np.stack([cx - .075 + (.052 + .0015 * a) * np.cos(a), -.21 + (.052 + .0015 * a) * np.sin(a), Z_TOP + .008 + .0011 * a], 1)
            b.tube(c, .0033, M["blue_cable"], segs=6)
        p = soft_cable([cx - .022, cy + .130, Z_TOP + .030], [cx - .022, run + cy - .130, Z_TOP + .030], sag=.5 if skip else .16, side=s[1] * 1.6, n=np_, wob=.018, rng=rng, floor=lambda q: flo(q, .0031), stiff=.034)
        b.tube(th(p), .0031 if lod == 0 else .0045, M["blue_cable"], segs=6 if lod == 0 else 4)
    else:
        b.boxes([[cx, cy, Z_TOP + .034]], [[.104, .236, .064]], M["white"], .004)
    return b


def prefilter(M):
    """Loose pad in a wire frame that some units carry over the inlet."""
    b = Build()
    z = Z_TOP + .004
    h = .262
    b.boxes([[-h, 0, z + .016], [h, 0, z + .016]], [[.016, 2 * h + .016, .032]], M["alu"], .002)
    b.boxes([[0, -h, z + .016], [0, h, z + .016]], [[2 * h - .016, .016, .032]], M["alu"], .002)
    n = 41
    g = np.linspace(-h + .008, h - .008, n); X, Y = np.meshgrid(g, g)
    rng = np.random.default_rng(3)
    Z = z + .020 + .006 * np.cos(X / h * 1.4) * np.cos(Y / h * 1.4) + rng.normal(0, .0007, X.shape)
    b.grid(X, Y, Z, M["pad"])
    for k in (-1, 0, 1):
        b.cyls([[-h, k * .14, z + .030]], [[h, k * .14, z + .030]], .0016, M["wire"], segs=6)
    return b


def service_tag(M):
    """Lock-out tag tied to the guard of a unit that is off."""
    b = Build()
    z = Z_GUARD + .0125
    c, s = math.cos(.42), math.sin(.42)
    q = lambda u, v: [.055 + c * u - s * v, -.075 + s * u + c * v]
    b.boxes([[*q(0, 0), z]], [[.082, .092, .0009]], M["label_white"], .0003, rotz=[.42])
    R = M["_rect"]["danger"]
    u0, v0, u1, v1 = R
    b.quads([[[*q(-.040, -.044), z + .0007], [*q(.040, -.044), z + .0007], [*q(.040, .044), z + .0007], [*q(-.040, .044), z + .0007]]], M["sticker"], uv=[[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])
    b.tube([[*q(0, .042), z + .001], [*q(.004, .060), z + .004], [*q(.012, .072), z - .006], [*q(.002, .070), z - .010], [*q(-.006, .058), z + .003], [*q(0, .042), z + .001]], .0011, M["red"], segs=6, fillet=.003)
    return b


# ------------------------------------------------------------------------------------------------ wheel
def wheel(M, lod=0):
    """The fan wheel as it looks at full speed: surfaces of revolution, their light and the soft swimming lobes come from plenum_glow.blades.
    The white plastic glows with the light from the room below; in our unit the blades are thin veils we can fly through, with the filter shining behind them."""
    b = Build()
    sg = [144, 40, 20][lod]
    z0 = UP + .166
    if lod == 0:
        for k, (z, r1) in enumerate(((UP + .266, .1475), (UP + .240, .160), (UP + .214, .180))):          # the sweep of the blades
            b.lathe([(r1, z + .002), (.080, z)], M["veil"], segs=sg)
        prof = [(.200, UP + .247), (.190, UP + .2495), (.176, UP + .2565), (.163, UP + .2665), (.154, UP + .2780), (.1505, UP + .286)]
        b.lathe([(r - .0025, z) for r, z in prof[::-1]], M["blades"], segs=sg, sharp=40)
        b.lathe([(.200, z0), (.200, UP + .247)], M["blades"], segs=sg)
    else:
        b.lathe([(.150, UP + .236), (.078, UP + .228)], M["blades"], segs=sg)
    # motor: a dark bell with a domed cap; what is printed on it has blurred into rings
    b.lathe([(.0765, z0), (.0755, UP + .2380), (.0740, UP + .2470), (.0690, UP + .2545), (.0600, UP + .2580), (.0420, UP + .2592)], M["hub"], segs=sg, sharp=25)
    b.lathe([(.0420, UP + .2592), (.0, UP + .2595)], M["hub_ring"], segs=sg, sharp=25)
    if lod == 0:
        z = UP + .2597
        b.lathe([(.0420, z - .0006), (.0420, z + .0006), (.0412, z + .0010), (.0400, z + .0002)], M["zinc"], segs=96, sharp=25)
        b.lathe([(.0088, z - .0006), (.0088, z + .0009), (.0080, z + .0016), (.0046, z + .0016), (.0030, z + .0002), (.0, z - .0002)], M["zinc"], segs=64, sharp=25)      # turned centre
    return b


# ------------------------------------------------------------------------------------------------ grid, blank cells, hangers
def rails(M, lod=0, side=(1, 1)):
    """The ceiling rails on the left and lower side of a cell, with light escaping past the seals."""
    b = Build()
    w = .6 - FH                                # half gap
    core, slot, zt = .0105, .0042, Z_LEDGE + .006
    L = 1.2 if lod else 1.2 - .062
    for ax in (0, 1):                          # 0: runs along y at x = -.6, 1: runs along x at y = -.6
        def bx(cu, cv, cz, su, sv, sz, mat, ch):
            c = [cu, cv, cz] if ax == 0 else [cv, cu, cz]
            s = [su, sv, sz] if ax == 0 else [sv, su, sz]
            b.boxes([c], [s], mat, ch)
        if lod == 0:
            for s in (-1, 1):
                bx(-.6 + s * (core + slot) / 2, 0, zt / 2, core - slot, L, zt, M["ledge"], .0008)
            bx(-.6, 0, (zt - .012) / 2, 2 * slot, L, zt - .012, M["black"], 0)
        else:
            bx(-.6, 0, zt / 2, 2 * core, L, zt, M["ledge"], .001)
        mat = M["slit"]
        for s in (-1, 1):                      # the gel seal does not quite close: a blade of light 3 mm wide against the frame
            hw = .0015
            u = -.6 + s * (w - hw - .0004)
            z = Z_LEDGE - .004
            q = [[u - hw, -L / 2, z], [u + hw, -L / 2, z], [u + hw, L / 2, z], [u - hw, L / 2, z]]
            if ax == 1:
                q = [[p[1], p[0], p[2]] for p in q][::-1]
            if s == side[ax]:
                b.quads([q], mat)
            u = -.6 + s * (core + w - 2 * hw) / 2
            hv = (w - 2 * hw - core) / 2
            z += .0005                         # the seal itself
            q = [[u - hv, -L / 2, z], [u + hv, -L / 2, z], [u + hv, L / 2, z], [u - hv, L / 2, z]]
            if ax == 1:
                q = [[p[1], p[0], p[2]] for p in q][::-1]
            b.quads([q], M["seal"])
        if lod == 0:                           # clips across the seal
            for v in (-.405, -.135, .135, .405):
                bx(-.6, v, Z_LEDGE + .0055, .052, .022, .005, M["zinc"], .001)
                p = [[-.6 + s * .0185, v, Z_LEDGE + .008] for s in (-1, 1)]
                screws(b, p if ax == 0 else [[q[1], q[0], q[2]] for q in p], .0036, .0026, M["zinc"], segs=6)
    return b


def node(M, lod=0):
    """Cast cross connector at a grid crossing, origin at the crossing."""
    b = Build()
    z = Z_LEDGE + .001
    if lod == 0:
        p = rrect(.150, .046, .008, n=3); q = rrect(.046, .150, .008, n=3)
        b.prism(p, 0, z + .008, M["alu"], .0015); b.prism(q, 0, z + .0083, M["alu"], .0015)
        b.cyls([[0, 0, z]], [[0, 0, z + .022]], .021, M["alu"], segs=24, r1=.018)
        P = [(s * .056, 0, z + .008) for s in (-1, 1)] + [(0, s * .056, z + .008) for s in (-1, 1)]
        screws(b, P, .0062, .0055, M["zinc"], segs=6, washer=.009)
    else:
        b.boxes([[0, 0, (z + .008) / 2]], [[.150, .046, z + .008]], M["alu"], .002); b.boxes([[0, 0, (z + .0083) / 2]], [[.046, .150, z + .0083]], M["alu"], .002)
    return b


def hanger(M, lod=0, top=Z_STRUT):
    """Threaded rod with a turnbuckle from the strut channel down to a node."""
    b = Build()
    z0 = Z_LEDGE + .02
    r = .0062
    sg = 10 if lod == 0 else 5
    b.cyls([[0, 0, z0]], [[0, 0, top]], r, M["rod"], segs=sg, caps=False)
    if lod == 0:
        b.cyls([[0, 0, z0], [0, 0, z0 + .013]], [[0, 0, z0 + .010], [0, 0, z0 + .023]], .0112, M["zinc"], segs=6)
        # turnbuckle: two bosses, two side bars
        a, c = z0 + .34, z0 + .52
        b.cyls([[0, 0, a], [0, 0, c - .03]], [[0, 0, a + .03], [0, 0, c]], .0125, M["zinc"], segs=14)
        b.boxes([[-.0135, 0, (a + c) / 2], [.0135, 0, (a + c) / 2]], [[.006, .012, c - a]], M["zinc"], .0015)
        b.cyls([[0, 0, a - .014], [0, 0, c + .004]], [[0, 0, a - .004], [0, 0, c + .014]], .0112, M["zinc"], segs=6)
        b.cyls([[0, 0, top - .060], [0, 0, top - .012]], [[0, 0, top - .050], [0, 0, top - .002]], .0112, M["zinc"], segs=6)
    else:
        b.boxes([[0, 0, z0 + .43]], [[.034, .014, .18]], M["rod"], .002)
    return b


def blank(M, lod=0, sprinkler=True, label=True):
    """Blank ceiling panel: a folded steel tray with a stiffening rim, some with a sprinkler drop through the middle."""
    b = Build()
    R = M["_rect"]
    frame_part(b, M, lod)
    h = FH - .024                                                      # laps over the frame
    zp = Z_LEDGE + .014
    b.boxes([[0, 0, Z_LEDGE + .003]], [[2 * h, 2 * h, .018]], M["panel"], .002)
    w = .030                                                           # rim, mitred at the corners
    b.boxes([[-(h - w / 2), 0, zp + .003], [h - w / 2, 0, zp + .003]], [[w, 2 * h, .012]], M["panel"], .002)
    b.boxes([[0, -(h - w / 2), zp + .003], [0, h - w / 2, zp + .003]], [[2 * (h - w) - .001, w, .012]], M["panel"], .002)
    c = h - w - .004                                                   # the sheet is cross-broken so it does not drum
    ap = [0, 0, zp + .0065]
    for q in range(4):
        a = [(-c, -c), (c, -c), (c, c), (-c, c)]
        v = np.array([[*a[q], zp + .0004], [*a[(q + 1) % 4], zp + .0004], ap])
        nn = np.cross(v[1] - v[0], v[2] - v[0]); b.add(v, np.tile(nn / np.linalg.norm(nn), (3, 1)), np.arange(3), [3], M["panel"])
    if lod == 0:
        t = np.linspace(-.48, .48, 5); e = h - w / 2
        screws(b, [(x, s * e, zp + .009) for x in t for s in (-1, 1)] + [(s * e, y, zp + .009) for y in t for s in (-1, 1)], .0045, .0026, M["zinc"], washer=.0075)
        decal(b, (0, 0, 1, 1), .335, -.40, .150, .056, zp + .0022, M["uid"])
    if label and lod < 2:
        decal(b, R["warn"], -.30, .385, .150, .075, zp + .0022, M["sticker"])
    for s in (-1, 1):
        x = s * .34
        b.tube([[x, -.06, Z_LEDGE + .013], [x, -.06, Z_LEDGE + .045], [x, .06, Z_LEDGE + .045], [x, .06, Z_LEDGE + .013]], .0045, M["black"], segs=8 if lod == 0 else 5, fillet=.012)
    if sprinkler:
        z = zp + .006
        sg = 20 if lod == 0 else 8
        b.lathe([(.058, z), (.057, z + .004), (.040, z + .010), (.024, z + .012)], M["stainless"], segs=sg)
        b.cyls([[0, 0, z]], [[0, 0, z + .10]], .0135, M["zinc"], segs=sg)
        b.cyls([[0, 0, z + .10]], [[0, 0, z + .155]], .0215, M["zinc"], segs=6)
        b.cyls([[0, 0, z + .155]], [[0, 0, z + .215]], .0190, M["red"], segs=sg)
        b.boxes([[0, 0, z + .128]], [[.030, 1.12, .024]], M["zinc"], .003)                 # its bracket spans the panel
        for sy in (-1, 1):
            b.boxes([[0, sy * .535, z + .060]], [[.040, .012, .150]], M["zinc"], .002)
    return b


def paper(M):
    """The filter of our unit from the fan side. Flat: the soft folds and the mesh in front are drawn by plenum_glow.paper."""
    b = Build(); h = CH - .004
    b.quads([[[-h, -h, Z_FILTER], [h, -h, Z_FILTER], [h, h, Z_FILTER], [-h, h, Z_FILTER]]], M["paper"])
    return b
