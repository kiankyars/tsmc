"""Exterior: the open hatch in the roof. It is the aim of the whole move: one warm pool on a dark roof from the first frame on, and in the end the lens falls through it.

Below its rim hangs the shaft of the next shot, built by that shot's own code, lit by its own lamps, with a picture of its ceiling field at the bottom.
So the last two frames here are the first two frames there. Positions below are metres from the centre of the opening, z from the deck.
"""
import json, math, os
from pathlib import Path
import numpy as np
import bpy
from fab.geo import Build, instances, fillet_path
from . import exterior_plan as P, exterior_mats as X
from .exterior_nodes import material, sparkle

HX, HY, KERB = P.HATCH[0] / 2, P.HATCH[1] / 2, P.RIM - P.ROOF
WARM = (1.0, .60, .28)                                                              # the only warm light on this roof
OPEN = math.radians(127)                                                            # how far the lid is folded back
LIGHT = (2.30, -1.70, 2.35)                                                         # head of the work light
POWER = ((-40, 30000), (100, 30000), (165, 11500), (200, 3200), (214, 1120), (222, 610), (229, 330), (245, 300))       # its strength over the shot: frame, watts
BULB = (-.47, .27, KERB - .47)                                                      # inspection lamp hanging in the opening
FROZEN = Path(__file__).resolve().parent.parent / "work" / "assets" / "exterior" / "hatchshaft_v1.blend"
FIELD = Path(__file__).resolve().parent.parent / "work" / "assets" / "exterior" / "ringfield_v1.npz"
JOINT = dict(exposure=-.73, look="AgX - High Contrast", bloom=.125, bloom_radius=1.0, vignette=.14, grain=.010, sat=1.03)      # the next shot's grade at its frames 1 and 2, if its file cannot be read


def joint():
    """How the next shot is graded where the two are mixed."""
    try:
        from . import plenum
        g = plenum.grade(1.5); return {**JOINT, **{k: g[k] for k in JOINT if k in g}}
    except Exception as e:
        print("[hatch] next shot's grade not readable:", e); return dict(JOINT)


def move(b, n0, R, t):
    """Turn and shift everything added to b since entry n0."""
    R, t = np.asarray(R, float), np.asarray(t, float)
    for k in range(n0, len(b.V)): b.V[k] = (b.V[k] @ R.T + t).astype(np.float32); b.N[k] = (b.N[k] @ R.T).astype(np.float32)


# ------------------------------------------------------------------------------------------------ surfaces
def worn(name, col, wear=.55, under=(.145, .125, .11), rough=.46):
    """Thick safety paint on steel, stepped on for years: chips down to brown metal, scuffs, grime in the low spots."""
    m, g, done = material(name); p = g.pos(); x, y, z = g.xyz(p)
    a, b, c = g.noise(p, 7.0, 6, .72), g.noise(p, 46.0, 4, .7), g.noise(g.vec(g.mul(x, 5), g.mul(y, 90), g.mul(z, 60)), 1.0, 3, .6)
    k = g.add(g.add(g.mul(a, .55), g.mul(b, .30)), g.mul(c, .15)); t = .64 - .17 * wear
    bare = g.remap(k, t, t + .022, 0, 1, True); halo = g.remap(k, t - .035, t, 0, 1, True)
    paint = g.vscale(col, g.mul(g.remap(g.noise(p, 2.4, 4, .6), .3, .7, .74, 1.12), g.remap(b, .3, .7, .92, 1.06)))
    metal = g.mix(g.remap(g.noise(p, 21.0, 5, .7), .42, .62), under, (.19, .078, .030))
    r = g.mix(bare, g.mix(g.mul(halo, .45), paint, (.23, .10, .035)), metal)
    m["nohaze"] = True
    return done(g.principled(r, g.fmix(bare, rough, .58), g.mul(bare, .45), normal=g.bump(g.one(bare), .8, .0006), spec=.45))


def pan(name="hatch_pan"):
    """Inside of the lid: white coated sheet, hand marks, drips that ran down while it stood open."""
    m, g, done = material(name); p = g.pos(); x, y, z = g.xyz(p)
    s = g.noise(g.vec(g.mul(x, 16), g.mul(y, 1.6), g.mul(z, 1.3)), 1.0, 5, .62); n = g.noise(p, 3.1, 5, .66); f = g.noise(p, 40.0, 3, .6)
    c = g.vscale((.64, .635, .60), g.mul(g.remap(n, .3, .7, .80, 1.06), g.remap(f, .3, .7, .95, 1.03)))
    c = g.mix(g.mul(g.remap(s, .52, .72, 0, .55, True), g.remap(n, .35, .6, .3, 1)), c, (.27, .17, .085))
    m["nohaze"] = True
    return done(g.principled(c, g.remap(n, .3, .7, .34, .52), spec=.45))


def rubber(name, col, rough=.55):
    m, g, done = material(name); n = g.noise(g.pos(), 30.0, 4, .6); m["nohaze"] = True
    return done(g.principled(g.vscale(col, g.remap(n, .3, .7, .75, 1.15)), rough, spec=.4))


def surfaces(T):
    S = dict(yellow=worn("hatch_yellow", (.66, .40, .035)), rail=worn("hatch_rail", (.68, .43, .045), .25, rough=.40), pan=pan(), gasket=rubber("hatch_gasket", (.022, .022, .024)), lead=rubber("hatch_lead", (.60, .17, .025), .42),
             kerb=X.concrete("hatch_kerb", (.41, .40, .375), .45, .8), skin=X.concrete("hatch_skin", (.30, .295, .28), .5, .85), zinc=X._galv("hatch_zinc", (.56, .565, .57), .36, .85, rust=.35), dark=X._paint("hatch_dark", (.055, .060, .066), .42, .25), black=rubber("hatch_black", (.020, .020, .022), .45))
    S["face"] = X.lampface("hatch_face", WARM, 62.0); S["bulb"] = X.lampface("hatch_bulb", (1.0, .66, .34), 46.0)
    S["label"] = X.text_plate("hatch_label", ["ROOF HATCH H-07", "KEEP CLOSED", "FALL HAZARD 18 m"], (900, 420), (18, 17, 15), (236, 176, 28), .42, scale=.78)
    S["sign"] = X.text_plate("hatch_sign", ["DANGER", "OPEN HATCH"], (640, 400), (236, 232, 222), (176, 24, 18), .42, scale=.74)
    S["mark"] = X.text_plate("hatch_mark", ["HATCH H-07"], (1400, 260), (226, 150, 30), (226, 150, 30), .6, True, .94)
    for k in ("kerb", "skin", "zinc", "dark", "label", "sign"): S[k]["nohaze"] = True
    return S


# ------------------------------------------------------------------------------------------------ things
def ring(b, i, o, z0, z1, mat, ch=.002):
    """Four bars round the opening: i, o = distance of the inner and outer faces from its edge."""
    a, c, d, e = HX + i, HX + o, HY + i, HY + o
    for q in ((-c, c, -e, -d), (-c, c, d, e), (-c, -a, -d, d), (a, c, -d, d)): b.box(*q, z0, z1, mat, ch)


def round_ring(o, n, z):
    """Points spaced n apart round the opening at distance o."""
    X0, Y0 = HX + o, HY + o; k, j = max(2, int(round(2 * X0 / n))), max(2, int(round(2 * Y0 / n))); x, y = np.linspace(-X0, X0, k + 1), np.linspace(-Y0, Y0, j + 1)[1:-1]
    q = np.r_[np.c_[x, 0 * x - Y0], np.c_[x, 0 * x + Y0], np.c_[0 * y - X0, y], np.c_[0 * y + X0, y]]; return np.c_[q, np.full(len(q), z)]


def kerb(b, S):
    ring(b, .072, .180, .0, KERB - .012, S["kerb"], .006)                              # upstand
    ring(b, .180, .188, .0, .255, S["skin"], .001)                                     # roofing felt turned up, over a cant strip
    a, c, d, e = HX + .186, HX + .262, HY + .186, HY + .262
    b.quads([[(-c, -e, .006), (c, -e, .006), (a, -d, .086), (-a, -d, .086)], [(c, e, .006), (-c, e, .006), (-a, d, .086), (a, d, .086)], [(-c, e, .006), (-c, -e, .006), (-a, -d, .086), (-a, d, .086)], [(c, -e, .006), (c, e, .006), (a, d, .086), (a, -d, .086)]], S["skin"])
    ring(b, .180, .422, .0, .005, S["skin"], .002)                                                      # and lapped onto the deck
    ring(b, .186, .194, .205, .275, S["zinc"], .001); q = round_ring(.194, .19, .240)                                           # clamping strip with screws
    n = np.where(np.abs(q[:, :1]) > HX + .193, np.c_[np.sign(q[:, 0]), 0 * q[:, 0], 0 * q[:, 0]], np.c_[0 * q[:, 1], np.sign(q[:, 1]), 0 * q[:, 1]]); b.cyls(q, q + n * .006, .0085, S["zinc"], 10)
    ring(b, .001, .118, KERB - .012, KERB, S["yellow"], .0025); ring(b, .001, .007, KERB - .075, KERB - .012, S["yellow"], .001)      # steel rim, folded into the opening
    ring(b, .188, .194, KERB - .115, KERB - .035, S["zinc"], .001)
    q = round_ring(.092, .235, KERB); b.cyls(q, q + [0, 0, .0035], .010, S["zinc"], 12)


def lid(b, S):
    """Insulated lid, folded back over the long side on three hinges and held by two stays. Built lying shut, then opened."""
    W, L, n0 = HX + .222, 1.245, len(b.V)                                            # x across, y from the hinge to the free edge, z outwards
    b.box(-W, W, 0, L, .0, .058, S["zinc"], .006); b.box(-W + .02, W - .02, .02, L - .02, -.005, .0, S["pan"], .001)
    for q in ((-W, W, L - .010, L), (-W, W, .0, .010), (-W, -W + .010, .010, L - .010), (W - .010, W, .010, L - .010)): b.box(*q, -.078, .0, S["yellow"], .002)
    g0, g1, gx = .118, L - .100, W - .112                                                                                        # gasket: where it meets the rim
    for q in ((-gx, gx, g0, g0 + .030), (-gx, gx, g1 - .030, g1), (-gx, -gx + .030, g0 + .030, g1 - .030), (gx - .030, gx, g0 + .030, g1 - .030)): b.box(*q, -.026, -.005, S["gasket"], .006)
    for y in (.41, .83): b.box(-W + .17, W - .17, y - .040, y + .040, -.036, -.005, S["pan"], .007); q = np.linspace(-W + .23, W - .23, 7); b.cyls(np.c_[q, 0 * q + y, 0 * q - .036], np.c_[q, 0 * q + y, 0 * q - .0395], .009, S["zinc"], 10)
    b.tube([(-.13, 1.035, -.005), (-.13, 1.035, -.066), (.13, 1.035, -.066), (.13, 1.035, -.005)], .0105, S["black"], 12, .028); b.boxes([[-.13, 1.035, -.008], [.13, 1.035, -.008]], [[.050, .034, .006]], S["zinc"], .001)       # handle
    b.boxes([[0, L - .052, -.022]], [[.11, .055, .034]], S["zinc"], .004); b.cyls([[-.075, L - .052, -.030]], [[.075, L - .052, -.030]], .0075, S["zinc"], 10)                                   # latch
    b.quads([[(-.17, .515, -.0062), (-.55, .515, -.0062), (-.55, .692, -.0062), (-.17, .692, -.0062)]], S["label"])
    hg = np.array([-.60, 0, .60]); b.boxes(np.c_[hg, 0 * hg + .052, 0 * hg + .061], [[.105, .088, .006]], S["zinc"], .002)
    c, s = math.cos(OPEN), math.sin(OPEN); R = np.array([[-1.0, 0, 0], [0, -c, s], [0, s, c]]); o = np.array([0, HY + .200, KERB + .026]); move(b, n0, R, o)
    b.cyls(np.c_[hg - .052, 0 * hg + o[1], 0 * hg + o[2]], np.c_[hg + .052, 0 * hg + o[1], 0 * hg + o[2]], .0145, S["zinc"], 14); b.boxes(np.c_[hg, 0 * hg + o[1] - .030, 0 * hg + KERB + .004], [[.105, .070, .007]], S["zinc"], .002)
    for sx in (-1, 1):                                                                 # gas springs
        p = np.array([sx * (HX + .205), .06, KERB - .145]); q = R @ np.array([-sx * (W - .020), .64, -.030]) + o; m = p + (q - p) * .56
        b.cyls([p], [m], .0135, S["dark"], 14); b.cyls([m], [q], .0068, S["zinc"], 10); b.cyls([p - [sx * .02, 0, 0]], [p + [sx * .016, 0, 0]], .017, S["zinc"], 12); b.cyls([q - [.016, 0, 0]], [q + [.016, 0, 0]], .015, S["zinc"], 12)


GX, GS, GN, GH = 1.34, -1.06, .52, 1.10                                               # guard rail: half width, south end, north end, height


def rails(b, S):
    """A hoop on either side, two chains across the front, and a pair of grab rails over the ladder."""
    for sx in (-1, 1):
        x = sx * GX; b.tube([(x, GS, .0), (x, GS, GH), (x, GN, GH), (x, GN, .0)], .0212, S["rail"], 16, .11); b.cyls([[x, GS, .56]], [[x, GN, .56]], .0190, S["rail"], 14); b.box(x - .006, x + .006, GS, GN, .012, .125, S["rail"], .002)
        for y in (GS, GN):
            b.boxes([[x, y, .006]], [[.16, .16, .012]], S["rail"], .002); q = np.array([(x + a * .055, y + c * .055, .012) for a in (-1, 1) for c in (-1, 1)]); b.cyls(q, q + [0, 0, .012], .011, S["zinc"], 6); b.cyls(q, q + [0, 0, .024], .0055, S["zinc"], 8); b.cyls([[x, y, .012]], [[x, y, .030]], .030, S["rail"], 16)
    for y in (-.235, .235): b.tube([(HX + .150, y, KERB - .10), (HX + .150, y, KERB + .98), (HX + .43, y, KERB + .98), (HX + .43, y, .0)], .0168, S["rail"], 14, .15); b.boxes([[HX + .43, y, .005]], [[.11, .11, .010]], S["zinc"], .002)
    for z, sag in ((1.045, .115), (.555, .10)):                                         # chain: links in turn flat and upright
        n = 78; t = (np.arange(n) + .5) / n; x = -GX + .03 + t * (2 * GX - .06); zz = z - sag * 4 * t * (1 - t); dz = np.gradient(zz, x); a = np.linspace(0, 2 * math.pi, 17)[:-1]; h = .0165
        prof = np.c_[np.where(np.cos(a) >= 0, .0085, -.0085) + .0115 * np.cos(a), .0115 * np.sin(a)]
        for k in range(n):
            l = np.array([1, 0, dz[k]]) / math.hypot(1, dz[k]); w = np.array([0, 1.0, 0]) if k % 2 else np.array([-l[2], 0, l[0]]); b.tube(np.array([x[k], GS, zz[k]]) + prof[:, :1] * l * 1.16 + prof[:, 1:] * w, .0036, S["zinc"], 6, closed=True)
    for x in (-.15, .15): b.cyls([[x, GS, .92]], [[x, GS, .945]], .003, S["zinc"], 6)
    b.boxes([[0, GS - .004, .795]], [[.42, .004, .262]], S["dark"], .001); b.quads([[(-.205, GS - .0068, .668), (.205, GS - .0068, .668), (.205, GS - .0068, .922), (-.205, GS - .0068, .922)]], S["sign"])


def curve(pts, n, wob=0.0, seed=1):
    """Smooth lead through a few points, with a little life in it."""
    from scipy.interpolate import make_interp_spline
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); q = make_interp_spline(s, p, k=3)(t)
    if wob: r = np.random.default_rng(seed); q[:, 0] += wob * np.sin(t * 5.1 + r.uniform(0, 6)) * np.sin(t * 1.7); q[:, 1] += wob * np.sin(t * 4.3 + r.uniform(0, 6)) * np.sin(t * 1.9)
    q[:, 2] = np.maximum(q[:, 2], .0085); return q


def worklight(b, S):
    """Site lamp on a tripod: a flat head with cooling fins, tilted at the opening."""
    c = np.array(LIGHT); t = np.array([-.10, .30, KERB]); f = t - c; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f); R = np.stack([r, u, -f], 1); n0 = len(b.V)      # local: x across, y up, z backwards
    b.box(-.205, .205, -.150, .150, .0, .052, S["rail"], .012); b.box(-.180, .180, -.125, .125, -.004, .0, S["black"], .001); b.quads([[(-.168, -.113, -.0055), (-.168, .113, -.0055), (.168, .113, -.0055), (.168, -.113, -.0055)]], S["face"])
    q = np.linspace(-.165, .165, 13); b.boxes(np.c_[q, 0 * q, 0 * q + .068], [[.007, .235, .034]], S["black"], .001)
    b.tube([(-.226, .0, .02), (-.226, -.215, .02), (.226, -.215, .02), (.226, .0, .02)], .011, S["dark"], 10, .03); b.cyls([[-.236, 0, .02], [.214, 0, .02]], [[-.206, 0, .02], [.244, 0, .02]], .026, S["black"], 14)
    move(b, n0, R, c)
    x, y, zt = c[0], c[1], c[2] - .245; b.cyls([[x, y, .62]], [[x, y, zt]], .0155, S["zinc"], 14); b.cyls([[x, y, .55]], [[x, y, 1.42]], .0215, S["dark"], 14); b.cyls([[x, y, 1.40]], [[x, y, 1.47]], .031, S["black"], 14); b.cyls([[x, y, zt - .03]], [[x, y, zt + .03]], .024, S["black"], 14)
    for k in range(3):
        a = 2 * math.pi * k / 3 + .4; d = np.array([math.cos(a), math.sin(a), 0]); foot = np.array([x, y, .02]) + d * .66; b.cyls([[x, y, 1.32] + d * .03], [foot], .0125, S["dark"], 12); b.cyls([[x, y, .66] + d * .02], [np.array([x, y, .66]) + d * .335 * 1.0], .008, S["zinc"], 8); b.cyls([foot - [0, 0, .02]], [foot + [0, 0, .015]], .021, S["black"], 12)
    b.cyls([[x, y, .52]], [[x, y, .70]], .028, S["black"], 14)
    b.tube(curve([c + R @ [0, -.12, .06], c + [-.02, -.05, -.55], [x + .03, y + .02, .9], [x + .10, y - .10, .25], [x - .05, y - .34, .009], [x - .8, y - .42, .009], [x - 2.0, y - .18, .009], [x - 3.3, y - .30, .009], [-2.08, -1.05, .009], [-2.30, -.62, .012]], 150, .018), .0062, S["lead"], 8)


def coil(b, S, c=(-2.12, -.46), seed=4):
    """Extension lead, thrown down in loops. One end goes over the kerb to the lamp in the opening."""
    r = np.random.default_rng(seed); n = 900; t = np.linspace(0, 11 * 2 * math.pi, n); from scipy.ndimage import gaussian_filter1d
    R = .215 + gaussian_filter1d(r.normal(0, 1, n), 34) * .26 * .5; ox, oy = gaussian_filter1d(r.normal(0, 1, n), 60) * .22, gaussian_filter1d(r.normal(0, 1, n), 60) * .22; z = .009 + .066 * (np.arange(n) / n) ** .8 + gaussian_filter1d(r.normal(0, 1, n), 20) * .022
    b.tube(np.c_[c[0] + ox + R * np.cos(t) * 1.06, c[1] + oy + R * np.sin(t) * .97, np.maximum(z, .009)], .0062, S["lead"], 8)
    e = HX + .118; a = np.array([c[0] + ox[-1] + R[-1] * math.cos(t[-1]) * 1.06, c[1] + oy[-1] + R[-1] * math.sin(t[-1]) * .97, z[-1]])
    b.tube(curve([a, a + [.06, .16, -.02], (-1.72, .10, .010), (-1.36, .30, .010), (-1.02, .26, .010), (-HX - .205, .26, .20), (-HX - .150, .265, KERB + .012), (-HX - .055, .27, KERB + .014), (BULB[0] - .10, .27, KERB - .06), (BULB[0], .27, KERB - .20), (BULB[0], BULB[1], BULB[2] + .10)], 170, .0), .0062, S["lead"], 8)


def bulb(b, S):
    """Caged inspection lamp on its lead."""
    x, y, z = BULB; b.lathe([(.0, -.075), (.022, -.069), (.034, -.045), (.034, .010), (.022, .030), (.0, .034)], S["bulb"], 20, center=(x, y, z))
    b.lathe([(.0, .175), (.012, .172), (.0165, .155), (.0165, .070), (.036, .055), (.040, .030), (.0, .028)][::-1], S["black"], 20, center=(x, y, z))
    for k in range(8): a = 2 * math.pi * (k + .5) / 8; q = np.array([math.cos(a), math.sin(a)]); b.tube([(x + q[0] * r, y + q[1] * r, z + h) for r, h in ((.040, .045), (.056, .010), (.056, -.060), (.030, -.105), (.004, -.112))], .0019, S["zinc"], 6, .014)
    for h in (.0, -.045): b.tube([(x + .0565 * math.cos(a), y + .0565 * math.sin(a), z + h) for a in np.linspace(0, 2 * math.pi, 25)[:-1]], .0017, S["zinc"], 6, closed=True)


def toolbox(b, S, c=(-2.62, .92), turn=.27):
    """Cantilever box of folded steel: rounded edges, lid with a lip, two latches, a handle."""
    n0 = len(b.V); b.box(-.27, .27, -.125, .125, .008, .185, S["dark"], .010); b.box(-.276, .276, -.131, .131, .182, .245, S["dark"], .014); b.box(-.278, .278, -.133, .133, .178, .186, S["black"], .002)
    for x in (-.15, .15): b.boxes([[x, -.134, .178]], [[.036, .008, .066]], S["zinc"], .002); b.boxes([[x, -.139, .196]], [[.024, .006, .018]], S["zinc"], .001)
    b.tube([(-.085, 0, .243), (-.085, 0, .285), (.085, 0, .285), (.085, 0, .243)], .0095, S["black"], 10, .022); b.boxes([[-.085, 0, .246], [.085, 0, .246]], [[.030, .028, .006]], S["zinc"], .001)
    for x in (-.22, .22): b.box(x - .02, x + .02, -.11, .11, .0, .010, S["black"], .002)
    a = math.cos(turn), math.sin(turn); move(b, n0, [[a[0], -a[1], 0], [a[1], a[0], 0], [0, 0, 1]], (*c, 0))


def marks(b, S, T):
    """Worn keep-clear line, and the number of the hatch."""
    a, c, d, e, w = -1.95, 1.95, -1.52, 1.98, .085; z = .0035
    b.quads(np.array([[(a, d, z), (c, d, z), (c, d + w, z), (a, d + w, z)], [(a, e - w, z), (c, e - w, z), (c, e, z), (a, e, z)], [(a, d + w, z), (a + w, d + w, z), (a + w, e - w, z), (a, e - w, z)], [(c - w, d + w, z), (c, d + w, z), (c, e - w, z), (c - w, e - w, z)]]), T["py"])
    b.quads([[(-1.05, -2.00, z), (1.05, -2.00, z), (1.05, -1.61, z), (-1.05, -1.61, z)]], S["mark"])


# ------------------------------------------------------------------------------------------------ what lies below
def _shaft_now():
    """The shaft exactly as the next shot builds it today: objects in that shot's own metres, its lamps as a list of settings."""
    from . import plenum_mats as pm, plenum_shaft as sh
    had = set(bpy.data.objects); M = pm.make(); sh.materials(M); sh.build(M); new = [o for o in bpy.data.objects if o not in had and o.name in bpy.context.scene.collection.objects]; lamps = []
    sh.lamps(lambda name, center, size, radiance, color, up=True, only=None, block=None, spread=180: lamps.append(dict(name=name, center=[float(v) for v in center], size=[float(v) for v in size], radiance=float(radiance), color=[float(v) for v in color], up=bool(up), only=only is not None, block=block is not None, spread=float(spread))), True)
    for o in list(new):
        if o.name.split(".")[0] == "roof": new.remove(o); bpy.data.objects.remove(o)                                             # the black sheet round the shaft: here the house itself is dark
    assert len(lamps) and any(o.name.split(".")[0] == "shaft" for o in new); return new, lamps, [float(sh.CX), float(sh.CY), float(sh.Z_SLAB)]


def freeze():
    """Keep today's shaft as a file, for the case that the next shot's code changes under our feet: .venv/bin/python -m shots.exterior_hatch"""
    bpy.ops.wm.read_factory_settings(use_empty=True); new, lamps, at = _shaft_now(); names = [o.name for o in new]; FROZEN.parent.mkdir(parents=True, exist_ok=True); t = FROZEN.with_suffix(".tmp.blend"); bpy.ops.file.pack_all(); bpy.data.libraries.write(str(t), set(new), compress=True)
    os.replace(t, FROZEN); FROZEN.with_suffix(".json").write_text(json.dumps(dict(objects=names, lamps=lamps, at=at))); print("kept", FROZEN, names, len(lamps), "lamps")


def _shaft_kept():
    k = json.loads(FROZEN.with_suffix(".json").read_text())
    with bpy.data.libraries.load(str(FROZEN), link=False) as (src, dst): dst.objects = [n for n in src.objects if n in k["objects"]]
    for o in dst.objects: bpy.context.scene.collection.objects.link(o)
    return list(dst.objects), k["lamps"], k["at"]


def shaft(col):
    """The next shot's shaft under our rim, with its lamps. Everything as it is built there, only moved."""
    had = set(bpy.data.objects)
    try:
        if os.environ.get("EXT_KEPT"): raise RuntimeError("asked for the kept shaft")
        new, lamps, at = _shaft_now()
    except Exception as e:
        print("[hatch] the next shot's shaft cannot be built, taking the kept one:", repr(e)[:200])
        for o in [o for o in bpy.data.objects if o not in had]: bpy.data.objects.remove(o)
        new, lamps, at = _shaft_kept()
    off = np.array([P.LAND[0] - at[0], P.LAND[1] - at[1], P.RIM - at[2]]); k = 2.0 ** (joint()["exposure"] - P.STOPS)                                         # that shot is graded this much darker or brighter than the end of ours
    for o in new:
        o.location = off
        for q in o.material_slots:
            if q.material: q.material["nohaze"] = True
    for m in bpy.data.materials:
        if m.name.split(".")[0] in ("shaft", "raw", "wool", "foil", "ribs", "primer", "letters", "plate", "zinc", "white", "stickers"): m["nohaze"] = True
    for q in lamps:
        d = bpy.data.lights.new("hatch_" + q["name"], "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y = q["size"]; d.color = q["color"]; d.energy = q["radiance"] * q["size"][0] * q["size"][1] * 4 * k * (.90 if q["up"] else 1.0); d.spread = math.radians(q["spread"])
        o = bpy.data.objects.new(d.name, d); col.objects.link(o); o.location = np.array(q["center"]) + off; o.rotation_euler = (math.pi if q["up"] else 0, 0, 0); o.visible_camera = False
        # no light linking here, on purpose: the shaft is closed all round, and a single lamp with chosen blockers costs one more ray per bounce in every frame of the whole shot
        if not q["up"]:                                                                  # measured against the finished frames 1 and 2 of the next shot: here a little real sky falls in as well
            e = d.energy
            for f_, s_ in ((231, 1.0), (239, .71), (240, .90), (242, .90)): d.energy = e * s_; d.keyframe_insert("energy", frame=f_)
            reach(d, .55, 1.70)                                              # the daylight lamp hangs in the opening itself: it may only begin below the part that the work light reaches
    return k, off


def reach(d, a, c, down=False):
    """Limit a lamp to a range of distances: nothing before a, all of it from c on (or the other way round)."""
    d.use_nodes = True; nt = d.node_tree; N, K = nt.nodes, nt.links; e = next(n for n in N if n.type == "EMISSION"); l = N.new("ShaderNodeLightPath"); r = N.new("ShaderNodeMapRange"); r.interpolation_type = "SMOOTHSTEP"
    K.new(l.outputs["Ray Length"], r.inputs["Value"]); r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = a, c; r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = (1.0, 0.0) if down else (0.0, 1.0); K.new(r.outputs[0], e.inputs["Strength"])


def field(k, off):
    """The lit fan field 18.5 m down: flat, far away and moving straight at us, so a picture of the real one at its true depth is enough (made by shots/exterior_hatchcard.py)."""
    if not FIELD.exists(): print("[hatch] no picture of the ceiling field:", FIELD); return
    q = np.load(FIELD); a = q["rgb"].astype(np.float32); h, w = a.shape[:2]
    im = bpy.data.images.new("ringfield", w, h, alpha=False, float_buffer=True); im.colorspace_settings.name = "Non-Color"; im.pixels.foreach_set(np.dstack([a, np.ones((h, w), np.float32)])[::-1].ravel()); im.update(); im.pack()      # colour space first: changing it later empties the picture
    m, g, done = material("ringfield"); done(g.emission(g.image(im, g.uv(), "Cubic", "EXTEND"), k)); m["nohaze"] = True; m.cycles.emission_sampling = "NONE"        # it also shines on the walls of the shaft, as there
    b = Build(); b.quads([q["corners"] + off], m); o = b.object("ringfield"); o.visible_shadow = False


# ------------------------------------------------------------------------------------------------ all of it
def build(T, col):
    S = surfaces(T); b = Build(); kerb(b, S); lid(b, S); rails(b, S); worklight(b, S); coil(b, S); bulb(b, S); toolbox(b, S); marks(b, S, T)
    o = b.object("hatch"); at = np.array([P.LAND[0], P.LAND[1], P.ROOF]); o.location = at
    k, off = shaft(col); field(k * .80, off)
    c = at + LIGHT; t = at + [.0, .35, KERB]; f = (t - c) / np.linalg.norm(t - c)
    from mathutils import Vector
    l = bpy.data.lights.new("hatch_work", "SPOT"); l.color = WARM; l.spot_size = math.radians(168); l.spot_blend = 1.0; l.shadow_soft_size = .055
    for f_ in range(P.F0 - P.PRE - 2, P.F1 + 6, 4):                                    # strong from the far end of the campus, where it is a few pixels wide, down to what a lens two metres away can hold. About 1/28 stop per frame: nobody sees it change
        l.energy = float(np.exp(np.interp(f_, [q[0] for q in POWER], np.log([q[1] for q in POWER])))); l.keyframe_insert("energy", frame=f_)
    for f_, c_ in ((90, (1.0, .50, .18)), (200, WARM)): l.color = c_; l.keyframe_insert("color", frame=f_)                                # far off the haze bleaches it, so it starts deeper
    w = bpy.data.objects.new("hatch_work", l); col.objects.link(w); w.location = c + f * .06; w.rotation_mode = "QUATERNION"; w.rotation_quaternion = Vector(f.tolist()).to_track_quat("-Z", "Y")
    l = bpy.data.lights.new("hatch_bulb", "POINT"); l.energy = 26; l.color = (1.0, .64, .32); l.shadow_soft_size = .035; reach(l, .75, 1.40, True)
    w = bpy.data.objects.new("hatch_bulb", l); col.objects.link(w); w.location = at + BULB; w.visible_camera = False
    sparkle("hatch_dots", [at + LIGHT + f * .08, at + [0, .95, KERB + .55]], [1.9, .55], [WARM, (1.0, .70, .40)], fade=(34.0, 95.0))
    sparkle("hatch_far", [at + [1.2, -2.0, 3.0]], [10.0], (1.0, .50, .18), k=.0010, fade=(330.0, 880.0))                                # the aim from the first frame on: three pixels of warm light at the far end of the campus. Closer in, the lit pool itself takes over


if __name__ == "__main__":
    freeze()
