"""Utility buildings with cooling cells, gas yard, the next phase under construction, crawler cranes, pylons, fields and fish ponds."""
import math
import numpy as np
import bpy
from fab.geo import Build, instances, spheres
from . import exterior_plan as P
from .exterior_nodes import material, grid_lines, sparkle
from .exterior_roof import duct, handrail, ladder, ahu, pump, cable_tray, penthouse
from .exterior_bld import wall_quads, ribbon, line_path, pol
from .exterior_lean import lean

CELL = 14.4                                                         # cooling cell pitch, 1.5 bays


def mats(T):
    m, g, done = material("ctwall")                                 # ribbed grey-green FRP casing, streaked by drift water
    x, y, z = g.xyz(g.pos()); nx, _, _ = g.xyz(g.geo("True Normal")); u = g.fmix(g.gt(g.abs(nx), .7), x, y)
    rib = g.remap(g.abs(g.sub(g.frac(g.div(z, .32)), .5)), .15, .3, 1, 0, True); st = g.noise(g.vec(g.mul(u, .9), g.mul(z, .07), 3.0), 1.0, 6, .64); sh = g.white(g.vec(g.floor(g.div(u, 2.4)), g.floor(g.div(z, 3.6)), 1.0))
    c = g.vscale((.30, .305, .235), g.mul(g.mul(g.remap(rib, 0, 1, .78, 1.05), g.remap(sh, 0, 1, .90, 1.06)), g.remap(st, .4, .75, 1.05, .62))); T["ctwall"] = done(g.principled(c, .55, spec=.4))
    m, g, done = material("ctstack")                                # fan stacks: fine vertical ribs
    x, y, z = g.xyz(g.obj()); a = g.m("ARCTAN2", y, x); rib = g.remap(g.abs(g.sub(g.frac(g.mul(a, 60 / math.pi)), .5)), .1, .4, 1.06, .84)
    st = g.noise(g.vec(g.mul(a, 5.0), g.mul(z, .15), g.mul(g.rnd(), 40)), 1.0, 5, .65); c = g.vscale((.44, .435, .345), g.mul(rib, g.remap(st, .4, .75, 1.04, .66))); T["ctstack"] = done(g.principled(c, .42, spec=.5))
    m, g, done = material("cupwall")                                # warm off-white horizontal panels
    x, y, z = g.xyz(g.pos()); nx, _, _ = g.xyz(g.geo("True Normal")); u = g.fmix(g.gt(g.abs(nx), .7), x, y); ln = grid_lines(g, u, z, 4.8, .95, .012, .014)
    st = g.noise(g.vec(g.mul(u, 1.2), g.mul(z, .06), 6.0), 1.0, 5, .6); sh = g.white(g.vec(g.floor(g.div(u, 4.8)), g.floor(g.div(z, .95)), 2.0)); c = g.mix(g.mul(ln, .6), g.vscale((.60, .575, .515), g.mul(g.remap(sh, 0, 1, .95, 1.03), g.remap(st, .42, .75, 1.02, .80))), (.05, .045, .04)); T["cupwall"] = done(g.principled(c, .5, spec=.4))
    from .exterior_mats import _paint, _galv, concrete, lampface, lawn, water
    from . import exterior_roof, exterior_detail
    exterior_detail.connect(exterior_roof.PLANS); exterior_detail.vary(exterior_roof)                      # before the roofs are built: every scrubber group gets its duct, not two groups alike
    T["frpgreen"] = _paint("frpgreen", (.43, .50, .43), .45, .2)
    T["craneA"] = _paint("craneA", (.62, .61, .56), .5, .15); T["craneB"] = _paint("craneB", (.66, .54, .26), .5, .15)
    T["bluedeck"] = _paint("bluedeck", (.15, .19, .215), .6, .4); T["oxide"] = _paint("oxide", (.27, .062, .038), .62, .3); T["colw"] = _paint("colw", (.58, .54, .47), .6, .22); T["mdeck"] = _galv("mdeck", (.36, .40, .43), .45, .6)
    T["cyanpipe"] = _paint("cyanpipe", (.27, .38, .37), .45, .2); T["throat"] = _paint("throat", (.022, .022, .020), .8, .2); T["finned"] = _galv("finned", (.10, .105, .11), .55, .5); T["mud"] = concrete("mud", (.20, .145, .092), .2, .95); T["cryel"] = _paint("cryel", (.58, .32, .03), .4, .15); T["steelg"] = _paint("steelg", (.36, .29, .05), .5, .2)
    T["worklamp"] = lampface("worklamp", (1.0, .95, .86), 42.0); T["cane"] = lawn("cane", (.030, .055, .014), (.060, .085, .024)); T["fallow"] = lawn("fallow", (.120, .095, .048), (.170, .135, .075)); T["tilled"] = concrete("tilled", (.105, .075, .048), .1, .95)
    T["fishpond"] = water("fishpond", 40.0, .070, (.020, .034, .026), .7); T["netting"] = concrete("nethouse", (.27, .28, .275), .2, .8); T["netting2"] = concrete("nethouse2", (.11, .135, .115), .3, .85); T["redroof"] = concrete("redroof", (.26, .070, .045), .3, .8); T["cabin"] = _paint("cabin", (.52, .54, .55), .5, .2)
    # beans and vegetables: planted rows
    m, g, done = material("rows"); x, y, _ = g.xyz(g.pos()); r = g.attr("dir"); w = g.fmix(g.gt(r, .5), x, y); rib = g.remap(g.abs(g.sub(g.frac(g.div(w, 1.5)), .5)), .12, .32, 1, 0, True); n = g.noise(g.pos(), .2, 5, .65)
    T["rows"] = done(g.principled(g.mix(g.mul(rib, g.remap(n, .3, .6, .4, 1)), (.095, .068, .042), (.050, .085, .024)), .9, spec=.2))


def truss(b, T, p, q, w0, w1, bays, r, mat, taper=0.0):
    """Lattice member: four chords and zig-zag bracing. taper = length over which the ends come to a point."""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; s = np.cross(d, [0, 0, 1.0]); s = s / np.linalg.norm(s) if np.linalg.norm(s) > 1e-3 else np.array([1.0, 0, 0]); t = np.cross(s, d)
    k = np.linspace(0, L, bays + 1); w = np.interp(k, [0, L], [w0, w1])
    if taper: w = w * np.clip(np.minimum(k / taper, (L - k) / taper), .28, 1)
    C = [p + d * k[:, None] + (s * a + t * c) * w[:, None] / 2 for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        b.cyls(C[i][:-1], C[i][1:], r, T[mat], 6); j = (i + 1) % 4; odd = np.arange(bays) % 2 == 0
        b.cyls(np.where(odd[:, None], C[i][:-1], C[j][:-1]), np.where(odd[:, None], C[j][1:], C[i][1:]), r * .55, T[mat], 5); b.cyls(C[i], C[j], r * .5, T[mat], 5)


# ------------------------------------------------------------------------------------------- instanced parts
def parts(T):
    out = {}
    b = Build()                                                       # fan stack of one cooling cell, origin on the casing roof
    b.lathe([(4.75, 0), (4.75, .16), (4.40, .22), (4.22, .9), (4.08, 1.9), (4.10, 2.7), (4.30, 3.5), (4.62, 4.15), (4.93, 4.5)], T["ctstack"], 72); b.lathe([(4.90, 4.40), (5.06, 4.42), (5.08, 4.66), (4.72, 4.68), (4.68, 4.52)], T["wsteel"], 72); b.lathe([(4.70, 4.60), (4.38, 4.05), (4.08, 3.3), (3.92, 2.6), (3.92, 1.6), (4.00, .2)], T["throat"], 72)
    for z, r in ((1.0, 4.24), (2.4, 4.13)): b.cyls([[0, 0, z - .06]], [[0, 0, z + .06]], r + .05, T["rack"], 72, False)
    b.cyls([[0, 0, .05]], [[0, 0, .08]], 4.0, T["black"], 48); b.boxes([[0, -.8, 1.05], [0, .8, 1.05]], [[7.9, .22, .34]], T["rack"], .02); b.boxes([[0, 0, 1.3]], [[1.3, 1.1, .7]], T["grey"], .06); b.cyls([[.6, 0, 1.4]], [[5.4, 0, 1.4]], .09, T["rack"], 10); b.boxes([[5.75, 0, 1.4]], [[1.1, .8, .8]], T["blue"], .05); b.boxes([[5.75, 0, .5]], [[1.2, .9, 1.0]], T["rack"], .02)
    b.boxes([[-4.9, 1.2, 2.3]], [[.06, .5, 4.6]], T["rack"], .01)
    out["cell"] = b.object("p_cell")
    b = Build()                                                       # the fan: eight twisted blades
    b.cyls([[0, 0, 1.72]], [[0, 0, 2.02]], .72, T["grey"], 24); b.cyls([[0, 0, 2.02]], [[0, 0, 2.12]], .5, T["wsteel"], 20)
    for k in range(8):
        a = k * math.pi / 4; ca, sa = math.cos(a), math.sin(a); Q = []
        for r, ch, tw in ((.6, .42, 24), (1.3, .86, 19), (2.4, .80, 13), (3.4, .66, 9), (3.82, .52, 7)):
            t = math.radians(tw); y = ch / 2 * math.cos(t); z = ch / 2 * math.sin(t); Q.append([(r * ca + y * sa, r * sa - y * ca, 1.88 - z), (r * ca - y * sa, r * sa + y * ca, 1.88 + z)])
        Q = np.array(Q); q = np.stack([Q[:-1, 0], Q[1:, 0], Q[1:, 1], Q[:-1, 1]], 1); b.quads(q, T["mgrey"]); b.quads(q[:, ::-1] - [0, 0, .03], T["mgrey"])
    out["fan"] = b.object("p_fan")
    b = Build()                                                       # riser mast: lattice tower with the hot-water pipe and its elbow into the cell (+x)
    truss(b, T, (0, 0, 0), (0, 0, 14.6), 1.9, 1.9, 9, .06, "rack"); b.boxes([[0, 0, .15]], [[2.6, 2.6, .3]], T["concrete"], .04); b.tube([(0, 0, .3), (0, 0, 13.6), (3.4, 0, 13.6), (3.4, 0, 12.0)], .46, T["cyanpipe"], 22, 1.0)
    for z in (3, 6, 9, 12): b.cyls([[0, 0, z - .06]], [[0, 0, z + .06]], .56, T["cyanpipe"], 22)
    b.cyls([[-.75, .3, .3]], [[-.75, .3, 13.9]], .11, T["red"], 10); b.quads([[(-1.2, -1.2, 14.6), (1.2, -1.2, 14.6), (1.2, 1.2, 14.6), (-1.2, 1.2, 14.6)]], T["openg"], np.array([[(0, 0), (2.4, 0), (2.4, 2.4), (0, 2.4)]])); handrail(b, T, [(-1.2, -1.2, 14.6), (1.2, -1.2, 14.6), (1.2, 1.2, 14.6), (-1.2, 1.2, 14.6), (-1.2, -1.2, 14.6)], mat="cream")
    out["mast"] = b.object("p_mast")
    def tank(r, H, name, band):
        b = Build(); prof = [(r * .97, 1.6)] + [(r, 1.9), (r, H - r * .55)] + [(r * math.cos(t), H - r * .55 + r * .55 * math.sin(t)) for t in np.linspace(.15, math.pi / 2, 9)]; b.lathe(prof, T["tank"], 48); b.lathe([(r * .92, 0), (r * .92, 1.7)], T["wsteel"], 40); b.cyls([[0, 0, 0]], [[0, 0, .3]], r + .5, T["concrete"], 32)
        if band: b.lathe([(r + .012, H * .60), (r + .012, H * .60 + 1.1)], T["cryel"], 48)
        for z in np.arange(5, H - 2, 6.2): b.cyls([[0, 0, z - .03]], [[0, 0, z + .03]], r + .02, T["wsteel"], 48, False)
        ladder(b, T, r + .25, 0, 0, H - 1.2, 1); b.cyls([[-r - .22, k, .4] for k in (-.3, .05, .35)], [[-r - .22, k, z] for k, z in ((-.3, H * .9), (.05, H * .55), (.35, H * .3))], .07, T["galvb"], 8)
        a = np.linspace(0, 2 * math.pi, 25); rr = r * .72; b.tube(np.c_[rr * np.cos(a), rr * np.sin(a), 0 * a + H + .55], .03, T["yellow"], 6); k = a[::3]; b.cyls(np.c_[rr * np.cos(k), rr * np.sin(k), 0 * k + H - .8], np.c_[rr * np.cos(k), rr * np.sin(k), 0 * k + H + .55], .03, T["yellow"], 6); b.boxes([[-r - .3, .1, 1.2]], [[.8, 1.6, 1.4]], T["wsteel"], .03)
        out[name] = b.object("p_" + name)
    tank(2.35, 33.0, "tankA", True); tank(1.55, 23.0, "tankB", True)
    b = Build(); x, y = np.meshgrid(np.linspace(-1.35, 1.35, 7), np.linspace(-1.35, 1.35, 7)); x, y = x.ravel(), y.ravel(); n = len(x); O = np.ones(n)
    b.boxes(np.c_[x, y, O * 5.2], [[.30, .02, 8.4]], T["finned"], 0); b.boxes(np.c_[x, y, O * 5.2], [[.02, .30, 8.4]], T["finned"], 0); b.boxes([[0, 0, z] for z in (.8, 9.5)], [[3.2, 3.2, .1]], T["rack"], .01); b.boxes([[sx * 1.4, sy * 1.4, .5] for sx in (-1, 1) for sy in (-1, 1)], [[.2, .2, 1.0]], T["rack"], .01)
    out["vapor"] = b.object("p_vapor")
    b = Build()                                                       # gas tube trailer with its tractor
    for i in range(3):
        for j in range(3): b.cyls([[-5.6, -.8 + .8 * i, 1.75 + .72 * j]], [[5.2, -.8 + .8 * i, 1.75 + .72 * j]], .33, T["cp_red" if (i + j) % 2 else "tank"], 16)
    b.boxes([[-.2, 0, 1.22]], [[11.6, 2.3, .22]], T["black"], .02); b.boxes([[-5.8, 0, 2.5], [5.35, 0, 2.5], [0, 0, 2.5]], [[.14, 2.45, 2.7]], T["cp_red"], .02); b.boxes([[7.9, 0, 1.95]], [[2.3, 2.45, 2.8]], T["cp_white"], .15); b.boxes([[9.02, 0, 2.5]], [[.05, 2.1, 1.0]], T["carglass"], .02); b.boxes([[6.4, 0, .95]], [[5.2, 1.0, .3]], T["black"], .03)
    for x in (-4.7, -3.4, 5.6, 8.2): b.cyls([[x, y - .15, .5] for y in (-1.05, 1.05)], [[x, y + .15, .5] for y in (-1.05, 1.05)], .5, T["black"], 18)
    out["trailer"] = b.object("p_trailer")
    return out


# --------------------------------------------------------------------------------------------- utility building
def cup(b, T, blk, place, fans, lamps, seed, side=1):
    """side=+1: cells on the east half, pipe maze on the west."""
    lean(b)
    rng = np.random.default_rng(seed); (x0, x1), (y0, y1), H = blk["x"], blk["y"], blk["z"]
    cs = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for (p, q) in zip(cs, cs[1:] + cs[:1]):
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([d[1], -d[0]]); a = math.atan2(d[1], d[0]); wall_quads(b, p, q, 0, H + 1.1, T["cupwall"]); wall_quads(b, p + n * .02, q + n * .02, 0, 1.0, T["concrete"])
        k = int(L // 9.6); s0 = (L - k * 9.6) / 2
        for i in range(k):
            c = p + d * (s0 + 4.8 + i * 9.6)
            if rng.random() < .82:
                for z0_, z1_ in ((3.0, 9.6), (12.4, 19.6)):
                    if rng.random() < .2: continue
                    b.boxes([[*(c + n * .05), (z0_ + z1_) / 2]], [[6.2, .12, z1_ - z0_]], T["black"], .01, rotz=a); zz = np.arange(z0_ + .15, z1_, .42); b.boxes(np.c_[np.tile(c + n * .16, (len(zz), 1)), zz], [[6.0, .22, .06]], T["dgrey"], .006, rotz=a); b.boxes([[*(c + n * .12), z0_ - .1], [*(c + n * .12), z1_ + .1]], [[6.6, .3, .18]], T["wsteel"], .015, rotz=a)
            elif rng.random() < .6:
                b.boxes([[*(c + n * .05), 2.3]], [[4.6, .12, 4.4]], T["mgrey"], .015, rotz=a); lamps.append((*(c + n * .9), 5.0, *n, "wall"))
            if i % 3 == 1: [b.cyls([[*(c + d * (3.9 + j * 1.25) + n * -.1), H - 3.0]], [[*(c + d * (3.9 + j * 1.25) + n * .9), H - 3.0]], .45, T["galvb"], 18) for j in range(3)]
        b.boxes([[*((p + q) / 2 - n * .16), H + 1.18]], [[L, .44, .2]], T["wsteel"], .03, rotz=a)
    b.quads([[(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H)]], T["deck"])
    # casing with two rows of six cells
    W, D = 2 * CELL, 6 * CELL; cx = (x1 - 3.6 - W / 2) if side > 0 else (x0 + 3.6 + W / 2); cy0 = y1 - 5 - D; top = H + 12.6
    for (p, q) in (((cx - W / 2, cy0), (cx + W / 2, cy0)), ((cx + W / 2, cy0), (cx + W / 2, cy0 + D)), ((cx + W / 2, cy0 + D), (cx - W / 2, cy0 + D)), ((cx - W / 2, cy0 + D), (cx - W / 2, cy0))):
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = np.array([d[1], -d[0]]); a = math.atan2(d[1], d[0]); long = L > 40; zl = H + (8.6 if long else 1.0)
        wall_quads(b, p, q, zl, top + 1.0, T["ctwall"]); m = int(round(L / 4.8)); k = np.arange(m + 1) * 4.8; b.boxes(np.c_[p + d * k[:, None], np.full(m + 1, H + 6.6)], [[.26, .26, 13.2]], T["ctstack"], .02, rotz=a)
        if long:                                                                       # air intake: slanted louvre blades in front of a cream lattice
            wall_quads(b, p - n * 1.6, q - n * 1.6, H, zl, T["black"]); zz = np.arange(H + .5, zl, .8); c = (p + q) / 2
            b.boxes(np.c_[np.tile(c - n * .28, (len(zz), 1)), zz], [[L - .2, .75, .05]], T["ctwall"], .004, rot=_tilt(a, .6))
            i = np.arange(m); b.cyls(np.c_[p + d * k[:-1, None] - n * .9, np.full(m, H + .2)], np.c_[p + d * k[1:, None] - n * .9, np.full(m, zl)], .07, T["cream"], 6); b.cyls(np.c_[p + d * k[1:, None] - n * .9, np.full(m, H + .2)], np.c_[p + d * k[:-1, None] - n * .9, np.full(m, zl)], .07, T["cream"], 6)
        b.boxes([[*((p + q) / 2), top + 1.05]], [[L, .3, .12]], T["wsteel"], .02, rotz=a)
    b.quads([[(cx - W / 2, cy0, top), (cx + W / 2, cy0, top), (cx + W / 2, cy0 + D, top), (cx - W / 2, cy0 + D, top)]], T["ctwall"])
    vents = []
    for i in range(2):
        for j in range(6):
            x, y = cx + (i - .5) * CELL, cy0 + (j + .5) * CELL; place.append(("cell", x, y, top, rng.integers(4) * math.pi / 2, 1.0)); on = rng.random() < .85 or (i, j) in blk["steam"]
            fans.append((x, y, top, rng.uniform(0, 6.28), (7.2 + rng.uniform(-.5, .5)) * (1 if on else 0)))
            if (i, j) in blk["steam"]: vents.append((x, y, top + 4.6))
            m = (cx - side * (W / 2 + 2.6)); place.append(("mast", m, y + (i - .5) * 6.2, H, 0 if side > 0 else math.pi, 1.0))
    # pipe maze between masts and the far parapet
    a, e = (x0 + 2.4, cx - W / 2 - 4.6) if side > 0 else (cx + W / 2 + 4.6, x1 - 2.4)
    for k in range(7):
        u = a + (e - a) * (k + .5) / 7; r = rng.choice([.32, .46, .62, .75]); z = H + 1.4 + (k % 3) * 1.5; mt = rng.choice(["cyanpipe", "cyanpipe", "wsteel", "galvb", "blue"]); v0, v1 = cy0 + rng.uniform(0, 8), y1 - rng.uniform(6, 14)
        duct(b, T, [(u, v0, H + .1), (u, v0, z), (u, v1, z), (u, v1, H + .1)], r, mt, ring=5.7, segs=20, fillet=r * 2.2); q = np.arange(v0 + 3, v1 - 2, 7.2); b.boxes(np.c_[np.full(len(q), u), q, np.full(len(q), H + (z - H - r) / 2)], [[r * 1.6, .2, z - r - H]], T["rack"], .01)
        for v in rng.uniform(v0 + 6, v1 - 6, 3): du = (e - a) / 7 * rng.choice([1, 2]) * (1 if k < 4 else -1); duct(b, T, [(u, v, z), (u, v, z + 1.7), (u + du, v, z + 1.7), (u + du, v, H + 1.6)], r * .6, mt, ring=0, segs=16, fillet=r * 1.4, caps=False)
    for y in np.arange(cy0 + 8, y1 - 8, 16): pump(b, T, a + 1.5, y, rng); b.boxes([[e - 1.0, y, H + 1.1]], [[1.0, 2.2, 2.2]], T["wsteel"], .03)
    # south end: blue tank deck, basin, chillers
    ys = cy0 - 3
    b.box(x0 + 3, x0 + 27, y0 + 3, ys, H, H + 1.2, T["bluedeck"], .06); b.quads([[(x0 + 4, y0 + 4, H + 1.215), (x0 + 15, y0 + 4, H + 1.215), (x0 + 15, ys - 1, H + 1.215), (x0 + 4, ys - 1, H + 1.215)]], T["fishpond"]); handrail(b, T, [(x0 + 3.2, y0 + 3.2, H + 1.2), (x0 + 26.8, y0 + 3.2, H + 1.2), (x0 + 26.8, ys - .2, H + 1.2), (x0 + 3.2, ys - .2, H + 1.2), (x0 + 3.2, y0 + 3.2, H + 1.2)], mat="cream")
    L_ = []; T2 = dict(T); penthouse_at(b, T, x0 + 31, x1 - 4, y0 + 4, ys - 1, H, 4.2, rng, L_)
    lamps += [(x, y, z, nx, ny, k) for x, y, z, nx, ny, k in L_]
    for y in (cy0 + 6, cy0 + D / 2, cy0 + D - 6): lamps.append((cx - side * (W / 2 + 1.0), y, H + 9.0, -side, 0, "flood"))
    for i in (-1, 1):
        for j in range(1, 6, 2): lamps.append((cx, cy0 + j * CELL, top + 5.6, i, 0, "post"))
    b.cyls([[cx, cy0 + j * CELL, top] for j in (1, 3, 5)], [[cx, cy0 + j * CELL, top + 5.8] for j in (1, 3, 5)], .06, T["wsteel"], 8); b.boxes([[cx, cy0 + j * CELL, top + 5.75] for j in (1, 3, 5)], [[1.5, .4, .14]], T["ledrim"], .03)
    return vents


def penthouse_at(b, T, x0, x1, y0, y1, H, h, rng, lamps):
    q = lean(Build()); L = []; penthouse(q, T, x0, x1, y0, y1, h, rng, L); _shift(b, q, H); lamps += [(x, y, z + H, nx, ny, k) for x, y, z, nx, ny, k in L]


def _shift(b, q, H):
    """Append another Build moved up by H."""
    remap = np.array([b.mat(m) for m in q.mats])
    for V, N, L, T, M, UV in zip(q.V, q.N, q.L, q.T, q.M, q.UV): b.V.append(V + np.array([0, 0, H], np.float32)); b.N.append(N); b.L.append(L + b.nv); b.T.append(T); b.M.append(remap[M].astype(np.int32)); b.UV.append(UV)
    b.nv += q.nv


def _tilt(a, t):
    ca, sa, ct, st = math.cos(a), math.sin(a), math.cos(t), math.sin(t); Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]); return Rz @ Rx


# ------------------------------------------------------------------------------------------------- gas yard
def gasyard(b, T, place, lamps):
    (x0, x1), (y0, y1) = P.GASYARD["x"], P.GASYARD["y"]; b.quads([[(x0, y0, .05), (x1, y0, .05), (x1, y1, .05), (x0, y1, .05)]], T["concrete"])
    for k in range(7): place.append(("tankA", x0 + 4.2, y0 + 12 + k * 6.8, .05, 0, 1.0))
    for k in range(6): place.append(("tankA", x1 - 4.2, y0 + 46 + k * 7.0, .05, math.pi, 1.0))
    for k in range(8): place.append(("tankB", x0 + 3.6 + (k % 2) * 4.2, y0 + 66 + (k // 2) * 5.2, .05, 0, 1.0))
    for k in range(5): place.append(("tankB", x1 - 3.8, y0 + 12 + k * 5.4, .05, math.pi, 1.0))
    for i in range(2):
        for j in range(6): place.append(("vapor", x0 + 4 + i * 4.2, y0 + 92 + j * 4.4, .05, 0, 1.0))
    for i in range(2):
        for j in range(4): place.append(("vapor", x1 - 4 - i * 4.2, y0 + 94 + j * 4.4, .05, 0, 1.0))
    for x, y, a in ((x0 + 15, y0 + 28, math.pi / 2), (x0 + 19.5, y0 + 52, -math.pi / 2), (x0 + 15, y0 + 84, math.pi / 2)): place.append(("trailer", x, y, .05, a, 1.0))
    for x in (x0 + 9, x1 - 9): b.boxes([[x, (y0 + y1) / 2, 5.2]], [[.9, y1 - y0 - 8, .1]], T["rack"], .01); q = np.arange(y0 + 6, y1 - 4, 9.6); b.boxes(np.c_[0 * q + x, q, 0 * q + 2.6], [[.22, .22, 5.2]], T["rack"], .012); [b.cyls([[x - .3 + k * .22, y0 + 5, 5.36]], [[x - .3 + k * .22, y1 - 5, 5.36]], .08, T["galvb" if k % 2 else "wsteel"], 10) for k in range(4)]
    for y in np.arange(y0 + 14, y1, 26): lamps += [(x0 + 9.3, y, 7.6, 1, 0, "flood"), (x1 - 9.3, y + 9, 7.6, -1, 0, "flood")]; b.boxes([[x0 + 9.3, y, 7.7], [x1 - 9.3, y + 9, 7.7]], [[.4, .5, .12]], T["ledrim"], .02); b.cyls([[x0 + 9.1, y, 5.2], [x1 - 9.1, y + 9, 5.2]], [[x0 + 9.1, y, 7.7], [x1 - 9.1, y + 9, 7.7]], .05, T["rack"], 8)


# ---------------------------------------------------------------------------------------- next phase, going up
SITE = dict(x=(-358, -190), y=(268, 402))
CRANES = [(-372, 300, 24, 62, 70, 82, 66), (-268, 254, 100, 65, 71, 80, 58), (-176, 352, 196, 58, 48, 84, 70), (-300, 414, -60, 54, 40, 83, 62)]     # x, y, heading, boom, jib, boom angle, jib angle


def construction(b, T, lamps):
    rng = np.random.default_rng(31); g = P.GRID; x0, y0 = -354.0, 272.0; nx, ny = 17, 13; Z = [0, 5.8, 13.0, 21.5, 30.0, 36.0]; WL = []
    b.quads([[(-392, 248, .02), (-166, 248, .02), (-166, 416, .02), (-392, 416, .02)]], T["mud"]); b.quads([[(x0 - 4, y0 - 4, .3), (x0 + nx * g + 4, y0 - 4, .3), (x0 + nx * g + 4, y0 + ny * g + 4, .3), (x0 - 4, y0 + ny * g + 4, .3)]], T["concrete"])
    X, Y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    H = np.clip(5.4 - (X * .22 + .10 * np.abs(Y - 6)) + rng.normal(0, .25, X.shape), 1.6, 5).round().astype(int)                   # how many levels stand at each column: high in the west, stepping down east
    P_ = lambda i, j, z: np.array([x0 + i * g, y0 + j * g, z])
    for l in range(5):
        z0, z1 = Z[l] + .3, Z[l + 1] + .3; k = H > l; c = np.c_[x0 + X[k] * g, y0 + Y[k] * g]; n = len(c)
        if l < 2: b.boxes(np.c_[c, np.full(n, (z0 + z1) / 2)], [[.95, .95, z1 - z0]], T["concrete"], .02)
        else: b.boxes(np.c_[c, np.full(n, (z0 + z1) / 2 + .6)], [[.62, .62, z1 - z0 + 1.2]], T["colw"], .02)
        full = k[:-1, :-1] & k[1:, :-1] & k[1:, 1:] & k[:-1, 1:]; mt = "concrete" if l < 2 else "oxide"
        for ax, kk in ((0, k[:-1] & k[1:]), (1, k[:, :-1] & k[:, 1:])):
            i, j = np.nonzero(kk); m = len(i); c = np.c_[x0 + i * g + (g / 2 if ax == 0 else 0), y0 + j * g + (g / 2 if ax == 1 else 0), np.full(m, z1 - .45)]; b.boxes(c, [[g, .42, .9] if ax == 0 else [.42, g, .9]], T[mt], .015)
            if l >= 2:                                                                                               # secondary beams
                for t in (1 / 3, 2 / 3):
                    f = full if True else None; i2, j2 = np.nonzero(full); m2 = len(i2); c = np.c_[x0 + (i2 + (t if ax == 1 else .5)) * g, y0 + (j2 + (t if ax == 0 else .5)) * g, np.full(m2, z1 - .3)]
                    if ax == 0: b.boxes(c, [[g, .24, .5]], T[mt], .01)
        i, j = np.nonzero(full & (rng.random(full.shape) < (.97 if l < 2 else .78 if l < 4 else .35))); m = len(i)
        if m: b.boxes(np.c_[x0 + (i + .5) * g, y0 + (j + .5) * g, np.full(m, z1 + .08)], [[g - .02, g - .02, .16]], T["concrete" if l < 2 else "mdeck"], 0)
        # strings of work lights under every floor
        for j in range(0, ny + 1):
            q = np.nonzero(k[:, j])[0]
            if len(q) < 3: continue
            xs = np.arange(x0 + q[0] * g + 1, x0 + q[-1] * g, 3.2); xs = xs[rng.random(len(xs)) < .82]; WL.append(np.c_[xs, np.full(len(xs), y0 + j * g + .5), np.full(len(xs), z1 - 1.15) - .18 * np.abs(np.sin(xs * 1.0))])
            for x in xs[::9]: lamps.append((x, y0 + j * g + .6, z1 - 1.3, 0, 0, "work"))
        # edge protection and netting on the open sides
        for jj in (0, ny):
            q = np.nonzero(k[:, jj])[0]
            if l and len(q) > 2: a, e = x0 + q[0] * g, x0 + q[-1] * g; [b.cyls([[a, y0 + jj * g, z0 + h]], [[e, y0 + jj * g, z0 + h]], .03, T["yellow"], 5) for h in (.6, 1.15)]
            if l in (1, 2) and len(q) > 2:
                for a in np.arange(q[0], q[-1], 2):
                    if rng.random() < .6: s = -1 if jj == 0 else 1; y = y0 + jj * g + s * .5; xx = np.linspace(x0 + a * g, x0 + min(a + 2, q[-1]) * g, 9); zz = np.linspace(z0, z1 - .4, 5); XX, ZZ = np.meshgrid(xx, zz); b.grid(XX, y + .18 * np.sin(XX * 1.7 + a) * (1 - .3 * np.sin(ZZ)), ZZ, T["net"])
    WL = np.concatenate(WL); sparkle("worklights", WL, .22 * rng.uniform(.6, 1.3, len(WL)), (1.0, .93, .80))
    # cores
    for i, j in ((2, 3), (2, 9), (9, 6)): c = P_(i + .5, j + .5, 0); b.boxes([[c[0], c[1], 19]], [[8.6, 8.6, 38]], T["concrete"], .05)
    # yard: cabins, stacked steel, containers, spoil under netting, hoarding
    for k in range(14):
        x = -388 + (k % 7) * 6.3; z = (k // 7) * 2.7; b.boxes([[x + 3, 251.5, 1.4 + z]], [[6.0, 2.5, 2.6]], T["cabin"], .04); b.quads([[(x + 1.2, 250.22, 1.1 + z), (x + 2.6, 250.22, 1.1 + z), (x + 2.6, 250.22, 2.2 + z), (x + 1.2, 250.22, 2.2 + z)]], T["room"], np.array([[(1.2 * (rng.random() < .6), .35)] * 4]))
    for k in range(26):
        x, y = rng.uniform(-386, -172), rng.choice([rng.uniform(256, 266), rng.uniform(402, 412)]); a = rng.choice([0, math.pi / 2]) + rng.normal(0, .05)
        if rng.random() < .55: [b.boxes([[x + d * .45 * math.sin(a), y + d * .45 * math.cos(a), .35 + .42 * (d % 2)]], [[rng.uniform(7, 11), .3, .4]], T["oxide"], .02, rotz=a) for d in range(5)]
        else: b.boxes([[x, y, 1.3]], [[6.1, 2.44, 2.6]], T[rng.choice(["blue", "cp_red", "cabin", "steelg"])], .03, rotz=a)
    L = [(-392, 248), (-166, 248), (-166, 416), (-392, 416), (-392, 248)]
    for p, q in zip(L[:-1], L[1:]): p, q = np.array(p, float), np.array(q, float); b.boxes([[*((p + q) / 2), 1.3]], [[np.linalg.norm(q - p), .08, 2.5]], T["cabin"], 0, rotz=math.atan2(*(q - p)[::-1]))
    beac = []
    for k, (x, y, hd, B, J, ab, aj) in enumerate(CRANES): beac += crawler(b, T, x, y, math.radians(hd), B, J, math.radians(ab), math.radians(aj), "craneB" if k % 2 else "craneA", lamps)
    sparkle("crane_beacons", np.array(beac), 7.0, (1.0, .035, .012), k=.00045)
    for x, y in ((-390, 330), (-250, 250), (-170, 280), (-170, 400), (-330, 414)):                                     # light towers
        b.cyls([[x, y, 0]], [[x, y, 14]], .12, T["rack"], 8); b.boxes([[x, y, 14.1]], [[1.8, .3, .7]], T["worklamp"], .03); lamps.append((x, y, 13.6, 0, 0, "tower"))


def crawler(b, T, x, y, h, B, J, ab, aj, mat, lamps):
    """Lattice-boom crawler crane with a luffing jib. Returns beacon positions."""
    d = np.array([math.cos(h), math.sin(h), 0]); s = np.array([-d[1], d[0], 0]); o = np.array([x, y, 0.0])
    for k in (-1, 1): b.boxes([o + s * 3.3 * k + [0, 0, .75]], [[10.2, 1.4, 1.5]], T["black"], .25, rotz=h)
    b.boxes([o + [0, 0, 1.3]], [[5.0, 5.4, .8]], T[mat], .08, rotz=h); b.boxes([o - d * 2.2 + [0, 0, 3.2]], [[9.6, 3.5, 2.8]], T[mat], .12, rotz=h); b.boxes([o + d * 3.4 + s * 2.4 + [0, 0, 3.0]], [[2.2, 1.4, 2.4]], T["cabin"], .08, rotz=h); b.boxes([o - d * 7.6 + [0, 0, 3.4]], [[2.4, 6.2, 3.6]], T["dgrey"], .1, rotz=h)
    r0 = o + d * 2.6 + [0, 0, 2.6]; u = d * math.cos(ab) + [0, 0, math.sin(ab)]; top = r0 + u * B; v = d * math.cos(aj) + [0, 0, math.sin(aj)]; tip = top + v * J
    truss(b, T, r0, top, 2.7, 2.7, int(B / 3.4), .23, mat, 7.0); truss(b, T, top, tip, 2.2, 2.0, int(J / 3.0), .18, mat, 6.0)
    st = top - d * 9.0 + [0, 0, 6.5]; truss(b, T, top, st, 1.4, .9, 4, .12, mat); am = o - d * 5.5 + [0, 0, 13.5]; truss(b, T, r0 - d * 3, am, 1.4, .9, 5, .13, mat)
    for a_, c_ in ((am, st), (st, tip), (am, o - d * 7.6 + [0, 0, 5]), (am, top)): b.cyls([a_ + s * .5, a_ - s * .5], [c_ + s * .4, c_ - s * .4], .055, T["dgrey"], 5)
    hz = tip[2] * .42; b.cyls([tip + s * .15, tip - s * .15], [np.r_[tip[:2], hz] + s * .15, np.r_[tip[:2], hz] - s * .15], .03, T["black"], 5); b.boxes([np.r_[tip[:2], hz - .8]], [[.7, .5, 1.7]], T["yellow"], .06)
    lamps.append((*(o + d * 9.0 + [0, 0, 1.2]), 0, 0, "crane"))                                      # one floodlight at the foot shines up the lattice, no lamps on the boom itself
    b.boxes([np.r_[tip[:2], hz - 3.4]], [[.10, .10, 3.6]], T["dgrey"], 0); b.boxes([np.r_[tip[:2], hz - 5.4]], [[6.4, .5, .6]], T["oxide"], .02, rotz=h + .5)                                                          # a beam on the hook
    return [tip + [0, 0, .5], r0 + u * B * .52 - d * 1.4]


# ---------------------------------------------------------------------------------------------- pylons and wires
def pylons(b, T):
    lean(b)
    pts = [(-1500, 250), (-1180, 345), (-850, 440), (-560, 700), (-470, 1010), (-560, 1340), (-820, 1660), (-1180, 1980)]; H = 46.0; beac = []; arms = [(26, 8.5), (33, 7.0), (40, 5.5)]; prev = None
    for k, (x, y) in enumerate(pts):
        a = np.array(pts[min(k + 1, len(pts) - 1)], float) - np.array(pts[max(k - 1, 0)], float); h = math.atan2(a[1], a[0]); s = np.array([-math.sin(h), math.cos(h), 0]); o = np.array([x, y, 0.0])
        for (z0, z1, w0, w1, n) in ((0, 24, 8.0, 2.6, 6), (24, H, 2.6, 1.2, 8)): truss(b, T, o + [0, 0, z0], o + [0, 0, z1], w0, w1, n, .10, "rack")
        tips = []
        for z, w in arms:
            for q in (-1, 1): e = o + s * q * w + [0, 0, z]; truss(b, T, o + s * q * 1.0 + [0, 0, z], e, 1.1, .3, 4, .05, "rack"); b.cyls([e], [e - [0, 0, 2.4]], .10, T["dgrey"], 6); tips.append(e - [0, 0, 2.4])
        beac.append(o + [0, 0, H + .5]); tips.append(o + [0, 0, H])
        if prev is not None:
            for p, q in zip(prev, tips): t = np.linspace(0, 1, 15)[:, None]; c = p + (q - p) * t; c[:, 2] -= 4 * 9.0 * (t[:, 0] * (1 - t[:, 0])); b.tube(c, .045, T["black"], 4)
        prev = tips
    sparkle("pylon_beacons", np.array(beac), 9.0, (1.0, .035, .012), k=.00045)


# ---------------------------------------------------------------------------------------------- farmland
def fields(T, blocked):
    """West of the campus: cane, vegetables, netting houses and fish ponds that hold the sky. blocked(x, y) -> True where nothing may lie."""
    rng = np.random.default_rng(14); b = Build(); trees, houses, lamps = [], [], []; rowdir = []
    occ = np.zeros((880, 660), bool)                                                                     # 9 m raster of what is under crops or water, so no copse grows in a pond
    for bx in np.r_[np.arange(-5200, -860, 262.0), np.arange(610, 2200, 262.0)]:
        for by in np.arange(-700, 4600, 214.0):
            a = .10 * math.sin(bx * .0011) + .05 * math.sin(by * .0017) + rng.normal(0, .02); ca, sa = math.cos(a), math.sin(a); W, H = 262 - 9, 214 - 9; mode = rng.random(); near = math.hypot(bx + 1200, by - 900) < 1500
            nx, ny = (int(rng.integers(2, 4)), int(rng.integers(2, 5))) if mode < .62 else (int(rng.integers(3, 6)), int(rng.integers(2, 4)))
            xs = np.sort(np.r_[0, 1, np.clip(np.linspace(0, 1, nx + 1)[1:-1] + rng.normal(0, .04, nx - 1), .1, .9)]); ys = np.sort(np.r_[0, 1, np.clip(np.linspace(0, 1, ny + 1)[1:-1] + rng.normal(0, .04, ny - 1), .1, .9)])
            for i in range(nx):
                for j in range(ny):
                    u0, u1, v0, v1 = xs[i] * W + 1.6, xs[i + 1] * W - 1.6, ys[j] * H + 1.6, ys[j + 1] * H - 1.6; R = lambda u, v: (bx + u * ca - v * sa, by + u * sa + v * ca); q = [R(u0, v0), R(u1, v0), R(u1, v1), R(u0, v1)]; c = R((u0 + u1) / 2, (v0 + v1) / 2)
                    if any(blocked(*p) for p in q + [c]): continue
                    uu, vv = np.meshgrid(np.arange(u0, u1 + 1, 6.0), np.arange(v0, v1 + 1, 6.0)); px, py = R(uu.ravel(), vv.ravel()); i_, j_ = ((px + 5480) / 9).astype(int), ((py + 960) / 9).astype(int); w_ = (i_ >= 0) & (i_ < 880) & (j_ >= 0) & (j_ < 660); occ[i_[w_], j_[w_]] = True
                    if (mode < .40 or (mode < .8 and rng.random() < .25)) and (bx < 0 or rng.random() < .35): kind = "fishpond"
                    else: kind = rng.choice(["cane", "rows", "fallow", "tilled", "netting", "ground"], p=[.32, .24, .15, .09, .08, .12])
                    if kind == "fishpond":                                            # bank, then water a little lower
                        k = 2.2; w = [R(u0 + k, v0 + k), R(u1 - k, v0 + k), R(u1 - k, v1 - k), R(u0 + k, v1 - k)]
                        for m in range(4): n = (m + 1) % 4; b.quads([[(*q[m], .7), (*q[n], .7), (*w[n], .12), (*w[m], .12)]], T["bank"])
                        b.quads([[(*p, .13) for p in w]], T["fishpond"])
                        if near and rng.random() < .5: houses.append((*R(u0 + 6, v0 - .5), a))
                    elif kind == "cane": b.box(0, 0, 0, 0, 0, 0, T["cane"], 0) if False else b.quads([[(*p, 2.2) for p in q]] + [[(*q[m], .0), (*q[(m + 1) % 4], .0), (*q[(m + 1) % 4], 2.2), (*q[m], 2.2)] for m in range(4)], T["cane"])
                    elif kind == "netting":
                        b.quads([[(*p, .05) for p in q]], T["tilled"]); mid = u0 + (u1 - u0) * rng.uniform(.4, .6); runs = [(u0 + 3, mid - 2.5), (mid + 2.5, u1 - 3)] if u1 - u0 > 80 else [(u0 + 3, u1 - 3)]
                        for t, (e0, e1) in [(t, e) for t in np.arange(v0 + 4.5, v1 - 3.5, 8.9) for e in runs if rng.random() > .07]:
                            p0, p1 = R(e0 + rng.uniform(0, 2), t), R(e1 - rng.uniform(0, 2), t); th = np.linspace(0, math.pi, 9); n_ = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]]); n_ = n_ / np.linalg.norm(n_); pr = lambda p: np.c_[p[0] + n_[0] * 3.2 * np.cos(th), p[1] + n_[1] * 3.2 * np.cos(th), 3.0 * np.sin(th)]; A, B_ = pr(p0), pr(p1); b.quads(np.stack([A[1:], A[:-1], B_[:-1], B_[1:]], 1), T["netting" if rng.random() < .68 else "netting2"])
                    elif kind != "ground": b.quads([[(*p, .22) for p in q]], T[kind])
            # hedgerows and trees on the tracks
            for _ in range(int(rng.integers(5, 26))):
                if rng.random() < .6: p = (rng.uniform(0, W + 9), -4.5 + rng.normal(0, 1))
                else: p = (-4.5 + rng.normal(0, 1), rng.uniform(0, H + 9))
                w = (bx + p[0] * ca - p[1] * sa, by + p[0] * sa + p[1] * ca)
                if not blocked(*w): trees.append(w)
            if rng.random() < .34: w = (bx - 4 + rng.uniform(0, W), by - 4); lamps.append((*w, 7.5)) if not blocked(*w) else None
    b.object("fields")
    # small red-roofed village and pump sheds
    v = Build(); src_n = 0
    for (cx, cy, n) in ((-1500, 1010, 46), (-1130, 60, 26), (-2300, 640, 60), (-1900, 1850, 70)):
        for _ in range(n):
            x, y = cx + rng.normal(0, 70), cy + rng.normal(0, 48)
            if blocked(x, y): continue
            houses.append((x, y, rng.choice([0, math.pi / 2]) + rng.normal(0, .08)))
            if rng.random() < .5: lamps.append((x + 6, y + 4, 5.5))
            if rng.random() < .8: trees.append((x + rng.normal(0, 9), y + rng.normal(0, 9)))
    for x, y, a in houses:
        w, d, h = rng.uniform(4, 8), rng.uniform(4, 6), rng.uniform(2.8, 6.8); ca, sa = math.cos(a), math.sin(a); R = lambda u, t, z: (x + u * ca - t * sa, y + u * sa + t * ca, z); hr = h + d * .42
        c = [R(-w, -d, 0), R(w, -d, 0), R(w, d, 0), R(-w, d, 0)]; t = [R(-w, -d, h), R(w, -d, h), R(w, d, h), R(-w, d, h)]
        v.quads([[c[i], c[(i + 1) % 4], t[(i + 1) % 4], t[i]] for i in range(4)], T["concrete"]); v.quads([[R(-w - .4, -d - .5, h - .1), R(w + .4, -d - .5, h - .1), R(w + .4, 0, hr), R(-w - .4, 0, hr)], [R(-w - .4, 0, hr), R(w + .4, 0, hr), R(w + .4, d + .5, h - .1), R(-w - .4, d + .5, h - .1)]], T["redroof" if rng.random() < .55 else "netting"])
        if rng.random() < .5: u = rng.uniform(-w * .6, w * .4); v.quads([[R(u, -d - .03, 1.0), R(u + 1.4, -d - .03, 1.0), R(u + 1.4, -d - .03, 2.2), R(u, -d - .03, 2.2)]], T["room"], np.array([[(1.3, .8)] * 4]))
    v.object("village")
    def taken(x, y):
        i, j = ((np.asarray(x) + 5480) / 9).astype(int), ((np.asarray(y) + 960) / 9).astype(int); k = (i >= 0) & (i < 880) & (j >= 0) & (j < 660); out = np.zeros(len(i), bool); out[k] = occ[i[k], j[k]]; return out
    return np.array(trees), np.array(lamps), taken


def gasworks(b, T):
    """Air-separation plant to the north: tall box towers and flat tanks painted with sky and grass."""
    m, g, done = material("mural"); x, y, z = g.xyz(g.pos()); t = g.div(z, 66.0); n = g.noise(g.vec(g.mul(x, .06), g.mul(y, .06), g.mul(z, .10)), 1.0, 5, .6)
    c = g.ramp(t, [(0, (.30, .32, .32)), (.35, (.50, .53, .55)), (.7, (.40, .45, .50)), (1, (.30, .36, .43))]); c = g.mix(g.mul(g.remap(n, .52, .68, 0, .9, True), g.gt(t, .22)), c, (.66, .70, .72)); T["mural"] = done(g.principled(c, .5))
    beac, glow = [], []
    for k, (x, y, w, h) in enumerate(((560, 1180, 11, 66), (584, 1184, 10, 60), (607, 1180, 11, 70), (634, 1186, 9, 58), (655, 1182, 10, 64))):
        b.box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, 0, h, T["mural"], .1); handrail(b, T, [(x - w / 2, y - w / 2, h), (x + w / 2, y - w / 2, h), (x + w / 2, y + w / 2, h), (x - w / 2, y + w / 2, h), (x - w / 2, y - w / 2, h)]); beac.append((x, y, h + 1.2)); b.boxes([[x + 9, y, 9]], [[7, 9, 18]], T["ctwall"], .05)
        zz = np.arange(9.0 + k % 3, h - 5, 10.5); f = y - w / 2; m_ = len(zz); full = np.arange(m_) % 3 == 1                       # access platforms, stair flights, pipework down the south face
        b.boxes(np.c_[np.full(m_, x), np.full(m_, f - .9), zz], np.c_[np.where(full, w + 2.4, w * .55), np.full(m_, 1.8), np.full(m_, .22)], T["rack"], .02); b.boxes(np.c_[np.full(m_, x), np.full(m_, f - 1.75), zz + .75], np.c_[np.where(full, w + 2.4, w * .55), np.full(m_, .08), np.full(m_, 1.2)], T["rack"], .01)
        for a, c in zip(np.r_[0, zz[:-1]], zz): sd = 1 if int(a) % 2 else -1; b.cyls([[x - sd * w * .22, f - 1.0, a], [x - sd * w * .22, f - 1.6, a]], [[x + sd * w * .22, f - 1.0, c], [x + sd * w * .22, f - 1.6, c]], .10, T["rack"], 5)
        for o, r, q_, mt in ((.40, .42, .93, "galv"), (.30, .26, .74, "wsteel"), (-.42, .34, .86, "galv"), (-.33, .20, .55, "cyanpipe")): b.tube([(x + o * w, f - .7, 0), (x + o * w, f - .7, h * q_), (x + o * w, f + .5, h * q_)], r, T[mt], 10, .8)
        b.boxes([[x, f - .03, z_] for z_ in np.arange(6, h, 6.6)], [[w - .1, .06, .16]] * len(np.arange(6, h, 6.6)), T["rack"], .005); glow += [(x + rng_ * w * .3, f - 1.9, z_ + 2.1) for z_, rng_ in zip(zz[::2], (1, -1, 1, -1, 1))]
    b.boxes([[606, 1168, 6.0]], [[112, 3.2, .5]], T["rack"], .03); [b.cyls([[551, 1168 + o, 6.6]], [[662, 1168 + o, 6.6]], r, T[mt], 10) for o, r, mt in ((-1.1, .36, "galv"), (-.2, .30, "wsteel"), (.6, .22, "cyanpipe"), (1.2, .30, "galv"))]
    q = np.arange(552, 662, 9.6); b.boxes(np.c_[q, 0 * q + 1168, 0 * q + 3.0], [[.4, 2.6, 6.0]], T["rack"], .02); glow += [(v, 1165.8, 7.8) for v in q[::2]]; sparkle("gas_lamps", np.array(glow), 3.0, (1.0, .86, .66))
    b.boxes([[532, 1176, 5.0], [682, 1160, 4.2]], [[22, 14, 10.0], [30, 12, 8.4]], T["ctwall"], .06); b.boxes([[532, 1176, 10.4], [682, 1160, 8.8]], [[14, 8, 1.4], [12, 6, 1.2]], T["wsteel"], .05)
    for x, y, r, h in ((500, 1196, 17, 24), (690, 1190, 14, 20)):
        b.lathe([(r, 0), (r, h), (r * .7, h + 2.6), (0, h + 3.8)], T["mural"], 48, center=(x, y, 0)); t_ = np.linspace(math.pi * 1.15, math.pi * 1.85, 14); b.tube(np.c_[x + (r + .7) * np.cos(t_), y + (r + .7) * np.sin(t_), np.linspace(.5, h, 14)], .16, T["rack"], 6); b.lathe([(r + .12, h - .3), (r + .12, h + .2), (r - .1, h + .2)], T["rack"], 48, center=(x, y, 0))
    sparkle("gas_beacons", np.array(beac), 14.0, (1.0, .035, .012), k=.00045)


# -------------------------------------------------------------------------------------- lots, gate, pipe bridges
def pv_canopy(b, T, x0, x1, y, w=9.8, z0=3.1, tilt=7.5, posts=9.6):
    """Mono-pitch solar roof over parked cars. One long row along x."""
    t = math.radians(tilt); dy, dz = w * math.cos(t), w * math.sin(t); n = int((x1 - x0) / 19.2)
    for k in range(n):
        a, e = x0 + (x1 - x0) * k / n + .12, x0 + (x1 - x0) * (k + 1) / n - .12
        b.quads([[(a, y, z0), (e, y, z0), (e, y + dy, z0 + dz), (a, y + dy, z0 + dz)]], T["pv"], np.array([[(0, 0), (e - a, 0), (e - a, w), (0, w)]])); b.quads([[(a, y + dy, z0 + dz - .06), (e, y + dy, z0 + dz - .06), (e, y, z0 - .06), (a, y, z0 - .06)]], T["wsteel"])
        b.boxes([[(a + e) / 2, y, z0 - .05], [(a + e) / 2, y + dy, z0 + dz - .05]], [[e - a, .12, .22]], T["wsteel"], .01)
    s = np.arange(x0 + 2, x1, posts); m = len(s); zc = z0 + dz * .5
    b.boxes(np.c_[s, np.full(m, y + dy / 2), np.full(m, zc / 2 - .2)], [[.24, .24, zc - .4]], T["wsteel"], .015); b.boxes(np.c_[s, np.full(m, y + dy / 2), np.full(m, zc - .24)], np.array([[.18, w * .94, .26]]), T["wsteel"], .012, rot=_rx(t)); b.boxes(np.c_[s, np.full(m, y + dy / 2), np.full(m, .3)], [[.5, .5, .6]], T["yellow"], .04)
    q = np.arange(x0 + 4, x1 - 2, 9.6); b.boxes(np.c_[q, np.full(len(q), y + dy * .5), np.full(len(q), zc - .44)], [[1.5, .16, .06]], T["led"], .01)


def _rx(t):
    c, s = math.cos(t), math.sin(t); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def lots(b, T, lamps):
    """Solar car park north of the cooling plant, solar field across the boulevard, gate wing, docks."""
    q = lambda x0, x1, y0, y1, z, m: b.quads([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]], T[m])
    q(-114, -32, 339, 408, .035, "asphalt2")
    for k in range(4):                                                                             # 9.7 m of roof, 6.5 m of open driving lane
        y = 342.5 + k * 16.2; pv_canopy(b, T, -111, -35, y); s = np.arange(-110, -36, 2.6)
        for yy in (y + .2, y + 5.2): b.quads(np.stack([np.c_[s, 0 * s + yy, 0 * s + .045], np.c_[s + .1, 0 * s + yy, 0 * s + .045], np.c_[s + .1, 0 * s + yy + 4.6, 0 * s + .045], np.c_[s, 0 * s + yy + 4.6, 0 * s + .045]], 1), T["pw"])
        for x in (-99, -83, -67, -51): lamps.append((x, y + 9.9, 3.9, 0, 1, "wall"))
    q(-334, -186, 130, 242, .03, "soil")
    from .exterior_bld import pv_row
    # tables of twelve modules, no two at quite the same angle; gravel lanes split the field into blocks
    rf = np.random.default_rng(77)
    q(-336, -184, 157.2, 162.0, .045, "gravel"); q(-336, -184, 187.4, 192.2, .045, "gravel"); q(-336, -184, 217.6, 222.4, .045, "gravel"); q(-272.6, -266.4, 130, 242, .048, "gravel"); q(-232.2, -227.6, 130, 242, .048, "gravel")
    for blk in range(4):
        for k in range(4 if blk < 3 else 3):
            y = 133.6 + blk * 30.2 + k * 5.9
            for x0, x1 in ((-331.0 + (blk % 2) * 6.2, -273.0), (-266.0, -232.6), (-227.2, -190.0 - (k % 2) * 6.2)):
                m = int((x1 - x0) / 12.4)
                for i in range(m):
                    if rf.random() > .03: pv_row(b, T, x0 + i * 12.4 + .2, x0 + (i + 1) * 12.4 - .2, y + rf.normal(0, .03), .03 + rf.normal(0, .05), 3.4, 13 + rf.normal(0, 1.1), .8)
    for x, y in ((-269.5, 172.0), (-269.5, 203.0), (-229.9, 146.0), (-229.9, 230.0)): b.boxes([[x, y, 1.45]], [[2.5, 6.0, 2.7]], T["wsteel"], .05); b.boxes([[x + 1.28, y - 1.4, 1.35]], [[.06, 1.1, 2.1]], T["grey"], .01); b.boxes([[x, y, 2.9]], [[1.6, 4.0, .22]], T["rack"], .03); lamps.append((x + 1.5, y - 1.4, 2.7, 1, 0, "wall"))
    for p0, p1 in (((-336, 128), (-184, 128)), ((-184, 128), (-184, 244)), ((-184, 244), (-336, 244)), ((-336, 244), (-336, 128))):              # fence
        p0, p1 = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(p1 - p0); n = int(L / 3); c = p0 + (p1 - p0) * np.linspace(0, 1, n + 1)[:, None]; b.cyls(np.c_[c, 0 * c[:, 0]], np.c_[c, 0 * c[:, 0] + 2.2], .035, T["rack"], 5); [b.cyls([[*p0, z]], [[*p1, z]], .02, T["rack"], 4) for z in (.3, 1.2, 2.15)]
    from . import exterior_detail as detail
    detail.gate(b, T, lamps); detail.parking(b, T)
    # pipe bridges from the plants to the fabs
    for x0, x1, y, z in ((-36, -14, 228, 15.0), (-36, -14, 318, 15.0), (236, 300, 324, 14.0), (464, 500, 300, 12.0)):
        for s in (-1.7, 1.7):
            for zz in (0, 3.0): b.cyls([[x0, y + s, z + zz]], [[x1, y + s, z + zz]], .13, T["rack"], 6)
            k = np.linspace(x0, x1, max(2, int((x1 - x0) / 3.6)) + 1); b.cyls(np.c_[k, 0 * k + y + s, 0 * k + z], np.c_[k, 0 * k + y + s, 0 * k + z + 3], .08, T["rack"], 6); b.cyls(np.c_[k[:-1], 0 * k[1:] + y + s, 0 * k[1:] + z], np.c_[k[1:], 0 * k[1:] + y + s, 0 * k[1:] + z + 3], .06, T["rack"], 6)
        for j, (dy, dz, r, mt) in enumerate(((-1.0, .5, .42, "cyanpipe"), (.1, .5, .42, "cyanpipe"), (1.05, .4, .28, "wsteel"), (-1.1, 1.8, .22, "galvb"), (-.5, 1.75, .16, "red"), (.1, 1.8, .22, "wsteel"), (.8, 1.8, .30, "galvb"))): b.cyls([[x0 - .5, y + dy, z + dz]], [[x1 + .5, y + dy, z + dz]], r, T[mt], 14)
        if x1 - x0 > 30:
            for x in np.arange(x0 + 12, x1 - 6, 16): b.boxes([[x, y - 1.7, z / 2], [x, y + 1.7, z / 2]], [[.35, .35, z]], T["rack"], .02); b.boxes([[x, y, z - .3]], [[.4, 4.4, .4]], T["rack"], .02)
    # container and truck yards along the service roads
    rng = np.random.default_rng(21); out = []
    for k, (x0, x1, y0, y1) in enumerate(P.YARDS):
        near = 146 < x0 < 160; q(x0 - .4, x1 + .4, y0 - .8, y1 + .8, .092, "concrete" if near else "gravel")
        if near: [b.box(x0 - .55, x1 + .55, yy - .08, yy + .08, 0, .17, T["kerb"], .02) for yy in (y0 - .9, y1 + .9)]; [q(xx, xx + .12, y0, y1, .098, "py") for xx in (x0 + .5, x1 - .62)]
        for lane in range(2 if x1 - x0 > 12 else 1):
            x_ = x0 + (lane + .5) * (x1 - x0) / (2 if x1 - x0 > 12 else 1); y = y0 + 1.0 + rng.uniform(0, 5)
            while True:
                kind = rng.choice(["c20", "c40", "trailer", "gen"], p=[.34, .22, .24, .20]); L_ = dict(c20=6.06, c40=12.2, trailer=15.5, gen=5.4)[kind]
                if y + L_ > y1: break
                x, yc = x_ + rng.normal(0, .15), y + L_ / 2
                if kind[0] == "c":
                    m = T[rng.choice(["blue", "cp_red", "cabin", "steelg", "tank"])]; b.boxes([[x, yc, 1.42]], [[2.44, L_, 2.6]], m, .03); r = np.arange(yc - L_ / 2 + .2, yc + L_ / 2 - .1, .28)
                    b.boxes([[x + s_ * 1.225, v, 1.42] for v in r for s_ in (-1, 1)], [[.04, .12, 2.3]] * (2 * len(r)), m, .008)
                    if kind == "c20" and rng.random() < .3: b.boxes([[x + .1, yc + .05, 4.04]], [[2.44, L_, 2.6]], T[rng.choice(["blue", "steelg", "tank"])], .03)
                elif kind == "trailer": out.append(("trailer", x, yc, .095, math.pi / 2 * rng.choice([-1, 1]), 1.0))
                else: b.boxes([[x, yc, 1.3]], [[2.6, 5.4, 2.3]], T["wsteel"], .05); b.boxes([[x, yc, 2.6]], [[1.8, 3.8, .3]], T["rack"], .04); b.cyls([[x, yc - 1.6, 2.5]], [[x, yc - 1.6, 4.3]], .16, T["galvb"], 12)
                y += L_ + rng.choice([.5, 2.2, 6.0, 13.0], p=[.3, .35, .2, .15])
    return out
