"""Plenum: the way in. A hoisting shaft through three floors, seen from above while we fall through it. The roof shot ends in this shaft, too.

Self-contained, so that it can be copied: M = materials(M); build(M); lamps(). Same axes and metres as plenum_move: z = 0 is the ceiling of the cleanroom.
From above: curb, insulation, raw slab, ribs of the metal deck, and the same again twice further down, with a lining of ribbed sheet between them.
"""
import math
import numpy as np
import bpy
from fab.geo import Build, instances
from shots import plenum_mats as pm
from shots import plenum_ffu as pf
from shots import plenum_steel as ps
from shots.plenum_move import Z_DECK, Z_SLAB

HOLE = (-1.80, -.50, -22.02, -21.18)          # clear opening x0 x1 y0 y1, 1.30 x 0.84 m
CX, CY = (HOLE[0] + HOLE[1]) / 2, (HOLE[2] + HOLE[3]) / 2
FLOORS = ((Z_DECK, .30), (16.08, .30), (17.86, .34))                             # underside of each floor, thickness of deck and slab
WOOL = .19                                    # insulation on top of each slab
DAY, WARM = (.56, .77, 1.0), (1.0, .905, .770)


def materials(M):
    M["shaft"] = pm.painted("shaft", (.34, .355, .365), rough=.40, bump=.0005, tone=.10)
    M["raw"] = raw_concrete()
    M["wool"] = wool()
    M["foil"] = pm.sheet_metal("foil", (.66, .67, .68), rough=.24, spangle=0, wave=.004, wave_scale=14, tone=.10)
    M["ribs"] = pm.sheet_metal("ribs", (.50, .515, .53), rough=.38, spangle=.012, tilt=.05, wave=.0010, tone=.12)
    M["primer"] = pm.painted("primer", (.17, .050, .032), rough=.55, bump=.0006, tone=.16)
    M["letters"] = pm.stencil_mat(bpy.data.images["stencils_v1.png"], "letters", (.045, .048, .052), .22)
    M["plate"] = pm.painted("plate", (.60, .60, .57), rough=.42, bump=0, tone=.10)
    return M


def raw_concrete():
    """Sawn and broken slab edge: grey matrix, pale stones, dark pores, rust stains."""
    m, nt, b = pm._new("raw"); n = pm.NT(nt)
    P = n.node("ShaderNodeNewGeometry").outputs["Position"]
    v = n.N.new("ShaderNodeTexVoronoi"); v.inputs["Scale"].default_value = 52; n.K.new(P, v.inputs["Vector"])
    s = n.node("ShaderNodeSeparateColor"); n.K.new(v.outputs["Color"], s.inputs[0])
    stone = n.math("MULTIPLY", n.rng(v.outputs["Distance"], .55, .35, 0, 1), n.rng(s.outputs[0], .45, .60, 0, 1))
    base = n.rng(n.noise(P, 7.0, 6, .65), .3, .7, .72, 1.18); pore = n.rng(n.noise(P, 90, 2, .5), .66, .72, 1.0, .35)
    k = n.math("MULTIPLY", n.math("MULTIPLY", base, pore), n.math("ADD", 1.0, n.math("MULTIPLY", stone, n.rng(s.outputs[1], 0, 1, -.25, .55))))
    c = n.vmath("SCALE", (.36, .345, .32), scale=k)
    n.put(b.inputs["Base Color"], n.mix(n.rng(n.noise(P, 3.1, 4, .7), .62, .78, 0, .6), c, (.16, .075, .035, 1)))
    b.inputs["Roughness"].default_value = .92
    bp = n.node("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = .006
    n.K.new(n.math("ADD", n.noise(P, 34, 5, .6), n.math("MULTIPLY", stone, .25)), bp.inputs["Height"]); n.K.new(bp.outputs[0], b.inputs["Normal"])
    m["clay"] = (.34, .33, .31)
    return m


def wool():
    """Cut edge of a mineral wool board: lying fibres, ochre."""
    m, nt, b = pm._new("wool"); n = pm.NT(nt)
    P = n.node("ShaderNodeNewGeometry").outputs["Position"]
    q = n.noise(n.vmath("MULTIPLY", P, (14, 14, 150)), 1.0, 5, .7); w = n.noise(P, 5.0, 4, .6)
    k = n.math("MULTIPLY", n.rng(q, .3, .7, .45, 1.35), n.rng(w, .3, .7, .75, 1.2))
    n.put(b.inputs["Base Color"], n.vmath("SCALE", (.50, .36, .13), scale=k)); b.inputs["Roughness"].default_value = 1.0; b.inputs["Specular IOR Level"].default_value = .1
    bp = n.node("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = .008
    n.K.new(q, bp.inputs["Height"]); n.K.new(bp.outputs[0], b.inputs["Normal"])
    m["clay"] = (.50, .36, .13)
    return m


def frame(b, z0, z1, inner, outer, mat, ch=.0):
    """Four boxes round the hole; inner and outer: distance of their faces from the clear opening."""
    x0, x1, y0, y1 = HOLE
    X0, X1, Y0, Y1 = x0 - inner, x1 + inner, y0 - inner, y1 + inner; o = outer - inner
    for q in ((X0 - o, X0, Y0 - o, Y1 + o), (X1, X1 + o, Y0 - o, Y1 + o), (X0, X1, Y0 - o, Y0), (X0, X1, Y1, Y1 + o)):
        b.box(*q, z0, z1, mat, ch)


def ribbed(b, z0, z1, mat, near=.028, far=.056, pitch=.130):
    """Lining of trapezoidal sheet, ribs upright: from above they run together in the depth."""
    x0, x1, y0, y1 = HOLE
    def line(L):
        k = max(1, int(round(L / pitch))); p = L / k; t = np.arange(k)[:, None] * p + np.array([0, .16, .34, .66, .84]) * p
        return np.r_[t.ravel(), L], np.r_[np.tile([far, far, near, near, far], k), far]
    for (a, c, out) in (((x0, y0), (x0, y1), (-1, 0)), ((x1, y1), (x1, y0), (1, 0)), ((x1, y0), (x0, y0), (0, -1)), ((x0, y1), (x1, y1), (0, 1))):
        a, c, out = (np.array(v, float) for v in (a, c, out)); d = c - a; L = np.hypot(*d); d /= L
        a, L = a - d * far, L + 2 * far                                          # meet in the corners
        t, o = line(L); P = a + t[:, None] * d + o[:, None] * out
        q = np.stack([np.c_[P[:-1], np.full(len(P) - 1, z0)], np.c_[P[1:], np.full(len(P) - 1, z0)], np.c_[P[1:], np.full(len(P) - 1, z1)], np.c_[P[:-1], np.full(len(P) - 1, z1)]], 1)
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        b.quads(q if (n[:, :2] @ -out).sum() > 0 else q[:, ::-1], mat)


def build(M):
    x0, x1, y0, y1 = HOLE
    b, B = Build(), ps.Bolts()
    # ---- three floors
    for z, t in FLOORS:
        frame(b, z + .075, z + t, 0, .45, M["raw"], .007)                         # slab, standing proud of the lining: its upper edge catches the daylight
        frame(b, z, z + .003, .012, .45, M["ribs"], 0)                            # metal deck below it: troughs filled with concrete
        for x in np.arange(x0 - .30, x1 + .30, .260):
            for s, y in ((-1, y0), (1, y1)):
                b.boxes([[x + .13, y + s * .22, z + .039]], [[.150, .44, .073]], M["ribs"], .004)
        for s, x in ((-1, x0), (1, x1)):
            b.boxes([[x + s * .22, CY, z + .039]], [[.44, y1 - y0 + .1, .073]], M["ribs"], .004)
        frame(b, z + t, z + t + WOOL, .060, .45, M["wool"], .004)
        frame(b, z + t + WOOL, z + t + WOOL + .012, .030, .45, M["foil"], .002)
        for y in np.linspace(y0 + .12, y1 - .12, 3):                              # cut ends of the reinforcement
            for s, x in ((1, x0), (-1, x1)):
                b.cyls([[x - s * .01, y, z + t - .085]], [[x + s * .016, y + .004, z + t - .087]], .0062, M["primer"], segs=8)
    # ---- lining between them, held by angles that are bolted through
    tops = [z + t + WOOL + .012 for z, t in FLOORS]; ends = [FLOORS[1][0], FLOORS[2][0], Z_SLAB]
    for a, c in zip(tops, ends):
        ribbed(b, a, c, M["ribs"])
        for z in ((a + c) / 2 + .10, c - .035):
            w, g = .058, .007
            frame(b, z - g, z, -.004, .030, M["shaft"], .0012); frame(b, z - w, z - g, .023, .030, M["shaft"], .0008)
            for q in np.linspace(y0 + .07, y1 - .07, 5):
                B.add([[x0 - .012, q, z], [x1 + .012, q, z]], [0, 0, 1], .46)
            for q in np.linspace(x0 + .13, x1 - .13, 8):
                B.add([[q, y0 - .012, z], [q, y1 + .012, z]], [0, 0, 1], .46)
    # ---- ladder on the right
    lx = x1 - .150
    for s in (-1, 1):
        b.boxes([[lx, CY + s * .205, (Z_DECK + Z_SLAB) / 2 + .18]], [[.052, .011, Z_SLAB - Z_DECK - .30]], M["shaft"], .002)
        for z in [f + d for f, t in FLOORS for d in (t - .06,)] + [a + .62 for a in tops[:2]]:
            b.boxes([[(lx + x1 + .03) / 2, CY + s * .205, z]], [[x1 - lx + .03, .008, .055]], M["shaft"], .001)
    z = np.arange(Z_DECK + .42, Z_SLAB, .28); n = len(z)
    b.cyls(np.c_[np.full(n, lx), np.full(n, CY - .20), z], np.c_[np.full(n, lx), np.full(n, CY + .20), z], .0150, M["zinc"], segs=14)
    # ---- a sign on the left, conduit and a box with a label at the back
    for z in ((tops[0] + ends[0]) / 2 - .02, (tops[1] + ends[1]) / 2 - .02):
        b.boxes([[x0 - .020, CY, z]], [[.004, .30, .92]], M["plate"], .001)
        ps.stencil(b, M, "SWL 2.0 t", [x0 - .0172, CY, z], [0, 0, -1.0], [0, 1.0, 0], .215, mat="letters")
    b.cyls([[x0 + .16, y1 - .018, Z_DECK + .02]], [[x0 + .16, y1 - .018, Z_SLAB]], .0125, M["zinc"], segs=12)
    b.boxes([[CX + .20, y1 - .010, 15.52]], [[.24, .070, .30]], M["white"], .006)
    pf.wall_decal(b, M["_rect"]["warn"], [CX + .20, y1 - .0462, 15.55], [1, 0, 0], [0, 0, 1], .20, .10, M["sticker"])
    b.object("shaft")
    p, nn, s = B.arrays()
    instances("shaft_bolts", ps.bolt(M).object("bolt_s"), p, rot=ps.euler_to(nn), scale=s)
    b = Build(); g = 9.0                                                          # underside of the roof around it
    for q in ((CX - g, x0 - .44, CY - g, CY + g), (x1 + .44, CX + g, CY - g, CY + g), (x0 - .44, x1 + .44, CY - g, y0 - .44), (x0 - .44, x1 + .44, y1 + .44, CY + g)):
        b.box(*q, Z_DECK, Z_DECK + .2, M["void"], 0)
    b.object("roof")


def lamps(area, only):
    """Cold daylight through the open hatch behind us, warm light of the ceiling field from below. area: see plenum.area."""
    x0, x1, y0, y1 = HOLE
    area("shaft_lamp", (CX, CY, Z_DECK - .55), (2.2, 1.7), L_UP, WARM, only=only, block=only)
    area("hatch", (CX, CY, Z_SLAB - .02), (x1 - x0 - .05, y1 - y0 - .05), L_DAY, DAY, up=False, only=only, block=only)


L_DAY, L_UP = 11.0, .36


def sketch(P, N):
    """The same light for the CPU sketch, no shadows."""
    q = np.array([CX, CY, Z_SLAB]) - P; r = np.linalg.norm(q, axis=1); q = q / r[:, None]
    d = L_DAY * 1.27 * 1.09 * np.clip(q[:, 2], 0, 1) * np.clip((q * N).sum(1), 0, 1) / r ** 2 / math.pi
    u = L_UP * ((1 - N[:, 2]) / 2) ** 1.3 * np.exp((Z_DECK - P[:, 2]) / 1.1)
    return d[:, None] * np.array(DAY) + u[:, None] * np.array(WARM)
