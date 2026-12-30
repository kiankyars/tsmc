"""Shot 2: plenum. Out of the black roof, down a shaft, over an endless dark field of lit fan inlets, and into one of them. Unit: 1 m.

The bright rooms below shine up through filters and turning wheels: every inlet is a ring of light, every seam a thin line. That light is
drawn by formulas (plenum_glow) and seen by the lens only. The steel above is lit by large soft lamps that lie on the deck and touch nothing else.
"""
import math
import numpy as np
import bpy
from fab.core import *
from fab.geo import Build, instances
from fab.mats import emitter
from shots import plenum_move as mv
from shots.plenum_move import *
from shots import plenum_mats as pm
from shots import plenum_glow as pg
from shots import plenum_ffu as pf
from shots import plenum_steel as ps
from shots import plenum_shaft as sh
from shots import plenum_man as man
from shots.plenum_steel import TY0
from shots.plenum_glow import LITHO_Y, WARM, GOLD


# ------------------------------------------------------------------------------------------------ grade
def grade(f):
    """The eye gets used to the dark while we fall through the shaft, and to the light in front of our fan. The roof shot ends on frames 1 and 2 of this one."""
    ev = -.75 + 1.20 * float(mv.smooth(f, .5, 13.5)) + .35 * float(mv.smooth(f, 18, 30)) - .72 * float(mv.smooth(f, 62, 86))      # not faster: the passing rows would flash
    return dict(exposure=ev, bloom=.125, bloom_radius=1.0, vignette=.14, grain=.010, look="AgX - High Contrast", sat=1.03)


META = dict(name="plenum", frames=(F0, F1), spp=16, mblur=True, grade=grade)


# ------------------------------------------------------------------------------------------------ layout
NX, NY0, NY1 = 62, -28, 40                    # cells i = -NX..NX, j = NY0..NY1; beyond that the field is a flat carpet of light
Y_NEAR, Y_FAR = TY0, 100.8                    # the steel runs from here to there
BLANK_ROW = 0                                 # rows with blank panels and sprinklers. Our fan stands alone in one of them
WALK_X = -3.05
DUCT = (4.75, 6.2, .95)
LADDER = (-4.75, 5.36)
RED_X, RED_Z = [1.845 + 4.8 * k for k in range(-5, 6)], 1.0
LAMP = (1.845, .27, .855)                     # the one work lamp: hooked over the red pipe beside our fan


def has_drop(i, j):
    """Sprinklers on 2.4 x 3.6 m."""
    return (i % 2 == 1) & (j % 3 == BLANK_ROW)


def is_blank(i, j):
    """Every third row is blank panels with a stray fan in it. Over the gold bay the field is nearly full. About 70 % fans in all."""
    v = np.sin(i * 12.9898 + j * 78.233) * 43758.5453
    b = (j % 3 == BLANK_ROW) & (has_drop(i, j) | ((j * PITCH < LITHO_Y) & ((v - np.floor(v) < .82) | (np.abs(i) < 2) | (np.abs(i) < 9) & (j == 0))))
    return b & ~((i == 0) & (j == 0)) | (i == man.CELL[0]) & (j == man.CELL[1])


def nearest(x, y, z=.4):
    """How close the lens ever comes."""
    P = np.array([mv.cam(f)["loc"] for f in np.arange(F0 + 3, F1, 1.0)])
    return np.sqrt(((np.stack([x, y, np.full(len(x), z)], -1)[:, None] - P[None]) ** 2).sum(-1)).min(1)


# ------------------------------------------------------------------------------------------------ the deck
def field(M):
    """Eight thousand units, rails, nodes, hangers and sprinkler hoses."""
    rng = np.random.default_rng(11)
    I, J = np.meshgrid(np.arange(-NX, NX + 1), np.arange(NY0, NY1 + 1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    x, y = I * PITCH, J * PITCH
    keep = np.abs(x) < np.maximum(14, 5 + .97 * (y + 21))               # nothing outside the widest view
    I, J, x, y = (a[keep] for a in (I, J, x, y))
    d = nearest(x, y)
    n = len(I)
    lod = np.where(d < 5.6, 0, np.where(d < 21, 1, 2))
    bl = is_blank(I, J)
    P = np.stack([x, y, np.zeros(n)], 1)
    # ---- units
    src = [pf.unit(M, 0, v, v).object(f"ffu0_{v}") for v in range(4)] + [pf.unit(M, 1, v, v).object(f"ffu1_{v}") for v in range(3)] + [pf.unit(M, 2).object("ffu2")]
    src += [pf.unit(M, 0, v, 7 + v, skip=True).object(f"ffu3_{v}") for v in range(4)] + [pf.unit(M, 1, v, 7 + v, skip=True).object(f"ffu4_{v}") for v in range(3)]      # the next cell is a blank panel
    var = rng.integers(0, 4, n)
    idx = np.where(lod == 0, var, np.where(lod == 1, 4 + var % 3, 7))
    idx = np.where(is_blank(I, J + 1) & (lod < 2), np.where(lod == 0, 8 + var, 12 + var % 3), idx)
    led = (rng.random(n) < .022).astype(float)
    led[(I == 0) & (J == 0)] = 0
    led[(np.abs(I) < 7) & (np.abs(J) < 14)] = 0
    for a, c in pg.OFF:
        led[(I == a) & (J == c)] = 1
    u = ~bl & ~((I == man.OPEN[0]) & (J == man.OPEN[1]))        # one unit is open, somebody works there
    instances("units", src, P[u], index=idx[u], attrs=dict(i_id=rng.permutation(np.arange(n) % 512)[u], i_led=led[u]))
    off = u & (led > 0) & (d < 14)
    if off.any():
        instances("tags", pf.service_tag(M).object("tag"), P[off])
    # ---- blank cells
    src = [pf.blank(M, l, d_, s_).object(f"blank{l}{d_:d}{s_:d}") for l in (0, 1) for d_ in (False, True) for s_ in (False, True)]
    instances("blanks", src, P[bl], index=(np.minimum(lod, 1) * 4 + has_drop(I, J) * 2 + (rng.random(n) < .3))[bl], attrs=dict(i_id=rng.permutation(np.arange(n) % 512)[bl]))
    # ---- wheels
    me = (I == 0) & (J == 0)
    w = np.where(me, 0, np.where(d < 14, 1, 2))
    instances("wheels", [pf.wheel(M, l).object(f"wheel{l}") for l in range(3)], P[u], index=w[u])
    # ---- rails with light in their seams
    src = [pf.rails(M, l, (a, b)).object(f"rail{l}{a > 0:d}{b > 0:d}") for l in (0, 1) for a in (-1, 1) for b in (-1, 1)]
    side = rng.integers(0, 2, 400)[I + 100] * 2 + rng.integers(0, 2, 400)[J + 60]
    instances("rails", src, P, index=np.minimum(lod, 1) * 4 + side)
    nd = P + [-.6, -.6, 0]
    k = d < 26
    instances("nodes", [pf.node(M, 0).object("node0"), pf.node(M, 1).object("node1")], nd[k], index=np.minimum(lod[k], 1))
    # ---- hangers 4.8 x 4.8 m: they carry the ceiling grid and the red pipes
    on = lambda a, a0, da: np.abs((a - a0) / da - np.round((a - a0) / da)) < .01
    h = on(nd[:, 0], 1.8, 4.8) & on(nd[:, 1], .6, 4.8) & (d < 34) & ~((np.abs(nd[:, 0] + .6) < 3) & (nd[:, 1] < -16))
    instances("hangers", [pf.hanger(M, 0).object("hang0"), pf.hanger(M, 1).object("hang1")], nd[h], index=np.minimum(lod[h], 1))
    # ---- braided hoses from the red pipes to the sprinklers
    b = [Build() for _ in range(2)]
    for q, dx in zip(b, (-.645, 1.755)):
        a = abs(dx); s = np.sign(dx)
        t = np.array([[0, 0, RED_Z - .03], [0, 0, RED_Z - .16], [s * .10, .03, .60], [s * .30, .10, .43], [s * a * .55, .16, .40], [s * a * .82, .10, .46], [s * a * .97, .02, .50], [s * a, 0, .43], [s * a, 0, .335]])
        from scipy.interpolate import make_interp_spline
        g = make_interp_spline(np.linspace(0, 1, len(t)), t, k=3)(np.linspace(0, 1, 36))
        q.tube(g, .0165, M["stainless"], segs=10)
        q.cyls([[0, 0, RED_Z - .14]], [[0, 0, RED_Z - .02]], .024, M["red"], segs=14)
        q.cyls([[s * a, 0, .335]], [[s * a, 0, .395]], .022, M["zinc"], segs=6)
    H = [(px, j * PITCH, 0, k) for px in RED_X for k, dx in enumerate((-.645, 1.755)) for j in range(NY0, NY1) if j % 3 == BLANK_ROW and abs(px) < max(13, 4 + .9 * (j * PITCH + 21)) and nearest(np.array([px]), np.array([j * PITCH]))[0] < 22]
    H = np.array(H)
    instances("hoses", [q.object(f"hose{k}") for k, q in enumerate(b)], H[:, :3], index=H[:, 3].astype(int))
    # ---- far away
    b = Build(); y0, y1 = (NY1 + .5) * PITCH, 260.0
    b.quads([[[-240, y0, Z_TOP], [240, y0, Z_TOP], [240, y1, Z_TOP], [-240, y1, Z_TOP]], [[-240, y0, 0], [240, y0, 0], [240, y0, Z_TOP], [-240, y0, Z_TOP]]], M["carpet"])
    b.object("carpet")
    b = Build(); b.lathe([(270, -3), (270, 120)], M["far"], segs=48); b.object("far")      # so that the air has something to stand against


# ------------------------------------------------------------------------------------------------ steel, ducts, pipes
def steel(M):
    B, Bn = ps.Bolts(), ps.Bolts()                              # bolts we never see, bolts near the path
    TY = TY0 + PANEL * np.arange(0, 29)
    XL, XR = TRUSS_X[:2]                                        # the nave we fly along lies between these two, and nothing crosses it below the trusses
    b = Build()
    for x in (XL, XR):
        ps.truss(b, Bn, M, x, TY0, 14.4, near=True)
        ps.truss(b, B, M, x, 14.4, Y_FAR, near=False)
    for x, s, t in ((XL, 1, "TR-04"), (XR, -1, "TR-05")):       # stencilled marks, a conduit clipped along the inside of each chord
        for k, y in enumerate(TY[1:10]):
            f = x + s * (ps.CH_H / 2 + .0186)
            ps.stencil(b, M, t, [f, y, Z_BOT + .02], [0, s, 0], [0, 0, 1], .10)
        f = x + s * (ps.CH_H / 2 + .034)
        b.cyls([[f, TY0, Z_BOT + .13]], [[f, 40, Z_BOT + .13]], .013, M["zinc"], segs=10)
        b.cyls([[f, TY0, Z_BOT + .09]], [[f, 40, Z_BOT + .09]], .010, M["zinc"], segs=10)
        for y in np.arange(TY0 + .6, 40, 1.2):
            b.boxes([[f - s * .010, y, Z_BOT + .11]], [[.030, .030, .085]], M["zinc"], .002)
    b.object("truss_near")
    b = Build()
    for x in TRUSS_X[2:]:
        y0 = TY[max(0, int((abs(x) - 8 - TY0 - 21) / PANEL))]
        ps.truss(b, B, M, x, y0, Y_FAR, near=False)
    b.object("truss_far")
    b = Build()
    XS = sorted(TRUSS_X)
    for g in ([x for x in XS if x >= XR], [x for x in XS if x <= XL]):
        ps.cross_steel(b, Bn, M, g[:2] if g[0] > 0 else g[-2:], TY[1:9], Z_BOT)
        ps.cross_steel(b, B, M, g, TY[9:], Z_BOT, mat="dim")                          # dark, or their undersides look like lit tubes
        ps.cross_steel(b, B, M, g[:2] if g[0] > 0 else g[-2:], TY[1:9], Z_TOPCH)
    ps.cross_steel(b, Bn, M, (XL, XR), TY[2:4], Z_TOPCH)         # carry the shaft
    ps.cross_steel(b, B, M, (XL, XR), TY[12::2], Z_BOT, mat="dim")
    ps.rods_x(b, M, (XL, XR), [(TY[k], TY[k + 1]) for k in (9, 13, 17)], Z_BOT - .02)
    for k, y in enumerate(TY):                                   # where no beam crosses, the big duct hangs from outriggers
        if k < 8 or k % 2:
            ps.bracket(b, Bn if k < 9 else B, M, XR, -1, y, DUCT[0] - DUCT[2] - .34)
    for y in TY[1:]:                                             # service level: only outside the nave
        hw = min(60.0, max(16.0, 6 + .95 * (y + 21)))
        for x0, x1 in ((XR + .06, hw), (-hw, XL - .06)):
            ps.hbeam(b, [x0, y, Z_SEC], [x1, y, Z_SEC], .20, .20, .012, .008, M["dim"])
        for x in XS:
            if abs(x) < hw:
                ps.post(b, Bn if y < 6 and abs(x) < 7 else B, M, x, y, Z_SEC + .10, Z_BOT - .20)
    b.object("secondary")
    b = Build()
    for k in range(-14, 15):                                     # channels that carry the hangers
        x = 1.8 + 4.8 * k
        y0 = -15.0 if abs(x + .6) < 3 else max(TY0 + .4, abs(x) - 26)
        if y0 < 40:
            ps.strut(b, M, x, y0, 62.0)
            c = np.array([(x, y) for y in TY if y0 < y < 62])
            b.boxes(np.c_[c, np.full(len(c), Z_BOT - .205)], [[.05, .30, .02]], M["zinc"], .002)
    b.object("struts")
    # ---- walkway, hung from the truss on flat bars
    b = Build()
    G = ps.walkway(b, Bn, M, 1, WALK_X, TY0, Y_FAR)
    for y in TY:
        for x in (WALK_X - .49, WALK_X + .49):
            b.boxes([[x, y + .3, (Z_WALK + Z_BOT) / 2]], [[.012, .06, Z_BOT - Z_WALK]], M["steel2"], .001)
        b.boxes([[(WALK_X + .5 - 3.6) / 2, y + .3, Z_BOT + .25]], [[abs(WALK_X + .5 + 3.6) + .5, .08, .08]], M["steel2"], .004)
    b.object("walkways")
    instances("gratings", ps.grating_panel(M).object("grate"), np.array(G))
    # ---- ducts
    b = Build()
    J, bl = ps.round_duct(b, M, 1, *DUCT, Y_NEAR, Y_FAR)
    ps.duct_bolts(Bn, 1, *DUCT, bl[:22])
    for y in TY:
        ps.trapeze(b, M, 1, *DUCT, y, Z_BOT - .10)
    for y in np.arange(-16.2, 60, 9.6):                          # make-up air drops, clear of the beams
        ps.take_off(b, M, DUCT[0], y, DUCT[1], DUCT[2])
    J, bl = ps.round_duct(b, M, 1, -8.2, 6.1, .60, Y_NEAR, Y_FAR, segs=48)
    for y in TY[2:]:
        ps.trapeze(b, M, 1, -8.2, 6.1, .60, y, Z_BOT - .125)
    b.object("ducts")
    # ---- pipes
    b = Build()
    for c, r, m, col, jt in ((-4.55, .057, "stainless", 0, 0), (-4.82, .084, "stainless", 0, 0), (-5.15, .110, "alu", .95, 0), (-5.50, .057, "steel2", 0, 0)):
        ps.pipe_run(b, M, 1, c, 7.05 + r, r, Y_NEAR, Y_FAR, m, collars=col, joint=jt)
    for y in TY:
        b.boxes([[-5.05, y, 7.02]], [[1.6, .06, .06]], M["zinc"], .003)
        for x in (-5.75, -4.3):
            b.cyls([[x, y, 6.95]], [[x, y, Z_BOT - .12]], .008, M["zinc"], segs=8)
    for x in RED_X:                                              # sprinkler lines, clamped to the hangers
        y0 = max(Y_NEAR, abs(x) - 26)
        ps.pipe_run(b, M, 1, x, RED_Z, .030, y0, 86.0, "red", collars=4.8, joint=1, segs=16)
        c = np.array([(x, y) for y in np.arange(-32.4 + .6 - 1.2, 40, 4.8) if y > y0])
        b.cyls(np.c_[c[:, 0], c[:, 1] - .014, np.full(len(c), RED_Z)], np.c_[c[:, 0], c[:, 1] + .014, np.full(len(c), RED_Z)], .034, M["zinc"], segs=16)
    b.object("pipes")
    # ---- cable ladder
    b = Build()
    LX, LZ = LADDER
    ps.ladder(b, M, 1, LX, LZ, Y_NEAR, Y_FAR)
    rng = np.random.default_rng(5)
    y = np.linspace(Y_NEAR, 70, 150)
    for k in range(11):
        x = LX + (-.18 + .036 * k) + .012 * np.sin(y * .9 + rng.uniform(0, 6)) + .008 * np.sin(y * 2.1 + rng.uniform(0, 6))
        z = LZ - .008 + .004 * np.sin(y * 1.7 + k) + (.022 if k % 3 == 1 else 0)
        b.tube(np.stack([x, y, z], 1), [.009, .013, .007][k % 3], M[["rubber", "grey_cable", "blue_cable"][k % 3]], segs=8)
    b.object("ladder")
    p, nn, s = Bn.arrays()
    instances("bolts", ps.bolt(M).object("bolt"), p, rot=ps.euler_to(nn), scale=s)


# ------------------------------------------------------------------------------------------------ light
STEEL = ("truss_near", "truss_far", "secondary", "struts", "walkways", "gratings", "ducts", "pipes", "ladder", "bolts")
L_WARM, L_GOLD, L_SKY = .46, .42, .044        # brightness of the lamps on the deck, and of the cold light above
SKY = (.47, .70, 1.0)
P_WORK = 7.0


def group(name, names):
    c = bpy.data.collections.new(name)
    for o in bpy.data.objects:
        if o.name.split(".")[0] in names:
            c.objects.link(o)
    return c


def area(name, center, size, radiance, color, up=True, only=None, block=None, spread=180):
    """Large soft lamp, level, facing up or down, with a given brightness per area. The lens never sees it."""
    d = bpy.data.lights.new(name, "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y = size; d.color = color; d.energy = radiance * size[0] * size[1] * 4; d.spread = math.radians(spread)
    o = bpy.data.objects.new(name, d); bpy.context.scene.collection.objects.link(o)
    o.location = center; o.rotation_euler = (math.pi if up else 0, 0, 0)
    o.visible_camera = False
    if only:
        o.light_linking.receiver_collection = only
    if block:
        o.light_linking.blocker_collection = block
    return o


def reach(d, a, b):
    """The light of this lamp fades out between b and a metres."""
    d.use_nodes = True; n = pm.NT(d.node_tree); e = next(q for q in n.N if q.type == "EMISSION")
    n.K.new(pg.sstep(pg.Sock(n, n.node("ShaderNodeLightPath").outputs["Ray Length"]), a, b).s, e.inputs["Strength"])


def lights(M):
    st = group("steel_only", STEEL)
    # the throats of the inlets send their light mostly upwards: undersides glow, sides stay dark
    area("deck_warm", (0, (TY0 + LITHO_Y) / 2, .50), (46, LITHO_Y - TY0), L_WARM, WARM, only=st, block=st, spread=115)
    area("deck_gold", (0, LITHO_Y + 45, .50), (120, 90), L_GOLD, GOLD, only=st, block=st, spread=115)
    area("sky", (0, 6, 12.6), (26, 74), L_SKY, SKY, up=False)
    sh.lamps(area, group("shaft_only", ("shaft", "shaft_bolts")))
    man.lamps(area, group)
    # a soft cool lamp over our fan, so that its lid can be read before we fall
    o = area("ours", (-.9, 2.3, 3.3), (1.4, .5), 1.1, (.62, .80, 1.0), up=False, only=group("deck_only", ("units", "blanks", "wheels", "rails", "nodes", "hoses", "pipes", "tags")))
    q = look_quat(np.array(o.location), np.array([0, 0, .4]), np.array([1.0, 0, 0])); o.rotation_mode = "QUATERNION"; o.rotation_quaternion = q
    reach(o.data, 5.6, 4.4)                                       # or it flashes up in the shoulders of housings further away
    # somebody works here: a caged inspection lamp beside our fan, with its lead
    b = Build()
    x, y, z = LAMP
    b.lathe([(.0, -.056), (.016, -.050), (.0225, -.028), (.0225, .006), (.015, .030), (.012, .052)], M["work"], segs=24, center=(x, y, z))
    b.lathe([(.0765, .024), (.0760, .029), (.066, .044), (.044, .059), (.018, .068), (.0, .070)], M["black"], segs=36, center=(x, y, z))       # small enamelled shade, white inside
    b.lathe([(.0, .066), (.018, .064), (.043, .055), (.064, .041), (.0745, .026), (.0765, .024)], M["white"], segs=36, center=(x, y, z))
    for k in range(8):                                            # cage
        a = 2 * math.pi * (k + .5) / 8; q = np.array([math.cos(a), math.sin(a)])
        b.tube([[x + q[0] * r, y + q[1] * r, z + h] for r, h in ((.030, -.075), (.047, -.055), (.049, .046))], .0025, M["hook"], segs=6, fillet=.012)
    for h in (-.044, -.010):
        b.tube(pf.ring_pts(.0485, 32, z + h, (x, y)), .0024, M["hook"], segs=6, closed=True)
    b.tube([[x, y, z + .066], [x, y, z + .118], [x + .036, y, z + .150], [x + .010, y, z + .186], [x - .034, y, z + .172], [x - .038, y, z + .150]], .0026, M["hook"], segs=8, fillet=.016)      # hook over the pipe
    b.lathe([(.0, -.235), (.013, -.232), (.017, -.215), (.0165, -.110), (.028, -.095), (.031, -.072), (.0, -.070)], M["rubber"], segs=24, center=(x, y, z), sharp=30)
    g = np.array([[x, y, z - .232], [x + .004, y, z - .36], [x + .05, y - .02, .24], [x + .20, y - .10, .142], [x + .55, y - .02, .140], [x + 1.1, y - .16, .140], [x + 1.9, y + .02, .140], [x + 2.6, y - .06, .140]])
    from scipy.interpolate import make_interp_spline
    b.tube(make_interp_spline(np.arange(len(g)), g, k=3)(np.linspace(0, len(g) - 1, 90)), .0042, M["rubber"], segs=8)
    b.object("work_lamp")
    d = bpy.data.lights.new("work", "POINT"); d.energy = P_WORK; d.color = (1.0, .50, .17); d.shadow_soft_size = .045
    o = bpy.data.objects.new("work", d); bpy.context.scene.collection.objects.link(o); o.location = (x - .012, y, z); o.visible_camera = False
    reach(d, 3.2, 1.0)                                            # a small lamp: its light ends after three metres
    o.light_linking.blocker_collection = group("not_the_lamp", ("units", "blanks", "nodes", "hoses", "tags", "rails", "hangers"))


CLAY_LIGHTS = []


def sketch_light(P, N):
    """The same lamps for the CPU sketch: light on points P with normals N."""
    g = pg.sstep(P[:, 1], LITHO_Y - 4, LITHO_Y + 4)[:, None]
    up = ((1 - N[:, 2]) / 2)[:, None] ** 2.4
    deck = P[:, 2] < .95
    a = up * (np.array(WARM) * L_WARM * (1 - g) + np.array(GOLD) * L_GOLD * g) * (~deck)[:, None]
    q = np.array(LAMP) - P; r = np.linalg.norm(q, axis=1); w = np.clip((q * N).sum(1) / r, 0, 1) / (r * r + .02) * .10 * pg.sstep(r, 3.2, 1.0)
    s = ((1 + N[:, 2]) / 2)[:, None] ** 1.3 * np.array(SKY) * L_SKY
    q = np.array([-.9, 2.3, 3.3]) - P; r = np.linalg.norm(q, axis=1); h = np.clip((q * N).sum(1) / r, 0, 1) / r ** 2 * .7 * 1.1 / math.pi * deck
    in_shaft = ((P[:, 2] > mv.Z_DECK - .01) & (np.abs(P[:, 0] - sh.CX) < 1.2) & (np.abs(P[:, 1] - sh.CY) < 1.0))[:, None]
    a, s = np.where(in_shaft, sh.sketch(P, N), a), np.where(in_shaft, 0, s)
    m, his = man.sketch(P, N); a = np.where(his[:, None], 0, a) + m
    return a + s + w[:, None] * np.array([1, .5, .17]) + h[:, None] * np.array([.62, .8, 1.0])


# ------------------------------------------------------------------------------------------------ materials
def materials():
    M = pm.make()
    M["rail"] = M["zinc"]
    sh.materials(M)
    man.materials(M)
    M["carpet"] = pm.light_only("carpet")
    M["work"] = emitter("work", (1.0, .56, .22), 5.5)
    M["work"].cycles.emission_sampling = "NONE"
    # status lamp: green running, red fault. Gone before it gets smaller than a pixel
    m = bpy.data.materials.new("led"); nt = m.node_tree; nt.nodes.clear(); n = pm.NT(nt)
    out, e = n.node("ShaderNodeOutputMaterial"), n.node("ShaderNodeEmission")
    q = n.N.new("ShaderNodeAttribute"); q.attribute_type = "INSTANCER"; q.attribute_name = "i_led"
    k = pg.sstep(pg.Sock(n, n.node("ShaderNodeCameraData").outputs["View Distance"]), 12, 5) * pg.Sock(n, n.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    n.K.new(n.mix(q.outputs["Fac"], (.05, 1.0, .28, 1), (1.0, .05, .02, 1)), e.inputs[0]); n.K.new((k * pg.Sock(n, n.mix(q.outputs["Fac"], 7.0, 16.0, color=False))).s, e.inputs[1])
    n.K.new(e.outputs[0], out.inputs[0]); m["clay_emit"] = 3.0; m.cycles.emission_sampling = "NONE"; M["led"] = m
    M["far"] = emitter("far", (0, 0, 0), 0.0)
    steel = [M[k] for k in ("steel", "steel2", "dim", "zinc", "duct", "grating", "stainless", "alu", "red", "black", "white", "rubber", "grey_cable", "blue_cable")]
    for m in steel:
        m["steel"] = True
    pg.breathe([m for k, m in M.items() if isinstance(m, bpy.types.Material) and k not in ("work", "void", "shaft", "raw", "wool", "foil", "ribs", "primer", "letters", "plate", "veil", "paper")], steel)
    return M


def target(M):
    """The lit filter under our fan. The shot ends a hand's breadth above it: guard, hub and folds grow past the edges, each uncovers the next."""
    pf.paper(M).object("paper")


def build():
    sc = bpy.context.scene
    M = materials()
    field(M)
    steel(M)
    sh.build(M)
    target(M)
    man.build(M)
    lights(M)
    for f, v in ((1, .16), (9, .16), (14, .24), (74, .24), (80, .20), (90, .20)):          # short: at this speed a normal shutter would wipe everything out
        sc.render.motion_blur_shutter = v; sc.render.keyframe_insert("motion_blur_shutter", frame=f)
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 1, 1, 1          # what glows is seen by the lens only, so there is little to bounce
    sc.cycles.transparent_max_bounces = 12
    sc.cycles.sample_clamp_indirect = 1.0
    def fn(f):
        c = mv.cam(f)
        return dict(loc=c["loc"], quat=look_quat(c["loc"], c["loc"] + c["fw"], c["up"]), lens=c["lens"], subject=mv.subject(f), focus=mv.focus(f), fstop=mv.fstop(f))
    bake_camera(fn, F0, F1, unit_m=1.0, clip=(.004, 400))
