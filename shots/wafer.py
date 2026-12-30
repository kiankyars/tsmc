"""Shot 6: wafer. Under the scanner's light, then down into one die. Unit: 1 mm; the landing point is the origin."""
import functools, math, os
import numpy as np
import bpy
from mathutils import Matrix
from fab.core import *
from fab.geo import Build
from fab.mats import pbr, emitter, haze
from shots import wafer_time as T, wafer_stage as W, wafer_optics as O, wafer_top as TOP, wafer_chip as CHIP
from shots.wafer_nodes import Tree, S
from shots.wafer_optics import Lamp

F0, F1 = T.F0, T.F1
CAM = T.Camera()


# ---------------------------------------------------------------------- light
def lamp_fade(f):
    """The work lamps go down as the light that comes straight down the axis takes over."""
    return 1 - .97 * float(smooth(f, 86, 108))


LAMPS = [Lamp("y", 430, 620, -300, 1500, 54, (1.0, .97, .92), 6.18, tube=6, glare=36, fade=lamp_fade),
         Lamp("x", 1450, 570, -1100, 1100, 46, (.92, .96, 1.0), 2.06, tube=5, glare=14, fade=lamp_fade, soft=320)]


def slit_power(f):
    """Light only while a field is being scanned: the blades are shut as the stage steps to the next one. Share of the film exposure that sees it."""
    k = T.sweep(f)[0]
    a = T.T_START + k * T.PERIOD if k else -99.0                # the first one is under way when we cut in
    b = T.T_START + k * T.PERIOD + T.T_EXPO + .1
    q = f + np.linspace(-.25, .25, 21)                          # the blades close softly, and never quite: the strip dims while the stage steps on
    hot = 1.0 + 1.8 * float(1 - smooth(f, 1.5, 9))              # white-hot when we cut in, as at the end of the shot before
    return 7.0 * hot * float(np.mean(.32 + .68 * smooth(q, a - 1.1, a + .5) * (1 - smooth(q, b - .5, b + 1.1)))) * float(1 - smooth(f, T.T_START + T.SWEEPS * T.PERIOD - 2.0, T.T_START + T.SWEEPS * T.PERIOD + 3.0))


# ---------------------------------------------------------------------- camera
def cam(f):
    """Steady: the stage steps, the camera does not. blur: aperture radius / distance."""
    return dict(CAM(f), blur=float(np.interp(f, [1, 5, 14, 22, 40, 60, 75, 90, 105, 120, 132], [.014, .012, .0022, .0007, .0008, .0012, .0022, .0030, .0024, .002, .002])))


def cam_key(f):
    c = cam(f)
    fw, up = c["fwd"], c["up"]
    q = Matrix((np.cross(fw, up), up, -fw)).transposed().to_quaternion()
    d = c["dist"]
    return dict(loc=c["loc"], quat=q, lens=c["lens"], focus=d, subject=d, fstop=c["lens"] * 1e-3 / (2 * c["blur"] * d))


@functools.lru_cache(None)
def _next():
    """Exposure and saturation the next shot opens with: we are blended with it over our last eight frames."""
    try:
        from shots import wafer_next
        g = wafer_next.wiring().grade(1)
        return float(np.clip(g["exposure"], -2.0, .5)), float(np.clip(g.get("sat", 1.05), .9, 1.35))
    except Exception as e:
        print("[wafer] next shot's grade unknown:", e)
        return -1.05, 1.24


def grade(f):
    # no lift at first: the shot before ends on the same strip of light at exposure 0
    ev, sat = _next()
    k = float(smooth(f, 105, 120))                             # early: bright bars that rush past must not read as flashes
    ev = .62 * float(smooth(f, 4, 14) * (1 - smooth(f, 28, 54))) + ev * k - .14 * float(smooth(f, 94, 99) * (1 - smooth(f, 120, 127))) - .25 * float(smooth(f, 94, 100) * (1 - smooth(f, 110, 117)))      # the bumps rush past as well
    ev -= .28 * float(smooth(f, 60, 67) * (1 - smooth(f, 82, 91)))     # bright bars rush past here: never more than two flashes in a second
    own = 1.05 - .13 * float(smooth(f, 20, 34)) + .10 * float(smooth(f, 74, 92))      # a hair less colour while the whole wafer glows: pastel, as in photographs
    return dict(exposure=ev, bloom=.05, vignette=.14, grain=.010, look="AgX - Medium High Contrast", sat=own + (sat - own) * k)


META = dict(name="wafer", frames=(F0, F1), spp=24, mblur=True, grade=grade)


# ---------------------------------------------------------------------- scene
def build():
    sc = bpy.context.scene
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 4, 1, 3
    sc.cycles.sample_clamp_indirect = 20.0
    last = TOP.shutter()
    for f in range(F0 - 1, F1 + 2):                             # a shorter shutter keeps the die readable; the dive needs some of its streaks again, or the rows of bumps seem to jump back; the end is as short as in the next shot
        sc.render.motion_blur_shutter = .5 - .29 * float(smooth(f, 56, 78)) + .27 * float(smooth(f, 90, 101)) + (last - .48) * float(smooth(f, 109, 126)); sc.render.keyframe_insert("motion_blur_shutter", frame=f)
    world_bg().inputs[0].default_value = (.012, .012, .020, 1); world_bg().inputs[1].default_value = 1.0
    surf = O.wafer_material(cam, LAMPS, slit_power)
    W.stage()
    edge = W.edge_glass(cam, LAMPS)
    W.wafer(surf, edge)
    TOP.build(CHIP.pad_sites(-6800, 6800, -4300, 3600), int(O.OPEN[0]) - 1)
    e = W.machine(LAMPS)
    optic(e)
    next_sky()
    low_lights()
    fills(e)
    bake_camera(cam_key, F0, F1, unit_m=1e-3, clip=(.002, 6000))


def optic(e):
    """The last lens over our heads, seen only as its reflection in the wafer. For the dive a broad calm sheet of light fades in below it."""
    fr = (F0, F1)
    m, t = Tree.material("last mirror")                         # dark glass in a black metal ring: two crescents of sheen, a lit rim, and deep inside a small picture of the slit
    x, y, _ = t.xyz(t.node("ShaderNodeTexCoord", out=3))
    r = t.sqrt(x * x + y * y)
    round_ = lambda a, b: t.sqrt((x - a) * (x - a) + (y - b) * (y - b))
    line = lambda at, w: t.m("EXPONENT", (r - at) * (r - at) * (-1.0 / (w * w)))
    lit = t.ramp((y * .8 - x * .6) / t.max(r, 1.0), -.35, 1.0)
    glass = t.ramp(r, 200.0, 197.0)
    sheen = t.ramp(r, 187.0, 176.0) * t.ramp(round_(30.0, -38.0), 166.0, 222.0) * (.35 + .65 * lit)
    inner = t.ramp(r, 128.0, 121.0) * t.ramp(round_(-22.0, 30.0), 96.0, 146.0)
    yy = y + 14.0 + 76.0 - t.sqrt(t.max(1.0, 76.0 * 76.0 - x * x))
    slit = t.ramp(abs(yy), 4.4, 1.4) * t.ramp(abs(x), 33.0, 27.0)
    col = t.scale((.040, .018, .150), glass * (.45 + .55 * t.ramp(r, 210.0, 20.0)))
    for c, k in (((.19, .11, .50), sheen * glass), ((.055, .030, .20), inner), ((.85, .58, 1.5), slit), ((.50, .38, .86), line(200.0, 1.7) * (.06 + .94 * lit)), ((.10, .09, .15), line(227.0, 1.5) * (.1 + .9 * lit))):
        col = t.addc(col, t.scale(c, k))
    t.out(t.emission(col, t.value("level", lambda f: (1.0 - .6 * smooth(f, 40, 70)) * smooth(f, 6, 17), fr)))
    disc("last mirror", m, 0, 230, 556.0, e)
    m, t = Tree.material("sheet")
    p = t.xyz(t.node("ShaderNodeTexCoord", out=3))
    r = t.sqrt(p[0] * p[0] + p[1] * p[1])
    on = t.value("on", lambda f: smooth(f, 78, 103), fr)
    a = t.ramp(r, 430.0, 350.0) * on
    # a slanted band of warm light over a cool dark: it slides across the copper as a soft sheen with a hard shoulder on the right.
    # While we land it stands up and its shoulder closes in to the middle of the picture, where the next shot has its light.
    key = lambda name, a, b, f0=108, f1=125: t.value(name, lambda f: a + (b - a) * smooth(f, f0, f1), fr)
    land = key("landing", 0.0, 1.0)
    u = p[0] + p[1] * key("lean", .60, 0.0)
    left = t.ramp(u, key("left from", -165.0, -340.0), key("left to", 52.0, 10.0))
    side = t.ramp(u, key("shadow from", 168.0, 45.0), key("shadow to", -5.0, -24.0)) * (.07 + .93 * left)
    warm = t.mixc(land, (1.0, .80, .58), (1.0, .855, .675))
    cool = t.scale(t.mixc(land, (.016, .036, .085), (.180, .123, .090)), t.ramp(u, 260.0, -60.0) * (land * .75) + (1.0 - land * .75))
    side = side * (1.0 + (1.0 - land) * (t.ramp(u, -40.0, 40.0) * t.ramp(u, 135.0, 75.0) * 1.0 - .38))      # a hot core with a soft skirt: polished metal wants a light with contrast in it
    level = t.value("sheet", lambda f: math.exp(np.interp(f, (96, 108, 116, 125), np.log((1.80, 2.20, 1.70, 1.38)))), fr)
    t.out(t.mix_shader(a, t.node("ShaderNodeBsdfTransparent"), t.emission(t.vm("ADD", t.scale(warm, side * level), t.scale(cool, (1.0 - side) * key("dark", .9, 1.62))))))
    o = disc("sheet", m, 0, 431, 420.0, e)
    for f, h in ((F0 - 1, True), (64, False)):
        o.hide_render = h; o.keyframe_insert("hide_render", frame=f)


def low_lights():
    """For the way down between the bumps: a long lamp low behind them draws a bright line along every edge and shoulder, a weak violet one
    opposite keeps the shadow side round. Both are gone before the next shot's light is alone."""
    sc = bpy.context.scene
    x, y = TOP.LIGHT
    for nm, d, up, w, h, level, col in (("low key", (x, y), 32, 60, 8, 8.0, (1.0, .95, .88)), ("low rim", (-x * 1.4, -y), 21, 44, 9, 2.4, (.42, .45, 1.0))):
        ld = bpy.data.lights.new(nm, "AREA"); ld.shape = "RECTANGLE"; ld.size, ld.size_y = w, h; ld.color = col
        for f in range(88, 127):
            ld.energy = level * math.pi * w * h * float(smooth(f, 90, 99) * (1 - smooth(f, 116, 124))); ld.keyframe_insert("energy", frame=f)
        q = np.array(d) / np.hypot(*d) * 40 * math.cos(math.radians(up)); loc = (*q, 40 * math.sin(math.radians(up)))
        o = bpy.data.objects.new(nm, ld); sc.collection.objects.link(o); o.location = loc; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(loc, (0, 0, 0))
        o.visible_camera = False
        for f, off in ((F0 - 1, True), (90, False), (125, True)):
            o.hide_render = off; o.keyframe_insert("hide_render", frame=f)


def next_sky():
    """The light of the next shot, for the copper only: a dim blue-grey dome, a warm key up on the left with a wide halo, a slanted
    softbox and a thin strip. It takes over from the sheet while we land, so both shots end up under one light."""
    m, t = Tree.material("next sky")
    x, y, z = t.xyz(t.vm("SCALE", S(t, t.N.new("ShaderNodeNewGeometry").outputs["Incoming"]), scale=-1.0))
    a, b = y, -x                                                # its axes
    k = np.array((.50, .36, .79)); k /= np.linalg.norm(k)
    dot = a * k[0] + b * k[1] + z * k[2]
    win = (t.ramp(dot, .93, .997) * .62 + t.ramp(dot, .52, .985) * .38) * 1.1
    u = (b * .85 + a * .53) / t.max(z, .2)
    win = win + (1.0 - t.ramp(abs(u - .11), .006, .125)) * (z > .2) * 2.9
    strip = (1.0 - t.ramp(abs(b - .35), .03, .10)) * t.ramp(z, .1, .4) * .4
    col = t.mixc(t.ramp(z, -.05, .25), (.010, .030, .085), (.050, .056, .074))
    col = t.vm("ADD", t.vm("ADD", col, t.scale((1.0, .80, .52), win)), t.scale((.9, .95, 1.0), strip))
    on = t.value("next sky", lambda f: smooth(f, 113, 124), (F0, F1))
    t.out(t.mix_shader(on, t.node("ShaderNodeBsdfTransparent"), t.emission(col)))
    m.cycles.emission_sampling = "NONE"
    R, q = 40.0, np.linspace(-.05, 1, 17) * math.pi / 2         # a bowl over the landing point, far outside the lens
    an = np.linspace(0, 2 * math.pi, 49)
    b = Build()
    b.grid(R * np.cos(q)[:, None] * np.cos(an)[None], R * np.cos(q)[:, None] * np.sin(an)[None], R * np.sin(q)[:, None] * np.ones((1, 49)), m)
    o = b.object("next sky")
    for v in ("camera", "diffuse", "transmission", "volume_scatter", "shadow"):
        setattr(o, f"visible_{v}", False)
    for f, h in ((F0 - 1, True), (113, False)):
        o.hide_render = h; o.keyframe_insert("hide_render", frame=f)


def disc(name, mat, r0, r1, z, parent, rings=13):
    b = Build()
    a = np.linspace(0, 2 * math.pi, 97)
    rr = np.linspace(r0, r1, rings)
    b.grid(rr[:, None] * np.cos(a)[None], rr[:, None] * np.sin(a)[None], np.full((rings, 97), float(z)), mat)
    o = b.object(name); o.parent = parent; o.visible_shadow = False; o.visible_diffuse = False
    return o


def fills(e):
    """Work lights. Low ones graze the hardware over the wafer (we see it mirrored), others wash the back wall and the stage."""
    sc = bpy.context.scene
    for nm, p, tgt, size, pw, col in (("key", (840, 760, 372), (40, 60, 0), 150, 1.3e7, (1.0, .90, .78)), ("fill", (-880, -620, 340), (-80, 40, 0), 220, 6.0e6, (.62, .74, 1.0)),
                                      ("under a", (-780, -860, 40), (-40, 40, 450), 240, 3.0e7, (.62, .66, 1.0)), ("under b", (900, 1040, 40), (120, 220, 450), 180, 2.4e7, (1.0, .80, .62)),
                                      ("wall a", (-560, 1000, 1200), (-460, 1560, 1000), 300, 8.0e6, (.55, .58, 1.0)), ("wall b", (420, 1000, 1200), (500, 1560, 900), 300, 7.0e6, (.62, .70, 1.0)),
                                      ("roof", (60, 700, 900), (0, 900, 1480), 300, 5.0e6, (.45, .42, 1.0))):
        ld = bpy.data.lights.new(nm, "AREA"); ld.size = size; ld.energy = pw * 1.7; ld.color = col
        o = bpy.data.objects.new(nm, ld); sc.collection.objects.link(o); o.location = p; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(p, tgt)
        o.parent = e; o.visible_glossy = False; o.visible_camera = False
        a, b = (11, 21) if nm.startswith("under") else (6, 16)     # we begin in the dark, with nothing but the strip of light; the machine lights up as the lens draws back
        for f in range(F0 - 1, b + 2):
            ld.energy = pw * 1.7 * (.004 + .996 * float(smooth(f, a, b))); ld.keyframe_insert("energy", frame=f)
