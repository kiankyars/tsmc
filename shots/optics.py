"""Shot 5, optics: riding the light through an EUV scanner. One unit is one millimetre."""
import math, os
import bpy
import numpy as np
from mathutils import Quaternion

from fab.core import bake_camera, look_quat, spline, world_bg
from fab.geo import Build
from . import optics_illum, optics_kit as K, optics_plan as pl, optics_reticle, optics_tower
from .optics_kit import Kit, Library, Nodes, rgba, surf, unit
from .optics_plan import P, RET_X, V, tri

F0, F1 = 1, pl.F_END
VIOLET, LAVENDER, STAR = (.42, .25, 1.0), (.60, .44, 1.0), (.80, .70, 1.0)
WHITE, COOL, WARM = (1.0, .985, .965), (.80, .90, 1.0), (1.0, .93, .84)                # light on the metal is neutral; violet belongs to the few places the source itself touches


def grade(f):
    return dict(exposure=0.0, look="AgX - Medium High Contrast", bloom=.06, streak=.04, vignette=.16, grain=.010, sat=1.06)


META = dict(name="optics", frames=(F0, F1), spp=18, mblur=True, grade=grade)


# ------------------------------------------------------------------------ materials
def materials():
    M = {}
    M["steel"] = surf("steel", (.60, .60, .62), .24, 1, .05, .04)
    M["turned"] = surf("turned", (.80, .80, .82), .22, 1, .03, .04, aniso=.6)
    M["cone"], M["cone2"], M["cone3"] = K.lathed("cone"), K.lathed("cone2", (.40, .40, .41), .30, .66), K.lathed("cone3", (.62, .60, .575), .19, .78)
    M["deck"], M["deck2"] = K.lathed("deck", (.115, .117, .125), .36, .6, .006), K.milled("deck2", (.21, .213, .225), .32, 8.0, .012, .55)
    M["bore"] = surf("bore", (.60, .47, .34), .55, 0, .04, .05)
    M["bored"] = surf("bored", (.17, .17, .18), .46, 1, .05, .06)                         # inside of deep drilled holes
    M["alu"] = surf("alu", (.74, .75, .77), .33, 1, .05, .03, .02)
    M["nickel"] = surf("nickel", (.62, .60, .56), .20, 1, .05, .05)
    M["chrome"] = surf("chrome", (.68, .69, .72), .07, 1, .02, .05)
    M["bar"] = surf("bar", (.20, .205, .225), .15, 1, .01, .02, tint=.02)                  # measuring bars: dark, a soft sheen instead of a hard white picture of a lamp
    M["milled"] = K.milled("milled"); M["milled2"] = K.milled("milled2", (.70, .71, .74), .33, 14.0, .008, .6, along=1); M["milled3"] = K.milled("milled3", (.74, .75, .78), .30, 22.0, .012, .55)
    M["dark"] = surf("dark", (.030, .031, .035), .42, 0, .06, .03)
    M["black"] = surf("black", (.012, .012, .014), .5, 0, .05, .05)
    M["anod"] = surf("anod", (.026, .027, .031), .36, 0, .05, .06)
    M["ceramic"] = surf("ceramic", (.052, .054, .060), .24, 0, .04, .03); M["ceramic2"] = surf("ceramic2", (.095, .096, .10), .30, 0, .04, .03)
    M["resin"] = surf("resin", (.016, .016, .018), .20, 0, .05, .05)
    M["blackox"] = surf("blackox", (.05, .05, .055), .30, .6, .05, .08)
    M["copper"] = surf("copper", (.82, .36, .20), .28, 1, .05, .05)
    M["invar"] = surf("invar", (.50, .48, .46), .30, 1, .05, .04)
    M["edge"] = surf("edge", (.66, .62, .60), .20, 1, .03, .2); M["blade_edge"] = surf("blade_edge", (.48, .46, .46), .36, 1, .03, .2)       # the rims of the strips shine softly along their length, no sparks
    M["glass"] = surf("glass", (.01, .012, .02), .03, 0, 0, tint=0)
    M["ink"] = surf("ink", (.018, .018, .02), .6, 0, 0, tint=0, spec=.2); M["inkw"] = surf("inkw", (.62, .62, .60), .5, 0, 0, tint=0); M["frost"] = surf("frost", (.80, .52, .38), .6, 0, 0, tint=0)
    M["amber"], M["amber2"] = K.amber("amber", .17, .58), K.amber("amber2", .035, .80)                                       # one glass everywhere: ground faces, polished faces
    M["amber3"], M["amber4"] = K.amber("amber3", .30, .35), K.amber("amber4", .05, .60)
    M["mirror"] = K.mirror("mirror", (.66, .665, .68), foot=1.25)
    M["facet"] = optics_illum.band_mirror("facet", flash=((1, 2.0), (4, 1.7), (8, 1.25), (13, 1.0), (22, 1.0), (30, .5)), dark=(140, 150))
    M["button"] = K.mirror("button", (.40, .40, .43), haze=.05, haze_rough=.20)
    M["button_a"] = optics_illum.star_mirror("button_a", P["FF"], (.40, .40, .43), (30.0, 1.35), (5.0, 1.2), 1.25, 13.0, (1.3, 1.25), (0, 4.0), shuffle=2.4, others=.05)
    M["button_b"] = optics_illum.star_mirror("button_b", P["FF"], (.40, .40, .43), (30.0, 1.6), (5.0, 1.4), .85, 4.0, (.55, 1.1), (0, 4.0), shuffle=2.8, others=.05)
    M["cab_black"] = surf("cab_black", (.018, .018, .02), .38, 0, .04, .1)
    M["cab_white"] = surf("cab_white", (.66, .66, .64), .42, 0, .04, .1)
    M["cab_orange"] = surf("cab_orange", (.72, .20, .032), .40, 0, .04, .1)
    M["ptfe"] = surf("ptfe", (.74, .74, .72), .4, 0, .04, .1)
    M["kapton"] = surf("kapton", (.62, .22, .03), .22, 0, .05, .06)
    M["wafer"] = wafer_material()
    return M


def wafer_material():
    """The end of the light path: a dark polished wafer and on it the small bright arc, 26 mm long, soft across, fading at both ends. Belly toward -x."""
    m = bpy.data.materials.new("wafer"); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, g, e, ad = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeBsdfAnisotropic"), x.new("ShaderNodeEmission"), x.new("ShaderNodeAddShader")
    px, py, _ = x.xyz(x.new("ShaderNodeNewGeometry").outputs["Position"])
    g.inputs["Roughness"].default_value = .05; g.inputs["Color"].default_value = (.17, .165, .18, 1)
    d = x.m("ABSOLUTE", x.m("SUBTRACT", x.m("SQRT", x.m("ADD", x.m("POWER", x.m("SUBTRACT", px, 33.0), 2.0), x.m("MULTIPLY", py, py))), 33.0)); y_ = x.m("ABSOLUTE", py)
    # profile, colour and strength at the last frame are those of slit_light() in shots/wafer_optics.py, whose first frame shows the same arc
    s = x.m("MULTIPLY", x.m("ADD", x.m("EXPONENT", x.m("MULTIPLY", x.m("MULTIPLY", d, d), -1.45)), x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", d, -.75)), .10)), x.m("POWER", x.ramp(y_, 9.8, 13.1, 1, 0), .7)); hot = x.new("ShaderNodeValue").outputs[0]
    for f, w in ((130, 6.0), (146, 8.0), (156, 12.2)):
        hot.default_value = w; hot.keyframe_insert("default_value", frame=f)
    x.K.new(x.v("SCALE", (.42, .16, 1.0), scale=x.m("MULTIPLY", s, hot)), e.inputs[0]); near = x.new("ShaderNodeValue").outputs[0]
    for f, w in ((147, 1.0), (152, 0.0)):                                                  # at the very end nothing is left but the arc itself: it lights nothing, the wafer mirrors nothing
        near.default_value = w; near.keyframe_insert("default_value", frame=f); g.inputs["Color"].default_value = (.17 * w, .165 * w, .18 * w, 1); g.inputs["Color"].keyframe_insert("default_value", frame=f)
    x.K.new(x.m("MAXIMUM", x.new("ShaderNodeLightPath").outputs["Is Camera Ray"], near), e.inputs[1])
    x.K.new(g.outputs[0], ad.inputs[0]); x.K.new(e.outputs[0], ad.inputs[1]); x.K.new(ad.outputs[0], out.inputs[0]); return m


# ----------------------------------------------------------------------- light
def panel(name, loc, power, color, sx, sy=None, aim=None, singular=False, spread=None, away=None, cone=None, iris=None):
    """Soft box as an emitting sheet. Same units as an area lamp, but a sheet knows which ray found it: polished mirrors look past it."""
    m = bpy.data.materials.new("lamp_" + name); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "FRONT"
    out, e, lp, geo = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeEmission"), x.new("ShaderNodeLightPath"), x.new("ShaderNodeNewGeometry")
    L = power / (4 * (sx * sy if sy else math.pi / 4 * sx * sx)); k = x.m("SUBTRACT", 1.0, geo.outputs["Backfacing"]); mean = 1.0
    if not singular:
        k = x.m("MULTIPLY", k, x.m("SUBTRACT", 1.0, lp.outputs["Is Singular Ray"]))
    if spread:                                                                             # honeycomb: narrower and stronger, as Cycles does it
        h = math.radians(spread) / 2; te = math.tan(h); mean = .4 * te / (te - h)
        c = x.m("MAXIMUM", x.m("ABSOLUTE", x.v("DOT_PRODUCT", geo.outputs["Normal"], geo.outputs["Incoming"])), 1e-3)
        tn = x.m("DIVIDE", x.m("SQRT", x.m("MAXIMUM", x.m("SUBTRACT", 1.0, x.m("MULTIPLY", c, c)), 0.0)), c)
        k = x.m("MULTIPLY", k, x.m("MAXIMUM", x.m("MULTIPLY", x.m("SUBTRACT", te, tn), 1 / (te - h) / mean), 0.0))
    if away is not None:                                                                   # a flag beside the lamp: nothing goes that way
        k = x.m("MULTIPLY", k, x.ramp(x.v("DOT_PRODUCT", geo.outputs["Incoming"], tuple(unit(away))), .28, .50, 1, 0, True))
    if cone:                                                                               # shines only this far off its axis: full up to the first angle, nothing beyond the second
        k = x.m("MULTIPLY", k, x.ramp(x.m("ABSOLUTE", x.v("DOT_PRODUCT", geo.outputs["Normal"], geo.outputs["Incoming"])), math.cos(math.radians(cone[1])), math.cos(math.radians(cone[0])), 0, 1, True))
    if iris:                                                                               # a hole in a black card: height of the card, radius up to which it is open, radius where it is closed, what still comes through
        z0, r0, r1, rest = iris; pos, inc = x.xyz(geo.outputs["Position"]), x.xyz(geo.outputs["Incoming"]); t = x.m("DIVIDE", x.m("SUBTRACT", z0, pos[2]), inc[2])
        xy = [x.m("ADD", pos[i], x.m("MULTIPLY", inc[i], t)) for i in (0, 1)]; k = x.m("MULTIPLY", k, x.ramp(x.m("SQRT", x.m("ADD", x.m("MULTIPLY", xy[0], xy[0]), x.m("MULTIPLY", xy[1], xy[1]))), r0, r1, 1, rest, True))
    e.inputs[0].default_value = (*(v * L * mean for v in color), 1); x.K.new(k, e.inputs[1]); x.K.new(e.outputs[0], out.inputs[0])       # brightness sits in the colour: the light tree reads it there
    b = Build(); a_ = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    v = np.c_[sx / 2 * np.cos(a_), sx / 2 * np.sin(a_), 0 * a_] if not sy else np.array([[-sx / 2, -sy / 2, 0], [sx / 2, -sy / 2, 0], [sx / 2, sy / 2, 0], [-sx / 2, sy / 2, 0]], float)
    b.add(v, np.tile([0, 0, -1.0], (len(v), 1)), np.arange(len(v))[::-1], [len(v)], m); ob = b.object("lamp_" + name)
    ob.location = loc; ob.visible_camera = ob.visible_shadow = False
    ob["lamp"] = [float(power), *map(float, color), float(sx), float(sy or 0), float(spread or 180)]
    if aim is not None:
        ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = look_quat(loc, aim)
    return ob


def lamp(name, kind, loc, power, color, size=1.0, size_y=None, aim=None, singular=False, spot=None, spread=None, away=None, cone=None, iris=None):
    if kind == "AREA":
        return panel(name, loc, power, color, size, size_y, aim, singular, spread, away, cone, iris)
    l = bpy.data.lights.new(name, kind); l.energy = power; l.color = color; l.shadow_soft_size = size
    if spot:
        l.spot_size, l.spot_blend = math.radians(spot[0]), spot[1]
    ob = bpy.data.objects.new(name, l); ob.location = loc; bpy.context.scene.collection.objects.link(ob); ob.visible_camera = False
    if aim is not None:
        ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = look_quat(loc, aim)
    return ob


def mirrored_wall(name, loc, aim, sx, sy, level=.22, sheen=(60.0, 70.0, 150.0), edge=-28.0, tilt=0.0, cables=(112.0, 60.0), lip=.55, thick=1.0, near=230.0):
    """What a polished projection mirror shows: the lit machine wall across from it, a plate with a soft sheen, the joint to the next plate, a hanging cable bundle.
    A flat picture that only this one perfect mirror sees (rays that start within `near` of `aim`), hence sharp and free of noise. Millimetres on the card."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, e, tr, mx = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeEmission"), x.new("ShaderNodeBsdfTransparent"), x.new("ShaderNodeMixShader")
    u0, v, _ = x.xyz(x.new("ShaderNodeTexCoord").outputs["Object"]); u = x.m("ADD", u0, x.m("MULTIPLY", v, tilt))

    def bell(mid, a, b):
        d = x.m("SUBTRACT", u, mid); d = x.m("MAXIMUM", x.m("DIVIDE", d, -a), x.m("DIVIDE", d, b)); return x.m("EXPONENT", x.m("MULTIPLY", x.m("MULTIPLY", d, d), -1.0))
    near_plate = x.m("ADD", x.m("MULTIPLY", bell(*sheen), level), .04); far_plate = x.m("ADD", x.m("MULTIPLY", bell(edge - 60, 90, 60), level * .30), .025)
    side = x.m("GREATER_THAN", u, edge); k = x.m("ADD", x.m("MULTIPLY", near_plate, side), x.m("MULTIPLY", far_plate, x.m("SUBTRACT", 1.0, side)))
    joint = x.m("MULTIPLY", x.ramp(u, edge - 4, edge - 2, 0, 1, True), x.ramp(u, edge - .5, edge + 1.5, 1, 0, True)); shine = bell(edge + 2.5, 1.3, 1.3)
    c = x.v("SCALE", WHITE, scale=x.m("ADD", x.m("MULTIPLY", k, x.m("SUBTRACT", 1.0, x.m("MULTIPLY", joint, .97))), x.m("MULTIPLY", shine, lip)))
    for i, col in enumerate(((.34, .09, .015), (.39, .39, .37), (.018, .018, .02), (.39, .39, .37))):
        way = x.m("ADD", cables[0] + 4.6 * thick * i, x.m("MULTIPLY", x.m("SINE", x.m("ADD", x.m("DIVIDE", v, cables[1]), .3 * i)), 5.0)); q = x.m("DIVIDE", x.m("SUBTRACT", u, way), 2.2 * thick)
        round_ = x.m("ADD", .1, x.m("MULTIPLY", x.m("SQRT", x.m("MAXIMUM", x.m("SUBTRACT", 1.0, x.m("MULTIPLY", q, q)), 0.0)), .75)); on = x.ramp(x.m("ABSOLUTE", q), 1.0, 1.25, 1, 0, True)
        c = x.v("ADD", x.v("SCALE", c, scale=x.m("SUBTRACT", 1.0, on)), x.v("SCALE", col, scale=x.m("MULTIPLY", on, round_)))
    x.K.new(c, e.inputs[0]); lp, geo = x.new("ShaderNodeLightPath"), x.new("ShaderNodeNewGeometry"); start = x.v("ADD", geo.outputs["Position"], x.v("SCALE", geo.outputs["Incoming"], scale=lp.outputs["Ray Length"]))
    x.K.new(x.m("MULTIPLY", lp.outputs["Is Singular Ray"], x.m("LESS_THAN", x.v("DISTANCE", start, tuple(aim)), near)), mx.inputs[0]); x.K.new(tr.outputs[0], mx.inputs[1]); x.K.new(e.outputs[0], mx.inputs[2]); x.K.new(mx.outputs[0], out.inputs[0])
    b = Build(); b.quads([[[-sx / 2, -sy / 2, 0], [sx / 2, -sy / 2, 0], [sx / 2, sy / 2, 0], [-sx / 2, sy / 2, 0]]], m); o = b.object("lamp_" + name); o.location = loc; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(loc, aim)
    o.visible_camera = o.visible_shadow = o.visible_diffuse = o.visible_transmission = False; return o


def light(M):
    A = lambda n, loc, pw, col, sx, sy, aim, spread=None, **kw: lamp(n, "AREA", loc, pw, col, sx, sy, aim=aim, spread=spread, **kw)
    ax = unit(P["FF"] - P["IF"]); D = V(150, 0, 90)                                         # the dish and what lights it stand here
    # the source: its light leaves only in the cone toward the dish
    lamp("star", "SPOT", P["IF"] + ax * 2, 7.0e6, (.90, .85, 1.0), 3.0, aim=P["FF"], spot=(31, .12))
    lamp("dish", "SPOT", P["FF"] + V(0, 0, -30), 1.0e7, (.90, .85, 1.0), 70.0, aim=P["PF"], spot=(25, .5))
    # field mirrors: edges of the blades, rim of the dish, a graze over its floor
    A("blades", tuple(V(300, 40, 1064) + D), 1.7e5, WHITE, 20, 420, tuple(V(640, 0, 1092) + D))
    A("blades2", tuple(V(420, -520, 860) + D), 4.0e5, WHITE, 260, 160, tuple(V(560, 0, 1090) + D))
    A("dish_left", tuple(V(330, -260, 940) + D), 2.6e4, COOL, 240, 60, tuple(V(620, 0, 1095) + D))
    A("dish_back", tuple(V(1010, 270, 1000) + D), 7.0e5, COOL, 160, 160, tuple(V(690, 60, 1090) + D))
    A("dish_front", tuple(V(900, -420, 720) + D), 2.4e5, WHITE, 260, 160, tuple(V(640, -40, 1090) + D), 100)
    # reticle stage from below: one pool of light, two edges
    A("under_l", (-260, 170, 1180), 5.2e5, WHITE, 260, 160, (95, -20, 1430))
    A("under_r", (470, 210, 1130), 3.4e5, COOL, 200, 120, (95, 0, 1430))
    A("stage_side", (95, 260, 1240), 2.1e5, COOL, 300, 40, (95, 0, 1415))
    A("stage_far", (-520, 60, 1290), 2.0e5, COOL, 60, 300, (95, 0, 1415))
    A("coils", (-60, -300, 1390), 5.0e4, (1.0, .98, .95), 60, 60, (95, 0, 1425))                       # copper of the near motor
    A("stage_front", (300, -520, 1270), 2.0e5, WHITE, 300, 60, (95, 0, 1415), 100)
    A("spill", (94, 0, 1408), 2.4e3, (.72, .58, 1.0), 7, 92, (94, 0, 1500))                             # what the arc of light sheds on its surroundings
    A("slit", (95, 0, 1405), 1.3e5, (.88, .84, 1.0), 10, 110, (20, 0, 700), away=(1, 0, 0), cone=(34, 52))
    # projection box: light grazing the plates, a low lamp drawing the edges, narrow ones on the glass
    A("wall_top", (40, 120, 1395), 4.6e5, COOL, 700, 60, (40, 300, 700), 120)
    A("wall_graze", (-120, 150, 1380), 2.8e5, COOL, 900, 40, (-120, 306, 900))
    A("wall_low", (-330, 230, 720), 2.0e5, COOL, 120, 120, (-110, 0, 800))
    A("end_wall", (-690, -410, 760), 3.6e5, COOL, 40, 900, (-790, 100, 760), away=(-1, 0, 0))
    A("end_top", (-520, -330, 1340), 3.4e5, COOL, 300, 60, (-790, 60, 1290), 84)                       # what stands behind the stage while we sink away from it
    A("service", (-60, 420, 1430), 9.0e5, (.50, .66, 1.0), 1300, 80, (-60, 420, 200))
    A("glass_top", (-160, -120, 1385), 5.0e5, WHITE, 160, 160, (-110, -20, 840), 50)
    A("glass_left", (-640, -200, 1340), 4.0e5, COOL, 160, 160, (-200, 60, 760), 80)
    A("glass_side", (-330, -430, 880), 1.35e5, WHITE, 90, 90, (-96, -40, 810), 50)                       # from mirror height: shape on the lobed body
    A("m1_rim", (-430, 190, 1010), 9.0e4, WHITE, 60, 160, (-96, 0, 850), 90)
    A("edges", (330, -330, 640), 8.8e4, COOL, 160, 240, (-50, -10, 700), 66)
    A("back_rake", (250, 170, 700), 6.0e4, WHITE, 60, 160, (0, 0, 650))
    A("m6_back", (140, 240, 810), 4.5e4, WHITE, 160, 40, (20, -20, 650), 90)
    A("m6_grad", (400, -140, 960), 6.0e4, WHITE, 120, 120, (60, -40, 640), 60)
    A("key", (-50, 236, 1350), 2.4e5, WHITE, 220, 120, (-70, -30, 780), 64)
    A("rake_l", (-450, -420, 1390), 4.2e5, COOL, 260, 200, (-380, 60, 760), 80)
    A("fill", (-250, -620, 1050), 1.8e5, COOL, 420, 420, (-160, 100, 780))
    A("corner", (-690, -770, 800), 8.5e4, COOL, 40, 900, (-790, -470, 860), away=(-1, 0, 0))
    mirrored_wall("wall_m1", (-485, 158, 860), tuple(P["M1"]), 560, 300); mirrored_wall("wall_m2", (-605, 75, 755), tuple(P["M2"]), 560, 460, level=.18, sheen=(40.0, 60.0, 130.0), edge=-40.0, tilt=.30, cables=(88.0, 60.0), lip=.22, thick=1.7)
    # floor: long low light from the wall side, a soft one on the button mirror, one over the funnel
    A("m5_key", (-420, -300, 640), 2.2e5, WHITE, 160, 160, (-204, 0, 318), 70)
    A("floor_key", (-560, -380, 640), 1.2e5, COOL, 240, 240, (-150, -60, 104), 80)
    A("floor_low", (620, 210, 330), 2.6e5, WHITE, 40, 240, (180, -80, 120), 110)
    A("floor_front", (120, -700, 560), 2.2e5, COOL, 500, 60, (180, -300, 110), 100)
    A("pupil_rim", (640, 250, 640), 2.0e5, WHITE, 200, 60, (384, 0, 300), 80)
    # inside the funnel: two strips whose reflections stand as wedges on the turned rings, and what the slit sheds on them
    A("cone_a", (120, 190, 330), 1.2e5, WHITE, 26, 210, (0, 0, 62), 60, iris=(122, 96, 108, .16))            # both shine into the funnel, hardly onto the flat rim around it
    A("cone_b", (-170, -130, 420), 1.0e5, COOL, 30, 200, (0, 0, 70), 60, iris=(122, 96, 108, .30))
    A("throat", (4, 0, 4.0), 1.5e3, (.78, .67, 1.0), 3.4, 24, (4, 0, 200))

    # lamps that give next to nothing to a part of the shot are off there: fewer lights, less noise; they fade over five frames, never cut, and slowly where one sees what they light
    SLOW = dict(end_top=16, under_l=15, under_r=17, stage_side=17, stage_far=17, stage_front=17)
    for n, (f0, f1) in dict(star=(0, 40), dish=(100, 149), blades=(0, 36), blades2=(0, 40), dish_left=(0, 40), dish_back=(0, 40), dish_front=(0, 40), under_l=(0, 88), under_r=(0, 92), stage_side=(6, 90), stage_far=(6, 92), stage_front=(6, 92), coils=(6, 72), spill=(16, 60), slit=(16, 130),
                            end_top=(40, 86), glass_top=(40, 130), glass_left=(36, 130), glass_side=(48, 120), m1_rim=(48, 120), edges=(56, 130), back_rake=(76, 138), m6_back=(76, 138), m6_grad=(76, 138), corner=(20, 110), key=(40, 138), rake_l=(30, 138), fill=(30, 138),
                            m5_key=(92, 140), floor_key=(92, 152), floor_low=(92, 150), floor_front=(92, 146), pupil_rim=(92, 146), cone_a=(100, 153), cone_b=(100, 153), throat=(100, 153), wall_top=(0, 142), wall_graze=(0, 142), wall_low=(20, 142), end_wall=(0, 142), service=(0, 146)).items():
        o = bpy.data.objects.get("lamp_" + n) or bpy.data.objects[n]
        for f in (F0 - 1, f0, f1):
            o.hide_render = not f0 <= f < f1; o.keyframe_insert("hide_render", frame=f)
        lit = o.type == "LIGHT"; e = o.data if lit else next(q for q in o.data.materials[0].node_tree.nodes if q.type == "EMISSION").inputs[0]; c = o.data.energy if lit else np.array(e.default_value[:3])
        for f, g in ([(f0, .02), (f0 + 5, 1)] if f0 > 0 else [(1, 2.2), (6, 1.6), (13, 1)] if n in ("star", "dish_back", "blades2") else [(0, 1)]) + ([(f1 - 1 - SLOW.get(n, 5), 1), (f1 - 1, .02)] if f1 < F1 else []):      # the flash of the source is still fading when the shot begins
            if lit: e.energy = c * g; e.keyframe_insert("energy", frame=f)
            else: e.default_value = (*(c * g), 1); e.keyframe_insert("default_value", frame=f)
        solid = ([(f0, 0), (f0 + 16, 1)] if 40 <= f0 <= 76 else []) + ([(f1 - 1 - SLOW[n], 1), (f1 - 1, 0)] if n in SLOW else [])
        if solid and not lit:                                                              # a lamp is a sheet in the way of the others: it must not step into their light from one frame to the next
            T, K = o.data.materials[0].node_tree.nodes, o.data.materials[0].node_tree.links; em = next(q for q in T if q.type == "EMISSION"); end = next(q for q in T if q.type == "OUTPUT_MATERIAL")
            tr, ad = T.new("ShaderNodeBsdfTransparent"), T.new("ShaderNodeAddShader"); K.new(em.outputs[0], ad.inputs[0]); K.new(tr.outputs[0], ad.inputs[1]); K.new(ad.outputs[0], end.inputs[0])
            for f, q in solid:
                tr.inputs[0].default_value = (1 - q, 1 - q, 1 - q, 1); tr.inputs[0].keyframe_insert("default_value", frame=f)


def _fcurves(idb):
    ad = idb.animation_data
    if not ad or not ad.action:
        return []
    act = ad.action
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        return list(act.fcurves)
    out = []
    for lay in getattr(act, "layers", []):
        for st in lay.strips:
            for bag in getattr(st, "channelbags", []):
                out += list(bag.fcurves)
    return out


FOCUS = {1: 308, 6: 324, 11: 348, 16: 384, 20: 436, 23: 520, 26: 720, 29: 930, 31: 965, 36: 928, 41: 890, 46: 858, 51: 848, 57: 848, 62: 882, 66: 893, 71: 868, 76: 836, 81: 798, 86: 748, 91: 652, 96: 702, 101: 749, 106: 768, 111: 800, 116: 806, 121: 782, 126: 716, 129: 662, 132: 618, 136: 590, 139: 470, 141: 380, 146: 184, 151: 80, 156: 60}
STOP = {1: .019, 18: .020, 25: .024, 31: .022, 38: .016, 46: .015, 60: .0125, 80: .0110, 104: .0110, 122: .013, 138: .015, 156: .020}      # f/9 to f/20 at true scale: the walls fall soft behind the mirrors


def camera_fn():
    p, sub, stop = pl.camera_path(), spline(FOCUS), spline(STOP)

    def fn(f):
        loc, r, lens = p(f); q = r.as_quat(); s = float(np.clip(sub(f), 40, 900))
        return dict(loc=loc, quat=Quaternion((q[3], q[0], q[1], q[2])), lens=lens, subject=s, focus=s, fstop=float(stop(f)))
    return fn


def moving(ob_list, parent):
    for o in ob_list:
        o.parent = parent


def build():
    sc = bpy.context.scene; c = sc.cycles
    c.transparent_max_bounces, c.max_bounces, c.glossy_bounces, c.diffuse_bounces, c.transmission_bounces = 8, 8, 5, 2, 7
    sh = {0: .28, 14: .30, 22: .38, 30: .34, 38: .26, 60: .25, 104: .25, 112: .32, 121: .28, 130: .30, 138: .38, 150: .36, 156: .30}      # short enough that small things keep their shape, long enough that nothing strobes
    for f in range(F0 - 1, F1 + 2):
        sc.render.motion_blur_shutter = float(np.interp(f, sorted(sh), [sh[k] for k in sorted(sh)])); sc.render.keyframe_insert("motion_blur_shutter", frame=f)
    M = materials(); lib = Library(M)
    for fn in (optics_illum.field_facets, optics_illum.pupil_facets, optics_illum.baffle, optics_tower.tower, optics_tower.wall, optics_tower.side, optics_tower.floor, optics_reticle.rails):
        fn(M).finish(fn.__name__, lib)
    root = bpy.data.objects.new("stage", None); sc.collection.objects.link(root); before = set(sc.objects)
    optics_reticle.stage(M).finish("stage", lib); moving([o for o in sc.objects if o not in before and o.parent is None and not o.name.startswith("lib_")], root)
    for f in range(F0 - 1, F1 + 2):
        root.location = P["RET"] + V(RET_X(f), 0, 0); root.keyframe_insert("location", frame=f)
    for fc in _fcurves(root):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    light(M)
    for ob in list(sc.collection.objects):
        if ob.name.startswith("lib_"):
            bpy.data.objects.remove(ob)
    bake_camera(camera_fn(), F0, F1, unit_m=.001, clip=(1.0, 9000))
    if os.environ.get("OPTICS_AUDITION"):                                                 # one light group per lamp, so that lamps can be mixed after rendering
        exec(compile(open(os.environ["OPTICS_AUDITION"]).read(), "audition", "exec"), dict(globals(), M=M))
    if os.environ.get("OPTICS_CLAY"):                                                     # layout check: flat grey light, everything sharp
        world_bg().inputs[1].default_value = .35; world_bg().inputs[0].default_value = (1, 1, 1, 1); sc.camera.data.dof.use_dof = False
        for o in sc.objects:
            o.hide_render = o.hide_render or o.name.startswith(("beam", "if_"))
