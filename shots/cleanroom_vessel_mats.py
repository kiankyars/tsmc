"""Part of the light source's vessel behind the service window: taken over from the next shot (source.py), so that both sides of the join show the same thing.

Written by a script; only what cleanroom_vessel.py needs."""
import math
import numpy as np
import bpy
from fab.mats import pbr
from . import cleanroom_vessel_time as T
from . import cleanroom_vessel_parts as P

P0 = 6.0e6                      # source lamp

def mirror(name, col, rough=0.0, edge=1.0):
    m = bpy.data.materials.new(name); b = m.node_tree.nodes["Principled BSDF"].inputs
    b["Base Color"].default_value = (*col, 1); b["Metallic"].default_value = 1.0; b["Roughness"].default_value = rough
    return m

def emit(name, col, strength=1.0):
    m = bpy.data.materials.new(name); nt = m.node_tree; nt.nodes.clear()
    e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    e.inputs[0].default_value = (*col, 1); e.inputs[1].default_value = strength; nt.links.new(e.outputs[0], o.inputs[0])
    return m, e.inputs[1]

class Nodes:
    """Tiny helper to write shader graphs as expressions."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.nt = self.m.node_tree; self.N, self.K = self.nt.nodes, self.nt.links
        self.b = self.N["Principled BSDF"].inputs

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket): self.K.new(v, sock)
        else: sock.default_value = v

    def ma(self, op, *a):
        n = self.N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate(a): self.put(n.inputs[i], v)
        return n.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=.55, dist=0.0):
        n = self.N.new("ShaderNodeTexNoise"); self.K.new(vec, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value, n.inputs["Distortion"].default_value = scale, detail, rough, dist
        return n.outputs[0]

    def stretch(self, vec, s, off=None):
        n = self.N.new("ShaderNodeMapping"); self.K.new(vec, n.inputs[0]); n.inputs["Scale"].default_value = s
        if off is not None: self.K.new(off, n.inputs["Location"])
        return n.outputs[0]

    def ramp(self, v, a, b, lo=0.0, hi=1.0, kind="SMOOTHSTEP"):
        n = self.N.new("ShaderNodeMapRange"); n.interpolation_type = kind; self.K.new(v, n.inputs["Value"])
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = a, b
        self.put(n.inputs["To Min"], lo); self.put(n.inputs["To Max"], hi)
        return n.outputs[0]

    def mix(self, f, a, b):
        n = self.N.new("ShaderNodeMix"); n.data_type = "RGBA"; self.put(n.inputs[0], f)
        for i, v in ((6, a), (7, b)): self.put(n.inputs[i], (*v, 1) if isinstance(v, tuple) else v)
        return n.outputs[2]

    def bump(self, h, strength, dist):
        n = self.N.new("ShaderNodeBump"); n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.K.new(h, n.inputs["Height"]); self.K.new(n.outputs[0], self.b["Normal"])

    def coord(self, kind="Object"):
        return self.N.new("ShaderNodeTexCoord").outputs[kind]

def stained(name, steel=(.46, .46, .47), dull=(.27, .27, .275), bright=(.62, .615, .60), streak=(.09, .09, .010), amount=.52, rough=(.30, .60), per_object=False):
    """Satin stainless that has lived with tin vapour: grey bloom in long streaks, brighter metallic patches, uneven sheen."""
    q = Nodes(name); c = q.coord()
    if per_object:
        oi = q.N.new("ShaderNodeObjectInfo"); cx = q.N.new("ShaderNodeCombineXYZ")
        for i, k in enumerate((900.0, 431.0, 1733.0)): q.K.new(q.ma("MULTIPLY", oi.outputs["Random"], k), cx.inputs[i])
        st = q.stretch(c, streak, cx.outputs[0]); c2 = q.stretch(c, (1, 1, 1), cx.outputs[0])
    else:
        st, c2 = q.stretch(c, streak), c
    n1, n2, n3 = q.noise(st, 1.0, 5, .62, .3), q.noise(c2, .022, 4), q.noise(c2, .55, 4, .6)
    v = q.ma("ADD", q.ma("MULTIPLY", n1, .62), q.ma("MULTIPLY", n2, .38))
    mask = q.ramp(v, amount - .09, amount + .07); hi = q.ramp(v, amount + .13, amount + .20)
    col = q.mix(hi, q.mix(mask, steel, dull), bright)
    hs = q.N.new("ShaderNodeHueSaturation"); q.K.new(col, hs.inputs["Color"]); q.K.new(q.ramp(n3, .25, .75, .86, 1.12, "LINEAR"), hs.inputs["Value"])
    q.K.new(hs.outputs[0], q.b["Base Color"])
    r = q.ma("ADD", q.ramp(mask, 0, 1, rough[0], rough[1], "LINEAR"), q.ma("MULTIPLY", q.ma("SUBTRACT", n3, .5), .22))
    q.K.new(q.ma("SUBTRACT", r, q.ma("MULTIPLY", hi, .22)), q.b["Roughness"])
    q.b["Metallic"].default_value = .92
    q.bump(q.ma("ADD", q.ma("MULTIPLY", mask, .5), q.ma("MULTIPLY", n3, .5)), .35, .25)
    return q.m

def satin(name, base=.36, per_object=False):
    """Satin stainless in tin vapour: even, faintly wavy sheen, narrow run marks along the axis, and patches of fine metallic specks."""
    q = Nodes(name); c = q.coord(); off = None
    if per_object:
        oi = q.N.new("ShaderNodeObjectInfo"); cx = q.N.new("ShaderNodeCombineXYZ")
        for i, k in enumerate((900.0, 431.0, 1733.0)): q.K.new(q.ma("MULTIPLY", oi.outputs["Random"], k), cx.inputs[i])
        off = cx.outputs[0]
    c2 = q.stretch(c, (1, 1, 1), off)
    slow, run, fine, dots = q.noise(c2, .013, 3), q.noise(q.stretch(c, (.21, .21, .011), off), 1.0, 4, .6), q.noise(c2, .9, 3), q.noise(c2, .36, 5, .72)
    zone = q.ramp(slow, .46, .64); specks = q.ma("MULTIPLY", q.ramp(dots, .575, .63), q.ma("ADD", q.ma("MULTIPLY", zone, .85), .06)); runs = q.ramp(run, .50, .72, 0.0, .55)
    col = q.mix(specks, q.mix(runs, (base, base, base * 1.02), (base * .62, base * .62, base * .635)), (.62, .615, .60))
    hs = q.N.new("ShaderNodeHueSaturation"); q.K.new(col, hs.inputs["Color"])
    tone = q.ma("ADD", q.ramp(slow, .3, .7, .76, 1.12, "LINEAR"), q.ma("MULTIPLY", q.ma("SUBTRACT", fine, .5), .22))
    if not per_object:                                                                     # no two of the 16 liner panels have quite the same tone
        sx = q.N.new("ShaderNodeSeparateXYZ"); q.K.new(c, sx.inputs[0]); wn = q.N.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "1D"
        q.K.new(q.ma("FLOOR", q.ma("MULTIPLY", q.ma("ARCTAN2", sx.outputs[1], sx.outputs[0]), 8 / math.pi)), wn.inputs["W"]); tone = q.ma("MULTIPLY", tone, q.ramp(wn.outputs[0], 0, 1, .93, 1.05, "LINEAR"))
    q.K.new(tone, hs.inputs["Value"])
    q.K.new(hs.outputs[0], q.b["Base Color"]); q.b["Metallic"].default_value = .94
    r = q.ma("ADD", q.ramp(slow, .3, .7, .31, .43, "LINEAR"), q.ma("MULTIPLY", q.ma("SUBTRACT", fine, .5), .16))
    q.K.new(q.ma("ADD", r, q.ma("SUBTRACT", q.ma("MULTIPLY", runs, .16), q.ma("MULTIPLY", specks, .15))), q.b["Roughness"])
    return q.m

def turned(name, col=(.55, .55, .565), rough=.26, aniso=.65, stain=.0):
    """Lathe-turned stainless: fine grooves around the axis, stretched highlights. Needs the UVs made by Rig.lathe."""
    q = Nodes(name); uv = q.coord("UV"); ob = q.coord()
    g = q.noise(q.stretch(uv, (.004, 2.4, 1)), 1.0, 3, .7); g2 = q.noise(q.stretch(uv, (.0015, .22, 1)), 1.0, 2); n = q.noise(ob, .03, 4)
    f = q.noise(ob, .6, 3)
    mask = q.ramp(n, .52, .70, 0.0, stain)
    c = q.mix(mask, col, (.27, .27, .275))
    hs = q.N.new("ShaderNodeHueSaturation"); q.K.new(c, hs.inputs["Color"]); q.K.new(q.ma("ADD", q.ramp(g2, .3, .7, .90, 1.08, "LINEAR"), q.ma("MULTIPLY", q.ma("SUBTRACT", f, .5), .10)), hs.inputs["Value"])
    q.K.new(hs.outputs[0], q.b["Base Color"]); q.b["Metallic"].default_value = 1.0
    q.K.new(q.ma("ADD", q.ma("ADD", q.ramp(g, .3, .7, rough - .06, rough + .07, "LINEAR"), q.ma("MULTIPLY", q.ma("SUBTRACT", f, .5), .10)), q.ma("MULTIPLY", mask, .22)), q.b["Roughness"])
    q.b["Anisotropic"].default_value = aniso
    t = q.N.new("ShaderNodeTangent"); t.direction_type = "UV_MAP"; q.K.new(t.outputs[0], q.b["Tangent"])
    q.bump(g, .10, .02)
    return q.m

def bowl_material():
    """Black chrome. The lens sees the exact ellipsoid. The tin hangs in the near focus, where an exact ellipsoid shows nothing but the exit hole, one even tone;
    for it alone the mirror behaves like a slightly less perfect bowl and shows the dim vessel: far end in the middle, ports and fins towards its rim."""
    q = Nodes("bowl"); q.b["Metallic"].default_value = 1.0; q.b["Roughness"].default_value = 0.0
    val = lambda label, v: (lambda n: (setattr(n, "label", label), setattr(n.outputs[0], "default_value", v), n.outputs[0])[2])(q.N.new("ShaderNodeValue"))

    def vm(op, a, b=None, sc=None, o=0):
        n = q.N.new("ShaderNodeVectorMath"); n.operation = op; q.K.new(a, n.inputs[0])
        if b is not None: q.K.new(b, n.inputs[1])
        if sc is not None: q.put(n.inputs["Scale"], sc)
        return n.outputs[o]
    on = val("tin sees the vessel", 0.0)
    far, near, power = val("far", 1100.0), val("near", 120.0), val("power", 1.0)
    g = q.N.new("ShaderNodeNewGeometry"); sx = q.N.new("ShaderNodeSeparateXYZ"); q.K.new(g.outputs["Position"], sx.inputs[0]); x, y = sx.outputs[0], sx.outputs[1]
    # only light on its way to the tin: a path that is not the lens's own and whose line passes the near focus closely
    miss = vm("LENGTH", vm("SUBTRACT", g.outputs["Position"], vm("SCALE", g.outputs["Incoming"], sc=vm("DOT_PRODUCT", g.outputs["Position"], g.outputs["Incoming"], o=1))), o=1)
    tin = q.ma("MULTIPLY", q.ma("SUBTRACT", 1.0, q.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]), q.ma("LESS_THAN", miss, 4.0))
    fac = q.ma("MULTIPLY", on, tin)
    r = q.ma("SQRT", q.ma("ADD", q.ma("MULTIPLY", x, x), q.ma("MULTIPLY", y, y)))
    u = q.ma("MINIMUM", q.ma("MAXIMUM", q.ma("DIVIDE", q.ma("SUBTRACT", r, T.R_HOLE), T.R_RIM - T.R_HOLE), 0.0), 1.0)
    z = q.ma("ADD", near, q.ma("MULTIPLY", q.ma("SUBTRACT", far, near), q.ma("POWER", q.ma("SUBTRACT", 1.0, u), power)))       # height on the wall that this ring of the bowl shows
    k = q.ma("DIVIDE", q.ma("SUBTRACT", 400.0, q.ma("MULTIPLY", z, .30)), r)
    t = q.N.new("ShaderNodeCombineXYZ"); q.K.new(q.ma("MULTIPLY", x, k), t.inputs[0]); q.K.new(q.ma("MULTIPLY", y, k), t.inputs[1]); q.K.new(z, t.inputs[2])
    half = vm("ADD", vm("NORMALIZE", vm("SUBTRACT", t.outputs[0], g.outputs["Position"])), g.outputs["Incoming"])
    nn = q.N.new("ShaderNodeMix"); nn.data_type = "VECTOR"; q.K.new(fac, nn.inputs[0]); q.K.new(g.outputs["Normal"], nn.inputs[4]); q.K.new(vm("NORMALIZE", half), nn.inputs[5])
    q.K.new(vm("NORMALIZE", nn.outputs[1]), q.b["Normal"])
    dim = q.N.new("ShaderNodeMix"); dim.data_type = "RGBA"; q.K.new(fac, dim.inputs[0]); dim.inputs[6].default_value = (.55, .553, .56, 1); dim.inputs[7].default_value = (*TIN_VIEW, 1)
    q.K.new(dim.outputs[2], q.b["Base Color"])
    # light of its own, for the lens only: the violet sheen around the star in the wide view, and later the answer of the great mirror to every single shot
    sheen, answer, fins = val("sheen", 0.0), val("answer", 0.0), val("fins", 0.0)
    cr = q.N.new("ShaderNodeValToRGB"); cr.color_ramp.interpolation = "EASE"
    while len(cr.color_ramp.elements) < len(RINGS): cr.color_ramp.elements.new(.5)
    for e, (a, v) in zip(cr.color_ramp.elements, RINGS): e.position = a; e.color = (v, v, v, 1)
    q.K.new(u, cr.inputs[0]); cc = q.N.new("ShaderNodeCombineXYZ")
    a = q.ma("MULTIPLY", q.ma("ARCTAN2", y, x), 112 / (2 * math.pi)); wn = q.N.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "1D"; q.K.new(q.ma("FLOOR", a), wn.inputs["W"])          # the fins of the vessel, mirrored: rays towards the hole, no two alike
    t_ = q.ma("ABSOLUTE", q.ma("SUBTRACT", q.ma("FRACT", a), .5)); ray = q.ma("MULTIPLY", q.ma("ADD", q.ma("MULTIPLY", q.ramp(t_, .17, .02), .80), q.ma("MULTIPLY", q.ramp(t_, .48, .10), .42)), q.ma("ADD", .30, q.ma("MULTIPLY", wn.outputs[0], 1.4)))
    ray = q.ma("ADD", 1.0, q.ma("MULTIPLY", q.ma("MULTIPLY", fins, q.ramp(u, .05, .32)), q.ma("SUBTRACT", q.ma("MULTIPLY", ray, 1.9), .70)))
    an = q.ma("MULTIPLY", q.ma("MULTIPLY", answer, cr.outputs[0]), ray)
    for i, (a, fall, b) in enumerate(((1.17, -102.0, .72), (.50, -88.0, .46), (1.50, -102.0, 1.0))):
        q.K.new(q.ma("ADD", q.ma("MULTIPLY", sheen, q.ma("MULTIPLY", q.ma("EXPONENT", q.ma("DIVIDE", r, fall)), a)), q.ma("MULTIPLY", an, b)), cc.inputs[i])
    q.K.new(cc.outputs[0], q.b["Emission Color"]); q.K.new(q.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"], q.b["Emission Strength"]); q.m.cycles.emission_sampling = "NONE"
    return q.m, dict(on=on, far=far, near=near, power=power, sheen=sheen, answer=answer, fins=fins)

RINGS = ((0, .50), (.035, .95), (.07, .62), (.15, .80), (.19, 1.0), (.23, .66), (.36, .74), (.40, .92), (.44, .58), (.60, .62), (.645, .80), (.69, .45), (.84, .40), (.90, .52), (1.0, .10))      # rings in the glow of the bowl: place between hole and rim, brightness

def hole_ring():
    """Steel around the hole in the bowl. The light of the star only catches it on one side: a closed bright ring made the star look like a pearl."""
    q = Nodes("hole_ring"); g = q.N.new("ShaderNodeNewGeometry"); sx = q.N.new("ShaderNodeSeparateXYZ"); q.K.new(g.outputs["Position"], sx.inputs[0])
    a = q.ma("COSINE", q.ma("SUBTRACT", q.ma("ARCTAN2", sx.outputs[1], sx.outputs[0]), .80)); w = q.ramp(a, .10, .95)
    q.K.new(q.mix(w, (.006, .006, .007), (.40, .40, .42)), q.b["Base Color"]); q.b["Metallic"].default_value = 1.0; q.b["Roughness"].default_value = .34
    return q.m

TIN_VIEW = (.30, .25, .42)              # tone of the vessel's second picture, the one that reaches the tin by way of the bowl
CAP_W = 62.0
CAP_R = ((0, 1.0), (16, .90), (24, .70), (29, .34), (31.2, .40), (32.4, 1.9), (33.8, 1.7), (35, .55), (46, .42), (47.4, .30), (49, 1.4), (51, 1.2), (53, .34), (72, .26), (74, .8), (76, .7), (79, .15), (95, .10))

def cap_material():
    """The cone around the intermediate focus. All collected light lands here, so it shines; near the plasma the whole bowl shows an enlarged
    picture of it. Around the opening: turned steps with bright lips, and two rows of slots (radius in mm, brightness)."""
    q = Nodes("cap"); q.b["Base Color"].default_value = (0, 0, 0, 1); q.b["Specular IOR Level"].default_value = 0
    g = q.N.new("ShaderNodeNewGeometry"); sx = q.N.new("ShaderNodeSeparateXYZ"); q.K.new(g.outputs["Position"], sx.inputs[0])
    r2 = q.ma("ADD", q.ma("MULTIPLY", sx.outputs[0], sx.outputs[0]), q.ma("MULTIPLY", sx.outputs[1], sx.outputs[1])); r = q.ma("SQRT", r2)
    cr = q.N.new("ShaderNodeValToRGB"); cr.color_ramp.interpolation = "EASE"; top = 2.0
    while len(cr.color_ramp.elements) < len(CAP_R): cr.color_ramp.elements.new(.5)
    for e, (x, v) in zip(cr.color_ramp.elements, CAP_R): e.position = x / 95; e.color = (v / top,) * 3 + (1,)
    q.K.new(q.ma("DIVIDE", r, 95.0), cr.inputs[0]); p = q.ma("MULTIPLY", cr.outputs[0], top)
    a = q.ma("ARCTAN2", sx.outputs[1], sx.outputs[0])
    for n, r0, r1, dark, slope, off in ((20, 35, 46, .35, 2.6, -.5), (10, 53, 72, .5, 5.0, -.8)):
        web = q.ma("MINIMUM", q.ma("MAXIMUM", q.ma("ADD", q.ma("MULTIPLY", q.ma("ABSOLUTE", q.ma("SINE", q.ma("MULTIPLY", a, float(n)))), slope), off), 0.0), 1.0)
        zone = q.ma("MULTIPLY", q.ma("GREATER_THAN", r, float(r0)), q.ma("LESS_THAN", r, float(r1)))
        p = q.ma("MULTIPLY", p, q.ma("SUBTRACT", 1.0, q.ma("MULTIPLY", zone, q.ma("MULTIPLY", q.ma("SUBTRACT", 1.0, web), 1.0 - dark))))
    v = q.N.new("ShaderNodeValue"); v.label = "blaze"
    q.b["Emission Color"].default_value = (.58, .34, 1.0, 1); q.K.new(q.ma("MULTIPLY", v.outputs[0], q.ma("MULTIPLY", p, q.ma("EXPONENT", q.ma("DIVIDE", r2, -CAP_W ** 2)))), q.b["Emission Strength"])
    q.m.cycles.emission_sampling = "NONE"
    return q.m, v.outputs[0]

def materials():
    m = {}
    m["steel"] = pbr("steel", (.56, .56, .57), .27, 1.0, breakup=.08, scale=.06, tint_var=.05)
    m["steel_turn"] = turned("steel_turn", stain=.26)
    m["screw"] = pbr("screw", (.30, .30, .305), .36, 1.0, breakup=.16, scale=.8, tint_var=.25)
    m["liner"] = satin("liner", .35)
    m["vane"] = satin("vane", .42, per_object=True)
    m["flange"] = stained("flange", steel=(.20, .20, .205), dull=(.10, .10, .104), bright=(.34, .34, .335), streak=(.05, .05, .05), amount=.52, rough=(.34, .60))
    m["tin_frozen"] = pbr("tin_frozen", (.64, .63, .61), .17, 1.0, breakup=.10, scale=1.2, tint_var=.10, bump=.25, bump_scale=2.2)
    m["black"] = pbr("black", (.012, .012, .013), .36, 0.0, breakup=.06, scale=.1)
    m["dark"] = pbr("dark", (.02, .02, .022), .6, 0.0)
    m["bore"] = pbr("bore", (.0012, .0012, .0014), .9, 0.0, breakup=0, tint_var=0, spec=.02); m["hole_ring"] = hole_ring()
    m["edge"] = pbr("edge", (.30, .30, .31), .35, 0.0, scale=.1)
    m["braid"] = pbr("braid", (.42, .42, .43), .38, 1.0, scale=.5, tint_var=.2, bump=.5, bump_scale=1.6)
    m["tin_wet"] = pbr("tin_wet", (.72, .71, .69), .08, 1.0, breakup=.06, scale=.04)
    m["window"] = pbr("window", (.004, .0015, .0004), .03, 0.0, breakup=0, tint_var=0, spec=.12)
    m["lens"] = pbr("lens", (.006, .007, .012), .02, 0.0, breakup=0, tint_var=0, spec=.8)
    m["bowl"], m["bowl_v"] = bowl_material()
    m["tin"] = mirror("tin", (.80, .795, .78))
    m["lamp"], m["lamp_s"] = emit("lamp", (.80, .92, 1.0), 26.0)
    m["cap"], m["cap_s"] = cap_material()
    m["shroud"] = m["steel"].copy(); m["shroud"].name = "shroud"
    # in the main pulse the bowl would show the glaring shroud as a grey bar in the gas: from then on mirrors do not see it
    nt = m["shroud"].node_tree; N, K = nt.nodes, nt.links; out = next(n for n in N if n.type == "OUTPUT_MATERIAL"); src = out.inputs[0].links[0].from_socket
    mx, lp, v, mu, bl = (N.new("ShaderNode" + k) for k in ("MixShader", "LightPath", "Value", "Math", "BsdfDiffuse")); mu.operation = "MULTIPLY"; v.label = "gone from mirrors"; v.outputs[0].default_value = 0; m["shroud_v"] = v.outputs[0]
    bl.inputs[0].default_value = (0, 0, 0, 1)
    for a, b in ((lp.outputs["Is Glossy Ray"], mu.inputs[0]), (v.outputs[0], mu.inputs[1]), (mu.outputs[0], mx.inputs[0]), (src, mx.inputs[1]), (bl.outputs[0], mx.inputs[2]), (mx.outputs[0], out.inputs[0])): K.new(a, b)
    m["tip"] = pbr("tip", (.034, .033, .036), .34, 1.0, breakup=.14, scale=.5, tint_var=.22, bump=.15, bump_scale=2.0)      # blackened molybdenum: 46 mm from the plasma
    m["lip"] = m["steel_turn"].copy(); m["lip"].name = "lip"
    # behind the hanging droplet the bowl's edge is a blurred bar: held back for the lens only, the droplet still mirrors it in full
    nt = m["lip"].node_tree; col = nt.nodes["Principled BSDF"].inputs["Base Color"]; src = col.links[0].from_socket
    mx, lp, v, mu = (nt.nodes.new("ShaderNode" + k) for k in ("Mix", "LightPath", "Value", "Math"))
    mx.data_type = "RGBA"; mx.inputs[7].default_value = (.03, .03, .032, 1); mu.operation = "MULTIPLY"; v.label = "hold back"; m["lip_v"] = v.outputs[0]
    for a, b in ((lp.outputs["Is Camera Ray"], mu.inputs[0]), (v.outputs[0], mu.inputs[1]), (mu.outputs[0], mx.inputs[0]), (src, mx.inputs[6]), (mx.outputs[2], col)): nt.links.new(a, b)
    return m

def lamp(name, col, radius):
    l = bpy.data.lights.new(name, "POINT"); l.color = col; l.shadow_soft_size = radius
    l.cycles.use_multiple_importance_sampling = False
    o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o)
    return o

def vessel(m):
    P.collector(m["bowl"], m["edge"], m["hole_ring"]); P.bore(m)
    g = P.rim(m); P.barrel(g, m); P.cone_wall(g, m); P.if_cap(g, m); P.nozzles(g, m)
    P.generator(g, m); P.catcher(g, m); P.hoses(g, m)
    P.shroud(g, m)
    pi = math.pi
    for z, a, kind, r, sn, L in ((70, .55 * pi, "cam", 40, (22, 14), 96), (64, .30 * pi, "cam", 34, (18, 12), 84), (74, .72 * pi, "lamp", 38, (21, 15), 88), (70, 1.28 * pi, "cam", 40, (22, 14), 96),
                                 (66, 1.52 * pi, "lamp", 38, (21, 15), 88), (72, 1.74 * pi, "cam", 34, (18, 12), 84), (142, .14 * pi, "window", 31, (13, 9), 60), (146, .43 * pi, "cam", 26, (13, 9), 60),
                                 (144, .86 * pi, "pump", 40, (13, 9), 60), (146, 1.14 * pi, "blind", 30, (13, 9), 60), (142, 1.40 * pi, "cam", 26, (13, 9), 60), (146, 1.63 * pi, "window", 25, (13, 9), 60),
                                 (144, 1.87 * pi, "blind", 36, (13, 9), 60)):
        P.port(g, m, z, a, r, sn, L, kind, 10 if r > 30 else 6)
    g.object("vessel")
    P.vanes(m); P.drips(m); P.splats(m)
    sc = P.screw_mesh(m["screw"], m["dark"])
    pos, rot, size = zip(*g.screws)
    P.instances("screws", sc, np.array(pos), rot=np.array(rot), scale=np.array(size, np.float32))
