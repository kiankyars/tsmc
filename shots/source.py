"""Shot 4, 'source': inside an EUV light source. Unit = 1 mm, the droplet meets the laser at the origin."""
import math
import numpy as np
import bpy
from fab.core import bake_camera, world_bg, look_quat
from fab.geo import spheres
from fab.mats import pbr
from . import source_time as T
from . import source_parts as P
from . import source_glow as G
from . import source_tin as S

P0 = 6.0e6                      # source lamp
SHELL = dict(wobble=.12, wobble_scale=.8, folds=.016, folds_scale=4.0, mottle=1.0, mottle_scale=3.0, r0=.72, veil=.35, rays=.95, rays_scale=4.5)


# ------------------------------------------------------------------ grade
def grade(f):
    return dict(exposure=T.expo(f), bloom=.085, bloom_radius=1.15, streak=.05, vignette=.16, look="AgX - High Contrast", sat=1.05)


META = dict(name="source", frames=(1, 240), spp=24, mblur=True, grade=grade)


# ------------------------------------------------------------------ materials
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
    ray = q.ma("MULTIPLY", q.ramp(q.ma("ABSOLUTE", q.ma("SUBTRACT", q.ma("FRACT", a), .5)), .5, .0), q.ma("ADD", .45, q.ma("MULTIPLY", wn.outputs[0], 1.1)))
    ray = q.ma("ADD", 1.0, q.ma("MULTIPLY", q.ma("MULTIPLY", fins, q.ramp(u, .12, .80)), q.ma("SUBTRACT", q.ma("MULTIPLY", ray, 2.0), 1.0)))        # soft, and lost towards the hole: sharp ones look like speed lines
    an = q.ma("MULTIPLY", q.ma("MULTIPLY", answer, cr.outputs[0]), ray)
    for i, (a, fall, b) in enumerate(((1.17, -102.0, .72), (.50, -88.0, .46), (1.50, -102.0, 1.0))):
        q.K.new(q.ma("ADD", q.ma("MULTIPLY", sheen, q.ma("MULTIPLY", q.ma("EXPONENT", q.ma("DIVIDE", r, fall)), a)), q.ma("MULTIPLY", an, b)), cc.inputs[i])
    q.K.new(cc.outputs[0], q.b["Emission Color"]); q.K.new(q.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"], q.b["Emission Strength"]); q.m.cycles.emission_sampling = "NONE"
    return q.m, dict(on=on, far=far, near=near, power=power, sheen=sheen, answer=answer, fins=fins)


RINGS = ((0, .50), (.035, .95), (.07, .62), (.15, .80), (.19, 1.0), (.23, .66), (.36, .74), (.40, .92), (.44, .58), (.60, .62), (.645, .80), (.69, .45), (.84, .40), (.90, .52), (1.0, .10))      # rings in the glow of the bowl: place between hole and rim, brightness


def hoop():
    """The flange steel again, with a control that dissolves it (0 solid, 1 gone)."""
    m = stained("hoop", steel=(.20, .20, .205), dull=(.10, .10, .104), bright=(.34, .34, .335), streak=(.05, .05, .05), amount=.52, rough=(.34, .60)); N, K = m.node_tree.nodes, m.node_tree.links
    b, out = next(n for n in N if n.type == "BSDF_PRINCIPLED"), next(n for n in N if n.type == "OUTPUT_MATERIAL")
    v, tr, mx = N.new("ShaderNodeValue"), N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader"); v.outputs[0].default_value = 0.0
    K.new(v.outputs[0], mx.inputs[0]); K.new(b.outputs[0], mx.inputs[1]); K.new(tr.outputs[0], mx.inputs[2]); K.new(mx.outputs[0], out.inputs[0])
    return m, v.outputs[0]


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
    m["hoop"], m["hoop_v"] = hoop()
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


SOFT = .0430                            # tilt of the finest ripples: the picture of the machine in the droplet blurs by about two degrees


def hit_material():
    """The sheet of tin. When the main pulse lands: white-hot in the middle, the rim lags behind. Before that it is a mirror that goes soft while it thins out:
    see soften()."""
    q = Nodes("tin_hit"); q.b["Base Color"].default_value = (.80, .795, .78, 1); q.b["Metallic"].default_value = 1.0; q.b["Roughness"].default_value = 0.0
    c = tuple(float(v) for v in T.disc_pos(T.F_MAIN))
    g, d = q.N.new("ShaderNodeNewGeometry"), q.N.new("ShaderNodeVectorMath"); d.operation = "DISTANCE"; q.K.new(g.outputs["Position"], d.inputs[0]); d.inputs[1].default_value = c
    r = q.ma("DIVIDE", d.outputs[1], .060); e = q.ma("ADD", q.ma("EXPONENT", q.ma("MULTIPLY", q.ma("MULTIPLY", r, r), -1.0)), .0025)
    v = q.N.new("ShaderNodeValue"); v.label = "hit"; v.outputs[0].default_value = 0
    # the laser comes from behind: first rim and threads catch fire, most of all where they look at the bowl
    bu = q.N.new("ShaderNodeValue"); bu.label = "burn"; bu.outputs[0].default_value = 0
    nz = q.N.new("ShaderNodeSeparateXYZ"); q.K.new(g.outputs["Normal"], nz.inputs[0]); back = q.ramp(nz.outputs[2], .35, -.85, .10, 1.0)
    edge = q.ma("MULTIPLY", q.ma("MULTIPLY", q.ramp(d.outputs[1], .140, .182), back), bu.outputs[0])
    lit = tin_light(q.m, q.ma("ADD", q.ma("MULTIPLY", v.outputs[0], e), edge), (.86, .80, 1.0))
    q.m.cycles.emission_sampling = "NONE"
    return q.m, (v.outputs[0], bu.outputs[0]), soften(q.m), lit


RIM, RIM_W = (.55, .76, 1.0), .34        # thin cool rim light on the tin: colour, and how far it reaches in (cosine of the angle to the lens)
SPOT = T.towards(170, -.38, .56)          # where the one small glint comes from
DEEP, DEEP_W = (.66, .57, 1.0), .60      # violet dusk in the far end of the vessel, as the tin mirrors it: colour, and half its width in radians
WALL, WALL_AT, WALL_W = (.66, .54, 1.0), T.towards(170, .62, -.04), (.15, 1.55)      # dim wall of the vessel on the side away from the bowl, where the tin was flat black: colour, direction, full / gone at (radians)


def tin_light(m, base, col):
    """Light added to the mirror of the tin: base * col, the rim all around, the dusk in the far end (without it the mirror had a black pupil) and the wall on the dark side. -> sockets (rim, dusk, glint, wall)"""
    nt = m.node_tree; N, K = nt.nodes, nt.links; b = N["Principled BSDF"].inputs; g = N.new("ShaderNodeNewGeometry")

    def ma(op, a, c=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, c)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: K.new(v, n.inputs[i])
        return n.outputs[0]
    d = N.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"; K.new(g.outputs["Incoming"], d.inputs[0]); K.new(g.outputs["Normal"], d.inputs[1])
    f = N.new("ShaderNodeVectorMath"); f.operation = "REFLECT"; K.new(g.outputs["Incoming"], f.inputs[0]); K.new(g.outputs["Normal"], f.inputs[1])
    z = N.new("ShaderNodeSeparateXYZ"); K.new(f.outputs[0], z.inputs[0]); w = []
    for lab in ("rim", "dusk", "glint", "wall"):
        n = N.new("ShaderNodeValue"); n.label = lab; n.outputs[0].default_value = 0; w.append(n.outputs[0])
    r = ma("MULTIPLY", w[0], ma("POWER", ma("MAXIMUM", ma("DIVIDE", ma("SUBTRACT", RIM_W, ma("ABSOLUTE", d.outputs[1])), RIM_W), 0.0), 2.0))
    a = ma("DIVIDE", ma("ARCCOSINE", ma("MINIMUM", ma("MAXIMUM", ma("MULTIPLY", z.outputs[2], -1.0), -1.0), 1.0)), DEEP_W)          # REFLECT of the way to the lens points into the tin: turned round
    q = ma("MULTIPLY", w[1], ma("EXPONENT", ma("MULTIPLY", ma("POWER", a, 4.0), -1.0)))
    t = N.new("ShaderNodeVectorMath"); t.operation = "DOT_PRODUCT"; K.new(f.outputs[0], t.inputs[0]); t.inputs[1].default_value = tuple(-v for v in SPOT)
    h = ma("MULTIPLY", w[2], ma("EXPONENT", ma("DIVIDE", ma("SUBTRACT", t.outputs[1], 1.0), .0009))); base = ma("ADD", base, h)
    # the wall: soft all around, lighter towards the top, with three faint ribs that bend with the ripples of the tin
    t = N.new("ShaderNodeVectorMath"); t.operation = "DOT_PRODUCT"; K.new(f.outputs[0], t.inputs[0]); t.inputs[1].default_value = tuple(-v for v in WALL_AT)
    e = ma("MINIMUM", ma("MAXIMUM", ma("DIVIDE", ma("SUBTRACT", WALL_W[1], ma("ARCCOSINE", ma("MINIMUM", ma("MAXIMUM", t.outputs[1], -1.0), 1.0))), WALL_W[1] - WALL_W[0]), 0.0), 1.0)
    e = ma("MULTIPLY", ma("MULTIPLY", e, e), ma("SUBTRACT", 3.0, ma("MULTIPLY", e, 2.0))); up = ma("MULTIPLY", z.outputs[1], -1.0); ribs = 1.0
    for h in (-.42, .02, .46): ribs = ma("SUBTRACT", ribs, ma("MULTIPLY", ma("EXPONENT", ma("MULTIPLY", ma("POWER", ma("ABSOLUTE", ma("DIVIDE", ma("SUBTRACT", up, h), .075)), 2.0), -1.0)), .30))
    e = ma("MULTIPLY", w[3], ma("MULTIPLY", ma("MULTIPLY", e, ribs), ma("ADD", ma("MULTIPLY", ma("MINIMUM", ma("MAXIMUM", ma("ADD", up, .3), 0.0), 1.0), .38), .62)))
    cc = N.new("ShaderNodeCombineXYZ")
    for i in range(3): K.new(ma("ADD", ma("ADD", ma("MULTIPLY", base, col[i]), ma("MULTIPLY", e, WALL[i])), ma("ADD", ma("MULTIPLY", r, RIM[i]), ma("MULTIPLY", q, DEEP[i]))), cc.inputs[i])
    for l in list(b["Emission Strength"].links): K.remove(l)
    K.new(cc.outputs[0], b["Emission Color"]); b["Emission Strength"].default_value = 1.0
    return w


def soften(m):
    """Ripples far smaller than a pixel: every sample gets its own slight tilt, so what the mirror shows melts a little. -> the socket with the tilt"""
    nt = m.node_tree; N, K = nt.nodes, nt.links; g = N.new("ShaderNodeNewGeometry"); k = N.new("ShaderNodeValue"); k.label = "ripples"; k.outputs[0].default_value = 0; w = []

    def vm(op, *a):
        n = N.new("ShaderNodeVectorMath"); n.operation = op
        for i, x in enumerate(a):
            if isinstance(x, tuple): n.inputs[i].default_value = x
            else: K.new(x, n.inputs[i])
        return n
    for o in ((3.1, 7.7, 1.3), (9.2, 2.9, 5.1)):
        n = N.new("ShaderNodeTexWhiteNoise"); n.noise_dimensions = "3D"; K.new(vm("ADD", vm("MULTIPLY", g.outputs["Position"], (7919.0,) * 3).outputs[0], o).outputs[0], n.inputs["Vector"]); w.append(n.outputs["Color"])
    s = vm("SCALE", vm("SUBTRACT", vm("ADD", *w).outputs[0], (1.0,) * 3).outputs[0]); K.new(k.outputs[0], s.inputs["Scale"])
    K.new(vm("NORMALIZE", vm("ADD", g.outputs["Normal"], s.outputs[0]).outputs[0]).outputs[0], N["Principled BSDF"].inputs["Normal"])
    return k.outputs[0]


def droplet_material(name, keys, single=False):
    """Tin droplets: mirror balls. The picture of the plasma on each ball is computed, not sampled: true in size once a ball is a few pixels wide,
    spread over at least a pixel before that, so tiny balls neither sparkle nor vanish. single: one object instead of a point cloud."""
    m = mirror(name, (.80, .795, .78)); nt = m.node_tree; N, K = nt.nodes, nt.links
    b = N["Principled BSDF"]; out = next(n for n in N if n.type == "OUTPUT_MATERIAL")
    geo, cam = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeCameraData")

    def ma(op, a, c=None, d=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, c, d)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: K.new(v, n.inputs[i])
        return n.outputs[0]

    def vm(op, a, c=None, o=0, sc=None):
        n = N.new("ShaderNodeVectorMath"); n.operation = op
        K.new(a, n.inputs[0])
        if c is not None: K.new(c, n.inputs[1])
        if sc is not None: n.inputs["Scale"].default_value = sc
        return n.outputs[o]
    c = N.new("ShaderNodeObjectInfo").outputs["Location"] if single else N.new("ShaderNodePointInfo").outputs["Position"]
    amp, wid, real, prl, rch = (N.new("ShaderNodeValue") for _ in range(5)); amp.label, wid.label, real.label, prl.label, rch.label = "glint", "star radius", "true size", "pearl", "reach"
    keys.append(tuple(n.outputs[0] for n in (amp, wid, real, prl, rch)))
    rfl = vm("REFLECT", vm("SCALE", geo.outputs["Incoming"], sc=-1.0), geo.outputs["Normal"])
    cosd = vm("DOT_PRODUCT", rfl, vm("NORMALIZE", vm("SCALE", c, sc=-1.0)), o=1)
    dist = vm("LENGTH", c, o=1)
    s2 = ma("ADD", ma("POWER", ma("DIVIDE", wid.outputs[0], ma("MAXIMUM", dist, .05)), 2.0), ma("POWER", ma("DIVIDE", cam.outputs["View Distance"], 18.0), 2.0))
    lobe = ma("EXPONENT", ma("DIVIDE", ma("SUBTRACT", cosd, 1.0), s2))
    L = ma("MULTIPLY", ma("DIVIDE", ma("MULTIPLY", amp.outputs[0], 2.4), ma("ADD", ma("POWER", dist, 1.3), .7)), lobe)      # falls off a little slower than in life, so the line can be read
    # every shot lights the row from the side, like a string of pearls: soft on the side of the plasma, with a bright edge
    side = ma("MAXIMUM", vm("DOT_PRODUCT", geo.outputs["Normal"], vm("NORMALIZE", vm("SCALE", c, sc=-1.0)), o=1), 0.0)
    edge = ma("POWER", ma("SUBTRACT", 1.0, ma("MINIMUM", ma("ABSOLUTE", vm("DOT_PRODUCT", geo.outputs["Normal"], geo.outputs["Incoming"], o=1)), 1.0)), 2.5)
    glow = ma("DIVIDE", ma("ADD", ma("POWER", side, 1.4), ma("MULTIPLY", edge, ma("ADD", .35, ma("MULTIPLY", side, 1.3)))), ma("ADD", 1.0, ma("POWER", ma("DIVIDE", dist, rch.outputs[0]), 1.3)))
    L = ma("ADD", L, ma("MULTIPLY", prl.outputs[0], glow))
    b.inputs["Emission Color"].default_value = (.95, .92, 1.0, 1); K.new(L, b.inputs["Emission Strength"])
    if single: m["rim"], m["deep"], m["spot"], m["wall"] = (q.node.name for q in tin_light(m, L, (.95, .92, 1.0)))
    m.cycles.emission_sampling = "NONE"
    # droplets that have crossed the axis are gone: burnt. While they are drawn enlarged, only the lens may see them: the bowl would show a glowing rod.
    seen = ma("MAXIMUM", N.new("ShaderNodeLightPath").outputs["Is Camera Ray"], real.outputs[0])
    if not single:
        sx = N.new("ShaderNodeSeparateXYZ"); K.new(c, sx.inputs[0]); seen = ma("MULTIPLY", seen, ma("LESS_THAN", sx.outputs[0], -.004))
    tr, mx = N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader")
    K.new(seen, mx.inputs[0]); K.new(tr.outputs[0], mx.inputs[1]); K.new(b.outputs[0], mx.inputs[2]); K.new(mx.outputs[0], out.inputs[0])
    return m


# ------------------------------------------------------------------ light
def lamp(name, col, radius):
    l = bpy.data.lights.new(name, "POINT"); l.color = col; l.shadow_soft_size = radius
    l.cycles.use_multiple_importance_sampling = False
    o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o)
    return o


def key(sock, f, v):
    sock.default_value = v; sock.keyframe_insert("default_value", frame=f)


def lights(m, star_keys):
    white, glow, flash = lamp("star", (1.0, .955, 1.0), .5), lamp("glow", (.95, .42, .95), 7.0), lamp("flash", (.9, .8, 1.0), .02)
    warm = lamp("ember_lamp", (.86, .78, 1.0), 6.0); warm.location = (25, 12, 300)
    for a, pw in ((.72 * math.pi, 1.0), (1.52 * math.pi, .55)):                       # droplet illuminators: cool white, narrow
        l = bpy.data.lights.new("illum", "SPOT"); l.color = (.80, .92, 1.0); l.energy = 2.2e6 * pw; l.spot_size = math.radians(34); l.spot_blend = .7; l.shadow_soft_size = 9
        l.cycles.use_multiple_importance_sampling = False
        o = bpy.data.objects.new("illum", l); bpy.context.scene.collection.objects.link(o)
        p = np.array([330 * math.cos(a), 330 * math.sin(a), 58.0]); o.location = p
        o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(p, (0, 0, 40))
    port = lamp("port_lamp", (.80, .92, 1.0), 10.0); port.location = (-70, 125, 130)
    # the shroud (seven times closer than the walls) and the bright lip at the bowl's edge would burn out behind the droplet
    skip = bpy.data.collections.new("no_afterglow")
    for n in ("shroud", "lip"): skip.objects.link(bpy.data.objects[n])
    for c in skip.collection_objects: c.light_linking.link_state = "EXCLUDE"
    for l in (warm, port): l.light_linking.receiver_collection = skip
    gs = G.gaussians
    haze = gs([(.055, .30, (.50, .44, 1.0)), (.13, .16, (.56, .31, 1.0)), (.28, .050, (1.0, .36, .78)), (.52, .010, (.52, .15, .95))])
    cl = dict(core=G.Cloud("core", gs([(.10, 1.0, (.96, .95, 1.0)), (.18, .16, (.84, .84, 1.0)), (.30, .022, (.64, .62, 1.0)), (.48, .003, (.56, .40, 1.0))]), far_mirror=True, mirror=0, wobble=.20, wobble_scale=1.3, seed=5.0),
              halo=G.Cloud("halo", gs(T.HALO), wobble=.10, seed=2.0, mirror=0),
              halo_m=G.Cloud("halo_m", gs([(.055, .05, (.50, .44, 1.0)), (.13, .06, (.56, .31, 1.0)), (.28, .045, (.95, .33, .85)), (.52, .012, (.52, .15, .95))]), mirror=.045, camera=False),     # its picture in the bowl, for the first frames only
              aura=G.Cloud("aura", haze, wobble=.16, seed=6.0, mirror=.25, rays=.6, rays_scale=4.0, camera=False),          # these three only for the picture of the plasma in bowl and tin, the lens sees the computed gas
              shell0=G.Cloud("shell0", G.shell(), seed=3.7, camera=False, **SHELL), shell1=G.Cloud("shell1", G.shell(), seed=8.7, camera=False, **SHELL),
              ember=G.Cloud("ember", gs([(.24, 1.0, (.66, .36, 1.0)), (.46, .35, (.72, .20, .85))]), wobble=.35, seed=8.0, mottle=.35, r0=.3, camera=False),          # for the mirror ball
              haze=G.Cloud("haze", gs([(.24, 1.0, (.66, .36, 1.0)), (.46, .35, (.72, .20, .85))]), wobble=.35, seed=8.0, mottle=.35, r0=.3, mirror=0),
              dusk=G.Cloud("dusk", gs([(.22, 1.0, (.60, .32, 1.0)), (.44, .30, (.74, .20, .80))]), wobble=.5, seed=21.0, mottle=.55, mottle_scale=2.6, r0=.4, mirror=0),        # and for the lens
              spark=G.Cloud("spark", gs([(.022, 1.0, (.94, .95, 1)), (.055, .20, (.84, .84, 1.0)), (.13, .030, (.66, .54, 1.0)), (.40, .0045, (.58, .30, 1.0))]), wobble=.22, wobble_scale=1.6, seed=4.0),
              ball0=G.Cloud("ball0", G.ball(), **G.BALL, seed=3.3), ball1=G.Cloud("ball1", G.ball(), **G.BALL, seed=8.3),                      # the single shots: soft balls of lit hydrogen
              glare=G.Cloud("glare", gs([(.018, 1.0, (1, .95, 1)), (.055, .030, (.95, .82, 1.0)), (.15, .0015, (.80, .62, 1.0))]), mirror=0),
              veil=G.Cloud("veil", gs([(.055, .567, (.95, .82, 1.0)), (.16, .089, (.80, .62, 1.0)), (.42, .017, (.72, .50, 1.0))]), mirror=0))          # the wide part of the glare: greys the dark hole behind the star, so it leaves soon
    for f in range(T.F0 - 1, T.F1 + 2):
        s, b = T.star(f), T.burst(f)
        c = tuple(T.disc_pos(f)) if f > 200 else (0.0, 0.0, 0.0)
        if f >= T.F_MAIN: s = T.strike(f)
        E = 2.0 ** -T.expo(f)
        for k, (R, S_, cc, *tint) in T.clouds(f).items():
            for q in ((k, "halo_m") if k == "halo" else (k,)): cl[q].key(f, R, S_ * E * (T.calm(f) if q == "halo_m" else 1), cc, tint=tint[0] if tint else None, boil=.02 * f)
        tp = f - T.F_PRE
        fl = 0 if tp < 0 or b > 6 else min(1.0, tp + .5) * math.exp(-tp / 3.2)
        white.data.energy = P0 * s * (.6 if f >= T.F_MAIN else 1); white.data.keyframe_insert("energy", frame=f)
        warm.data.energy = 1.0e6 * T.afterglow(f); warm.data.keyframe_insert("energy", frame=f)
        port.data.energy = 2.4e5 * T.afterglow(f) ** .7; port.data.keyframe_insert("energy", frame=f)
        glow.data.energy = P0 * (s if f >= T.F_MAIN else .40 * (T.steady(f) + 4 * (s - T.steady(f)))); glow.data.keyframe_insert("energy", frame=f)          # lavender: single shots light the machine in the colour of their own gas
        flash.data.energy = P0 * 2e-4 * fl; flash.data.keyframe_insert("energy", frame=f)
        for o in (white, glow):
            o.location = c; o.keyframe_insert("location", frame=f)
        amp, wid = T.glint(f)
        for a_, w_, r_, p_, l_ in star_keys:
            key(a_, f, amp * E); key(w_, f, wid); key(r_, f, 1 - float(T.smooth(T.fat(f), 1.0, 1.6))); key(p_, f, 1.7 * T.answer(f) * E / T.fat(f) ** .7); key(l_, f, max(5.0, .6 * T.half(f)))
        key(m["cap_s"], f, T.blaze(f) * E)
        key(m["bowl_v"]["on"], f, float(T.smooth(f, 78, 88))); b_, r_ = T.bowl(f)
        key(m["bowl_v"]["sheen"], f, T.sheen(f) * E); key(m["bowl_v"]["answer"], f, b_ * E); key(m["bowl_v"]["fins"], f, r_)
        key(m["lamp_s"], f, 26.0 * float(1 - T.smooth(f, 118, 136)) if f < T.F_MAIN else 26.0)                          # in the droplet the two lamps would be a lens's reflections
        key(m["shroud_v"], f, float(f >= T.F_MAIN))
        key(m["lip_v"], f, float(.72 * T.smooth(f, 112, 136) + .10 * T.smooth(f, 200, 216)))                          # and beside the main pulse it would be a straight white line


def backdrop(cam):
    """Black card behind the droplet, seen by the lens only. It stands behind the glowing gas (15 mm) and in front of everything solid."""
    m = bpy.data.materials.new("backdrop"); nt = m.node_tree; N, K = nt.nodes, nt.links; N.clear()
    e, tr, mx, out = N.new("ShaderNodeEmission"), N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeOutputMaterial")
    e.inputs[0].default_value, e.inputs[1].default_value = (0, 0, 0, 1), 0.0
    dark = N.new("ShaderNodeValue"); eye = N.new("ShaderNodeMath"); eye.operation = "MULTIPLY"; K.new(dark.outputs[0], eye.inputs[0]); K.new(N.new("ShaderNodeLightPath").outputs["Is Camera Ray"], eye.inputs[1]); K.new(eye.outputs[0], mx.inputs[0])
    K.new(tr.outputs[0], mx.inputs[1]); K.new(e.outputs[0], mx.inputs[2]); K.new(mx.outputs[0], out.inputs[0]); m.cycles.emission_sampling = "NONE"
    d, w = 33.0, 20.0
    me = bpy.data.meshes.new("backdrop"); me.from_pydata([(-w, -w / 2, -d), (w, -w / 2, -d), (w, w / 2, -d), (-w, w / 2, -d)], [], [(0, 1, 2, 3)]); me.materials.append(m)
    ob = bpy.data.objects.new("backdrop", me); bpy.context.scene.collection.objects.link(ob); ob.parent = cam
    for k in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_transmission", "visible_volume_scatter"): setattr(ob, k, False)
    for f in range(T.F0 - 1, T.F1 + 2):
        k = T.dark(f); key(dark.outputs[0], f, k); ob.hide_render = max(k, T.dark(f - 1), T.dark(f + 1)) <= 0; ob.keyframe_insert("hide_render", frame=f)
    return ob


# ------------------------------------------------------------------ build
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
    P.vanes(m); P.drips(m); P.splats(m); hp = P.hoops(m)
    for f in range(T.F0 - 1, T.F1 + 2):
        k = float(T.smooth(f, 4, 26)); key(m["hoop_v"], f, k); hp.hide_render = k >= 1; hp.keyframe_insert("hide_render", frame=f)
    sc = P.screw_mesh(m["screw"], m["dark"])
    pos, rot, size = zip(*g.screws)
    P.instances("screws", sc, np.array(pos), rot=np.array(rot), scale=np.array(size, np.float32))


def build():
    sc = bpy.context.scene
    sc.cycles.transparent_max_bounces = 32
    sc.cycles.glossy_bounces, sc.cycles.diffuse_bounces, sc.cycles.max_bounces = 4, 2, 5
    world_bg().inputs[1].default_value = 0
    m = materials()
    vessel(m)
    keys = []
    far = droplet_material("tin_far", keys)
    j = np.array([k for k in range(-150, 290) if k != T.HERO])
    ch = spheres("chain", np.c_[-T.PITCH * (j - 0.0), 0 * j, 0 * j], T.RD, far)
    ng = ch.modifiers["pts"].node_group; m2p = next(n for n in ng.nodes if n.bl_idname == "GeometryNodeMeshToPoints")
    rad = ng.nodes.new("ShaderNodeMath"); rad.operation = "MULTIPLY"; ng.links.new(m2p.inputs["Radius"].links[0].from_socket, rad.inputs[0]); ng.links.new(rad.outputs[0], m2p.inputs["Radius"])
    hero = S.droplet(droplet_material("tin_hero", keys, single=True))
    for f in range(T.F0 - 1, T.F1 + 2):
        ch.location.x = T.PITCH * T.phase(f); ch.keyframe_insert("location", index=0, frame=f)
        k = T.fat(f); key(rad.inputs[1], f, k)
        if f < 188: hero.location.x = T.hero_x(f); hero.scale = (k, k, k); hero.keyframe_insert("location", index=0, frame=f); hero.keyframe_insert("scale", frame=f)
    m["tin_hit"], hot, soft, lit = hit_material(); hm = hero.data.materials[0]; soften(hm).default_value = SOFT
    lit = list(zip(lit, [hm.node_tree.nodes[hm[k]].outputs[0] for k in ("rim", "deep", "spot", "wall")], (T.rim, T.deep, T.spot, T.wall)))
    for f, v, w in ((216, 0, 0), (217, 0, .4), (218, 2.5, 9), (219, 40, 60), (220, 300, 300)): key(hot[0], f, v); key(hot[1], f, w)
    parts = S.splash(m["tin_hit"], m["tin_hit"])
    for f in range(T.F0 - 1, T.F1 + 2):
        key(soft, f, SOFT * (1 - .55 * float(T.smooth(f, 187, 201))))
        for a_, b_, v_ in lit: key(a_, f, v_(f) * 2.0 ** -T.expo(f)); key(b_, f, v_(f) * 2.0 ** -T.expo(f))
        a, b = f >= T.F_PRE, not (T.F_PRE <= f <= T.F_MAIN + 1)
        hero.hide_render = a; hero.keyframe_insert("hide_render", frame=f)
        for o in parts: o.hide_render = b; o.keyframe_insert("hide_render", frame=f)
    lights(m, keys)
    backdrop(bake_camera(T.cam, T.F0, T.F1, unit_m=1e-3, clip=(1e-4, 5e3)))

    from . import source_nova_card                                             # the glowing gas, computed on the processor and added as pure light
    source_nova_card.add(sc.camera, T.expo)
