"""Shot 7 helpers: node materials, haze and sky. Unit: 1 um."""
import bpy


MODE = ""                                                       # "albedo" / "height" for the flat plate, see wiring_plate.py


class NT:
    """Small helper to write node trees like formulas."""
    def __init__(self, tree):
        self.t, self.N, self.L = tree, tree.nodes, tree.links

    def node(self, typ, **props):
        n = self.N.new(typ)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        else:
            if hasattr(sock, "default_value") and hasattr(sock.default_value, "__len__"):
                v = (v,) * len(sock.default_value) if isinstance(v, (int, float)) else tuple(v)
                if len(v) == 3 and len(sock.default_value) == 4:
                    v = (*v, 1.0)
            sock.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def v(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs["Scale"], scale)
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs["Vector"]

    def xyz(self, a):
        n = self.node("ShaderNodeSeparateXYZ"); self.put(n.inputs[0], a); return n.outputs[0], n.outputs[1], n.outputs[2]

    def vec(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def step(self, x, a, b, lo=0.0, hi=1.0, kind="SMOOTHSTEP"):
        n = self.node("ShaderNodeMapRange", interpolation_type=kind)
        for k, v in (("Value", x), ("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
            self.put(n.inputs[k], v)
        return n.outputs[0]

    def mix(self, f, a, b, kind="RGBA", blend="MIX"):
        n = self.node("ShaderNodeMix", data_type=kind)
        if kind == "RGBA":
            n.blend_type = blend
        i = {"FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1), "RGBA": (6, 7, 2)}[kind]
        self.put(n.inputs[0], f); self.put(n.inputs[i[0]], a); self.put(n.inputs[i[1]], b)
        return n.outputs[i[2]]

    def attr(self, name, inst=False):
        n = self.node("ShaderNodeAttribute", attribute_name=name, attribute_type="INSTANCER" if inst else "GEOMETRY")
        return n.outputs["Fac"], n.outputs["Vector"]

    def geo(self):
        return self.node("ShaderNodeNewGeometry").outputs

    def noise(self, vec, scale, detail=2.0, rough=.5):
        n = self.node("ShaderNodeTexNoise"); self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]

    def voronoi(self, vec, scale, feature="F1"):
        n = self.node("ShaderNodeTexVoronoi", feature=feature); self.put(n.inputs["Vector"], vec); n.inputs["Scale"].default_value = scale
        return n.outputs


def clock(frames, **curves):
    """Shared node group: frame number plus any slow curves, keyed once and used by every material."""
    g = bpy.data.node_groups.new("Clock", "ShaderNodeTree")
    curves = {"Frame": float, **curves}
    for nm in curves:
        g.interface.new_socket(nm, in_out="OUTPUT", socket_type="NodeSocketFloat")
    t = NT(g); go = t.node("NodeGroupOutput")
    for i, fn in enumerate(curves.values()):
        v = t.node("ShaderNodeValue"); t.L.new(v.outputs[0], go.inputs[i])
        for f in range(frames[0] - 1, frames[1] + 2):
            v.outputs[0].default_value = float(fn(f)); v.outputs[0].keyframe_insert("default_value", frame=f)
    return g


SUN = dict(side=20.0, core=.9985, rim=.945, col=(1.0, .72, .45), cool=(.95, .89, .84), dome=.055, horizon=(.10, .36, 1.0))
BLUE, POINT = (.030, .120, .400), (.120, .260, .460)            # the blue light at the end of the last street and the bright point in it (shot 8 begins in the same light)


def dusk(t, u, clk, lens, wide=0.0):
    """That light, seen along the direction u: a deep blue that swells around one bright point. lens: 1 for the camera, 0 for reflections (softer)."""
    o = clk.outputs; to = t.vec(o["LdX"], o["LdY"], o["LdZ"]) if lens else (1.0, 0.0, 0.0)
    an = t.m("MULTIPLY", t.m("ARCCOSINE", t.m("MINIMUM", t.v("DOT_PRODUCT", u, to), 1.0)), 57.29578)
    spot = lambda w: t.m("DIVIDE", 1.0, t.m("ADD", 1.0, t.m("POWER", t.m("DIVIDE", an, w), 2.0)))
    c = t.v("SCALE", BLUE, scale=t.m("ADD", .02, t.m("MULTIPLY", spot(t.m("ADD", o["SwellW"], wide)), .98)))
    return t.v("ADD", c, t.v("SCALE", POINT, scale=t.m("MULTIPLY", t.m("POWER", spot(1.7 if lens else 6.0), 1.5), t.m("MULTIPLY", o["Point"], 1.0 if lens else .28))))


def broken(t, P, d, amount=.85, phase=(4.2, 0.0)):
    """The wires above stand between us and the light: soft bars and gaps in the reflected sun, seen from P along d.
    Their size grows with the height above the transistors, like the wires do."""
    x, y, z = t.xyz(P); dx, dy, dz = t.xyz(d)
    q = t.m("ADD", .05, t.m("MULTIPLY", t.m("MAXIMUM", z, 0.0), .35))
    k = t.m("DIVIDE", 1.2, t.m("MAXIMUM", dz, .15))
    X, Y = (t.m("ADD", t.m("DIVIDE", a, q), t.m("MULTIPLY", b, k)) for a, b in ((x, dx), (y, dy)))
    s = lambda a, fa, b, fb, wob, ph: t.m("SINE", t.m("ADD", t.m("MULTIPLY", a, fa), t.m("ADD", t.m("MULTIPLY", t.m("SINE", t.m("MULTIPLY", b, fb)), wob), ph)))
    v = t.m("ADD", .5, t.m("MULTIPLY", t.m("ADD", s(X, 1.9, Y, .7, 1.3, phase[0]), s(Y, 3.1, X, .9, .8, phase[1])), .25))
    return t.step(v, .32, .58, 1.0 - amount, 1.0)


def sun(t, d, clk, gate=None, deep=None):
    """Virtual sky for reflections deep inside the stack: a low sun over a dim dome, turning from warm to white on the way
    down. It turns with our heading, so the light always lies ahead of us. d is the direction one looks along."""
    import math
    strength, cool = clk.outputs["Sun"], clk.outputs["Cool"]
    x, y, dz = t.xyz(d); C, S = clk.outputs["SkyC"], clk.outputs["SkyS"]
    dx = t.m("ADD", t.m("MULTIPLY", x, C), t.m("MULTIPLY", y, S)); dy = t.m("SUBTRACT", t.m("MULTIPLY", y, C), t.m("MULTIPLY", x, S))
    a = math.radians(SUN["side"])
    dot = t.m("ADD", t.m("MULTIPLY", t.m("ADD", t.m("MULTIPLY", dx, math.cos(a)), t.m("MULTIPLY", dy, math.sin(a))), clk.outputs["SunC"]), t.m("MULTIPLY", dz, clk.outputs["SunS"]))
    s = t.step(dot, SUN["rim"], SUN["core"])
    if gate is not None:
        s = t.m("MULTIPLY", s, gate)
    if deep is not None:                                        # second reflections see the same light spread out wide: no sparkling noise
        s = t.mix(deep, s, t.step(dot, .2, 1.0, 0.0, .07), "FLOAT")
    dome = t.m("MULTIPLY", t.step(dz, -.05, .25), SUN["dome"])
    if gate is not None:
        dome = t.m("MULTIPLY", dome, t.m("ADD", .30, t.m("MULTIPLY", gate, .90)))
    s = t.m("ADD", s, dome)
    c = t.v("SCALE", t.mix(cool, (*SUN["col"], 1), (*SUN["cool"], 1)), scale=t.m("MULTIPLY", s, strength))
    # blue light low over the horizon, where the wires lead
    h = t.m("MULTIPLY", t.m("EXPONENT", t.m("DIVIDE", t.m("ABSOLUTE", dz), -.10)), t.step(dx, .35, .97))
    return t.v("ADD", c, t.v("SCALE", SUN["horizon"], scale=t.m("MULTIPLY", h, clk.outputs["Horizon"])))


def haze_group(clk, z_top, high, far, low, lowfar, glow_h, refl=.8, near=(.2, 1.2), below=.022, floor=.07, floor_h=.018):
    """Air inside the glass: a faint blue veil the lens and every reflection see. Dark nearby (high), luminous over long
    distances like a dusk horizon (far), and lit from beneath by the transistor field (low, lowfar, scale height glow_h).
    For the lens, distance counts only below the top surface.
    Reflections stay true close by; what lies further off gives way to a virtual sky (clock: Env), else polished tops
    deep in the stack would mirror nothing but the dark underside of the next level."""
    g = bpy.data.node_groups.new("WHaze", "ShaderNodeTree")
    g.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketShader")
    g.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    t = NT(g); gi, go = t.node("NodeGroupInput"), t.node("NodeGroupOutput")
    G = t.geo(); cam = t.node("ShaderNodeCameraData"); lp = t.node("ShaderNodeLightPath")
    c = t.node("ShaderNodeGroup"); c.node_tree = clk
    px, _, pz = t.xyz(G["Position"]); ix, _, iz = t.xyz(G["Incoming"])
    inside = t.m("DIVIDE", t.m("MAXIMUM", t.m("SUBTRACT", z_top, pz), 0.0), t.m("MAXIMUM", iz, 1e-3))
    d = t.m("MINIMUM", cam.outputs["View Distance"], inside)
    isc, isg = lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"]
    d = t.mix(isc, t.m("MINIMUM", lp.outputs["Ray Length"], inside), d, "FLOAT")
    f = t.m("SUBTRACT", 1.0, t.m("EXPONENT", t.m("MULTIPLY", t.m("MULTIPLY", d, c.outputs["Density"]), -1.0)))
    w = t.m("MULTIPLY", t.m("EXPONENT", t.m("DIVIDE", t.m("MAXIMUM", pz, 0.0), -glow_h)), c.outputs["Low"])
    # the virtual sky and, for rays going down, the glow of the depths
    ray = t.v("SCALE", G["Incoming"], scale=-1.0)
    r = t.m("DIVIDE", lp.outputs["Ray Length"], c.outputs["Focus"])
    ev = t.m("MULTIPLY", t.m("MULTIPLY", t.step(r, *near), c.outputs["Env"]), t.m("SUBTRACT", isg, isc, clamp=True))
    dn = t.v("SCALE", (.16, .42, 1.0), scale=t.m("ADD", t.m("MULTIPLY", t.m("SQRT", w), below), t.m("MULTIPLY", t.m("EXPONENT", t.m("DIVIDE", t.m("MAXIMUM", pz, 0.0), -floor_h)), floor)))
    dn = t.v("SCALE", dn, scale=t.step(t.noise(G["Position"], 9.0, 0.0), .36, .66, .2, 1.9))      # some quarters are lit, others sleep
    gate = broken(t, t.v("ADD", G["Position"], t.v("SCALE", G["Incoming"], scale=lp.outputs["Ray Length"])), ray)
    ee = t.node("ShaderNodeEmission"); t.L.new(t.mix(t.step(iz, -.02, .02), sun(t, ray, c, gate, t.m("GREATER_THAN", lp.outputs["Glossy Depth"], 1.5)), dn), ee.inputs[0])
    m0 = t.node("ShaderNodeMixShader"); t.L.new(ev, m0.inputs[0]); t.L.new(gi.outputs[0], m0.inputs[1]); t.L.new(ee.outputs[0], m0.inputs[2])
    em = t.node("ShaderNodeEmission"); f2 = t.m("MULTIPLY", f, f); t.L.new(t.mix(w, t.mix(f2, high, far), t.mix(f2, low, lowfar)), em.inputs[0])
    f = t.m("MULTIPLY", f, t.m("ADD", isc, t.m("MULTIPLY", isg, refl), clamp=True))
    mx = t.node("ShaderNodeMixShader")
    t.L.new(f, mx.inputs[0]); t.L.new(m0.outputs[0], mx.inputs[1]); t.L.new(em.outputs[0], mx.inputs[2])
    # the end of the last street: far things drown in blue air, near ones stay dark against it
    near_ = t.m("SUBTRACT", 1.0, t.m("EXPONENT", t.m("DIVIDE", t.m("MAXIMUM", t.m("SUBTRACT", lp.outputs["Ray Length"], .025), 0.0), -.090)))
    ec, eg = t.node("ShaderNodeEmission"), t.node("ShaderNodeEmission"); t.L.new(dusk(t, ray, c, 1), ec.inputs[0]); t.L.new(dusk(t, ray, c, 0, 8.0), eg.inputs[0])
    qc, qg = (t.m("MULTIPLY", t.m("MULTIPLY", near_, c.outputs["Swell"]), k_) for k_ in (isc, t.m("MULTIPLY", t.m("SUBTRACT", isg, isc, clamp=True), .8)))
    m2, m3 = t.node("ShaderNodeMixShader"), t.node("ShaderNodeMixShader")
    t.L.new(qg, m2.inputs[0]); t.L.new(mx.outputs[0], m2.inputs[1]); t.L.new(eg.outputs[0], m2.inputs[2])
    t.L.new(qc, m3.inputs[0]); t.L.new(m2.outputs[0], m3.inputs[1]); t.L.new(ec.outputs[0], m3.inputs[2]); t.L.new(m3.outputs[0], go.inputs[0])
    return g


def flat(t, col):
    """Plate modes: show colour or height, unlit."""
    if not MODE:
        return False
    e = t.node("ShaderNodeEmission")
    if MODE == "height":
        z = t.xyz(t.geo()["Position"])[2]; col = t.vec(z, z, z)
    t.put(e.inputs[0], col); finish(t, e.outputs[0], None)
    return True


def finish(t, shader, haze):
    out = next((n for n in t.N if n.type == "OUTPUT_MATERIAL"), None) or t.node("ShaderNodeOutputMaterial")
    if haze is None:
        t.L.new(shader, out.inputs[0]); return
    h = t.node("ShaderNodeGroup"); h.node_tree = haze
    t.L.new(shader, h.inputs[0]); t.L.new(h.outputs[0], out.inputs[0])


def metal(name, haze, clk, grain, base=(.913, .539, .429), rough=(.13, .30), tilt=.05, tone=.10, twin=.20, thin=False, liner=(.40, .355, .325),
          side_rough=.34, wave=0.0, wave_scale=60.0, micro=0.0, warp=.9, glow=1.0, z0=0.0, h=1.0, shift=(0, 0, 0), bolts=0.0, side=None, along=(1.0, 0.0, 0.0), fine=0.0, ember=((1.0, .14, .006, 1), (1.0, .22, .012, 1))):
    """Crystalline damascene metal: grains with straight twin bands, a thin metallic liner rim, opaque side walls. A net that
    carries a pulse glows like hot metal does: gold and nearly white at the head, then its edges and single crystals in ever darker orange.
    side: colour of the walls where it differs from the top (copper with a pale skin). along: the way the wires of this level run."""
    m = bpy.data.materials.new(name)
    t = NT(m.node_tree); b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED")
    G = t.geo(); P = G["Position"]
    nz = t.node("ShaderNodeTexNoise"); t.L.new(P, nz.inputs["Vector"])          # crooked grain boundaries, uneven sizes
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = .9 / grain, 1.0
    Pg = t.v("ADD", P if not any(shift) else t.v("ADD", P, shift), t.v("SCALE", t.v("SUBTRACT", nz.outputs["Color"], (.5, .5, .5)), scale=warp * grain))
    c = t.voronoi(Pg, 1.0 / grain)["Color"]
    cx, cy, cz = t.xyz(c)
    dirv = t.v("NORMALIZE", t.v("SUBTRACT", c, (.5, .5, .5)))
    s = t.m("ADD", t.m("MULTIPLY", t.v("DOT_PRODUCT", P, dirv), 1.0 / (grain * twin * 2.6)), t.m("MULTIPLY", cx, 17.0))
    band = t.m("LESS_THAN", t.m("FRACT", s), t.m("ADD", .05 if thin else .10, t.m("MULTIPLY", cy, .11 if thin else .28)))
    band = t.m("MULTIPLY", band, t.m("GREATER_THAN", cz, .38))
    o = t.m("ADD", t.m("MULTIPLY", cz, .72), t.m("MULTIPLY", band, .30))
    itone = t.attr("tone", True)[0]
    k = t.m("ADD", 1.0 - tone * .75, t.m("MULTIPLY", o, tone * 1.5))
    k = t.m("MULTIPLY", k, t.m("ADD", 1.0, t.m("MULTIPLY", itone, .05)))
    li = t.attr("liner")[0]
    nup = t.m("ABSOLUTE", t.xyz(G["Normal"])[2]); top = t.step(nup, .55, .9)
    far = t.m("DIVIDE", t.node("ShaderNodeCameraData").outputs["View Distance"], grain)
    groove = t.step(t.voronoi(Pg, 1.0 / grain, "DISTANCE_TO_EDGE")["Distance"], .0, .013, 1.0, 0.0) if micro > 0 else None
    if groove is not None:                                      # hairline grain boundaries on the polished tops; gone in the distance
        groove = t.m("MULTIPLY", t.m("MULTIPLY", groove, t.mix(top, .8, 1.0, "FLOAT") if bolts else top), t.step(far, 5.0, 14.0, 1.0, 0.0))
        k = t.m("MULTIPLY", k, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", groove, .16)))
    # the walls: fine vertical streaks from the etch, darker towards the foot
    v = t.m("MULTIPLY", t.m("SUBTRACT", t.xyz(P)[2], z0 + h / 2), 2.0 / h)
    streak = t.noise(t.v("MULTIPLY", P, (1.0, 1.0, .10)), 3.2 / (h * .9), 2.0, .55)
    ks = t.m("MULTIPLY", t.step(v, -1.3, .9, .50, 1.0), t.m("ADD", .72, t.m("MULTIPLY", streak, .56)))
    k = t.m("MULTIPLY", k, t.mix(top, ks, 1.0, "FLOAT"))
    if fine > 0:                                                # marks of the etch as fine as the lens can see
        fn = t.noise(t.v("MULTIPLY", P, (1.0, 1.0, .06)), fine, 4.0 if bolts else 2.0, .70)
        k = t.m("MULTIPLY", k, t.mix(top, t.m("ADD", .30, t.m("MULTIPLY", fn, 1.4)), 1.0, "FLOAT"))
    col = t.v("SCALE", base if side is None else t.mix(top, (*side, 1.0), (*base, 1.0)), scale=k)
    col = t.mix(li, col, (*liner, 1.0))
    t.L.new(col, b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 1.0
    r = t.m("ADD", rough[0], t.m("MULTIPLY", t.m("ADD", t.m("MULTIPLY", cx, .7), t.m("MULTIPLY", band, .3)), rough[1] - rough[0]))
    r = t.mix(top, side_rough, r, "FLOAT")
    r = t.mix(li, r, .30, "FLOAT")
    t.L.new(r, b.inputs["Roughness"])
    # each crystal face etches at a slightly different angle
    dn = t.v("ADD", t.v("SUBTRACT", c, (.5, .5, .5)), t.v("SCALE", t.v("SUBTRACT", t.vec(cy, cz, cx), (.5, .5, .5)), scale=t.m("MULTIPLY", band, .8)))
    N = t.v("NORMALIZE", t.v("ADD", G["Normal"], t.v("SCALE", dn, scale=t.mix(top, tilt * (2.2 if bolts else .6), tilt, "FLOAT"))))
    if wave > 0:                                                # fine side wall roughness, drawn out vertically by the etch
        q = t.v("MULTIPLY", P, (1.0, 1.0, .22))
        bp = t.node("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = wave
        ht = t.m("MULTIPLY", t.noise(q, wave_scale, 3.0, .6), t.m("SUBTRACT", 1.0, t.m("MULTIPLY", top, .9)))
        if micro > 0:                                           # polish and etch marks a few nanometres across, only near the lens
            ht = t.m("ADD", ht, t.m("MULTIPLY", t.noise(P, 1.0 / micro, 2.0, .6), t.m("MULTIPLY", t.step(far, 4.0, 14.0, 1.0, 0.0), .022 * micro / wave)))
            ht = t.m("SUBTRACT", ht, t.m("MULTIPLY", groove, .0004 * grain / wave))
            ht = t.m("MULTIPLY", ht, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", t.step(li, .12, .55), .85)))
        if fine > 0:
            ht = t.m("ADD", ht, t.m("MULTIPLY", fn, t.m("MULTIPLY", t.m("MULTIPLY", t.m("SUBTRACT", 1.0, top), t.step(li, .15, .55, 1.0, 0.0)), .0011 / wave)))
        t.L.new(ht, bp.inputs["Height"]); t.L.new(N, bp.inputs["Normal"])
        N = bp.outputs[0]
    t.L.new(N, b.inputs["Normal"])
    lp = t.node("ShaderNodeLightPath"); out = b.outputs[0]
    # what reflections see: the same metal without its fine structure, at a fraction of the cost (the unused branch is skipped)
    q = t.node("ShaderNodeBsdfAnisotropic")
    t.L.new(t.v("SCALE", tuple(.97 * v_ for v_ in base) if side is None else t.mix(top, (*(.97 * v_ for v_ in side), 1.0), (*(.97 * v_ for v_ in base), 1.0)), scale=t.m("MULTIPLY", t.m("ADD", 1.0, t.m("MULTIPLY", itone, .05)), t.mix(top, .74, 1.0, "FLOAT"))), q.inputs["Color"])
    t.L.new(t.mix(top, side_rough, .5 * (rough[0] + rough[1]), "FLOAT"), q.inputs["Roughness"])
    cheap = q.outputs[0]
    if glow > 0:
        ck = t.node("ShaderNodeGroup"); ck.node_tree = clk
        gr = t.attr("gr", True)[0]                              # frames the light takes per um. It comes in at v0, spreads both ways along the wire, and runs down the vias under it
        sv, a0, a1 = t.v("DOT_PRODUCT", P, along), t.attr("v0", True)[0], t.attr("v1", True)[0]
        way = t.m("ADD", t.m("ABSOLUTE", t.m("SUBTRACT", sv, a0)), t.m("MAXIMUM", t.m("SUBTRACT", z0, t.xyz(P)[2]), 0.0))
        go = t.m("SIGN", t.m("SUBTRACT", a1, a0))               # the stub behind the entry stays nearly dark, beyond the exit the light fades out
        past = t.m("ADD", t.m("MULTIPLY", t.m("MAXIMUM", t.m("MULTIPLY", t.m("SUBTRACT", a0, sv), go), 0.0), 3.0), t.m("MAXIMUM", t.m("MULTIPLY", t.m("SUBTRACT", sv, a1), go), 0.0))
        x = t.m("SUBTRACT", t.m("SUBTRACT", ck.outputs["Frame"], t.attr("t0", True)[0]), t.m("MULTIPLY", gr, way))
        x = t.m("DIVIDE", x, t.m("MAXIMUM", t.attr("dur", True)[0], .01)); xp = t.m("MAXIMUM", x, 0.0)
        rise = t.m("MULTIPLY", t.step(x, -1.5, .7), t.m("EXPONENT", t.m("MULTIPLY", t.m("MULTIPLY", past, gr), -.55)))
        head = t.m("MULTIPLY", rise, t.m("EXPONENT", t.m("MULTIPLY", xp, -.42))); env = t.m("ADD", t.m("MULTIPLY", head, .74), t.m("MULTIPLY", rise, t.m("MULTIPLY", t.m("EXPONENT", t.m("MULTIPLY", xp, -.13)), .26)))
        hue = t.node("ShaderNodeValToRGB"); hue.color_ramp.interpolation = "B_SPLINE"; ce = hue.color_ramp.elements
        ce[0].position, ce[0].color, ce[1].position, ce[1].color = .0, ember[0], 1.0, (1.0, .62, .29, 1)
        for p_, c_ in ((.22, ember[1]), (.55, (1.0, .40, .080, 1))):
            q_ = ce.new(p_); q_.color = c_
        amp = t.attr("amp", True)[0]; t.L.new(t.m("MULTIPLY", env, t.m("ADD", .60, t.m("MULTIPLY", amp, .40))), hue.inputs[0]); hue = hue.outputs[0]
        near_ = t.step(t.m("DIVIDE", t.node("ShaderNodeCameraData").outputs["View Distance"], ck.outputs["Focus"]), .40, .95, .12, 1.0)      # what passes close to the lens stays metal
        env = t.m("MULTIPLY", env, amp); head = t.m("MULTIPLY", head, amp)
        em = t.node("ShaderNodeEmission"); t.L.new(hue, em.inputs[0]); t.L.new(t.m("MULTIPLY", env, 1.15 * glow), em.inputs[1])
        ad = t.node("ShaderNodeAddShader"); t.L.new(cheap, ad.inputs[0]); t.L.new(em.outputs[0], ad.inputs[1]); cheap = ad.outputs[0]
        # seen directly: a hot edge, crystals of uneven brightness on top, walls that fall off into the dark; at the head of the pulse all of it is hot
        u = t.step(v, -1.0, 1.0, 0.0, 1.0, "LINEAR")
        wall = t.m("MULTIPLY", t.m("ADD", .035, t.m("MULTIPLY", t.m("POWER", u, 3.0), .60)), t.m("ADD", .50, t.m("MULTIPLY", streak, 1.0)))
        wall = t.mix(t.step(v, -1.3, -1.02), .30, wall, "FLOAT")  # a via: even all the way down
        face = t.m("ADD", .10, t.m("MULTIPLY", t.m("POWER", o, 1.5), .42))
        heat = t.m("ADD", t.mix(top, wall, face, "FLOAT"), t.m("MULTIPLY", li, .40))
        core = t.mix(top, t.m("MULTIPLY", t.m("ADD", .25, t.m("MULTIPLY", u, .75)), t.m("ADD", .20, t.m("MULTIPLY", streak, 1.6))), t.m("ADD", .30, t.m("MULTIPLY", t.m("POWER", o, 1.3), 1.25)), "FLOAT")
        if groove is not None:
            core = t.m("MULTIPLY", core, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", groove, .55)))
        core = t.mix(li, core, 1.15, "FLOAT")
        lit = t.m("MULTIPLY", t.m("MULTIPLY", t.m("ADD", t.m("MULTIPLY", t.m("MULTIPLY", env, heat), 1.0), t.m("MULTIPLY", t.m("MULTIPLY", head, head), t.m("MULTIPLY", core, .80))), near_), glow)
        if bolts > 0:                                           # light that falls through the gaps between the lines above (one every `bolts`) and strikes the walls
            f_ = t.m("ADD", t.m("DIVIDE", t.m("ADD", t.xyz(P)[0], t.m("MULTIPLY", t.xyz(P)[2], -.62)), bolts), .10)
            q_ = t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", f_), .5))
            wn = t.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D"); t.L.new(t.m("FLOOR", f_), wn.inputs["W"])
            bl = t.m("MULTIPLY", t.step(q_, .05, .21, 1.0, 0.0), t.m("ADD", .35, t.m("MULTIPLY", wn.outputs["Value"], .65)))
            bl = t.m("MULTIPLY", t.m("MULTIPLY", bl, t.m("ADD", .25, t.m("MULTIPLY", u, .75))), t.m("MULTIPLY", t.m("ADD", .45, t.m("MULTIPLY", streak, 1.1)), t.m("ADD", .65, t.m("MULTIPLY", o, .7))))
            bl = t.m("MULTIPLY", t.m("MULTIPLY", bl, t.m("MULTIPLY", t.mix(top, 1.0, .25, "FLOAT"), t.step(t.m("ABSOLUTE", t.xyz(G["Normal"])[0]), .30, .75, 1.0, 0.0))), ck.outputs["Bolt"])
            if fine > 0:
                bl = t.m("MULTIPLY", bl, t.m("ADD", .1, t.m("MULTIPLY", fn, 1.8)))
            hue = t.mix(t.step(bl, .0, .02), hue, (1.0, .84, .70, 1)); lit = t.m("ADD", lit, bl)
        t.L.new(hue, b.inputs["Emission Color"]); t.L.new(lit, b.inputs["Emission Strength"])
        m.cycles.emission_sampling = "NONE"                     # neighbours are lit through reflections; no light tree entries
    sw = t.node("ShaderNodeMixShader"); t.L.new(lp.outputs["Is Camera Ray"], sw.inputs[0]); t.L.new(cheap, sw.inputs[1]); t.L.new(out, sw.inputs[2]); out = sw.outputs[0]
    if not flat(t, col):
        finish(t, out, haze)
    return m


def soft_window(ld, col=(1, 1, 1), edge=.5):
    """Give an area light a soft falloff toward its rim, so reflections of it have no hard outline."""
    ld.use_nodes = True
    t = NT(ld.node_tree); t.N.clear()
    G = t.geo(); u, v, _ = t.xyz(G["Parametric"])
    # Parametric runs 0..1 over the lamp
    x, y = t.m("MULTIPLY", t.m("ABSOLUTE", t.m("SUBTRACT", u, .5)), 2.0), t.m("MULTIPLY", t.m("ABSOLUTE", t.m("SUBTRACT", v, .5)), 2.0)
    r = t.m("SQRT", t.m("ADD", t.m("MULTIPLY", x, x), t.m("MULTIPLY", y, y)))
    e = t.node("ShaderNodeEmission"); t.put(e.inputs[0], (*col, 1)); t.L.new(t.step(r, 1.0 - edge, 1.0, 1.0, 0.0), e.inputs[1])
    o = t.node("ShaderNodeOutputLight"); t.L.new(e.outputs[0], o.inputs[0])


def lens_only(ob):
    for k in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"):
        setattr(ob, k, False)
    return ob


def transistors(name, haze, clk, gate=.048, row=.175, row0=0.0, gain=1.0):
    """What shines up between the gate bars: every channel of every cell row, each breathing at its own slow pace."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    x, y, _ = t.xyz(t.geo()["Position"])
    ck = t.node("ShaderNodeGroup"); ck.node_tree = clk
    fy = t.m("DIVIDE", t.m("SUBTRACT", y, row0), row); r = t.m("FLOOR", fy); q = t.m("FRACT", fy)
    gx = t.m("DIVIDE", x, gate); ix = t.m("FLOOR", gx); px = t.m("SUBTRACT", t.m("FRACT", gx), .5)
    # two sheet stacks per cell row (n and p), 35 nm wide
    bell = lambda v, w: t.m("EXPONENT", t.m("MULTIPLY", t.m("MULTIPLY", t.m("DIVIDE", v, w), t.m("DIVIDE", v, w)), -1.0))
    n_, p_ = bell(t.m("SUBTRACT", q, .25), .12), bell(t.m("SUBTRACT", q, .75), .12)
    across = bell(px, .30)
    side = t.m("GREATER_THAN", q, .5)
    wn = t.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D"); t.L.new(t.vec(ix, r, side), wn.inputs["Vector"])
    a, b, c = t.xyz(wn.outputs["Color"])
    ph = t.m("ADD", t.m("DIVIDE", ck.outputs["Frame"], t.m("ADD", 46.0, t.m("MULTIPLY", b, 60.0))), a)
    s = t.m("ADD", .5, t.m("MULTIPLY", t.m("SINE", t.m("MULTIPLY", ph, 6.28318)), .5))
    s = t.m("MULTIPLY", t.m("POWER", s, 3.0), t.m("LESS_THAN", c, .55))
    e = t.node("ShaderNodeEmission"); t.L.new(t.mix(s, (.05, .20, .72, 1), (.32, .62, 1.0, 1)), e.inputs[0])
    t.L.new(t.m("MULTIPLY", t.m("ADD", t.m("MULTIPLY", t.m("MULTIPLY", t.m("ADD", n_, p_), across), t.m("ADD", .5, t.m("MULTIPLY", s, 1.7))), .10), gain), e.inputs[1])
    m.cycles.emission_sampling = "NONE"
    finish(t, e.outputs[0], haze)
    return m


def woven(name, haze, pitch=.13, fill=.54):
    """Stand-in for the levels below the far tiles: broken lines along y, darker ones along x beneath, a few lit channels in the holes."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED")
    x, y, _ = t.xyz(t.geo()["Position"])

    def white(a, c, k):
        n = t.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D"); t.L.new(t.vec(a, c, k), n.inputs["Vector"]); return n.outputs["Value"]

    def lines(u, v, k):
        fu = t.m("DIVIDE", u, pitch); iu = t.m("FLOOR", fu)
        w = t.m("ADD", t.m("DIVIDE", v, pitch * 5.0), t.m("MULTIPLY", white(iu, 0.0, k), 7.0)); iv = t.m("FLOOR", w)
        r = white(iu, iv, k + 1.0)
        on = t.m("MULTIPLY", t.m("LESS_THAN", t.m("FRACT", fu), fill), t.m("LESS_THAN", t.m("FRACT", w), t.m("ADD", .55, t.m("MULTIPLY", r, .4))))
        return t.m("MULTIPLY", on, t.m("GREATER_THAN", r, .10)), r
    on1, r1 = lines(x, y, 1.0); on2, r2 = lines(y, x, 5.0)
    k = t.mix(on1, t.m("MULTIPLY", on2, t.m("ADD", .22, t.m("MULTIPLY", r2, .3))), t.m("ADD", .60, t.m("MULTIPLY", r1, .4)), "FLOAT")
    col = t.v("SCALE", (.90, .50, .37), scale=t.m("ADD", .02, k))
    t.L.new(col, b.inputs["Base Color"]); b.inputs["Metallic"].default_value = 1.0; b.inputs["Roughness"].default_value = .20
    c = t.v("SCALE", t.vec(t.m("SUBTRACT", r1, .5), t.m("SUBTRACT", r2, .5), 0.0), scale=.16)
    t.L.new(t.v("NORMALIZE", t.v("ADD", (0, 0, 1), c)), b.inputs["Normal"])
    dots = t.m("GREATER_THAN", white(t.m("FLOOR", t.m("DIVIDE", x, .048)), t.m("FLOOR", t.m("DIVIDE", y, .06)), 9.0), .93)
    dots = t.m("MULTIPLY", dots, t.m("SUBTRACT", 1.0, t.m("MAXIMUM", on1, on2)))
    b.inputs["Emission Color"].default_value = (.10, .34, 1.0, 1); t.L.new(t.m("MULTIPLY", dots, .8), b.inputs["Emission Strength"])
    m.cycles.emission_sampling = "NONE"
    if not flat(t, col):
        finish(t, b.outputs[0], haze)
    return m


def outlines(name, clk, y0, z0, pitch=.014, half=.0026):
    """A pane that draws only the outlines of stacked sheets, two stacks side by side: light that leaks out of the thin glass around them. Clock: Sheets."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    ck = t.node("ShaderNodeGroup"); ck.node_tree = clk
    P = t.geo()["Position"]; _, y, z = t.xyz(t.v("SUBTRACT", P, (0.0, y0, z0)))
    rag = t.m("MULTIPLY", t.m("SUBTRACT", t.noise(P, 1500.0, 2.0, .6), .5), .0007)
    k = t.m("MAXIMUM", t.m("MINIMUM", t.m("ROUND", t.m("DIVIDE", z, pitch)), 1.0), -1.0); dz = t.m("ABSOLUTE", t.m("SUBTRACT", z, t.m("MULTIPLY", k, pitch)))
    def sheet(a, b):                                            # signed distance to a bar from y = b to y = a (left end round, seen from the lens)
        c, h, r = (a + b) / 2, (a - b) / 2, .0019
        qx, qz = t.m("SUBTRACT", t.m("ABSOLUTE", t.m("SUBTRACT", y, c)), h - r), t.m("SUBTRACT", dz, half - r)
        out = t.m("SQRT", t.m("ADD", t.m("POWER", t.m("MAXIMUM", qx, 0.0), 2.0), t.m("POWER", t.m("MAXIMUM", qz, 0.0), 2.0)))
        return t.m("SUBTRACT", t.m("ADD", out, t.m("MINIMUM", t.m("MAXIMUM", qx, qz), 0.0)), r)
    d1, d2 = sheet(.0081, -.0400), sheet(.0800, .0362)          # the first one is cut off at y = -.0155
    cut = t.step(y, -.0160, -.0150)
    lum = lambda d: t.m("ADD", t.m("EXPONENT", t.m("MULTIPLY", t.m("POWER", t.m("DIVIDE", t.m("ADD", d, rag), .00036), 2.0), -1.0)), t.m("MULTIPLY", t.m("EXPONENT", t.m("DIVIDE", t.m("MAXIMUM", d, 0.0), -.0012)), .16))
    on = t.m("ADD", t.m("MULTIPLY", lum(d1), cut), lum(d2)); inside = t.m("MAXIMUM", t.m("MULTIPLY", t.step(d1, -.0004, .0002, 1.0, 0.0), cut), t.step(d2, -.0004, .0002, 1.0, 0.0))
    far = t.m("DIVIDE", 1.0, t.m("ADD", 1.0, t.m("POWER", t.m("DIVIDE", t.m("SQRT", t.m("ADD", t.m("MULTIPLY", y, y), t.m("MULTIPLY", z, z))), .034), 2.0)))
    e = t.node("ShaderNodeEmission"); e.inputs[0].default_value = (.085, .270, .560, 1); t.L.new(t.m("MULTIPLY", t.m("MULTIPLY", t.m("MULTIPLY", on, far), ck.outputs["Sheets"]), .42), e.inputs[1])
    tr = t.node("ShaderNodeBsdfTransparent"); w = t.m("SUBTRACT", 1.0, t.m("MULTIPLY", t.m("MULTIPLY", inside, ck.outputs["Sheets"]), .55)); t.L.new(t.vec(w, w, w), tr.inputs[0])
    ad = t.node("ShaderNodeAddShader"); t.L.new(tr.outputs[0], ad.inputs[0]); t.L.new(e.outputs[0], ad.inputs[1])
    o = t.node("ShaderNodeOutputMaterial"); t.L.new(ad.outputs[0], o.inputs[0]); m.cycles.emission_sampling = "NONE"
    return m


def gates(name, haze, pitch=.048, half=.0085):
    """Gate bars seen from above: a dark cap between two thin pale spacers."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED"); G = t.geo()
    q = t.m("MULTIPLY", t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", t.m("DIVIDE", t.xyz(G["Position"])[0], pitch)), .5)), pitch / half)
    li = t.m("MULTIPLY", t.m("MULTIPLY", t.step(q, .60, .68), t.step(q, .84, .92, 1.0, 0.0)), t.step(t.xyz(G["Normal"])[2], .6, .9))
    col = t.mix(li, (.075, .08, .09, 1), (.42, .43, .46, 1)); t.L.new(col, b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 1.0; t.L.new(t.mix(li, .42, .30, "FLOAT"), b.inputs["Roughness"])
    if not flat(t, col):
        finish(t, b.outputs[0], haze)
    return m


def plain(name, haze, base, rough=.4, metallic=1.0, emit=None, strength=0.0):
    m = bpy.data.materials.new(name)
    t = NT(m.node_tree); b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED")
    t.put(b.inputs["Base Color"], base); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metallic
    if emit is not None:
        t.put(b.inputs["Emission Color"], emit); b.inputs["Emission Strength"].default_value = strength
        m.cycles.emission_sampling = "NONE"
    if not flat(t, base):
        finish(t, b.outputs[0], haze)
    return m


def sky(world, key_dir, key_col, key, base, below, cam_col, cam_low=None, strip=0.0, clk=None):
    """Studio sky above the chip: dark blue dome, one big soft window, a thin strip light. The lens itself only ever sees haze."""
    t = NT(world.node_tree); t.N.clear()
    out, bg = t.node("ShaderNodeOutputWorld"), t.node("ShaderNodeBackground")
    d = t.v("NORMALIZE", t.node("ShaderNodeTexCoord").outputs["Generated"])
    x, y, z = t.xyz(d)
    import mathutils
    k = mathutils.Vector(key_dir).normalized()
    dot = t.v("DOT_PRODUCT", d, tuple(k))
    win = t.m("ADD", t.m("MULTIPLY", t.step(dot, .93, .997), .62), t.m("MULTIPLY", t.step(dot, .52, .985), .38))     # a bright heart in a wide soft halo
    col = t.mix(t.step(z, -.05, .25), below, base)
    win = t.m("MULTIPLY", win, key)
    if clk:                                                     # opening only: one long softbox, its edge breaks up on the crystals
        c = t.node("ShaderNodeGroup"); c.node_tree = clk
        win = t.m("MULTIPLY", win, c.outputs["Key"])
        u = t.m("DIVIDE", t.m("ADD", t.m("MULTIPLY", y, .85), t.m("MULTIPLY", x, .53)), t.m("MAXIMUM", z, .2))
        bar = t.step(t.m("ABSOLUTE", t.m("SUBTRACT", u, .11)), .006, .125, 1.0, 0.0)
        win = t.m("ADD", win, t.m("MULTIPLY", t.m("MULTIPLY", bar, t.m("GREATER_THAN", z, .2)), c.outputs["Open"]))
    col = t.mix(1.0, col, t.v("SCALE", key_col, scale=win), blend="ADD")
    if strip > 0:
        s = t.m("MULTIPLY", t.step(t.m("ABSOLUTE", t.m("SUBTRACT", y, .35)), .03, .10, 1.0, 0.0), t.step(z, .1, .4))
        col = t.mix(1.0, col, t.v("SCALE", (.9, .95, 1.0), scale=t.m("MULTIPLY", s, strip)), blend="ADD")
    if clk:                                                     # deep in the stack the real sky gives way to the virtual one
        c = t.node("ShaderNodeGroup"); c.node_tree = clk
        col = t.v("SCALE", col, scale=c.outputs["Studio"])
        col = t.mix(c.outputs["Env"], col, sun(t, d, c))
    lp = t.node("ShaderNodeLightPath")
    if clk:                                                     # the lens looks out into endless haze, never into a black void
        cam_col = t.mix(c.outputs["Swell"], t.mix(c.outputs["Deep"], cam_col, cam_low), dusk(t, d, c, 1))
    col = t.mix(lp.outputs["Is Camera Ray"], col, cam_col)
    t.L.new(col, bg.inputs[0]); bg.inputs[1].default_value = 1.0
    t.L.new(bg.outputs[0], out.inputs[0])

# Copy of the next shot (state of 10:04, its new copper) for our last frames, see wafer_next.py. Do not edit.
