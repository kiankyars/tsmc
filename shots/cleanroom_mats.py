"""Shot 3 materials. Unit 1 m. Everything is a node tree (no OSL on this GPU)."""
import bpy
from fab.mats import srgb

PIX = 0.00058                               # width of one final pixel at 1 m through the 24 mm lens


class NT:
    """Write node trees like formulas."""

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
            self.L.new(v, sock); return
        if hasattr(sock, "default_value") and hasattr(sock.default_value, "__len__"):
            v = (v,) * len(sock.default_value) if isinstance(v, (int, float)) else tuple(v)
            if len(v) == 3 and len(sock.default_value) == 4:
                v = (*v, 1.0)
            if len(v) == 4 and len(sock.default_value) == 3:
                v = v[:3]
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

    def attr(self, name, kind="GEOMETRY"):
        n = self.node("ShaderNodeAttribute", attribute_name=name, attribute_type=kind)
        return n.outputs["Fac"]

    def noise(self, vec, scale, detail=2.0, rough=0.5, out=0):
        n = self.node("ShaderNodeTexNoise"); self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[out]

    def white(self, vec, out="Value"):
        n = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D"); self.put(n.inputs["Vector"], vec); return n.outputs[out]

    def bump(self, h, dist, strength=1.0, normal=None):
        n = self.node("ShaderNodeBump"); n.inputs["Strength"].default_value = strength; n.inputs["Distance"].default_value = dist
        self.put(n.inputs["Height"], h)
        if normal is not None:
            self.put(n.inputs["Normal"], normal)
        return n.outputs[0]

    def image(self, img, vec, interp="Linear", ext="EXTEND"):
        n = self.node("ShaderNodeTexImage", image=img, interpolation=interp, extension=ext); self.put(n.inputs[0], vec); return n.outputs[0], n.outputs[1]


def new(name):
    m = bpy.data.materials.new(name)
    t = NT(m.node_tree)
    b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED")
    return m, t, b


def lin(c):
    return srgb(c)[:3] if isinstance(c, str) else tuple(c)


def litho_tint(m, y0=22.0, y1=26.0, tint=(1.0, 0.74, 0.24)):
    """Glossy black mirrors the white bays behind the lens, and inside the yellow bay that neutral patch looks blue. It turns gold there, like everything else."""
    t = NT(m.node_tree); b = next(n for n in t.N if n.type == "BSDF_PRINCIPLED")
    y = t.xyz(t.node("ShaderNodeNewGeometry").outputs["Position"])[1]
    t.put(b.inputs["Specular Tint"], t.mix(t.step(y, y0, y1), (1.0, 1.0, 1.0, 1.0), (*tint, 1.0)))
    return m


def paint(name, color, rough=0.42, var=0.035, wave=0.0, peel=0.0, spec=0.5, metal=0.0, coat=0.0):
    """Painted sheet metal or plastic: a slightly different tone for every tool, soft roughness breakup, optional panel waviness."""
    m, t, b = new(name)
    P = t.node("ShaderNodeTexCoord").outputs["Object"]
    rnd = t.node("ShaderNodeObjectInfo").outputs["Random"]
    n1 = t.noise(P, 1.3, 3.0, 0.55)
    k = t.m("ADD", 1.0 - var, t.m("MULTIPLY", rnd, 1.2 * var))
    k = t.m("ADD", k, t.m("MULTIPLY", t.m("SUBTRACT", n1, 0.5), var * 1.3))
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular IOR Level"].default_value = spec
    t.put(b.inputs["Base Color"], t.v("SCALE", lin(color), scale=k))
    n2 = t.noise(P, 5.0, 4.0, 0.6)
    t.put(b.inputs["Roughness"], t.step(n2, 0.3, 0.7, max(0.02, rough * 0.86), min(1.0, rough * 1.16), "LINEAR"))
    if coat:
        b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.06
    nrm = None
    if wave:                                        # sheet metal is never flat: long soft dents
        nrm = t.bump(t.noise(P, 1.9, 1.0, 0.4), wave)
    if peel:
        nrm = t.bump(t.noise(P, 260.0, 1.0, 0.5), peel, normal=nrm)
    if nrm is not None:
        t.put(b.inputs["Normal"], nrm)
    return m


def metal(name, color, rough=0.3, brush=None, amount=0.35, wave=0.0, var=0.04):
    """Bare metal. brush = axis along which it was drawn or ground: 'x', 'y' or 'z' in object space."""
    m, t, b = new(name)
    P = t.node("ShaderNodeTexCoord").outputs["Object"]
    b.inputs["Metallic"].default_value = 1.0
    n1 = t.noise(P, 2.2, 3.0, 0.5)
    r = t.step(n1, 0.3, 0.7, rough * 0.85, rough * 1.2, "LINEAR")
    k = t.m("ADD", 1.0 - var * 0.5, t.m("MULTIPLY", n1, var))
    if brush:
        s = {"x": (1.5, 420.0, 420.0), "y": (420.0, 1.5, 420.0), "z": (420.0, 420.0, 1.5)}[brush]
        f = t.noise(t.v("MULTIPLY", P, s), 1.0, 2.0, 0.6)
        r = t.m("ADD", r, t.m("MULTIPLY", t.m("SUBTRACT", f, 0.5), amount * rough))
        k = t.m("ADD", k, t.m("MULTIPLY", t.m("SUBTRACT", f, 0.5), 0.10 * amount))
        b.inputs["Anisotropic"].default_value = 0.0
    t.put(b.inputs["Base Color"], t.v("SCALE", lin(color), scale=k))
    t.put(b.inputs["Roughness"], r)
    if wave:
        t.put(b.inputs["Normal"], t.bump(t.noise(P, 2.4, 1.0, 0.4), wave))
    return m


def plain(name, color, rough=0.5, metal=0.0, spec=0.5):
    m, t, b = new(name)
    t.put(b.inputs["Base Color"], lin(color)); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    return m


def tinted(name, tint, rough=0.03, ior=1.5):
    """Smoked or amber sheet: mirror-like front, tinted see-through, no refraction (cheap and free of fireflies)."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    out, tr, gl, mx, fr = t.node("ShaderNodeOutputMaterial"), t.node("ShaderNodeBsdfTransparent"), t.node("ShaderNodeBsdfGlossy"), t.node("ShaderNodeMixShader"), t.node("ShaderNodeFresnel")
    fr.inputs[0].default_value = ior; gl.inputs["Roughness"].default_value = rough
    t.put(tr.inputs[0], lin(tint)); t.put(gl.inputs[0], (1, 1, 1))
    t.L.new(fr.outputs[0], mx.inputs[0]); t.L.new(tr.outputs[0], mx.inputs[1]); t.L.new(gl.outputs[0], mx.inputs[2]); t.L.new(mx.outputs[0], out.inputs[0])
    return m


def melt(m, first, last, a, b):
    """A pane the lens is about to fly through: its reflections and its tint fade away between frames a and b, or they would go out like a lamp when the lens is through."""
    N, K = m.node_tree.nodes, m.node_tree.links; mx, tr = (next(n for n in N if n.type == k) for k in ("MIX_SHADER", "BSDF_TRANSPARENT")); src = mx.inputs[0].links[0].from_socket
    k = N.new("ShaderNodeMath"); k.operation = "MULTIPLY"; K.new(src, k.inputs[0]); K.new(k.outputs[0], mx.inputs[0]); c0 = tuple(tr.inputs[0].default_value)
    for f in range(first, last + 1):
        q = min(max((f - a) / (b - a), 0.0), 1.0); q = q * q * (3 - 2 * q)
        k.inputs[1].default_value = 1 - q; k.inputs[1].keyframe_insert("default_value", frame=f)
        tr.inputs[0].default_value = tuple(v + (1 - v) * q for v in c0); tr.inputs[0].keyframe_insert("default_value", frame=f)


def glow(name, color, strength, camera=None, sample=True):
    """Light source. camera = strength as seen directly by the lens."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    out, e = t.node("ShaderNodeOutputMaterial"), t.node("ShaderNodeEmission")
    t.put(e.inputs[0], lin(color))
    s = strength
    if camera is not None:
        s = t.mix(t.node("ShaderNodeLightPath").outputs["Is Camera Ray"], strength, camera, "FLOAT")
    t.put(e.inputs[1], s)
    t.L.new(e.outputs[0], out.inputs[0])
    if not sample:
        m.cycles.emission_sampling = "NONE"
    return m


def decal(name, img, rough=0.4, emit=0.0, cells=None, attr=None, attr_kind="OBJECT", alpha=False, gain=1.0):
    """Printed label, panel or screen from an atlas. cells = (columns, rows): the UVs cover one cell, `attr` picks which one."""
    m, t, b = new(name)
    uv = t.node("ShaderNodeTexCoord").outputs["UV"]
    if cells:
        c, r = cells
        i = t.m("ROUND", t.attr(attr, attr_kind))
        col = t.m("MODULO", i, c); row = t.m("FLOOR", t.m("DIVIDE", i, c))
        x, y, _ = t.xyz(uv)
        uv = t.vec(t.m("DIVIDE", t.m("ADD", x, col), c), t.m("SUBTRACT", 1.0, t.m("DIVIDE", t.m("ADD", t.m("SUBTRACT", 1.0, y), row), r)), 0.0)
    col, al = t.image(img, uv)
    b.inputs["Roughness"].default_value = rough
    if emit:
        t.put(b.inputs["Base Color"], (0.012, 0.012, 0.014))
        t.put(b.inputs["Emission Color"], col); b.inputs["Emission Strength"].default_value = emit
        m.cycles.emission_sampling = "NONE"
    else:
        t.put(b.inputs["Base Color"], t.v("SCALE", col, scale=gain) if gain != 1 else col)
    if alpha:
        t.put(b.inputs["Alpha"], al)
    return m


def floor(name, tiles, extent, holes=True):
    """Raised floor. `tiles` is one pixel per 0.6 m tile (R = kind, G B = tilt, A = tone), extent = (x0, y0, x1, y1) in metres."""
    m, t, b = new(name)
    G = t.node("ShaderNodeNewGeometry").outputs
    cam = t.node("ShaderNodeCameraData").outputs["View Distance"]
    P = G["Position"]
    x0, y0, x1, y1 = extent
    px, py, _ = t.xyz(P)
    uv = t.vec(t.m("DIVIDE", t.m("SUBTRACT", px, x0), x1 - x0), t.m("DIVIDE", t.m("SUBTRACT", py, y0), y1 - y0), 0.0)
    im = t.node("ShaderNodeTexImage", image=tiles, interpolation="Closest", extension="EXTEND"); t.put(im.inputs[0], uv)
    sp = t.node("ShaderNodeSeparateColor"); t.L.new(im.outputs[0], sp.inputs[0])
    kind, tx, ty, tone = sp.outputs[0], sp.outputs[1], sp.outputs[2], im.outputs[1]
    # size of a pixel on the floor, across and along the view
    ci = t.m("MAXIMUM", t.m("ABSOLUTE", t.v("DOT_PRODUCT", G["Incoming"], G["Normal"])), 0.02)
    foot = t.m("DIVIDE", t.m("MULTIPLY", cam, PIX), t.m("SQRT", ci))
    fine = t.m("DIVIDE", t.m("MULTIPLY", cam, PIX), ci)
    lx = t.m("SUBTRACT", t.m("FRACT", t.m("DIVIDE", t.m("SUBTRACT", px, x0), 0.6)), 0.5)          # -0.5..0.5 in the tile
    ly = t.m("SUBTRACT", t.m("FRACT", t.m("DIVIDE", t.m("SUBTRACT", py, y0), 0.6)), 0.5)
    ax, ay = t.m("ABSOLUTE", lx), t.m("ABSOLUTE", ly)
    edge = t.m("MULTIPLY", t.m("SUBTRACT", 0.5, t.m("MAXIMUM", ax, ay)), 0.6)                         # metres to the joint
    w = 0.0014
    joint = t.m("MULTIPLY", t.step(edge, w, t.m("ADD", t.m("MULTIPLY", foot, 1.2), w * 1.6), 1.0, 0.0), t.m("DIVIDE", w * 1.8, t.m("ADD", t.m("MULTIPLY", foot, 0.6), w * 1.8)))
    is_perf = t.m("MULTIPLY", t.m("GREATER_THAN", kind, 0.125), t.m("LESS_THAN", kind, 0.375))
    is_slot = t.m("MULTIPLY", t.m("GREATER_THAN", kind, 0.375), t.m("LESS_THAN", kind, 0.625))
    is_gril = t.m("GREATER_THAN", kind, 0.75)
    field = t.m("MULTIPLY", t.m("LESS_THAN", ax, 0.415), t.m("LESS_THAN", ay, 0.415))
    # round holes: 26 x 26, 10 mm; slots: 24 rows of 5 mm
    hx = t.m("SUBTRACT", t.m("FRACT", t.m("MULTIPLY", t.m("ADD", lx, 0.415), 26 / 0.83)), 0.5)
    hy = t.m("SUBTRACT", t.m("FRACT", t.m("MULTIPLY", t.m("ADD", ly, 0.415), 26 / 0.83)), 0.5)
    rr = t.m("SQRT", t.m("ADD", t.m("MULTIPLY", hx, hx), t.m("MULTIPLY", hy, hy)))
    pitch = 0.6 * 0.83 / 26
    soft = t.m("DIVIDE", fine, pitch)
    hole = t.step(rr, t.m("SUBTRACT", 0.265, t.m("MULTIPLY", soft, 0.35)), t.m("ADD", 0.265, t.m("MULTIPLY", soft, 0.35)), 1.0, 0.0)
    hole = t.mix(t.step(soft, 0.45, 1.0), hole, 0.221, "FLOAT")
    sx = t.m("LESS_THAN", t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", t.m("MULTIPLY", t.m("ADD", lx, 0.415), 8 / 0.83)), 0.5)), 0.42)
    sy = t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", t.m("MULTIPLY", t.m("ADD", ly, 0.415), 26 / 0.83)), 0.5))
    slot = t.m("MULTIPLY", t.step(sy, t.m("SUBTRACT", 0.15, t.m("MULTIPLY", soft, 0.35)), t.m("ADD", 0.15, t.m("MULTIPLY", soft, 0.35)), 1.0, 0.0), sx)
    slot = t.mix(t.step(soft, 0.45, 1.0), slot, 0.252, "FLOAT")
    dark = t.m("MULTIPLY", field, t.m("ADD", t.m("MULTIPLY", is_perf, hole), t.m("MULTIPLY", is_slot, slot)))
    # black grille: 2 x 2 squares, each with four round openings
    qx, qy = t.m("SUBTRACT", ax, 0.245), t.m("SUBTRACT", ay, 0.245)
    sq = t.m("LESS_THAN", t.m("MAXIMUM", t.m("ABSOLUTE", qx), t.m("ABSOLUTE", qy)), 0.215)
    ox, oy = t.m("SUBTRACT", t.m("ABSOLUTE", qx), 0.1), t.m("SUBTRACT", t.m("ABSOLUTE", qy), 0.1)
    ro = t.m("SQRT", t.m("ADD", t.m("MULTIPLY", ox, ox), t.m("MULTIPLY", oy, oy)))
    op = t.step(ro, 0.076, 0.080, 1.0, 0.0)
    # depth: follow the view ray 45 mm down inside each opening; where it leaves the shaft we see the lit wall
    ix, iy, iz = t.xyz(G["Incoming"])
    dz = t.m("DIVIDE", 0.045 / 0.6, t.m("MAXIMUM", iz, 0.08))
    sgx, sgy = t.m("SIGN", t.m("MULTIPLY", lx, qx)), t.m("SIGN", t.m("MULTIPLY", ly, qy))
    wx_ = t.m("SUBTRACT", ox, t.m("MULTIPLY", sgx, t.m("MULTIPLY", ix, dz))); wy_ = t.m("SUBTRACT", oy, t.m("MULTIPLY", sgy, t.m("MULTIPLY", iy, dz)))
    rw = t.m("SQRT", t.m("ADD", t.m("MULTIPLY", wx_, wx_), t.m("MULTIPLY", wy_, wy_)))
    shaft = t.step(rw, 0.078, 0.150, 0.0, 1.0)
    ring = t.m("MULTIPLY", t.step(ro, 0.078, 0.084), t.step(ro, 0.088, 0.094, 1.0, 0.0))
    # tone: every tile a little different, faint scuffs, long soft roughness drift
    n1 = t.noise(P, 0.9, 4.0, 0.6)
    sc = t.noise(t.v("MULTIPLY", P, (3.0, 11.0, 1.0)), 1.6, 5.0, 0.72)
    val = t.m("ADD", 0.95, t.m("MULTIPLY", tone, 0.07))
    val = t.m("MULTIPLY", val, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", joint, 0.86)))
    val = t.m("MULTIPLY", val, t.m("SUBTRACT", 1.0, dark))
    base = t.v("SCALE", (0.500, 0.500, 0.492), scale=val)
    gb = t.mix(op, (0.017, 0.017, 0.018, 1), t.mix(shaft, (0.0012, 0.0012, 0.0015, 1), (0.030, 0.030, 0.031, 1)))
    gb = t.mix(ring, gb, (0.06, 0.06, 0.062, 1))
    gs = t.m("MULTIPLY", is_gril, sq)
    base = t.mix(gs, base, gb)
    t.put(b.inputs["Base Color"], base)
    ro_ = t.m("ADD", 0.125, t.m("MULTIPLY", n1, 0.075))
    ro_ = t.m("ADD", ro_, t.m("MULTIPLY", t.step(sc, 0.56, 0.74), 0.10))
    ro_ = t.mix(gs, ro_, 0.42, "FLOAT")
    t.put(b.inputs["Roughness"], ro_)
    k = t.m("SUBTRACT", 1.0, t.m("MAXIMUM", dark, t.m("MAXIMUM", t.m("MULTIPLY", gs, op), joint)))
    t.put(b.inputs["Specular IOR Level"], t.m("MULTIPLY", k, 0.5))
    # every tile sits a hair out of level, and is very slightly dished
    tilt = 0.0060
    nx = t.m("ADD", t.m("MULTIPLY", t.m("SUBTRACT", tx, 0.5), tilt), t.m("MULTIPLY", lx, 0.0020))
    ny = t.m("ADD", t.m("MULTIPLY", t.m("SUBTRACT", ty, 0.5), tilt), t.m("MULTIPLY", ly, 0.0020))
    w1 = t.noise(P, 2.7, 1.0, 0.4, 1)
    wx, wy, _ = t.xyz(w1)
    nx = t.m("ADD", nx, t.m("MULTIPLY", t.m("SUBTRACT", wx, 0.5), 0.0030)); ny = t.m("ADD", ny, t.m("MULTIPLY", t.m("SUBTRACT", wy, 0.5), 0.0030))
    t.put(b.inputs["Normal"], t.v("NORMALIZE", t.vec(nx, ny, 1.0)))
    return m


def zone_fill(m, t, b, y, col, wall, white, yellow):
    """A little light of the zone on a ceiling: real ones carry many more lamps than ours."""
    z = t.mix(t.m("GREATER_THAN", y, wall), tuple(white * q for q in (.96, 1.0, .985)) + (1,), tuple(yellow * q for q in (1.0, .69, .030)) + (1,))
    t.put(b.inputs["Emission Color"], t.v("MULTIPLY", z, t.v("SCALE", col, scale=1.45))); b.inputs["Emission Strength"].default_value = 1.0
    m.cycles.emission_sampling = "NONE"


def panels(name, color, cell, rough=0.78, line=0.05, line_color="#c9cac8", axes=("x", "y"), origin=(0.0, 0.0), var=0.05, tilt=0.006, fill=None):
    """A flat surface divided into cells by grid tees: used for the side ceilings and tall walls."""
    m, t, b = new(name)
    G = t.node("ShaderNodeNewGeometry").outputs
    c = dict(zip("xyz", t.xyz(G["Position"])))
    cx, cy = cell
    u, v = t.m("DIVIDE", t.m("SUBTRACT", c[axes[0]], origin[0]), cx), t.m("DIVIDE", t.m("SUBTRACT", c[axes[1]], origin[1]), cy)
    eu = t.m("MULTIPLY", t.m("SUBTRACT", 0.5, t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", u), 0.5))), cx)
    ev = t.m("MULTIPLY", t.m("SUBTRACT", 0.5, t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", v), 0.5))), cy)
    e = t.m("MINIMUM", eu, ev)
    tee = t.m("LESS_THAN", e, line / 2)
    gap = t.m("MULTIPLY", t.m("GREATER_THAN", e, line / 2), t.m("LESS_THAN", e, line / 2 + 0.006))
    r = t.white(t.vec(t.m("FLOOR", u), t.m("FLOOR", v), 3.0), "Color")
    r1, r2, r3 = t.xyz(r)
    col = t.v("SCALE", lin(color), scale=t.m("ADD", 1 - var, t.m("MULTIPLY", r1, var * 1.4)))
    col = t.mix(tee, col, (*lin(line_color), 1)); col = t.mix(gap, col, (0.10, 0.10, 0.10, 1))
    t.put(b.inputs["Base Color"], col)
    if fill:
        zone_fill(m, t, b, c["y"], col, *fill)
    t.put(b.inputs["Roughness"], t.mix(tee, rough, 0.35, "FLOAT"))
    k = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    d = t.v("ADD", t.v("SCALE", k[axes[0]], scale=t.m("MULTIPLY", t.m("SUBTRACT", r2, 0.5), tilt)), t.v("SCALE", k[axes[1]], scale=t.m("MULTIPLY", t.m("SUBTRACT", r3, 0.5), tilt)))
    t.put(b.inputs["Normal"], t.v("NORMALIZE", t.v("ADD", G["Normal"], d)))
    return m


def rail(name, color, rough=0.33):
    """Extruded, clear-anodised aluminium: part mirror, part scatter from the oxide layer, so it stays silver beside the yellow bay.
    UV: u = metres along the rail, v = metres around the section."""
    m, t, b = new(name)
    uv = t.node("ShaderNodeTexCoord").outputs["UV"]
    P = t.node("ShaderNodeNewGeometry").outputs["Position"]
    b.inputs["Metallic"].default_value = 0.58
    f = t.noise(t.v("MULTIPLY", uv, (0.7, 900.0, 0.0)), 1.0, 2.0, 0.6)
    n1 = t.noise(P, 0.55, 3.0, 0.55)
    r = t.m("ADD", rough - 0.05, t.m("MULTIPLY", n1, 0.10))
    r = t.m("ADD", r, t.m("MULTIPLY", t.m("SUBTRACT", f, 0.5), 0.06))
    k = t.m("ADD", 0.93, t.m("ADD", t.m("MULTIPLY", t.m("SUBTRACT", f, 0.5), 0.04), t.m("MULTIPLY", n1, 0.10)))
    t.put(b.inputs["Base Color"], t.v("SCALE", lin(color), scale=k)); t.put(b.inputs["Roughness"], r)
    return m


def frost(name):
    m, t, b = new(name)
    t.put(b.inputs["Base Color"], (0.72, 0.74, 0.74)); b.inputs["Roughness"].default_value = 0.45
    b.inputs["Subsurface Weight"].default_value = 0.0; b.inputs["Alpha"].default_value = 0.72
    return m


def lens(name, color):
    """Coloured plastic lens of an unlit signal lamp."""
    m, t, b = new(name)
    t.put(b.inputs["Base Color"], color); b.inputs["Roughness"].default_value = 0.16; b.inputs["Coat Weight"].default_value = 0.6; b.inputs["Coat Roughness"].default_value = 0.04
    return m


def wafer(name):
    """Polished wafer edge and faces: mirror with thin-film tint that changes from wafer to wafer (object z)."""
    m, t, b = new(name)
    x, y, z = t.xyz(t.node("ShaderNodeTexCoord").outputs["Object"])
    i = t.m("FLOOR", t.m("DIVIDE", z, 0.010))
    r = t.white(t.vec(i, 7.0, 1.0), "Color"); r1, r2, r3 = t.xyz(r)
    c = t.mix(r1, (0.92, 0.52, 0.30, 1), (0.42, 0.66, 0.78, 1)); c = t.mix(t.m("MULTIPLY", r2, 0.7), c, (0.86, 0.80, 0.70, 1))
    b.inputs["Metallic"].default_value = 1.0; t.put(b.inputs["Base Color"], c); b.inputs["Roughness"].default_value = 0.08
    return m


def filter_face(name, color, cell, origin=(0.0, 0.0), fill=None):
    """Fan filter unit seen from below: fine white screen behind a thin frame. Matte."""
    m, t, b = new(name)
    G = t.node("ShaderNodeNewGeometry").outputs; cam = t.node("ShaderNodeCameraData").outputs["View Distance"]
    x, y, _ = t.xyz(G["Position"])
    u, v = t.m("DIVIDE", t.m("SUBTRACT", x, origin[0]), cell[0]), t.m("DIVIDE", t.m("SUBTRACT", y, origin[1]), cell[1])
    fu, fv = t.m("SUBTRACT", t.m("FRACT", u), .5), t.m("SUBTRACT", t.m("FRACT", v), .5)
    e = t.m("MULTIPLY", t.m("SUBTRACT", .5, t.m("MAXIMUM", t.m("ABSOLUTE", fu), t.m("ABSOLUTE", fv))), cell[0])
    r1, r2, r3 = t.xyz(t.white(t.vec(t.m("FLOOR", u), t.m("FLOOR", v), 9.0), "Color"))
    # pleats run one way: soft lines every 40 mm, gone in the distance
    fade = t.step(cam, 3.0, 12.0, 1.0, 0.0)
    pl = t.m("MULTIPLY", t.m("SUBTRACT", t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", t.m("DIVIDE", x, .04)), .5)), .25), t.m("MULTIPLY", fade, .22))
    k = t.m("ADD", t.m("ADD", .95, t.m("MULTIPLY", r1, .07)), pl)
    fr = t.m("LESS_THAN", e, .062); gp = t.m("MULTIPLY", t.m("GREATER_THAN", e, .062), t.m("LESS_THAN", e, .068))
    c = t.v("SCALE", lin(color), scale=k); c = t.mix(fr, c, (*lin("#c9cac8"), 1)); c = t.mix(gp, c, (.12, .12, .12, 1))
    t.put(b.inputs["Base Color"], c); b.inputs["Roughness"].default_value = .85
    if fill:
        zone_fill(m, t, b, y, c, *fill)
    t.put(b.inputs["Normal"], t.v("NORMALIZE", t.v("ADD", G["Normal"], t.vec(t.m("MULTIPLY", t.m("SUBTRACT", r2, .5), .012), t.m("MULTIPLY", t.m("SUBTRACT", r3, .5), .012), 0.0))))
    return m


def bay_ceiling(name, cell, origin, wall, white=.05, yellow=.17):
    """Ceiling over the bays in one surface: fine white filter screens in a grid of aluminium tees."""
    m, t, b = new(name); g = t.node("ShaderNodeNewGeometry").outputs; x, y, _ = t.xyz(g["Position"])
    u, v = t.m("DIVIDE", t.m("SUBTRACT", x, origin[0]), cell[0]), t.m("DIVIDE", t.m("SUBTRACT", y, origin[1]), cell[1])
    fu, fv = t.m("SUBTRACT", t.m("FRACT", u), .5), t.m("SUBTRACT", t.m("FRACT", v), .5)
    e = t.m("MULTIPLY", t.m("SUBTRACT", .5, t.m("MAXIMUM", t.m("ABSOLUTE", fu), t.m("ABSOLUTE", fv))), cell[0])
    r1, r2, r3 = t.xyz(t.white(t.vec(t.m("FLOOR", u), t.m("FLOOR", v), 5.0), "Color"))
    blank = t.m("GREATER_THAN", r1, .70)                                                     # three of ten cells hold a plain panel
    k = t.m("SUBTRACT", t.m("ADD", .93, t.m("MULTIPLY", r2, .10)), t.m("MULTIPLY", blank, .16))
    # 26 mm half tee, 8 mm joint, 30 mm frame of the filter, joint, screen
    tee, jo, fr, ji = t.m("LESS_THAN", e, .026), t.m("LESS_THAN", e, .034), t.m("LESS_THAN", e, .064), t.m("LESS_THAN", e, .070)
    c = t.v("SCALE", lin("#d3d4d1"), scale=k); c = t.mix(t.m("MULTIPLY", ji, t.m("SUBTRACT", 1.0, blank)), c, (.16, .16, .16, 1)); c = t.mix(t.m("MULTIPLY", fr, t.m("SUBTRACT", 1.0, blank)), c, (*lin("#c9cac8"), 1))
    c = t.mix(jo, c, (.10, .10, .10, 1)); c = t.mix(tee, c, (*lin("#cfd0ce"), 1))
    t.put(b.inputs["Base Color"], c); t.put(b.inputs["Roughness"], t.mix(tee, .85, .35, "FLOAT"))
    t.put(b.inputs["Normal"], t.v("NORMALIZE", t.v("ADD", g["Normal"], t.vec(t.m("MULTIPLY", t.m("SUBTRACT", r2, .5), .010), t.m("MULTIPLY", t.m("SUBTRACT", r3, .5), .010), 0.0))))
    zone_fill(m, t, b, y, c, wall, white, yellow)
    return m


def zone_glow(name, strength):
    """Lamp inside a tool: white in the white zone, yellow in the litho zone."""
    from .cleanroom_plan import Y_LITHO
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    out, e = t.node("ShaderNodeOutputMaterial"), t.node("ShaderNodeEmission")
    _, y, _ = t.xyz(t.node("ShaderNodeNewGeometry").outputs["Position"])
    t.put(e.inputs[0], t.mix(t.m("GREATER_THAN", y, Y_LITHO), (0.95, 1.0, 0.985, 1), (1.0, 0.67, 0.02, 1))); e.inputs[1].default_value = strength
    t.L.new(e.outputs[0], out.inputs[0])
    return m


def oneway(name, color, strength):
    """Lamp that shines from its front only."""
    m = glow(name, color, strength); t = NT(m.node_tree); e = next(n for n in t.N if n.type == "EMISSION")
    t.put(e.inputs[1], t.m("MULTIPLY", t.m("SUBTRACT", 1.0, t.node("ShaderNodeNewGeometry").outputs["Backfacing"]), strength))
    return m


def violet(name, rad=.26, camera=1.0, light=24.0):
    """Light of the source, seen through its port: a white-hot point in a violet haze that thins out to the rim. Object z axis is not used: distance from the middle comes from the UVs."""
    m = bpy.data.materials.new(name); t = NT(m.node_tree); t.N.clear()
    out, e = t.node("ShaderNodeOutputMaterial"), t.node("ShaderNodeEmission")
    from . import cleanroom_plan as P
    x, y, z = t.xyz(t.node("ShaderNodeNewGeometry").outputs["Position"])
    r = t.m("DIVIDE", t.m("SQRT", t.m("ADD", t.m("POWER", t.m("SUBTRACT", y, P.SEAM_Y), 2.0), t.m("POWER", t.m("SUBTRACT", z, P.WIN_Z), 2.0))), rad)
    g = lambda s: t.m("EXPONENT", t.m("MULTIPLY", t.m("POWER", t.m("DIVIDE", r, s), 2.0), -1.0))
    up = t.m("ADD", 1.0, t.m("MULTIPLY", t.m("DIVIDE", t.m("SUBTRACT", z, P.WIN_Z), rad), .30))                     # a little brighter towards the top, as in the vessel itself
    ring = t.m("ADD", 1.0, t.m("MULTIPLY", t.m("ADD", t.m("SINE", t.m("MULTIPLY", r, 97.0)), t.m("SINE", t.m("MULTIPLY", r, 61.0))), t.m("MULTIPLY", t.m("SUBTRACT", 1.0, g(.34)), .022)))      # turned grooves of the mirror behind the light
    core, inner = t.m("MULTIPLY", g(.040), 70.0), t.m("MULTIPLY", g(.125), 3.4)
    haze = t.m("MULTIPLY", t.m("MULTIPLY", t.m("ADD", t.m("MULTIPLY", g(.34), 1.05), t.m("ADD", t.m("MULTIPLY", g(.78), .30), .018)), up), ring)
    c = t.v("ADD", t.v("SCALE", (1.0, .88, 1.0), scale=core), t.v("ADD", t.v("SCALE", (.80, .48, 1.0), scale=inner), t.v("SCALE", (.60, .165, .96), scale=haze)))
    t.put(e.inputs[0], c)
    t.put(e.inputs[1], t.mix(t.node("ShaderNodeLightPath").outputs["Is Camera Ray"], light, camera, "FLOAT"))
    t.L.new(e.outputs[0], out.inputs[0])
    return m


def suit(name, color):
    """Polyester with a fine carbon-thread grid that only shows close up, slight sheen."""
    m, t, b = new(name)
    P = t.node("ShaderNodeTexCoord").outputs["Object"]; cam = t.node("ShaderNodeCameraData").outputs["View Distance"]
    x, y, z = t.xyz(P)
    ln = [t.m("LESS_THAN", t.m("ABSOLUTE", t.m("SUBTRACT", t.m("FRACT", t.m("DIVIDE", v, .006)), .5)), .06) for v in (x, z)]
    g = t.m("MULTIPLY", t.m("MAXIMUM", *ln), t.step(cam, 2.5, 7.0, .35, .0))
    t.put(b.inputs["Base Color"], t.v("SCALE", lin(color), scale=t.m("SUBTRACT", 1.0, g)))
    b.inputs["Roughness"].default_value = .62; b.inputs["Sheen Weight"].default_value = .25; b.inputs["Sheen Roughness"].default_value = .4
    t.put(b.inputs["Normal"], t.bump(t.noise(P, 38.0, 3.0, .55), .0011))
    return m
