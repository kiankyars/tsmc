"""Small helper for writing node graphs as expressions. Used by all exterior_* modules."""
import bpy
from fab.mats import srgb


def lin(c):
    return srgb(c) if isinstance(c, str) else ((*c[:3], 1.0) if hasattr(c, "__len__") else (c, c, c, 1.0))


class G:
    """g = G(node_tree); values are sockets, numbers or tuples."""

    def __init__(self, nt):
        self.nt, self.N, self.K = nt, nt.nodes, nt.links

    def put(self, v, sock):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.K.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.K.new(v.outputs[0], sock)
        elif sock.type == "RGBA":
            sock.default_value = lin(v)
        elif sock.type in ("VECTOR", "ROTATION") and not hasattr(v, "__len__"):
            sock.default_value = (v, v, v)
        else:
            sock.default_value = v

    def node(self, typ, inputs=None, **props):
        n = self.N.new(typ)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.put(v, n.inputs[k])
        return n

    # ---- maths
    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            self.put(v, n.inputs[i])
        return n.outputs[0]

    def add(self, a, b): return self.m("ADD", a, b)
    def sub(self, a, b): return self.m("SUBTRACT", a, b)
    def mul(self, a, b): return self.m("MULTIPLY", a, b)
    def div(self, a, b): return self.m("DIVIDE", a, b)
    def mad(self, a, b, c): return self.m("MULTIPLY_ADD", a, b, c)
    def pow(self, a, b): return self.m("POWER", a, b)
    def max(self, a, b): return self.m("MAXIMUM", a, b)
    def min(self, a, b): return self.m("MINIMUM", a, b)
    def abs(self, a): return self.m("ABSOLUTE", a)
    def floor(self, a): return self.m("FLOOR", a)
    def frac(self, a): return self.m("FRACT", a)
    def lt(self, a, b): return self.m("LESS_THAN", a, b)
    def gt(self, a, b): return self.m("GREATER_THAN", a, b)
    def sat(self, a): return self.m("ADD", a, 0.0, clamp=True)
    def one(self, a): return self.m("SUBTRACT", 1.0, a)

    def remap(self, v, a, b, c=0.0, d=1.0, smooth=False):
        n = self.N.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        for k, x in (("Value", v), ("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            self.put(x, n.inputs[k])
        return n.outputs[0]

    # ---- vectors
    def v(self, op, a, b=None, scale=None, out=0):
        n = self.N.new("ShaderNodeVectorMath"); n.operation = op
        self.put(a, n.inputs[0]); self.put(b, n.inputs[1])
        if scale is not None:
            self.put(scale, n.inputs["Scale"])
        return n.outputs[out]

    def dot(self, a, b): return self.v("DOT_PRODUCT", a, b, out=1)
    def vscale(self, a, s): return self.v("SCALE", a, scale=s)

    def xyz(self, v):
        n = self.N.new("ShaderNodeSeparateXYZ"); self.put(v, n.inputs[0]); return n.outputs[0], n.outputs[1], n.outputs[2]

    def vec(self, x=0.0, y=0.0, z=0.0):
        n = self.N.new("ShaderNodeCombineXYZ")
        for i, q in enumerate((x, y, z)):
            self.put(q, n.inputs[i])
        return n.outputs[0]

    # ---- inputs
    def pos(self): return self._one("geo", "ShaderNodeNewGeometry").outputs["Position"]
    def geo(self, k): return self._one("geo", "ShaderNodeNewGeometry").outputs[k]
    def obj(self): return self._one("tc", "ShaderNodeTexCoord").outputs["Object"]
    def uv(self): return self._one("tc", "ShaderNodeTexCoord").outputs["UV"]
    def lp(self, k): return self._one("lp", "ShaderNodeLightPath").outputs[k]
    def rnd(self): return self._one("oi", "ShaderNodeObjectInfo").outputs["Random"]
    def dist(self): return self._one("cd", "ShaderNodeCameraData").outputs["View Distance"]

    def time(self):
        """Seconds, as a driven value, so textures can drift. frame 1 = 0."""
        n = self.N.get("_time")
        if n is None:
            n = self.N.new("ShaderNodeValue"); n.name = "_time"
            d = n.outputs[0].driver_add("default_value").driver; d.type = "SCRIPTED"; d.expression = "(frame-1)/24"
        return n.outputs[0]

    def _one(self, key, typ):
        k = "_" + key
        n = self.N.get(k)
        if n is None:
            n = self.N.new(typ); n.name = k
        return n

    def attr(self, name, inst=False, vec=False):
        n = self.N.new("ShaderNodeAttribute"); n.attribute_name = name; n.attribute_type = "INSTANCER" if inst else "GEOMETRY"
        return n.outputs["Vector" if vec else "Fac"]

    # ---- textures
    def noise(self, vec=None, scale=1.0, detail=4.0, rough=0.55, distort=0.0, dims="3D", w=None, color=False, lac=2.0):
        n = self.N.new("ShaderNodeTexNoise"); n.noise_dimensions = dims
        if vec is not None and dims != "1D":
            self.put(vec, n.inputs["Vector"])
        if w is not None:
            self.put(w, n.inputs["W"])
        for k, x in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", distort), ("Lacunarity", lac)):
            self.put(x, n.inputs[k])
        return n.outputs[1 if color else 0]

    def voronoi(self, vec=None, scale=1.0, feature="F1", out="Distance", rand=1.0, dims="3D", metric="EUCLIDEAN"):
        n = self.N.new("ShaderNodeTexVoronoi"); n.voronoi_dimensions = dims; n.feature = feature
        if feature != "DISTANCE_TO_EDGE":
            n.distance = metric
        self.put(vec, n.inputs["Vector"]); self.put(scale, n.inputs["Scale"]); self.put(rand, n.inputs["Randomness"])
        return n.outputs[out]

    def white(self, vec=None, w=None, dims="3D", color=False):
        n = self.N.new("ShaderNodeTexWhiteNoise"); n.noise_dimensions = dims
        if vec is not None:
            self.put(vec, n.inputs["Vector"])
        if w is not None:
            self.put(w, n.inputs["W"])
        return n.outputs["Color" if color else "Value"]

    def image(self, img, vec=None, interp="Linear", ext="REPEAT", alpha=False):
        n = self.N.new("ShaderNodeTexImage"); n.image = img; n.interpolation = interp; n.extension = ext
        if vec is not None:
            self.put(vec, n.inputs["Vector"])
        return n.outputs[1 if alpha else 0]

    # ---- colours
    def mix(self, f, a, b, mode="MIX"):
        n = self.N.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode
        self.put(f, n.inputs[0]); self.put(a, n.inputs[6]); self.put(b, n.inputs[7]); return n.outputs[2]

    def fmix(self, f, a, b):
        n = self.N.new("ShaderNodeMix"); n.data_type = "FLOAT"
        self.put(f, n.inputs[0]); self.put(a, n.inputs[2]); self.put(b, n.inputs[3]); return n.outputs[0]

    def cmul(self, col, f):
        """colour times scalar"""
        return self.vscale(col, f)

    def ramp(self, f, stops, interp="LINEAR"):
        n = self.N.new("ShaderNodeValToRGB"); r = n.color_ramp; r.interpolation = interp
        while len(r.elements) > 1:
            r.elements.remove(r.elements[-1])
        for i, (p, c) in enumerate(stops):
            e = r.elements[0] if i == 0 else r.elements.new(p)
            e.position, e.color = p, lin(c)
        self.put(f, n.inputs[0]); return n.outputs[0]

    def hsv(self, col, h=0.5, s=1.0, v=1.0):
        n = self.N.new("ShaderNodeHueSaturation")
        for k, x in (("Hue", h), ("Saturation", s), ("Value", v), ("Color", col)):
            self.put(x, n.inputs[k])
        return n.outputs[0]

    # ---- shaders
    def principled(self, color, rough=0.5, metal=0.0, normal=None, spec=0.5, ior=1.5, **kw):
        n = self.N.new("ShaderNodeBsdfPrincipled"); I = n.inputs
        for k, x in (("Base Color", color), ("Roughness", rough), ("Metallic", metal), ("Specular IOR Level", spec), ("IOR", ior), ("Normal", normal)):
            self.put(x, I[k])
        for k, x in kw.items():
            self.put(x, I[k.replace("_", " ")])
        return n.outputs[0]

    def diffuse(self, color, normal=None, rough=0.0):
        n = self.N.new("ShaderNodeBsdfDiffuse"); self.put(color, n.inputs[0]); self.put(rough, n.inputs[1]); self.put(normal, n.inputs["Normal"]); return n.outputs[0]

    def translucent(self, color, normal=None):
        n = self.N.new("ShaderNodeBsdfTranslucent"); self.put(color, n.inputs[0]); self.put(normal, n.inputs["Normal"]); return n.outputs[0]

    def glossy(self, color, rough=0.1, normal=None):
        n = self.N.new("ShaderNodeBsdfAnisotropic"); self.put(color, n.inputs["Color"]); self.put(rough, n.inputs["Roughness"]); self.put(normal, n.inputs["Normal"]); return n.outputs[0]

    def transparent(self, color=(1, 1, 1)):
        n = self.N.new("ShaderNodeBsdfTransparent"); self.put(color, n.inputs[0]); return n.outputs[0]

    def emission(self, color, strength=1.0):
        n = self.N.new("ShaderNodeEmission"); self.put(color, n.inputs[0]); self.put(strength, n.inputs[1]); return n.outputs[0]

    def smix(self, f, a, b):
        n = self.N.new("ShaderNodeMixShader"); self.put(f, n.inputs[0]); self.put(a, n.inputs[1]); self.put(b, n.inputs[2]); return n.outputs[0]

    def sadd(self, a, b):
        n = self.N.new("ShaderNodeAddShader"); self.put(a, n.inputs[0]); self.put(b, n.inputs[1]); return n.outputs[0]

    def fresnel(self, ior=1.5, normal=None):
        n = self.N.new("ShaderNodeFresnel"); self.put(ior, n.inputs[0]); self.put(normal, n.inputs["Normal"]); return n.outputs[0]

    def bump(self, height, strength=1.0, dist=1.0, normal=None):
        n = self.N.new("ShaderNodeBump"); self.put(strength, n.inputs["Strength"]); self.put(dist, n.inputs["Distance"])
        self.put(height, n.inputs["Height"]); self.put(normal, n.inputs["Normal"]); return n.outputs[0]


def material(name, light=False):
    """Empty material -> (material, G, connect(shader)). light=False: its glow is never sampled as a lamp (fast)."""
    m = bpy.data.materials.new(name); m.node_tree.nodes.clear()
    g = G(m.node_tree)
    out = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
    m.cycles.emission_sampling = "AUTO" if light else "NONE"

    def done(shader):
        m.node_tree.links.new(shader, out.inputs["Surface"]); return m
    return m, g, done


def grid_lines(g, u, v, du, dv, wu, wv, off=0.0):
    """1 on the joints of a panel grid (pitch du x dv, half widths wu, wv)."""
    a = g.abs(g.sub(g.frac(g.div(u, du)), 0.5)); b = g.abs(g.sub(g.frac(g.div(v, dv)), 0.5))
    return g.max(g.gt(a, 0.5 - wu / du), g.gt(b, 0.5 - wv / dv))


def sparkle(name, pos, power, col, k=.00034, rmin=.05, rmax=3.0, vel=None, face=None, fade=None):
    """Lamps seen from afar: every one is about a pixel wide at any distance and dims with distance squared, so it never flickers.
    power = radiance times area (m2). col = (n,3) or one colour. vel = metres per second (moves with scene time), face = unit direction it shines in,
    fade = (near, far) distances between which the dot takes over from a modelled lamp."""
    import numpy as np, math
    from fab.geo import spheres
    pos = np.asarray(pos, float).reshape(-1, 3); n = len(pos); col = np.broadcast_to(np.asarray(col, float), (n, 3)); m, g, done = material("spark_" + name)
    vis = g.max(g.lp("Is Camera Ray"), g.lp("Is Glossy Ray")); more = {}
    if face is not None: vis = g.mul(vis, g.pow(g.sat(g.dot(g.geo("Incoming"), g.attr("face", vec=True))), 1.5)); more["face"] = np.asarray(face, float)
    if fade: vis = g.mul(vis, g.remap(g.dist(), *fade, smooth=True))
    if vel is not None: more["vel"] = np.asarray(vel, float)
    done(g.emission(g.attr("col", vec=True), g.mul(g.attr("lum"), vis)))
    ob = spheres(name, pos, 1.0, m, dict(i0=np.broadcast_to(np.asarray(power, float), (n,)) / math.pi, col=col, **more)); ob.visible_shadow = ob.visible_diffuse = False
    ng = ob.modifiers[0].node_group; N, K = ng.nodes, ng.links; m2p = next(q for q in N if q.bl_idname == "GeometryNodeMeshToPoints"); src = m2p.inputs["Mesh"].links[0].from_socket
    if vel is not None:
        tm = N.new("GeometryNodeInputSceneTime"); va = N.new("GeometryNodeInputNamedAttribute"); va.data_type = "FLOAT_VECTOR"; va.inputs["Name"].default_value = "vel"; mu = N.new("ShaderNodeVectorMath"); mu.operation = "SCALE"
        K.new(va.outputs["Attribute"], mu.inputs[0]); K.new(tm.outputs["Seconds"], mu.inputs["Scale"]); sp = N.new("GeometryNodeSetPosition"); K.new(src, sp.inputs["Geometry"]); K.new(mu.outputs[0], sp.inputs["Offset"]); src = sp.outputs[0]
    cam = N.new("GeometryNodeInputActiveCamera"); oi = N.new("GeometryNodeObjectInfo"); oi.transform_space = "RELATIVE"; K.new(cam.outputs[0], oi.inputs["Object"]); p = N.new("GeometryNodeInputPosition")
    d = N.new("ShaderNodeVectorMath"); d.operation = "DISTANCE"; K.new(p.outputs[0], d.inputs[0]); K.new(oi.outputs["Location"], d.inputs[1])
    def mt(op, a, b): q = N.new("ShaderNodeMath"); q.operation = op; [K.new(v, q.inputs[i]) if hasattr(v, "is_output") else setattr(q.inputs[i], "default_value", v) for i, v in enumerate((a, b))]; return q.outputs[0]
    r = mt("MINIMUM", mt("MAXIMUM", mt("MULTIPLY", d.outputs["Value"], k), rmin), rmax); at = N.new("GeometryNodeInputNamedAttribute"); at.data_type = "FLOAT"; at.inputs["Name"].default_value = "i0"
    st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"; st.inputs["Name"].default_value = "lum"; K.new(src, st.inputs["Geometry"]); K.new(mt("DIVIDE", at.outputs["Attribute"], mt("MULTIPLY", r, r)), st.inputs["Value"])
    K.new(st.outputs[0], m2p.inputs["Mesh"]); K.new(r, m2p.inputs["Radius"]); return ob
