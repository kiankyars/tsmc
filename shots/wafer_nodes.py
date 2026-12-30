"""Shot 6: small expression layer over shader nodes, so the optics below can be read as formulas."""
import bpy


class S:
    """A node socket (or number) with arithmetic."""
    __slots__ = ("t", "s")

    def __init__(self, t, s):
        self.t, self.s = t, s

    def _b(self, op, o, r=False):
        return self.t.m(op, o, self) if r else self.t.m(op, self, o)
    __add__ = lambda a, b: a._b("ADD", b)
    __radd__ = lambda a, b: a._b("ADD", b)
    __sub__ = lambda a, b: a._b("SUBTRACT", b)
    __rsub__ = lambda a, b: a._b("SUBTRACT", b, True)
    __mul__ = lambda a, b: a._b("MULTIPLY", b)
    __rmul__ = lambda a, b: a._b("MULTIPLY", b)
    __truediv__ = lambda a, b: a._b("DIVIDE", b)
    __rtruediv__ = lambda a, b: a._b("DIVIDE", b, True)
    __pow__ = lambda a, b: a._b("POWER", b)
    __neg__ = lambda a: a.t.m("MULTIPLY", a, -1.0)
    __abs__ = lambda a: a.t.m("ABSOLUTE", a)
    __gt__ = lambda a, b: a._b("GREATER_THAN", b)
    __lt__ = lambda a, b: a._b("LESS_THAN", b)


class Tree:
    def __init__(self, nt):
        self.nt, self.N, self.K = nt, nt.nodes, nt.links

    @staticmethod
    def material(name):
        m = bpy.data.materials.new(name)
        m.node_tree.nodes.clear()
        return m, Tree(m.node_tree)

    # ---- plumbing
    def put(self, sock, v):
        if isinstance(v, S):
            self.K.new(v.s, sock)
        elif isinstance(v, (int, float)):
            try:
                sock.default_value = float(v)
            except TypeError:
                n = len(sock.default_value); sock.default_value = [float(v)] * n
        else:
            v = [float(q) for q in v]
            sock.default_value = v + [1.0] * (len(sock.default_value) - len(v))

    def node(self, kind, out=0, props=None, **ins):
        n = self.N.new(kind)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in ins.items():
            self.put(n.inputs[int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")], v)
        return S(self, n.outputs[out])

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        return S(self, n.outputs[0])

    def vm(self, op, a, b=None, c=None, scale=None):
        n = self.N.new("ShaderNodeVectorMath"); n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        if scale is not None:
            self.put(n.inputs["Scale"], scale)
        return S(self, n.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else "Vector"])

    # ---- shorthands
    def xyz(self, v):
        n = self.N.new("ShaderNodeSeparateXYZ"); self.put(n.inputs[0], v)
        return [S(self, o) for o in n.outputs]

    def vec(self, x, y, z=0.0):
        n = self.N.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(n.inputs[i], v)
        return S(self, n.outputs[0])

    def sqrt(self, a): return self.m("SQRT", a)
    def max(self, a, b): return self.m("MAXIMUM", a, b)
    def min(self, a, b): return self.m("MINIMUM", a, b)
    def fract(self, a): return self.m("FRACT", a)
    def exp(self, a): return self.m("EXPONENT", a)
    def floor(self, a): return self.m("FLOOR", a)
    def sat(self, a): return self.m("ADD", a, 0.0, clamp=True)
    def log(self, a, base=2.718281828): return self.m("LOGARITHM", a, base)

    def ramp(self, x, a, b, lo=0.0, hi=1.0, smooth=True):
        """Smoothstep (or line) from lo at x = a to hi at x = b, clamped."""
        n = self.N.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"; n.clamp = True
        for i, v in enumerate((x, a, b, lo, hi)):
            self.put(n.inputs[i], v)
        return S(self, n.outputs[0])

    def mix(self, t, a, b):
        n = self.N.new("ShaderNodeMix"); n.data_type = "FLOAT"
        self.put(n.inputs[0], t); self.put(n.inputs[2], a); self.put(n.inputs[3], b)
        return S(self, n.outputs[0])

    def mixc(self, t, a, b, mode="MIX"):
        n = self.N.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode; n.clamp_factor = True
        self.put(n.inputs[0], t); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return S(self, n.outputs[2])

    def mulc(self, a, b): return self.vm("MULTIPLY", a, b)
    def addc(self, a, b): return self.vm("ADD", a, b)
    def scale(self, a, k): return self.vm("SCALE", a, scale=k)

    def image(self, im, u, v, interp="Linear", ext="EXTEND"):
        """-> color socket, alpha socket"""
        n = self.N.new("ShaderNodeTexImage"); n.image = im; n.interpolation = interp; n.extension = ext
        self.put(n.inputs[0], self.vec(u, v))
        return S(self, n.outputs[0]), S(self, n.outputs[1])

    def value(self, name, fn=None, frames=None, v=0.0):
        """A number, or a number keyed over the frames."""
        n = self.N.new("ShaderNodeValue"); n.name = n.label = name
        o = n.outputs[0]; o.default_value = float(v)
        if fn is not None:
            for f in range(int(frames[0]) - 1, int(frames[1]) + 2):
                o.default_value = float(fn(f)); o.keyframe_insert("default_value", frame=f)
        return S(self, o)

    # ---- closures
    def emission(self, color, strength=1.0):
        return self.node("ShaderNodeEmission", Color=color, Strength=strength)

    def glossy(self, color, rough, normal=None, dist="GGX"):
        n = self.N.new("ShaderNodeBsdfAnisotropic"); n.distribution = dist
        self.put(n.inputs["Color"], color); self.put(n.inputs["Roughness"], rough)
        if normal is not None:
            self.put(n.inputs["Normal"], normal)
        return S(self, n.outputs[0])

    def add_shader(self, a, b):
        n = self.N.new("ShaderNodeAddShader"); self.put(n.inputs[0], a); self.put(n.inputs[1], b)
        return S(self, n.outputs[0])

    def mix_shader(self, t, a, b):
        n = self.N.new("ShaderNodeMixShader"); self.put(n.inputs[0], t); self.put(n.inputs[1], a); self.put(n.inputs[2], b)
        return S(self, n.outputs[0])

    def out(self, surface):
        n = self.N.new("ShaderNodeOutputMaterial"); self.K.new(surface.s, n.inputs["Surface"])
