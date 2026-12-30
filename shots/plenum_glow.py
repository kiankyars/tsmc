"""Plenum: the light that is only seen. Rings, seams, the shine on the housing shoulders, the paper of our filter.

All of it is emission for the lens alone, so it costs no noise. The real light on the steel comes from a few large lamps (plenum.py).
One set of formulas serves the shader nodes and the CPU sketch (plenum_clay): they are written with + - * and the small functions below,
which work on numpy arrays and on node sockets alike. Positions are world positions: every cell of the ceiling is 1.2 m and centred on a multiple of it.
"""
import math
import numpy as np
from shots import plenum_move as mv
from shots.plenum_move import PITCH, Z_LEDGE, Z_TOP, Z_FILTER

WHITE = 1.12                                  # scene value of the lit filter: 0.83 after grading
LITHO_Y = 13.8                                # beyond this line the bay below is lit gold
WARM, GOLD, PURE = (1.0, .905, .770), (1.0, .595, .105), (.965, .985, 1.0)
MIST = (.86, .93, 1.0)                       # the air over the white bay
COLD = (.56, .76, 1.0)                       # the last of the light, where it dies away on the metal
FH, R_HUB, R_EYE, R_RING = .582, .076, .146, .222
OFF = ((-2, 1), (3, -5))                      # units that are switched off for service: red lamp, a tag, the wheel stands still


# ------------------------------------------------------------------ numbers that are arrays or sockets
class Sock:
    def __init__(self, n, s):
        self.n, self.s = n, s

    def op(self, name, *a, rev=False):
        v = [self.s] + [x.s if isinstance(x, Sock) else float(x) for x in a]
        return Sock(self.n, self.n.math(name, *(v[::-1] if rev else v)))
    def __add__(self, o): return self.op("ADD", o)
    def __radd__(self, o): return self.op("ADD", o)
    def __sub__(self, o): return self.op("SUBTRACT", o)
    def __rsub__(self, o): return self.op("SUBTRACT", o, rev=True)
    def __mul__(self, o): return self.op("MULTIPLY", o)
    def __rmul__(self, o): return self.op("MULTIPLY", o)
    def __truediv__(self, o): return self.op("DIVIDE", o)
    def __pow__(self, o): return self.op("POWER", o)
    def __neg__(self): return self.op("MULTIPLY", -1.0)


def _fn(op, f):
    return lambda a, *b: a.op(op, *b) if isinstance(a, Sock) else f(a, *b)


exp, cos, sin, ab, sqrt = _fn("EXPONENT", np.exp), _fn("COSINE", np.cos), _fn("SINE", np.sin), _fn("ABSOLUTE", np.abs), _fn("SQRT", np.sqrt)
mx, mn, atan2, gt, rnd = _fn("MAXIMUM", np.maximum), _fn("MINIMUM", np.minimum), _fn("ARCTAN2", np.arctan2), _fn("GREATER_THAN", lambda a, b: (a > b) * 1.0), _fn("ROUND", np.round)


def sstep(x, a, b):
    """0 at a, 1 at b, smooth between; a may be larger than b."""
    if isinstance(x, Sock):
        q = x.n.N.new("ShaderNodeMapRange"); q.interpolation_type = "SMOOTHSTEP"
        for i, v in enumerate((x.s, a, b, 0.0, 1.0)):
            x.n.put(q.inputs[i], v)
        return Sock(x.n, q.outputs[0])
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(f, a, b):
    return a + (b - a) * f


def hashed(i, j, k=0.0):
    """An even random number for each cell."""
    if isinstance(i, Sock):
        n = i.n; q = n.N.new("ShaderNodeTexWhiteNoise"); q.noise_dimensions = "3D"
        c = n.node("ShaderNodeCombineXYZ"); n.put(c.inputs[0], i.s); n.put(c.inputs[1], j.s if isinstance(j, Sock) else float(j)); c.inputs[2].default_value = k
        n.K.new(c.outputs[0], q.inputs["Vector"]); return Sock(n, q.outputs[0])
    v = np.sin(i * 12.9898 + j * 78.233 + k * 37.719) * 43758.5453
    return v - np.floor(v)


def wavy(x, scale, detail=2.0):
    """Smooth random curve of one variable, 0..1, mean one half."""
    if isinstance(x, Sock):
        n = x.n; q = n.N.new("ShaderNodeTexNoise"); q.noise_dimensions = "1D"
        n.K.new(x.s, q.inputs["W"]); q.inputs["Scale"].default_value = scale; q.inputs["Detail"].default_value = detail; q.inputs["Roughness"].default_value = .6
        return Sock(n, q.outputs[0])
    y = x * scale
    return .5 + .13 * np.sin(y * 2.1 + 1.3) + .11 * np.sin(y * 4.7 + .4) + .08 * np.sin(y * 9.3 + 2.2)


def patchy(p, scale, detail=2.0):
    """The same in space."""
    if isinstance(p.x, Sock):
        return Sock(p.x.n, p.x.n.noise(p.pos, scale, detail, .6))
    return .5 + .17 * np.sin(p.x * scale * 2.3 + p.y * scale * 1.1) * np.sin(p.y * scale * 1.9 + 1.0) + .1 * np.sin(p.x * scale * 5.1 - p.y * scale * 3.3)


# ------------------------------------------------------------------ where we are in the ceiling
class Place:
    """x y z: world position. d: distance to the lens. t: frame. fan: 1 in our unit."""

    def __init__(self, x, y, z, d, t, pos=None, look=None):
        self.x, self.y, self.z, self.d, self.t, self.pos = x, y, z, d, t, pos
        self.look = look                                                         # unit vector from here to the lens: (y, z, x)
        self.i, self.j = rnd(x / PITCH), rnd(y / PITCH)
        self.dx, self.dy = x - self.i * PITCH, y - self.j * PITCH
        self.r = sqrt(self.dx * self.dx + self.dy * self.dy)
        self.fan = gt(.6 - mx(ab(x), ab(y)), 0.0)
        self.u, self.u2 = hashed(self.i, self.j), hashed(self.i, self.j, 5.0)
        self.off = 0.0
        for a, b in OFF:
            self.off = self.off + gt(.5 - mx(ab(self.i - float(a)), ab(self.j - float(b))), 0.0)

    @property
    def phi(self):
        return atan2(self.dy, self.dx)

    @property
    def turn(self):
        """Angle on the turning wheel. Every wheel runs at its own speed."""
        return self.phi - self.t * math.radians(4.4) * (.75 + .5 * self.u) + 6.283 * self.u

    @property
    def dark(self):
        """The horizon is lost in the dark."""
        return exp(mx(self.d - 40.0, 0.0) * (-1 / 60.0))

    @property
    def gold(self):
        return sstep(self.y, LITHO_Y - .02, LITHO_Y + .02)

    @property
    def amp(self):
        """Rooms, filters and fans differ a little."""
        return mix(self.fan, (.72 + 1.10 * self.u) * self.room * (1.0 - .62 * self.off), 1.18) * (1.0 + 1.3 * self.gold * self.pool)

    @property
    def pool(self):
        """The gold bay is brightest right ahead of us."""
        return .22 + .78 * exp(self.x * self.x * (-1 / 24.0 ** 2))

    @property
    def room(self):
        """Some rooms below are lit brighter than others."""
        if not hasattr(self, "_room"):
            self._room = .52 + .96 * patchy(self, .13, 1.0)
        return self._room

    # how far a detail has melted into the average of its row: rings before they get flatter than two pixels, seams much earlier
    @property
    def m_ring(self):
        return sstep(self.d, 25.0, 50.0)

    @property
    def m_gap(self):
        return sstep(self.d, 4.5, 15.0)

    @property
    def carpet(self):
        """What a row of units averages to, seen flat."""
        a = ab(self.dx)
        return (.022 + .110 * sstep(a, .27, .05) + .040 * sstep(a, .47, .60)) * (1.0 + 3.0 * self.gold * self.pool) * self.room


GAP = .105                                    # the gap between two housings, averaged


def bell(p):
    """Polished inlet ring. Brightest right at its inner lip; the flatter we look at it, the further up it carries the light of the throat."""
    t = mn(mx((R_RING - p.r) / (R_RING - R_EYE), 0.0), 1.0)
    flat = sstep(p.look[1], .42, .07)
    e = .018 + .075 * t + mix(flat, .30, .62) * t ** mix(flat, 3.4, 1.7) + .95 * t ** 16.0
    e = e * (1.0 + .30 * (1.0 - p.off) * sstep(p.d, 15.0, 7.0) * sstep(p.d, .9, 1.8) * cos(7.0 * p.turn))        # the polished throat mirrors the blades
    return mix(p.m_ring, p.amp * e, p.carpet)


def blades(p, layer=0.0):
    """The turning wheel, blurred: seven soft lobes that swim round, fine lines drawn out along the turn, dim round the motor and bright outside."""
    s = (p.r - .092) / .108
    ph = p.turn + 1.25 * s + layer * .45
    near = sstep(p.d, .60, .10)
    lobes = cos(7.0 * ph) * .70 + cos(14.0 * ph + 1.1) * .18 + cos(3.0 * ph + 2.0 * p.u) * .12
    lobes = mix(p.off, lobes, sstep(cos(7.0 * (p.phi + 1.25 * s) + 1.0), -.35, .10) * 1.5 - .75)             # standing still: seven sharp blades
    lines = (wavy(p.r + layer * .137 + p.u, 210.0, 3.0) - .5) * mix(p.fan, .30, .50 + .26 * near)
    e = mix(near, mix(sstep(p.r, R_HUB - .012, .150), .16, .70), .74)
    return mix(p.m_ring, p.amp * e * (1.0 + mix(p.fan, .72, .55) * lobes + lines), p.carpet)


def wire(p):
    """The guard. Far away its wires take on the light behind them, so that they are gone before they get thinner than a pixel."""
    return sstep(p.d, 3.5, 9.0) * p.amp * .23 * (1.0 - p.off * .5)


def hub(p):
    """Motor cap: light creeps over its edge, and climbs its side from below."""
    side = sstep(p.z, mv.Z_CAP - .012, mv.Z_CAP - .080)
    return mix(p.m_ring, .003 + .10 * sstep(p.r, .060, .0765) ** 2.0 + .42 * side, p.carpet)


def cowl(p):
    """Housing: the light of the seams climbs its shoulders and dies before the lid."""
    t = mn(mx((Z_TOP - .008 - p.z) / (Z_TOP - .008 - Z_LEDGE), 0.0), 1.0)
    e = (.35 + 1.30 * patchy(p, .9)) * (.007 * t + .150 * t ** 5.0) * gt(Z_TOP - .009 - p.z, 0.0)
    halo = p.amp * (.060 * exp((p.r - R_RING) * (-1 / .030)) + .034 * exp((p.r - R_RING) * (-1 / .085))) * gt(p.z, Z_TOP - .009)          # what the guard scatters on to the lid
    return mix(p.m_ring, e + halo, p.carpet)


def sheen(p):
    """Seen flat, the lids mirror the glowing horizon."""
    return .034 * gt(p.z, Z_TOP - .009) * exp(mx(p.look[1], 0.0) * (-1 / .060)) * mx(-p.look[0], 0.0) * glory(p) * (.5 + p.u2) * (1.0 - p.m_ring)


def slit(p):
    """The seal does not quite close: a blade of light three millimetres wide."""
    line = .55 + .75 * hashed(rnd(p.x / .6), rnd(p.y / 7.2), 3.0)
    return mix(p.m_gap, 3.0 * line * (.25 + 1.5 * sstep(patchy(p, 1.35), .30, .66)), GAP * 1.6)


def ledge(p):
    """Frames, rails and seals beside the slit."""
    return mix(p.m_gap, .040, GAP * (.5 + patchy(p, 1.35)))


def panel(p):
    """Blank panel: only its rim catches the seams."""
    a = mx(ab(p.dx), ab(p.dy))
    return .0016 + .030 * sstep(a, .500, .575) ** 2.0


def carpet(p):
    """Beyond the last built row."""
    return p.carpet * 1.0


def paper(p, h):
    """Our filter from h metres above it: soft folds of glass fibre behind a fine mesh."""
    calm = mix(sstep(h, .04, .26), .70, 1.0) * mix(sstep(h, .55, 1.3), 1.0, .35)      # contrast left
    wob = (wavy(p.y, 7.0) - .5) * .016 + (wavy(p.y + 3.7, 26.0) - .5) * .0035
    q = p.x + wob + (patchy(p, 14.0) - .5) * .006
    soft = sstep(wavy(q, 120.0, 1.0), .62, .34) * .75 + sstep(wavy(q + 5.1, 47.0, 1.0), .60, .36) * .45      # no two folds alike
    fibre = patchy(p, 95.0, 3.0) - .5
    w = .0125
    a, b = (p.x + p.y * 1.7) / w, (p.x - p.y * 1.7) / w
    mesh = mx(sstep(ab(a - rnd(a)), .075, .015), sstep(ab(b - rnd(b)), .075, .015))
    c = (p.y + (patchy(p, 9.0) - .5) * .004) / .0254                              # beads of glue that keep the folds apart
    bead = sstep(ab(c - rnd(c)), .060, .022) * (.55 + .9 * wavy(q, 60.0, 1.0))
    e = 1.0 - calm * (.38 * soft - .16 * fibre + .13 * mesh + .17 * bead)
    return WHITE * mix(sstep(h, .235, .430), 1.0, .72) * e                       # full light only once we are through the wheel


# ------------------------------------------------------------------ the air above the units
AIR = (.088, .50)                              # brightness of the haze over the white bay and over the gold one
LAYERS = ((.34, .023), (3.1, .0042))          # scale height above the lids, density: a thin veil right over the units, and a faint dome above it


def glory(p):
    """The glow over the gold bay: strongest straight ahead, falling off to the sides, a little uneven."""
    a = p.look[2] + .015
    return (.17 + .83 * exp(a * a * (-1 / .36 ** 2))) * (.80 + .40 * wavy(a, 4.0, 1.0))


def air(p):
    """(how much of the haze lies between the lens and here, how much of that is over the gold bay). No volume: the integral is known."""
    zc = p.z + p.look[1] * p.d
    yc = p.y + p.look[0] * p.d
    dz = zc - p.z
    dz = dz + (1.0 - gt(ab(dz), .02)) * .04                                      # never divide by nothing
    tau = 0.0
    for h, k in LAYERS:
        tau = tau + k * h * (exp(mx(p.z - Z_TOP, 0.0) * (-1 / h)) - exp(mx(p.z + dz - Z_TOP, 0.0) * (-1 / h))) / dz * p.d
    f = 1.0 - exp(-mx(tau, 0.0))
    g = mn(mx((p.y - LITHO_Y) / mx(p.y - yc, .5), 0.0), 1.0)
    return f, g ** .7


def high(p):
    """The roof steel far ahead sinks into the dark."""
    return exp(mx(p.z - 4.6, 0.0) * sstep(p.d, 6.0, 24.0) * (-1 / 3.8) - mx(p.d - 30.0, 0.0) * (1 / 60.0))


FORMULAS = dict(carpet=carpet, bell=bell, blades=blades, hub=hub, cowl=cowl, slit=slit, ledge=ledge, panel=panel, wire=wire)


# ------------------------------------------------------------------ as shader nodes
def frame_value(n):
    v = n.node("ShaderNodeValue"); v.label = "frame"
    for f in (mv.F0 - 2, mv.F1 + 2):
        v.outputs[0].default_value = f; v.outputs[0].keyframe_insert("default_value", frame=f)
    return v.outputs[0]


def place(n, clock=False):
    g = n.node("ShaderNodeNewGeometry"); s = n.node("ShaderNodeSeparateXYZ"); n.K.new(g.outputs["Position"], s.inputs[0])
    cam = n.node("ShaderNodeCameraData")
    S = lambda q: Sock(n, q)
    v = n.node("ShaderNodeSeparateXYZ"); n.K.new(g.outputs["Incoming"], v.inputs[0])
    return Place(S(s.outputs[0]), S(s.outputs[1]), S(s.outputs[2]), S(cam.outputs["View Distance"]), S(frame_value(n)) if clock else 0.0, g.outputs["Position"], (S(v.outputs[1]), S(v.outputs[2]), S(v.outputs[0])))


def glow(n, p, e, gold=True, dark=True, extra=None):
    """(colour socket, strength socket) of a formula result, seen by the lens only."""
    if dark:
        e = e * p.dark
    lp = n.node("ShaderNodeLightPath")
    e = e * Sock(n, lp.outputs["Is Camera Ray"])
    near = sstep(p.d, 1.5, .45).s                                                # as we fall, warm turns into the even white of the next shot
    c = n.mix(p.gold.s, n.mix(near, n.mix(sstep(e, .010, .150).s, (*COLD, 1), n.mix(p.u2.s, (1.0, .87, .70, 1), (1.0, .94, .85, 1))), (*PURE, 1)), (*GOLD, 1)) if gold else n.mix(near, (*WARM, 1), (*PURE, 1))
    if extra is not None:                                                        # more light, always gold
        x = extra * Sock(n, lp.outputs["Is Camera Ray"]); c = n.mix((x / (e + x + 1e-6)).s, c, (*GOLD, 1)); e = e + x
    return c, e.s


def air_group():
    """Node group: surface in, surface behind the haze out. `Steel` 1: also sinks into the dark with height and distance."""
    import bpy
    from shots.plenum_mats import NT
    g = bpy.data.node_groups.new("Air", "ShaderNodeTree")
    g.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketShader")
    q = g.interface.new_socket("Steel", in_out="INPUT", socket_type="NodeSocketFloat"); q.default_value = 0.0
    g.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    n = NT(g); gi, go = n.node("NodeGroupInput"), n.node("NodeGroupOutput")
    p = place(n); f, k = air(p)
    seen = Sock(n, n.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    black = n.node("ShaderNodeEmission"); black.inputs[1].default_value = 0.0
    m1 = n.node("ShaderNodeMixShader"); n.put(m1.inputs[0], ((1.0 - high(p)) * Sock(n, gi.outputs["Steel"]) * seen).s)
    n.K.new(gi.outputs[0], m1.inputs[1]); n.K.new(black.outputs[0], m1.inputs[2])
    e = n.node("ShaderNodeEmission"); n.put(e.inputs[1], mix(k, AIR[0], AIR[1] * glory(p)).s); n.K.new(n.mix(k.s, (*MIST, 1), (*GOLD, 1)), e.inputs[0])
    m2 = n.node("ShaderNodeMixShader"); n.put(m2.inputs[0], (f * seen).s); n.K.new(m1.outputs[0], m2.inputs[1]); n.K.new(e.outputs[0], m2.inputs[2])
    n.K.new(m2.outputs[0], go.inputs[0])
    return g


def breathe(materials, steel=()):
    """Puts the air in front of every material."""
    g = air_group()
    for m in materials:
        nt = m.node_tree
        for out in [q for q in nt.nodes if q.type == "OUTPUT_MATERIAL"]:
            src = out.inputs["Surface"]
            if src.is_linked:
                h = nt.nodes.new("ShaderNodeGroup"); h.node_tree = g; h.inputs["Steel"].default_value = float(m in steel)
                nt.links.new(src.links[0].from_socket, h.inputs[0]); nt.links.new(h.outputs[0], src); m.cycles.emission_sampling = "NONE"


# ------------------------------------------------------------------ as arrays, for the CPU sketch
def sketch(name, X, d, f):
    """Emission (n, 3) of points X on material `name`, or None."""
    fn = FORMULAS.get(name)
    if fn is None and name != "paper":
        return None
    p = array_place(X, d, f)
    if name == "paper":
        return np.asarray(paper(p, mv.cam(f)["loc"][2] - Z_FILTER))[:, None] * np.array(PURE)
    e = fn(p) * p.dark
    g, k = p.gold[:, None], sstep(d, 1.5, .45)[:, None]
    w = sstep(e, .010, .150)[:, None]
    return e[:, None] * (((np.array(WARM) * w + np.array(COLD) * (1 - w)) * (1 - k) + np.array(PURE) * k) * (1 - g) + np.array(GOLD) * g) + (sheen(p)[:, None] * np.array(GOLD) if name == "cowl" else 0)


def array_place(X, d, f):
    v = mv.cam(f)["loc"] - X
    return Place(X[:, 0], X[:, 1], X[:, 2], d, float(f), None, (v[:, 1] / d, v[:, 2] / d, v[:, 0] / d))


def sketch_air(X, d, f, C, steel):
    p = array_place(X, d, f); a, g = air(p)
    C = C * np.where(steel, high(p), 1.0)[:, None]
    return C * (1 - a)[:, None] + (a * mix(g, AIR[0], AIR[1] * glory(p)))[:, None] * (np.array(MIST) * (1 - g)[:, None] + np.array(GOLD) * g[:, None])
