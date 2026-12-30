"""Shot 8, transistor: a row of nanosheet transistors, cut open, made of real atom positions; then into the middle sheet and
down an open <110> channel of the silicon crystal toward the light. Unit = 1 nm. Atoms come from transistor_atoms.py."""
import math
import bpy
import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from fab.core import *
from shots import transistor_atoms as T
from shots import transistor_light as L
from shots import transistor_view as V

N = L.N                                             # from frame L.FIRST on light replaces the solid atoms, and from L.SOLID on nothing is rendered here any more
XF = float(T.XF[T.SI])                             # the cut end of the silicon sheets
T_IN = 120.0                                       # frame at which the lens passes the cut face
AP = T.AP

# ---------------------------------------------------------------------- moves
# Two speeds matter. Below about .45 nm per frame no atom of the cut face moves half a repeat, so the lattice can be followed by eye; until then it reads
# as one solid (TELL). Below .19 the same holds for the rows along the channel, so we brake just before the tunnel wall opens up, or it would seem to run backwards.
_speed = logspline({0: 6.6, 12: 5.15, 24: 3.6, 34: 1.9, 42: .82, 50: .48, 60: .42, 74: .43, 88: .43, 96: .39, 102: .265, 108: .178, 114: .152, 120: .140, 131: .119, 154: .115, 194: .115})
_tt = np.linspace(0, N + 2, (N + 2) * 32 + 1)
_v = np.array([_speed(t) for t in _tt])
_s = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_tt))])
_s += XF - np.interp(T_IN, _tt, _s)


J = 60.0                                           # up to this frame the way in is described by RATE and the short curves below; from here on by the older ones, which the light is timed to
# Share of the distance covered per frame. The wiring shot hands over in full flight down a narrow slot; we brake at once, swing round the three sheets, and sink towards the middle one
RATE = {0: .0415, 3: .0335, 7: .0190, 12: .0125, 17: .0160, 22: .0275, 28: .0405, 34: .0430, 40: .0365, 46: .0255, 52: .0200}


def _end(f, h=.25):
    """Value, slope and curvature of a curve at frame J, looking only at later frames."""
    a, b, c, d = f(J), f(J + h), f(J + 2 * h), f(J + 3 * h); return a, (-11 * a + 18 * b - 9 * c + 2 * d) / (6 * h), (2 * a - 5 * b + 4 * c - d) / h ** 2


def joined(keys, late):
    """Smooth through the keys and on into the curve `late` at frame J, with the same slope and curvature."""
    v, s, c = _end(late); k = sorted(keys); sp = make_interp_spline([*k, J], [*[keys[i] for i in k], v], k=5, bc_type=([(3, 0.0), (4, 0.0)], [(1, s), (2, c)]))
    return lambda t: late(t) if t >= J else float(sp(t))


def _early():
    v, s, c = _end(lambda t: math.log(XF - float(np.interp(t, _tt, _s)))); k = sorted(RATE); sp = make_interp_spline([*k, J], [*[RATE[i] for i in k], -s], k=3, bc_type=([(2, 0.0)], [(1, -c)]))
    t = np.linspace(0, J, 6001); r = sp(t); q = np.concatenate([[0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(t))]); return t, XF - np.exp(v + q[-1] - q)


_te, _xe = _early()


def xcam(t):
    return float(np.interp(t, _tt, _s)) if t >= J else float(np.interp(t, _te, _xe))


def clock(t):
    """The timing below was made for a faster way in. This is the moment at which that way had come as close to the cut face as we are at frame t."""
    return t if t <= 88 else float(np.interp(L.xcam(t), _s, _tt)) if t < L.T_IN else T_IN + (t - L.T_IN)


def shot(f):
    """The camera at frame f of the film."""
    return {**cam(clock(f), f), "lens": L.lens(f)}


def curve(keys):
    """Smooth through the keys without overshooting, constant outside."""
    k = sorted(keys); f = PchipInterpolator(k, [keys[i] for i in k]); return lambda t: float(f(min(max(t, k[0]), k[-1])))


def ease(t, a, b, v0=0.0, v1=1.0):
    return v0 + (v1 - v0) * float(smooth(t, a, b))


_az = spline({0: 58, 12: 55, 28: 43, 40: 29, 52: 17.5, 64: 10, 78: 4, 92: .6, 102: 0.0, 112: 0.0}, "clamped")
_el = spline({0: 8, 12: 9.5, 30: 11, 46: 8.6, 62: 5.0, 78: 1.8, 92: .3, 102: 0.0, 112: 0.0}, "clamped")
_yo = spline({0: 14, 12: 12.4, 22: 7.8, 30: 3.8, 38: 1.0, 46: .1, 54: 0.0, 74: 0.0, 112: 0.0}, "clamped")      # the pan is over before single atoms show
_po = spline({0: 1.5, 12: 1.2, 30: .6, 46: .25, 62: 0, 78: 0, 92: 0.0, 112: 0.0}, "clamped")
_lens = spline({0: 34, 30: 40, 60: 50, 90: 50, 106: 42, 122: 35, 136: 34, 194: 34}, "clamped")
# At first we look straight along the slot, which runs like the channels: at the light that shines out of the end of the middle sheet. Then we swing out to the side, and the depth of the row opens.
_az = joined({0: 0, 1: 0, 5: 3.4, 10: 14.0, 15: 25.0, 20: 32.6, 25: 35.6, 31: 34.4, 38: 29.6, 45: 23.4, 54: 15.9}, _az)
_el = joined({0: 0, 1: 0, 6: 1.8, 12: 5.2, 18: 8.0, 25: 9.2, 34: 8.8, 46: 7.6}, _el)
_yo = joined({0: 0, 1: 0, 6: 1.2, 12: 4.6, 18: 6.6, 24: 5.8, 32: 2.6, 40: .6, 48: 0}, _yo)
_po = joined({0: 0, 1: 0, 6: .3, 12: .7, 20: .7, 30: .4, 40: .2, 50: .08}, _po)
GATE = (79.4, 32.0)                                 # at frame 1 the subject is the end of the slot, so far ahead (the picture there is 84 nm wide, as in the wiring shot); from the second number on it is the sheet


OPEN = curve({1: 1.6, 8: 2.6, 18: 3.8, 28: 3.4, 38: 2.2, 50: 1.2, 58: 1})      # wide open while the whole row is in view: the depth behind the sheets goes soft, as in macro photography


def cam(t, film=None):
    """film: the frame of the film, which is what the turn of the view and its lens go by, as in the light module; t runs a little differently after frame 88."""
    film = t if film is None else film
    a, e = math.radians(_az(t)), math.radians(_el(t))
    x = xcam(t); d = max(XF - x, 0.0)
    loc = np.array([XF, 0, 0]) + d * np.array([-math.cos(e) * math.cos(a), -math.cos(e) * math.sin(a), math.sin(e)]) if d > 0 else np.array([x, 0, 0])
    yaw, pit = a - math.radians(_yo(t)), -e + math.radians(_po(t))
    f = np.array(V.forward(*V.turned(film, L.lens(film), yaw, pit)))
    lens, subj, focus = _lens(t), math.hypot(d, 2.4), math.hypot(d, 1.7)
    blur = ease(t, 46, 106, .0032, .0016) * OPEN(t)                     # aperture radius relative to the focus distance
    if t < GATE[1]:
        subj *= (GATE[0] / (XF - xcam(1))) ** ease(t, 1, GATE[1], 1.0, 0.0)
    return dict(loc=loc, look=loc + f * 10, lens=lens, subject=subj, focus=focus, fstop=lens / (2000 * blur * focus))


# light in the story: the row appears out of the dark, the channel switches on, waves of electrons pass us, the light fills everything
# We come out of the slot of the wiring shot into the same blue light: first it draws thin lines around the sheets, then their cold faces show, then the metal between them warms up.
AIR = curve({1: 1.0, 3: .70, 6: .34, 9: .14, 13: 0})                        # how thick the blue air is
SKY = curve({1: 0, 5: .5, 9: 1.0, 15: .95, 23: .55, 34: 0})                 # the same blue light, far behind the row, for as long as there is empty space beside it
BLUE = curve({1: 3.0, 5: 3.2, 8: 2.2, 12: .9, 17: 0})                       # blue light that leaks out of the thin glass around every sheet
DEEP, BLUEAT = (.075, .30, 1.0), (16.0, 0.0, 0.0)                            # its colour, and where it is brightest: in the middle sheet, where the wiring shot was heading
BEAD, BEADW = curve({1: 5.0, 3: 4.2, 5: 2.2, 7: .7, 10: 0}), 1.7           # and the bright point in it: how strong, how wide in degrees
SLOT = (79.4, 34.0, 90.0)                           # the last two walls of the slot, seen from frame 1: they end so far ahead, so far to the side, and reach so far back
DAWN = lambda t: ease(t, 1, 10)
WARM = lambda t: ease(t, 3.5, 16)
HAND = lambda t: 1 - ease(t, 68, 118)              # the outside light hands over to the light in the channel
YIELD = curve({42: 1, 54: .78, 66: .50, 80: .52, 90: .75, 96: 1})                 # on the crystal it does so sooner, so that the rows are drawn by the light that comes towards us
ON = curve({44: 0, 53: .10, 60: .24, 70: .46, 80: .69, 90: .87, 96: .927, 100: .973, 108: 1})        # light in the channels: first a glint where they line up with us, then the whole tunnel
RAY = curve({20: 0, 30: .7, 40: .9, 50: 1, 60: 1.15, 68: 1.4, 84: 1.4, 92: 1.1, 100: .55, 108: .14, 116: 0})             # light that comes towards us through the lattice as soon as its atoms stand apart
RAYW = curve({50: 9, 66: 8, 82: 7.2, 96: 5})         # and how far from the direction of the channels it can be seen, degrees: it gathers into a star
GLINT = curve({50: 0, 62: .4, 78: 1, 110: 1, 124: .7})         # every atom also mirrors the golden gate around the channel, on the side that faces it: the more so the closer it lies to it
SUNC = (curve({84: .35, 96: .40, 106: .20}), curve({84: .62, 96: .68, 106: .48}))  # red and green of the light at the end (blue is 1)
INS = lambda t: ease(t, 90, 124, .03, 1.0)         # soft studio light inside the crystal
SOFT = lambda t: ease(t, 112, 134, .5, .9)         # its large warm lamp, behind us
SOAK = lambda t: ease(t, 106, 132, 0, .15)         # light soaking into the near atoms from the side of the tunnel
AHEAD = lambda t: ease(t, 94, 128, 0, .8) + ease(t, 160, 190, 0, 4)
VE = 0.30                                          # electron drift, nm per film frame: 24 frames = 100 fs, so 0.7e7 cm/s, a normal nanosheet value
CH = lambda i, j: (i * AP / 2, j * T.A / 2)        # centre of a neighbouring open channel (i + j even)
# each electron is a soft wave packet: frame at which it passes the lens, channel (y, z), light it throws on our channel's wall, glow of its cloud, length, radius.
# Broad ones run down our own channel; slim bright ones pass in the channels beside us.
MAIN, SIDE = (1.0, .030, 1.3, .42), (.15, .60, .9, .15)
PACKETS = [(103.0, CH(0, 0), *MAIN), (133, CH(0, 0), *MAIN), (150, CH(0, 0), *MAIN), (166, CH(0, 0), *MAIN),
           (121, CH(3, -1), *SIDE), (132, CH(-4, 0), *SIDE), (142, CH(2, 2), *SIDE), (152, CH(-3, -1), *SIDE), (161, CH(4, 0), *SIDE), (174, CH(-2, 2), *SIDE)]
_x0 = [xcam(p[0]) if p[0] > T_IN else XF - .4 for p in PACKETS]              # the first one forms at the mouth of the channel and leads us in


def packet(i, t):
    """Distance ahead of the lens, light it throws on the wall, glow of its cloud."""
    t0, _, wall, glow = PACKETS[i][:4]
    x = _x0[i] + VE * (t - t0); dx = x - xcam(t)
    a = ON(t) * (1 - (ease(dx, 5.5, 10) if i < 4 else ease(dx, 3.6, 6.8))) * ease(x - XF, 0, 1.6)
    return dx, wall * a * ease(dx, .2, 3.4), glow * a * ease(dx, -2.6, 2.2 if i < 4 else .8)


def _slots():
    """Packets that never overlap in time share one set of shader nodes."""
    out = []
    for i in sorted(range(len(PACKETS)), key=lambda i: PACKETS[i][0]):
        on = [t for t in range(0, N + 2) if packet(i, t)[2] > 1e-5]
        for s in out:
            if s["shape"] == PACKETS[i][4:] and on[0] > s["end"] + 1:
                break
        else:
            s = dict(shape=PACKETS[i][4:], who=[]); out.append(s)
        s["who"].append((i, on[0])); s["end"] = on[-1]
    return out


SLOTS = _slots()


EDGE = lambda t: .75 * ease(t, 58, 102)               # glow in the thin rims of atoms that stand between us and the light
TELL = lambda t: ease(t, 42, 59)                   # crystals shade as solid metal while the camera is fast; then every atom shows
TELLG = lambda t: ease(t, 26, 44)                  # the glasses are smooth ceramic from afar, then heaps of atoms
# In the silicon the atoms come out one after the other from the left end of the middle sheet, always just when that spot of the picture has come to rest: a pattern that slides by half a
# repeat or more per frame seems to jump about or run backwards. (first frame, frames per nm to the right, per nm above and below the sheet, frames it takes)
SHOW = (27.0, 1.45, 2.0, 7.0)
LAG = 2.5                                          # so many frames later the atoms shrink and the lattice opens for the light behind it
SOLID = curve({0: .80, 14: .80, 26: .52, 34: .40, 60: .42})                 # brightness of the solid: at the end what the single atoms have on average
YEND = -13.6                                       # the open crystal ends here, out of the picture; what follows is the outer skin of the block
CHAN = lambda t: .5 * ease(t, 78, 120)              # light running along the channel walls
# haze between the lens and the lattice, and the light at the end of the channel
HAZE = lambda t: .10 + .07 * ease(t, 146, 172) + 2.8 * ease(t, 167, 199) ** 3
SUN = lambda t: 2.4 + 1.8 * ease(t, 154, 188)
SUNW = lambda t: 4.5 - 2.3 * ease(t, 96, 107) + 5 * ease(t, 134, 170) + 220 * ease(t, 163, 196) ** 4           # angular width, degrees


# colour, metallic, roughness, glass. The gate metal is titanium nitride, which really is golden; hafnium oxide is a milky glass, the thin oxide dark glass with garnet red oxygen,
# the nitride of spacers and walls smoked glass. Only silicon is cold.
SKINNED = ("Si", "SiE", "P")
STUFF = {k: (v[1], v[2], v[3], 0.0) for k, v in T.SPECIES.items()}
STUFF.update({"Si": ((.17, .25, .43), 0.0, .38, 0), "SiE": ((.19, .27, .44), 0.0, .38, 0), "P": ((.24, .26, .36), 0.0, .38, 0), "Ti": ((.74, .47, .20), 1.0, .30, 0), "N": ((.34, .20, .09), .85, .36, 0), "W": ((.33, .305, .27), 1.0, .36, 0), "TiS": ((.50, .40, .30), .85, .36, 0),
              "Hf": ((.29, .35, .38), 0.0, .30, 1.0), "OH": ((.26, .30, .32), 0.0, .30, 1.0), "SiO": ((.13, .16, .19), 0.0, .26, 1.0), "O": ((.145, .056, .044), 0.0, .28, 1.0),
              "SiN": ((.026, .034, .050), 0.0, .26, .45), "NN": ((.020, .026, .040), 0.0, .28, .45)})
PALE = {"SiN": (.40, .43, .45), "NN": (.32, .35, .37)}      # the inner spacers between gate and source are a pale, matt insulator
GLOW = lambda t: .10 * ease(t, 3, 13) + .14 * ease(t, 40, 62)                 # cold light that leaves the silicon through the glass around it
EMBER = lambda t: .05 * ease(t, 6, 16)                # warm light that comes back from the metal
MILK = lambda t: .040 * WARM(t) * HAND(t)            # light that has spread inside the glass: no black pits between its atoms


# ------------------------------------------------------------------- shading
class G:
    """Small helper for node graphs."""

    def __init__(self, nt):
        self.nt, self.N, self.K = nt, nt.nodes, nt.links

    def math(self, op, *a, clamp=False):
        n = self.N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate(a):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def vec(self, op, *a):
        n = self.N.new("ShaderNodeVectorMath"); n.operation = op
        for k, v in enumerate(a):
            self.set(n.inputs[3] if (op == "SCALE" and k == 1) else n.inputs[k], v)
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs[0]

    def mix(self, f, a, b, t="FLOAT"):
        n = self.N.new("ShaderNodeMix"); n.data_type = t
        i = {"FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1), "RGBA": (6, 7, 2)}[t]
        self.set(n.inputs[0], f); self.set(n.inputs[i[0]], a); self.set(n.inputs[i[1]], b)
        return n.outputs[i[2]]

    def ramp(self, v, a, b, x0=0.0, x1=1.0, smoothstep=True):
        n = self.N.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smoothstep else "LINEAR"
        for i, q in enumerate((v, a, b, x0, x1)):
            self.set(n.inputs[i], q)
        return n.outputs[0]

    def xyz(self, v):
        n = self.N.new("ShaderNodeSeparateXYZ"); self.set(n.inputs[0], v)
        return n.outputs

    def join(self, x, y, z):
        n = self.N.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def set(self, s, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.K.new(v, s)
        elif isinstance(v, (tuple, list, np.ndarray)):
            v = tuple(float(q) for q in v)
            s.default_value = v if len(s.default_value) == len(v) else (*v, 1.0)
        else:
            s.default_value = v

    def attr(self, name, vec=False):
        n = self.N.new("ShaderNodeAttribute"); n.attribute_name = name
        return n.outputs["Vector"] if vec else n.outputs["Fac"]

    def value(self, fn=None, v=0.0, name=""):
        """A number, keyed every frame when fn is given."""
        n = self.N.new("ShaderNodeValue"); n.label = name; o = n.outputs[0]; o.default_value = v
        if fn:
            for f in range(0, N + 2):
                o.default_value = float(fn(clock(f))); o.keyframe_insert("default_value", frame=f)
        return o


def _slide(f):
    """Camera, its velocity (nm per frame) and its turning (radians per frame) at film frame f."""
    a, b, c = (shot(max(f + d, 0)) for d in (-.5, .5, 0)); q, r = (look_quat(v["loc"], v["look"]) for v in (a, b)); w = (r @ q.inverted()).to_axis_angle(); w = w[0] * (w[1] if w[1] < math.pi else w[1] - 2 * math.pi)
    return tuple(c["loc"]), tuple(b["loc"] - a["loc"]), tuple(w)


def slide_nodes(k, P):
    """How far (nm) a still point P slides across the line of sight from one frame to the next. Where a crystal slides by half a repeat or more its atoms would seem to jump
    about or run backwards, so there it is drawn as the smooth, ribbed solid it is on average."""
    q = [[k.N.new("ShaderNodeCombineXYZ") for _ in range(3)], [_slide(f) for f in range(0, N + 2)]]
    for n, node in enumerate(q[0]):
        for i in range(3):
            for f, v in enumerate(q[1]):
                node.inputs[i].default_value = float(v[n][i]); node.inputs[i].keyframe_insert("default_value", frame=f)
    C, V, Wn = (n.outputs[0] for n in q[0]); r = k.vec("SUBTRACT", P, C); u = k.vec("ADD", V, k.vec("CROSS_PRODUCT", Wn, r)); d = k.vec("NORMALIZE", r)
    return k.vec("SUBTRACT", u, k.vec("SCALE", d, k.vec("DOT_PRODUCT", u, d)))


def shown(ma, P, xyz, now):
    """0 = this part of the silicon is still drawn as a ribbed solid, 1 = as single atoms. Same sum in the shader and in the geometry, so it takes their node makers."""
    q = xyz(P); y, z = q[1], q[2]; w = ma("MULTIPLY_ADD", ma("MAXIMUM", ma("SUBTRACT", 5.0, y), 0.0), SHOW[1], SHOW[0])
    w = ma("MULTIPLY_ADD", ma("MAXIMUM", ma("SUBTRACT", ma("ABSOLUTE", z), 2.8), 0.0), SHOW[2], w); w = ma("MULTIPLY_ADD", ma("MAXIMUM", ma("SUBTRACT", y, 9.0), 0.0), SHOW[1], w)
    q = ma("MINIMUM", ma("MAXIMUM", ma("DIVIDE", ma("SUBTRACT", now, w), SHOW[3]), 0.0), 1.0); return ma("MULTIPLY", ma("MULTIPLY", q, q), ma("MULTIPLY_ADD", q, -2.0, 3.0))


def shown_at(p, t):
    """The same for arrays of points."""
    w = SHOW[0] + SHOW[1] * (np.maximum(5 - p[:, 1], 0) + np.maximum(p[:, 1] - 9, 0)) + SHOW[2] * np.maximum(np.abs(p[:, 2]) - 2.8, 0); q = np.clip((t - w) / SHOW[3], 0, 1); return q * q * (3 - 2 * q)


ROWZ = T.A / 2                                      # height of a row of silicon atom pairs


def toward(k, u):
    """Angle in degrees between the direction u and the blue light, seen from the lens."""
    way = lambda i: (lambda t: float((lambda v: v / np.linalg.norm(v))(np.array(BLUEAT) - cam(t)["loc"])[i])); e = k.join(*[k.value(way(i), name="to the blue light") for i in range(3)])
    return k.math("MULTIPLY", k.math("ARCCOSINE", k.math("MINIMUM", k.vec("DOT_PRODUCT", e, u), 1.0)), 180 / math.pi)


def dawn(k, u, D):
    """The blue air of the first frames, seen along the direction u over the distance D: how much of what lies behind it is hidden, its colour, how near the ray passes to its bright spot."""
    an = toward(k, u)
    spot = lambda w, lo: k.math("MULTIPLY_ADD", k.math("DIVIDE", 1.0, k.math("ADD", 1.0, k.math("POWER", k.math("DIVIDE", an, w), 2.0))), 1 - lo, lo)
    q = k.math("MULTIPLY", k.value(AIR, name="air"), k.math("SUBTRACT", 1.0, k.math("EXPONENT", k.math("DIVIDE", k.math("MAXIMUM", k.math("SUBTRACT", D, 25.0), 0.0), -90.0))))
    bead = k.math("MULTIPLY", k.value(BEAD, name="bead"), k.math("POWER", spot(BEADW, 0.0), 1.5))
    return q, k.vec("ADD", k.vec("SCALE", DEEP, spot(8.0, .02)), k.vec("SCALE", (.26, .56, 1.0), bead)), spot(18.0, .30)


def packet_nodes(k):
    """Keyed position, wall light and glow of the electron waves, one entry per slot."""
    out = []
    for sl in SLOTS:
        def now(t, who=sl["who"]):
            return max((w for w in who if w[1] <= t + .5), key=lambda w: w[1], default=who[0])[0]
        out.append(dict(x=k.value(lambda t: xcam(t) + packet(now(t), t)[0], name="packet x"), y=k.value(lambda t: PACKETS[now(t)][1][0], name="packet y"), z=k.value(lambda t: PACKETS[now(t)][1][1], name="packet z"),
                        wall=k.value(lambda t: packet(now(t), t)[1], name="packet wall light"), glow=k.value(lambda t: packet(now(t), t)[2], name="packet glow"), shape=sl["shape"]))
    return out


def haze_group():
    """Everything between the lens and a surface inside the crystal: thin blue air, electron packets, the light ahead.
    Integrated along the view ray in closed form, so there is no noise."""
    g = bpy.data.node_groups.new("Haze", "ShaderNodeTree")
    g.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketShader")
    g.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    k = G(g)
    gi, go = k.N.new("NodeGroupInput"), k.N.new("NodeGroupOutput")
    geo, cd, lp = k.N.new("ShaderNodeNewGeometry"), k.N.new("ShaderNodeCameraData"), k.N.new("ShaderNodeLightPath")
    P, I, D = geo.outputs["Position"], geo.outputs["Incoming"], cd.outputs["View Distance"]
    C = k.vec("ADD", P, k.vec("SCALE", I, D)); u = k.vec("SCALE", I, -1.0)
    ux = k.math("MAXIMUM", k.xyz(u)[0], .04); cx = k.xyz(C)[0]
    s0 = k.math("MAXIMUM", k.math("DIVIDE", k.math("SUBTRACT", XF, cx), ux), 0.0)      # the ray enters the crystal at the cut face
    L = k.math("MAXIMUM", k.math("SUBTRACT", D, s0), 0.0)
    on, cam_ray = k.value(ON, name="on"), lp.outputs["Is Camera Ray"]
    q = k.math("SUBTRACT", 1.0, k.math("EXPONENT", k.math("MULTIPLY", L, k.value(lambda t: -HAZE(t), name="haze"))))
    th = k.math("MULTIPLY", k.math("ARCCOSINE", k.math("MINIMUM", k.xyz(u)[0], 1.0)), 180 / math.pi)
    sun = k.math("ADD", k.math("MULTIPLY", k.value(SUN, name="sun"), k.math("EXPONENT", k.math("MULTIPLY", k.math("POWER", k.math("DIVIDE", th, k.value(SUNW, name="sun width")), 1.3), -1.0))),
                 k.math("MULTIPLY", .025, k.math("EXPONENT", k.math("DIVIDE", th, -14.0))))
    col = k.vec("SCALE", k.vec("ADD", (.005, .011, .025), k.vec("SCALE", k.join(k.value(SUNC[0], name="sun red"), k.value(SUNC[1], name="sun green"), 1.0), sun)), q)
    for pk in packet_nodes(k):                                         # line integral of a drawn-out Gaussian cloud, exact up to erf ~ tanh
        c, amp, (sx, sr) = k.join(pk["x"], pk["y"], pk["z"]), pk["glow"], pk["shape"]
        w = (1 / sx, 1 / sr, 1 / sr)
        kk, e = k.vec("MULTIPLY", k.vec("SUBTRACT", C, c), w), k.vec("MULTIPLY", u, w)
        A = k.vec("DOT_PRODUCT", e, e); B = k.math("DIVIDE", k.vec("DOT_PRODUCT", kk, e), A)
        cc = k.math("SUBTRACT", k.vec("DOT_PRODUCT", kk, kk), k.math("MULTIPLY", A, k.math("MULTIPLY", B, B)))
        sa = k.math("SQRT", k.math("MULTIPLY", A, .5))
        erf = lambda v: k.math("TANH", k.math("MULTIPLY", k.math("MULTIPLY", k.math("ADD", v, B), sa), 1.2))
        integ = k.math("DIVIDE", k.math("MULTIPLY", k.math("MULTIPLY", k.math("EXPONENT", k.math("MULTIPLY", cc, -.5)), k.math("MAXIMUM", k.math("SUBTRACT", erf(D), erf(s0)), 0.0)), .886), sa)
        col = k.vec("ADD", col, k.vec("SCALE", (.22, .50, .92), k.math("MULTIPLY", integ, amp)))
    em = k.N.new("ShaderNodeEmission"); k.set(em.inputs[0], k.vec("SCALE", col, on)); k.set(em.inputs[1], cam_ray)
    fade = k.math("SUBTRACT", 1.0, k.math("MULTIPLY", k.math("MULTIPLY", q, .95), k.math("MULTIPLY", on, cam_ray)))
    black = k.N.new("ShaderNodeEmission"); black.inputs[1].default_value = 0.0
    ms, ad = k.N.new("ShaderNodeMixShader"), k.N.new("ShaderNodeAddShader")
    k.set(ms.inputs[0], fade); k.K.new(black.outputs[0], ms.inputs[1]); k.K.new(gi.outputs[0], ms.inputs[2])
    k.K.new(ms.outputs[0], ad.inputs[0]); k.K.new(em.outputs[0], ad.inputs[1]); k.K.new(ad.outputs[0], go.inputs[0])
    return g


def atom_material(name="atom", haze=None):
    m = bpy.data.materials.new(name); k = G(m.node_tree)
    b = next(n for n in k.N if n.type == "BSDF_PRINCIPLED"); out = next(n for n in k.N if n.type == "OUTPUT_MATERIAL")
    geo, cd = k.N.new("ShaderNodeNewGeometry"), k.N.new("ShaderNodeCameraData")
    col = k.vec("SCALE", k.attr("col", True), k.math("ADD", 1.0, k.math("MULTIPLY", k.attr("tone"), .10)))
    px = k.math("DIVIDE", k.math("MULTIPLY", k.attr("ra"), k.value(lambda t: _lens(t) / 36 * W, name="focal px")), cd.outputs["View Distance"])
    w = k.ramp(px, 1.6, 6.5)                                           # atoms smaller than a few pixels shade as one polished surface
    if haze:
        w = k.math("MAXIMUM", w, k.value(lambda t: ease(t, 72, 98), name="close"))
    lod = k.vec("NORMALIZE", k.mix(w, k.attr("fn", True), geo.outputs["Normal"], "VECTOR"))
    row = k.math("MULTIPLY", k.math("SINE", k.math("MULTIPLY", k.xyz(geo.outputs["Position"])[2], 2 * math.pi / ROWZ)), k.math("MULTIPLY_ADD", k.attr("bar"), -2.0, 1.0)); row = k.math("MULTIPLY", row, k.ramp(k.math("ABSOLUTE", k.xyz(slide_nodes(k, geo.outputs["Position"]))[2]), .06, .14, 1.0, 0.0))
    ribs = k.math("MULTIPLY", k.math("MULTIPLY", row, k.ramp(px, 1.6, 5.0)), k.math("MULTIPLY", k.attr("pol"), .80))                     # atomic rows of the silicon, no single atoms
    ribs = k.math("MULTIPLY", ribs, k.ramp(k.xyz(k.attr("fn", True))[2], -.5, -.15, .15, 1.0))                                       # the lower edge turns away from the light
    solid = k.vec("NORMALIZE", k.vec("ADD", k.attr("fn", True), k.join(0.0, 0.0, ribs)))
    whole = k.math("MULTIPLY", k.attr("cry"), k.mix(k.ramp(k.attr("pol"), 0, .5), k.mix(k.ramp(k.attr("glass"), 0, .3), k.value(lambda t: 1 - TELL(t), name="solid"), k.value(lambda t: 1 - TELLG(t), name="smooth glass")), k.math("SUBTRACT", 1.0, k.math("MULTIPLY", shown(k.math, geo.outputs["Position"], k.xyz, k.value(lambda t: t, name="frame")), k.math("SUBTRACT", 1.0, k.attr("bar"))))))
    face = k.vec("NORMALIZE", k.mix(whole, lod, solid, "VECTOR")); k.set(b.inputs["Normal"], face)
    eye = geo.outputs["Incoming"]; veil, air, spot = dawn(k, k.vec("SCALE", eye, -1.0), cd.outputs["View Distance"])
    turn = k.math("POWER", k.math("SUBTRACT", 1.0, k.math("MINIMUM", k.math("MAXIMUM", k.vec("DOT_PRODUCT", face, eye), 0.0), 1.0)), 3.0); turn = k.math("MULTIPLY", turn, k.ramp(k.xyz(k.attr("fn", True))[2], -.80, -.45)); turn = k.math("MULTIPLY", turn, k.ramp(k.xyz(k.attr("fn", True))[1], -.95, -.6, .12, 1.0)); turn = k.math("MULTIPLY", turn, k.ramp(k.attr("met"), .2, .5, 1.0, 0.0))      # edges that turn away from us, but not the undersides, the long side and the metal
    leak = k.math("MULTIPLY", k.math("MULTIPLY", k.attr("glass"), k.math("MULTIPLY_ADD", k.math("MAXIMUM", k.vec("DOT_PRODUCT", lod, eye), 0.0), .75, .25)), k.math("MULTIPLY_ADD", k.math("EXPONENT", k.math("DIVIDE", k.math("MAXIMUM", k.attr("gap"), 0.0), -.38)), .98, .02))
    first = k.vec("SCALE", DEEP, k.math("MULTIPLY", k.math("MULTIPLY", k.math("MULTIPLY_ADD", turn, .25, leak), spot), k.math("MULTIPLY", k.value(BLUE, name="blue"), k.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"])))
    col = k.vec("SCALE", col, k.math("MULTIPLY_ADD", k.math("MULTIPLY", whole, k.ramp(k.attr("pol"), 0, .5)), k.value(lambda t: SOLID(t) - 1, name="dim"), 1.0))
    if haze:                                                           # the light comes from ahead: what is close to us stays in shade
        near = k.math("SUBTRACT", 1.0, k.math("MULTIPLY", .70, k.math("EXPONENT", k.math("DIVIDE", cd.outputs["View Distance"], -2.5))))
        col = k.vec("SCALE", col, k.mix(k.value(lambda t: ease(t, 106, 128), name="in"), 1.0, near))
    k.set(b.inputs["Base Color"], col)
    k.set(b.inputs["Metallic"], k.math("MAXIMUM", k.attr("met"), k.math("MULTIPLY", k.attr("pol"), k.math("MULTIPLY_ADD", w, -.24, 1.0)))); k.set(b.inputs["Roughness"], k.math("MULTIPLY_ADD", k.math("MULTIPLY", whole, k.attr("pol")), .14, k.attr("rgh")))
    if haze:
        b.inputs["Specular IOR Level"].default_value = .5
    else:
        k.set(b.inputs["Specular IOR Level"], k.math("ADD", k.attr("spec"), k.math("MULTIPLY", .5, k.math("LESS_THAN", k.attr("spec"), .01))))       # the dark nitride wall stays calm; what has no such number is a crystal
    if not haze:                                                       # glass: lit from inside, cold where it touches the crystal, warm where it touches the metal
        o, s, Nn = k.attr("out", True), k.attr("gap"), k.vec("NORMALIZE", k.mix(w, k.attr("fn", True), geo.outputs["Normal"], "VECTOR")); no = k.vec("DOT_PRODUCT", Nn, o)
        cold = k.math("MULTIPLY", k.math("EXPONENT", k.math("DIVIDE", s, -.8)), k.math("POWER", k.math("MULTIPLY_ADD", no, -.5, .5), 1.6))
        warm = k.math("MULTIPLY", k.math("EXPONENT", k.math("DIVIDE", k.math("ABSOLUTE", k.math("SUBTRACT", 2.7, s)), -.7)), k.math("POWER", k.math("MULTIPLY_ADD", no, .5, .5), 1.6))
        lp = k.N.new("ShaderNodeLightPath"); g = k.math("MULTIPLY", k.attr("glass"), lp.outputs["Is Camera Ray"])
        em = k.vec("ADD", k.vec("SCALE", (.42, .72, 1.0), k.math("MULTIPLY", cold, k.value(GLOW, name="glow"))), k.vec("SCALE", (1.0, .52, .17), k.math("MULTIPLY", warm, k.value(EMBER, name="ember")))); em = k.vec("ADD", em, k.vec("SCALE", (1.0, .86, .68), k.value(MILK, name="milk")))
        k.set(b.inputs["Emission Color"], k.vec("ADD", first, k.vec("SCALE", k.vec("MULTIPLY", em, k.vec("ADD", k.vec("SCALE", k.attr("col", True), 2.2), (.12, .12, .12))), k.math("MULTIPLY", g, 4.0)))); k.set(b.inputs["Emission Strength"], 1.0)
        camera_only(k, behind_air(k, b.outputs[0], veil, air), b, out)
    if haze:
        # light that runs along the channel: it wraps the side of each atom that faces the axis ahead and glows in its thin rim, like frosted glass lit
        # from behind. Every electron wave brightens the stretch of wall it is passing.
        P, Nn = geo.outputs["Position"], geo.outputs["Normal"]
        x, y, z = k.xyz(P); yz = k.join(0.0, y, z)
        d = k.vec("NORMALIZE", k.vec("SUBTRACT", (.9, 0, 0), yz))
        nl = k.vec("DOT_PRODUCT", Nn, d); nv = k.math("MAXIMUM", k.vec("DOT_PRODUCT", Nn, geo.outputs["Incoming"]), 0.0)
        wrap = k.math("POWER", k.math("MAXIMUM", k.math("DIVIDE", k.math("ADD", nl, .25), 1.25), 0.0), 1.4)
        thin = k.math("POWER", k.math("SUBTRACT", 1.0, k.math("MINIMUM", nv, 1.0)), k.ramp(px, 60, 520, 3.0, 12.0))      # the rim stays a fine line when an atom is large
        thin = k.math("MULTIPLY", thin, k.ramp(k.attr("ra"), .01, .03, .25, 1.0))                                         # bonds stay quiet
        rim = k.math("MULTIPLY", thin, k.math("MULTIPLY_ADD", k.math("MAXIMUM", nl, 0.0), .75, .25))
        wave = 1.0
        for pk in packet_nodes(k):
            q = k.math("DIVIDE", k.math("SUBTRACT", x, pk["x"]), 1.2)
            wave = k.math("ADD", wave, k.math("MULTIPLY", k.math("MULTIPLY", pk["wall"], 3.0), k.math("EXPONENT", k.math("MULTIPLY", k.math("MULTIPLY", q, q), -.5))))
        ro = k.vec("LENGTH", yz)
        fall = k.math("EXPONENT", k.math("DIVIDE", k.math("MAXIMUM", k.math("SUBTRACT", ro, .2), 0.0), -.35))
        lp = k.N.new("ShaderNodeLightPath")
        amt = k.math("MULTIPLY", k.math("MULTIPLY", fall, wave), k.math("MULTIPLY", k.value(CHAN, name="channel light"), lp.outputs["Is Camera Ray"]))
        glow = k.vec("SCALE", k.vec("ADD", k.vec("SCALE", k.attr("col", True), wrap), k.join(rim, rim, rim)), amt)
        inn = k.math("MAXIMUM", k.math("MULTIPLY_ADD", k.vec("DOT_PRODUCT", Nn, k.vec("NORMALIZE", yz)), -.5, .5), 0.0)            # 1 on the side of the tunnel, 0 behind
        calm = k.math("SUBTRACT", 1.0, k.math("MULTIPLY", .9, k.math("EXPONENT", k.math("DIVIDE", cd.outputs["View Distance"], -.8))))                      # what brushes past the lens stays dark
        soak = k.math("MULTIPLY", k.math("MULTIPLY", k.math("MULTIPLY", k.math("POWER", inn, 4.0), calm), k.ramp(k.attr("ra"), .01, .03, .25, 1.0)),
                      k.math("MULTIPLY", k.math("MULTIPLY", fall, wave), k.math("MULTIPLY", k.value(SOAK, name="soak"), lp.outputs["Is Camera Ray"])))
        glow = k.vec("ADD", glow, k.vec("SCALE", k.attr("col", True), soak))
        th = k.math("MULTIPLY", k.math("ARCCOSINE", k.math("MINIMUM", k.math("MULTIPLY", k.xyz(geo.outputs["Incoming"])[0], -1.0), 1.0)), 180 / math.pi)
        edge = k.math("MULTIPLY", k.math("MULTIPLY", k.math("MULTIPLY", thin, k.math("MULTIPLY", calm, k.math("MULTIPLY_ADD", k.math("POWER", inn, 1.5), .8, .2))), k.math("EXPONENT", k.math("DIVIDE", th, -14.0))),
                      k.math("MULTIPLY", k.value(EDGE, name="edge glow"), lp.outputs["Is Camera Ray"]))
        dep = k.math("MAXIMUM", k.math("SUBTRACT", x, XF), 0.0); gone = lambda l: k.math("SUBTRACT", 1.0, k.math("EXPONENT", k.math("DIVIDE", dep, -l)))
        deep = k.math("MULTIPLY_ADD", gone(5.0), 1.28, k.math("MULTIPLY", gone(.6), .15))                    # deeper rows stand closer to the light
        back = k.math("POWER", k.math("MAXIMUM", k.math("MULTIPLY_ADD", k.xyz(Nn)[0], .65, .35), 0.0), 1.5); big = k.ramp(px, 9.0, 42.0); rim2 = k.math("MULTIPLY", k.math("POWER", k.math("SUBTRACT", 1.0, k.math("MINIMUM", nv, 1.0)), k.mix(big, 2.8, 5.0)), k.math("MULTIPLY", k.math("MULTIPLY_ADD", deep, 3.0, 1.6), k.mix(big, .34, 1.0)))      # small ones in the depth: soft, not a net of rings
        seen = shown(k.math, P, k.xyz, k.value(lambda t: t - LAG, name="frame")); body = k.math("MULTIPLY", deep, k.math("MULTIPLY_ADD", seen, .65, .35))           # a little of it already shines through the grooves of the solid
        rays = inner_light(k, body, back, k.math("MULTIPLY", rim2, seen), k.math("MULTIPLY", k.math("MULTIPLY", k.ramp(y, YEND + .4, YEND + 3), k.ramp(k.attr("ra"), .01, .03, .05, 1.0)), lp.outputs["Is Camera Ray"]))       # bonds stay dark lines in front of the light
        oy, oz = k.math("MULTIPLY", y, .35), z; away = k.vec("NORMALIZE", k.join(0.0, oy, oz)); nh = k.math("MAXIMUM", k.math("MULTIPLY_ADD", k.xyz(Nn)[0], -.76, k.math("MULTIPLY", k.vec("DOT_PRODUCT", Nn, away), .65)), 0.0)
        glint = k.math("MULTIPLY_ADD", k.math("POWER", nh, 8.0), .16, k.math("POWER", nh, 34.0)); glint = k.math("MULTIPLY", glint, k.math("MULTIPLY", k.ramp(k.vec("LENGTH", k.join(0.0, oy, oz)), .2, 1.8, .25, 1.0), k.math("MULTIPLY", k.ramp(px, 3.0, 9.0), k.ramp(k.attr("ra"), .01, .03))))
        rays = k.vec("ADD", rays, k.vec("SCALE", (1.0, .50, .17), k.math("MULTIPLY", glint, k.math("MULTIPLY", k.value(GLINT, name="glint"), lp.outputs["Is Camera Ray"]))))
        full = k.vec("ADD", k.vec("ADD", first, rays), k.vec("MULTIPLY", (.66, .86, 1.0), k.vec("ADD", glow, k.join(edge, edge, edge))))
        # the change into light: a spark lights up in the heart of the atom, its skin closes in on it and goes dark
        film = k.N.new("ShaderNodeValue"); film.label = "film frame"
        for f in range(0, N + 2):
            film.outputs[0].default_value = f; film.outputs[0].keyframe_insert("default_value", frame=f)
        gone = k.ramp(k.math("SUBTRACT", film.outputs[0], k.attr("melt")), -EMBERS[0], 0.0); left = k.math("SUBTRACT", 1.0, gone); isatom = k.ramp(k.attr("ra"), .01, .03)
        heart = k.vec("ADD", k.vec("SCALE", EMBER_C[0], k.math("POWER", nv, k.mix(gone, 9.0, 1.6))), k.vec("SCALE", EMBER_C[1], k.math("POWER", nv, k.mix(gone, 60.0, 34.0))))
        beyond = k.math("MAXIMUM", k.math("SUBTRACT", cd.outputs["View Distance"], k.value(lambda t: max(XF - xcam(t), 0) + 1.0, name="near cores")), 0.0); clear = k.math("MULTIPLY_ADD", k.math("EXPONENT", k.math("DIVIDE", beyond, -1.8)), .96, .04)      # near ones burn, the rest sinks into the dark
        calm = k.ramp(k.math("SUBTRACT", film.outputs[0], k.attr("melt")), -1.5, 5.0, 1.0, EMBER_C[2])          # it sparks as its skin closes in, then settles to the gold of the light picture
        heart = k.vec("SCALE", heart, k.math("MULTIPLY", k.math("MULTIPLY", k.math("MULTIPLY", k.math("MULTIPLY", k.ramp(gone, 0.0, .6), calm), isatom), clear), lp.outputs["Is Camera Ray"]))
        k.set(b.inputs["Base Color"], k.vec("SCALE", col, left)); k.set(b.inputs["Specular IOR Level"], k.math("MULTIPLY", .5, left))
        k.set(b.inputs["Emission Color"], k.vec("ADD", k.vec("SCALE", full, left), heart)); k.set(b.inputs["Emission Strength"], 1.0)
        h = k.N.new("ShaderNodeGroup"); h.node_tree = haze
        k.K.new(b.outputs[0], h.inputs[0]); camera_only(k, behind_air(k, h.outputs[0], veil, air), b, out)
    return m


def behind_air(k, full, veil, air):
    x, em = k.N.new("ShaderNodeMixShader"), k.N.new("ShaderNodeEmission"); k.set(em.inputs[0], air); k.set(x.inputs[0], veil); k.K.new(full, x.inputs[1]); k.K.new(em.outputs[0], x.inputs[2]); return x.outputs[0]


def slot():
    """The two metal walls we leave behind in the first frames. Only the lens sees them."""
    c = cam(clock(1)); loc = np.array(c["loc"]); f = np.array(c["look"]) - loc; f[2] = 0; f /= np.linalg.norm(f); s = np.array([f[1], -f[0], 0]); up = np.array([0, 0, 60.0]); ahead, aside, back = SLOT; v, q = [], []
    for a in (-aside, aside * 1.06):
        e = loc + f * ahead + s * a; n = len(v); v += [e - up, e + up, e + up - f * back, e - up - f * back]; q.append((n, n + 1, n + 2, n + 3))
    me = bpy.data.meshes.new("slot"); me.from_pydata([tuple(map(float, p)) for p in v], [], q); at = me.attributes.new("in", "FLOAT", "POINT"); at.data.foreach_set("value", np.array([0, 0, back, back] * 2, np.float32))
    m = bpy.data.materials.new("slot"); k = G(m.node_tree); out = next(n for n in k.N if n.type == "OUTPUT_MATERIAL"); d = k.attr("in"); P = k.N.new("ShaderNodeNewGeometry").outputs["Position"]
    no = k.N.new("ShaderNodeTexNoise"); k.set(no.inputs["Vector"], k.join(k.math("MULTIPLY", d, 1.6), k.math("MULTIPLY", k.xyz(P)[2], .05), 0.0)); no.inputs["Detail"].default_value = 4.0
    lum = k.math("ADD", k.math("MULTIPLY_ADD", k.math("EXPONENT", k.math("DIVIDE", d, -9.0)), .09, .010), k.math("MULTIPLY", .6, k.math("EXPONENT", k.math("DIVIDE", d, -.18))))      # brushed metal that catches the blue light, most of all at its last edge
    em = k.N.new("ShaderNodeEmission"); k.set(em.inputs[0], k.vec("SCALE", DEEP, k.math("MULTIPLY", lum, k.math("MULTIPLY_ADD", no.outputs["Fac"], 1.2, .4)))); k.K.new(em.outputs[0], out.inputs[0]); m.cycles.emission_sampling = "NONE"
    me.materials.append(m); o = bpy.data.objects.new("slot", me); bpy.context.scene.collection.objects.link(o)
    o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_shadow = o.visible_volume_scatter = False
    for f, gone in ((1, False), (7, True)):                            # they have left the picture by then, and must not come back when we turn
        o.hide_render = gone; o.keyframe_insert("hide_render", frame=f)


def inner_light(k, deep, back, rim, amt):
    """Light on its way to us along the channels: deep blue seen from the side, white where we look straight into them. deep, back: how far inside a point lies and how much it
    faces the light; rim: its thin bright edge."""
    I = k.N.new("ShaderNodeNewGeometry").outputs["Incoming"]; th = k.math("MULTIPLY", k.math("ARCCOSINE", k.math("MINIMUM", k.math("MULTIPLY", k.xyz(I)[0], -1.0), 1.0)), 180 / math.pi); w = k.value(RAYW, name="ray width")
    lor = lambda f: k.math("DIVIDE", 1.0, k.math("ADD", 1.0, k.math("POWER", k.math("DIVIDE", th, k.math("MULTIPLY", w, f)), 2.0)))
    near, far = lor(1.0), k.math("MULTIPLY_ADD", lor(2.2), .88, .12); body = k.math("MULTIPLY", k.math("MULTIPLY", deep, back), k.math("MULTIPLY", far, .95))
    c = k.vec("ADD", k.vec("SCALE", (.06, .26, 1.0), k.math("ADD", body, k.math("MULTIPLY", rim, far))), k.vec("SCALE", (.26, .48, .75), k.math("MULTIPLY", rim, near)))
    return k.vec("SCALE", c, k.math("MULTIPLY", amt, k.value(RAY, name="rays")))


def camera_only(k, full, b, out):
    """Bounced rays see the bare surface b: the haze and glow are for the lens alone, and skipping them there makes a frame much cheaper."""
    p = k.N.new("ShaderNodeBsdfPrincipled")
    for n in ("Base Color", "Metallic", "Roughness", "Normal", "Specular IOR Level"):
        if b.inputs[n].links:
            k.K.new(b.inputs[n].links[0].from_socket, p.inputs[n])
        elif n != "Normal":
            p.inputs[n].default_value = b.inputs[n].default_value
    x, lp = k.N.new("ShaderNodeMixShader"), k.N.new("ShaderNodeLightPath")
    k.K.new(lp.outputs["Is Camera Ray"], x.inputs[0]); k.K.new(p.outputs[0], x.inputs[1]); k.K.new(full, x.inputs[2]); k.K.new(x.outputs[0], out.inputs[0])


# ------------------------------------------------------------------ geometry
def vibration(ng, amp=1.0):
    """Thermal motion, 0.008 nm rms per axis: long waves shared by neighbours plus a small private part. 1 s of film = 100 fs."""
    N_, K = ng.nodes, ng.links
    r = np.random.default_rng(8)
    pos, tm = N_.new("GeometryNodeInputPosition"), N_.new("GeometryNodeInputSceneTime")

    def put(sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            K.new(v, sock)
        else:
            sock.default_value = v

    def vm(op, a, b=None, s=None):
        n = N_.new("ShaderNodeVectorMath"); n.operation = op
        for i, v in ((0, a), (1, b), (3, s)):
            if v is not None:
                put(n.inputs[i], v)
        return n.outputs["Value"] if op == "DOT_PRODUCT" else n.outputs[0]

    def ma(op, *a):
        n = N_.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate(a):
            put(n.inputs[i], v)
        return n.outputs[0]
    tot = None
    waves = [(5.0, 53), (3.6, 44), (2.8, 37), (2.1, 30), (1.6, 25), (1.15, 20), (.9, 17)]       # wavelength nm, period in frames
    for lam, per in waves:
        d = r.normal(0, 1, 3); d /= np.linalg.norm(d); e = r.normal(0, 1, 3); e /= np.linalg.norm(e)
        ang = ma("ADD", vm("DOT_PRODUCT", pos.outputs[0], tuple(d * 2 * math.pi / lam)), ma("MULTIPLY_ADD", tm.outputs["Frame"], -2 * math.pi / per, float(r.uniform(0, 6.283))))
        a = amp * .0080 * math.sqrt(3 * 2 * .72 / len(waves))
        v = vm("SCALE", tuple(e * a), None, ma("SINE", ang)); tot = v if tot is None else vm("ADD", tot, v)
    ph = N_.new("GeometryNodeInputNamedAttribute"); ph.data_type = "FLOAT_VECTOR"; ph.inputs["Name"].default_value = "ph"
    for per, w in ((15.4, 7.0), (23.0, 4.0)):
        off = vm("SCALE", ph.outputs["Attribute"], None, w)
        t3 = N_.new("ShaderNodeCombineXYZ"); f = ma("MULTIPLY", tm.outputs["Frame"], 2 * math.pi / per)
        for i in range(3):
            K.new(f, t3.inputs[i])
        v = vm("SCALE", vm("SINE", vm("ADD", off, t3.outputs[0])), None, amp * .0080 * math.sqrt(2 * .28 / 2)); tot = vm("ADD", tot, v)
    return tot


# size of the silicon atoms at the cut end: nearly touching while the crystal should read as solid, then single atoms, then slim, so the channel stands open
SWELL = .05                                         # while the silicon is drawn as a solid
SKIN = ((78, 119, 0.0, -.036),)


CLOSED = dict(Hf=1.16, OH=1.28, SiO=1.28, O=1.28, SiN=1.28, NN=1.28)               # glasses are packed without holes
SHUT = dict(Hf=1.55, OH=1.60, SiO=1.55, O=1.50, SiN=1.65, NN=1.65)                 # from afar, and while the flight is fast, they are swollen to a smooth ceramic: pits between their atoms would draw streaks like fur
OPENS = (30, 46)


def cloud(name, d, mat, live=False):
    """Atoms as a native point cloud; live atoms carry the thermal motion."""
    S = [STUFF[n] for n in T.SPN]; sp = d["sp"]; n = len(sp)
    ra = d["ra"] if "ra" in d else np.array([T.SPECIES[q][0] * CLOSED.get(q, 1.0) * (1.0 if live and q not in PALE else SHUT.get(q, 1.0)) for q in T.SPN], np.float32)[sp]
    at = dict(ra=ra, tone=d["tone"], fn=d["n"], col=np.array([s[0] for s in S], np.float32)[sp])
    at["met"], at["rgh"] = (np.array([s[i] for s in S], np.float32)[sp] for i in (1, 2))
    if not np.isin(sp, [T.SPI[q] for q in SKINNED]).any():
        at["glass"] = np.array([s[3] for s in S], np.float32)[sp]; at["gap"], at["out"] = around(d["pos"]); at["spec"] = np.where(np.isin(sp, [T.SPI["SiN"], T.SPI["NN"]]), .14, .5).astype(np.float32)
        c = np.where(np.isin(sp, [T.SPI[q] for q in PALE]))[0]; c = c[T.labels(*np.asarray(d["pos"])[c].T) == T.SPC]
        for q, v in PALE.items():
            at["col"][c[sp[c] == T.SPI[q]]] = v
        at["rgh"][c] = .55; at["spec"][c] = .3
        if live:
            at["grow"] = np.array([0 if q in PALE else SHUT.get(q, 1.0) - 1 for q in T.SPN], np.float32)[sp]          # (the nitride stays closed: it is gone before we are near enough)
    at["pol"] = np.array([.85 if n in ("Si", "SiE", "P") else 0 for n in T.SPN], np.float32)[sp]      # silicon seen from afar is a polished metal grey
    at["cry"] = np.array([1 if n in SKINNED else .75 if n in ("Ti", "N", "W", "TiS", "Cu", "Co") else .88 for n in T.SPN], np.float32)[sp]      # crystals, where a fast move would make the pattern strobe
    if live:
        at["ph"] = phase(n)
    if "face" in d:
        at["face"] = d["face"]
    for q in ("melt", "sw"):
        if q in d:
            at[q] = d[q]
    me = bpy.data.meshes.new(name)
    me.vertices.add(n); me.vertices.foreach_set("co", np.ascontiguousarray(d["pos"], np.float32).ravel())
    for a, v in at.items():
        v = np.ascontiguousarray(v, np.float32)
        q = me.attributes.new(a, "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT", "POINT"); q.data.foreach_set("vector" if v.ndim == 2 else "value", v.ravel())
    ob = bpy.data.objects.new(name, me); me.materials.append(mat); bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        ng.interface.new_socket("Geometry", in_out=io, socket_type="NodeSocketGeometry")
    N_, K = ng.nodes, ng.links
    gi, go = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput"); src = gi.outputs[0]

    def named(a):
        q = N_.new("GeometryNodeInputNamedAttribute"); q.data_type = "FLOAT"; q.inputs["Name"].default_value = a; return q.outputs["Attribute"]

    def setmat(s):
        q = N_.new("GeometryNodeSetMaterial"); q.inputs["Material"].default_value = mat; K.new(s, q.inputs["Geometry"]); return q.outputs[0]
    if live:
        s = N_.new("GeometryNodeSetPosition"); K.new(src, s.inputs["Geometry"]); K.new(vibration(ng), s.inputs["Offset"]); src = s.outputs[0]
    rad = named("ra")
    if "grow" in at:
        k = G(ng); rad = k.math("MULTIPLY", rad, k.math("MULTIPLY_ADD", named("grow"), k.ramp(N_.new("GeometryNodeInputSceneTime").outputs["Frame"], *OPENS, 1.0, 0.0), 1.0))
    if "face" in d:
        tm, face = N_.new("GeometryNodeInputSceneTime"), named("face")
        for t0, t1, v0, v1 in SKIN:
            mr, mu = N_.new("ShaderNodeMapRange"), N_.new("ShaderNodeMath"); mr.interpolation_type = "SMOOTHSTEP"; mu.operation = "MULTIPLY_ADD"
            K.new(tm.outputs["Frame"], mr.inputs[0])
            for i, v in enumerate((t0, t1, v0, v1)):
                mr.inputs[i + 1].default_value = v
            K.new(face, mu.inputs[0]); K.new(mr.outputs[0], mu.inputs[1]); K.new(rad, mu.inputs[2]); rad = mu.outputs[0]

        def ma(op, *a):
            n_ = N_.new("ShaderNodeMath"); n_.operation = op
            for i, v in enumerate(a):
                if isinstance(v, bpy.types.NodeSocket):
                    K.new(v, n_.inputs[i])
                else:
                    n_.inputs[i].default_value = v
            return n_.outputs[0]

        def xyz(v):
            q = N_.new("ShaderNodeSeparateXYZ"); K.new(v, q.inputs[0]); return q.outputs
        big = ma("SUBTRACT", 1.0, shown(ma, N_.new("GeometryNodeInputPosition").outputs[0], xyz, ma("SUBTRACT", tm.outputs["Frame"], LAG))); rad = ma("MULTIPLY_ADD", ma("MULTIPLY", ma("MULTIPLY", face, big), named("sw") if "sw" in d else 1.0), SWELL, rad)
    if "melt" in d:
        k = G(ng); gone = k.ramp(k.math("SUBTRACT", N_.new("GeometryNodeInputSceneTime").outputs["Frame"], named("melt")), -EMBERS[0], 0.0); rad = k.mix(gone, rad, k.math("MINIMUM", rad, EMBERS[1]))
    p = N_.new("GeometryNodeMeshToPoints"); K.new(src, p.inputs["Mesh"]); K.new(rad, p.inputs["Radius"])
    K.new(setmat(p.outputs[0]), go.inputs[0])
    ob.modifiers.new("atoms", "NODES").node_group = ng
    return ob


def around(p):
    """Distance to the nearest silicon sheet and the direction away from it."""
    y, z = p[:, 1], p[:, 2]; m = y > T.YMIR; y = np.where(m, 2 * T.YMIR - y, y); f = lambda a, b: T.sd_sheets(a, b); h = .05
    g = np.stack([np.zeros(len(p), np.float32), (f(y + h, z) - f(y - h, z)) * np.where(m, -1, 1), f(y, z + h) - f(y, z - h)], -1); return f(y, z), g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)


def halves(name, d, mat, live=False):
    """Silicon and everything else as two clouds, because they are lit differently."""
    si = np.isin(d["sp"], [T.SPI[q] for q in SKINNED]); return cloud(name + " silicon", {k: v[si] for k, v in d.items()}, mat, live), cloud(name, {k: v[~si] for k, v in d.items() if k not in ("face", "sw")}, mat, live)


def phase(n):
    return np.random.default_rng(n).uniform(0, 6.283, (n, 3)).astype(np.float32)


EMBERS = (7.0, .026, .75)                           # each atom shrinks to a glowing core of this radius, in so many frames, and is done when so much of the picture at its place is still solid


EMBER_C = (1.10, .47, .075), (2.4, 1.8, 1.1), .42         # colour of the core and of the point in its middle, as in the light picture that follows


def melts(p):
    """Film frame at which the light picture (transistor_light.solid) starts to take the place of each of the atoms p: next to the light first, then further and further out."""
    out = np.full(len(p), 999.0, np.float32); w, h = 256, 108; last = np.ones(len(p), np.float32); s = L.solid(L.FIRST + 5, w, h); j, i = np.where(s <= s.min() + .02); mid = np.array([i.mean() + .5, j.mean() + .5])
    for f in range(L.FIRST - 1, L.SOLID + 1):
        c = shot(f); F = np.array(c["look"], float) - c["loc"]; F /= np.linalg.norm(F); R = np.cross(F, (0, 0, 1)); R /= np.linalg.norm(R); U = np.cross(R, F); k = c["lens"] / 18 * w / 2
        at = lambda v: ((v @ R) / np.maximum(v @ F, .05) * k + w / 2, h / 2 - (v @ U) / np.maximum(v @ F, .05) * k)
        v = p - np.array(c["loc"], np.float32); x, y = at(v); lx, ly = at(np.array([1.0, 0, 0])); s = L.solid(f, w, h) if f < L.SOLID else None              # the change starts at the light, wherever the mask itself is centred
        s = np.zeros(len(p), np.float32) if s is None else s[np.clip(y - ly + mid[1], 0, h - 1).astype(int), np.clip(x - lx + mid[0], 0, w - 1).astype(int)]
        new = (s < EMBERS[2]) & (out > 900) & ((v @ F) > .05); out[new] = f - 1 + ((last - EMBERS[2]) / np.maximum(last - s, 1e-3))[new]; last = s
    return out


BONDS = (5.0, 10.0)                                 # bonds closer to the lens than this are drawn in full, beyond that not at all


def rods(name, pos, edges, rb, mat, melt):
    """Bonds as native round curves that follow the same thermal motion as the atoms they join. rb: radius at each atom."""
    e = np.ascontiguousarray(edges, np.int64); n = len(e); idx = e.ravel(); s = T.SPECIES["Si"]
    cu = bpy.data.hair_curves.new(name); cu.add_curves([2] * n)
    at = dict(position=pos[idx], radius=rb[idx], ph=phase(len(pos))[idx], col=np.tile(np.array(s[1], np.float32) * .92, (2 * n, 1)), met=np.full(2 * n, s[2]), rgh=np.full(2 * n, s[3]), tone=np.zeros(2 * n),
              ra=np.full(2 * n, .0065), melt=melt[idx], pol=np.full(2 * n, .85), fn=np.tile(np.array((-1, 0, 0), np.float32), (2 * n, 1)))
    for a, v in at.items():
        v = np.ascontiguousarray(v, np.float32)
        q = cu.attributes.get(a) or cu.attributes.new(a, "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT", "POINT")
        q.data.foreach_set("vector" if v.ndim == 2 else "value", v.ravel())
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        ng.interface.new_socket("Geometry", in_out=io, socket_type="NodeSocketGeometry")
    N_, K = ng.nodes, ng.links
    gi, go, q = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput"), N_.new("GeometryNodeSetPosition")
    K.new(gi.outputs[0], q.inputs["Geometry"]); K.new(vibration(ng), q.inputs["Offset"])
    # from afar they would only be a dark hatching in front of the light: they grow as the lens comes near
    k = G(ng); r = N_.new("GeometryNodeInputNamedAttribute"); r.data_type = "FLOAT"; r.inputs["Name"].default_value = "radius"; far = k.math("SUBTRACT", k.xyz(N_.new("GeometryNodeInputPosition").outputs[0])[0], k.value(lambda t: cam(t)["loc"][0], name="lens x"))
    sr = N_.new("GeometryNodeSetCurveRadius"); K.new(q.outputs[0], sr.inputs[0]); q = N_.new("GeometryNodeInputNamedAttribute"); q.data_type = "FLOAT"; q.inputs["Name"].default_value = "melt"; gone = k.ramp(k.math("SUBTRACT", N_.new("GeometryNodeInputSceneTime").outputs["Frame"], q.outputs["Attribute"]), -EMBERS[0], -.4 * EMBERS[0], 1.0, 0.0)
    k.set(sr.inputs["Radius"], k.math("MULTIPLY", k.math("MULTIPLY", r.outputs["Attribute"], gone), k.ramp(far, *BONDS, 1.0, 0.0))); K.new(sr.outputs[0], go.inputs[0])
    ob.modifiers.new("bonds", "NODES").node_group = ng
    return ob


BAR = (.158, .112, .22, 1.0, .61)                   # radius of a bar around a chain of two rows, around a single row; how far it draws back while it shrinks; its delay behind the shading, frames;
                                                    # its colour: a closed surface has no dark gaps, so it is darkened to what the atoms and their gaps have on average (measured)


def cut_face(pos):
    """Which silicon atoms belong to the two front planes of a sheet: its number from below (-1, 0, 1), or 9 if they do not."""
    i = np.round(pos[:, 2] / 14.0); return np.where((pos[:, 0] - XF < .42) & (np.abs(i) < 1.5) & (np.abs(pos[:, 2] - 14.0 * i) < 2.8), i, 9).astype(int)


def bars(name, pos, nrm, mat):
    """The rows of the cut faces while they slide too fast for the eye to follow single atoms: smooth bars around the atomic chains, so that nothing can seem to stand still or to run backwards.
    pos, nrm: the atoms of the two front planes."""
    dep = pos[:, 0] - XF; at = {q: [] for q in ("position", "radius", "fn")}; sizes = []; tree = cKDTree(pos); cap = np.linspace(0, .5 * math.pi * .98, 7)
    for lo, hi, z0 in ((-1, .224, T.A / 4), (.224, 1, -T.A / 4)):
        for side in (0, 1):                                                  # our transistor and its mirrored neighbour
            m = (dep >= lo) & (dep < hi) & ((pos[:, 1] > T.YMIR) == bool(side)); q = pos[m]; c = np.round((q[:, 2] - z0) / T.A).astype(int)
            for i in np.unique(c):
                a = q[c == i]; up = (a[:, 2] > z0 + i * T.A).mean(); two = .2 < up < .8; r = BAR[0] if two else BAR[1]; y0, y1 = a[:, 1].min() + .05, a[:, 1].max()
                if len(a) < 6 or y1 - y0 < .8:
                    continue
                mid = np.arange(y0, y1 - .05, .096); y = np.concatenate([y0 - r * np.sin(cap[:0:-1]), mid, y1 + r * np.sin(cap)]); rr = np.concatenate([r * np.cos(cap[:0:-1]), np.full(len(mid), r), r * np.cos(cap)])
                P = np.stack([np.full(len(y), XF + .128), y, np.full(len(y), z0 + i * T.A if two else a[:, 2].mean())], 1)      # the second plane too: its rows show between those of the first
                n = nrm[tree.query(P, k=6)[1]].mean(1); n = np.stack([gaussian_filter1d(n[:, j], 5, mode="nearest") for j in range(3)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
                sizes.append(len(y)); at["position"].append(P); at["radius"].append(rr); at["fn"].append(n)
    at = {q: np.concatenate(v).astype(np.float32) for q, v in at.items()}; n = len(at["position"]); s = STUFF["Si"]; one = np.ones(n, np.float32)
    at.update(col=np.tile(np.array(s[0], np.float32) * BAR[4], (n, 1)), met=one * s[1], rgh=one * s[2], tone=one * 0, ra=one * .1, pol=one * .85, cry=one, bar=one, melt=one * 999)
    cu = bpy.data.hair_curves.new(name); cu.add_curves(sizes)
    for q, v in at.items():
        w = cu.attributes.get(q) or cu.attributes.new(q, "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT", "POINT"); w.data.foreach_set("vector" if v.ndim == 2 else "value", np.ascontiguousarray(v).ravel())
    cu.materials.append(mat); ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob); ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        ng.interface.new_socket("Geometry", in_out=io, socket_type="NodeSocketGeometry")
    N_, K = ng.nodes, ng.links; gi, go, mv, sr = (N_.new(q) for q in ("NodeGroupInput", "NodeGroupOutput", "GeometryNodeSetPosition", "GeometryNodeSetCurveRadius")); k = G(ng)
    big = k.math("SUBTRACT", 1.0, shown(k.math, N_.new("GeometryNodeInputPosition").outputs[0], k.xyz, k.math("SUBTRACT", N_.new("GeometryNodeInputSceneTime").outputs["Frame"], BAR[3])))
    r = N_.new("GeometryNodeInputNamedAttribute"); r.data_type = "FLOAT"; r.inputs["Name"].default_value = "radius"
    K.new(gi.outputs[0], sr.inputs[0]); k.set(sr.inputs["Radius"], k.math("MULTIPLY", r.outputs["Attribute"], k.math("POWER", big, .6))); K.new(sr.outputs[0], mv.inputs["Geometry"]); k.set(mv.inputs["Offset"], k.join(k.math("MULTIPLY", k.math("SUBTRACT", 1.0, big), BAR[2]), 0.0, 0.0)); K.new(mv.outputs[0], go.inputs[0])
    ob.modifiers.new("bars", "NODES").node_group = ng
    return ob


def area(name, loc, to, size, color, fn, only=None):
    l = bpy.data.lights.new(name, "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = size; l.color = color
    o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o)
    o.location = loc; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(loc, to)
    keyed(l, "energy", fn)
    if only:
        o.light_linking.receiver_collection = only
    return o


def keyed(obj, path, fn):
    for f in range(0, N + 2):
        setattr(obj, path, fn(clock(f))); obj.keyframe_insert(path, frame=f)


# name, place, aimed at, size, colour, power, which side of the story it lights (None: both). Same key for both sides, cold on the crystal, warm on everything else
LAMPS = [("key", (-56, 44, 62), (4, -4, 0), (36, 36), (.80, .91, 1.0), lambda t: 2.4e5 * DAWN(t) * (.10 + .90 * HAND(t)) * YIELD(t), "cold"),
         ("key on metal", (-56, 44, 62), (4, -4, 0), (36, 36), (1.0, .83, .62), lambda t: 2.4e5 * WARM(t) * (.10 + .90 * HAND(t)), "warm"),
         ("sheen", (-62, 84, -6), (0, -2, 0), (56, 60), (1.0, .74, .44), lambda t: 7.5e4 * WARM(t) * HAND(t), "warm"),               # its mirror image lies on the metal of the front
         ("bounce", (-46, -14, -66), (-1, -4, -3), (70, 60), (1.0, .66, .36), lambda t: 4.2e4 * WARM(t) * HAND(t), None),               # comes back from the gold: no black trench below the sheets
         ("rim", (150, -120, 20), (30, -16, 0), (110, 60), (.84, .92, 1.0), lambda t: 1.05e5 * ease(t, 1, 20) * HAND(t), None),
         ("strip", (-10, -40, 120), (10, -10, 0), (120, 12), (.80, .90, 1.0), lambda t: 1.3e5 * ease(t, 1, 20) * HAND(t), None)]

FRONT = ((-4, -17, -84), (60, 104, 84))                 # blocks meet inside a glassy spacer, where a joint cannot show
ROW = ((60, -17, -92), (156, 8, 84))


def build():
    sc = bpy.context.scene
    haze = haze_group()
    solid, inner = atom_material("atom"), atom_material("atom inside", haze)
    f = T.cached("front", lambda: T.build_block(*FRONT, True, 1), "front", *FRONT)
    r = T.cached("row", lambda: T.build_block(*ROW, False, 2, shell=.8), "row", *ROW)
    # ---- the middle sheet is a full crystal where we look into it and fly; atoms get slimmer inside so the lattice opens up
    core = T.crystal((XF - .01, YEND, -2.62), (24, 8.2, 2.62))
    lab = T.labels(core[:, 0], core[:, 1], core[:, 2]); core = core[np.isin(lab, (T.SI, T.EPI))]
    p = f["pos"]; mine = np.isin(f["sp"], [T.SPI["Si"], T.SPI["SiE"], T.SPI["P"]]) & (p[:, 1] > YEND) & (p[:, 1] < 10) & (np.abs(p[:, 2]) < 2.8) & (p[:, 0] < 24)
    dep, mine_f = core[:, 0] - XF, np.isin(f["sp"], [T.SPI[n] for n in SKINNED])
    nrm = np.zeros_like(core); nrm[:, 0] = -1                          # same surface normals as the block it replaces, so no seam
    dn, ix = cKDTree(p[mine]).query(core, distance_upper_bound=.06); hit = np.isfinite(dn); nrm[hit] = f["n"][mine][ix[hit]]
    nrm[~hit] = nrm[hit][cKDTree(core[hit]).query(core[~hit])[1]]      # atoms the outer block lost as too loose: they face the way their neighbours do. One of them used to shine

    def sm(a, b, d=dep):
        q = np.clip((d - a) / (b - a), 0, 1)
        return q * q * (3 - 2 * q)
    f["face"] = (mine_f * (1 - sm(.2, 2.3, p[:, 0] - XF))).astype(np.float32)
    e = cKDTree(core).query_pairs(.25, output_type="ndarray")
    down = np.array((-.5, 0, -.87), np.float32)                        # a lone atom under the lower edge belongs to no row: it faces away from the light until atoms show
    edge = np.where(mine_f & (p[:, 0] < XF + .5) & (p[:, 2] > -3) & (p[:, 2] < -1.5))[0]
    f["n"][edge[np.bincount(cKDTree(p[edge]).query_pairs(.3, output_type="ndarray").ravel(), minlength=len(edge)) < 2]] = down
    nrm[(np.bincount(e.ravel(), minlength=len(core)) < 2) & (dep < .5) & (core[:, 2] < -1.5)] = down
    row = np.where(mine_f, cut_face(p), 9); q = row != 9; f["sw"] = (~q).astype(np.float32); rows = row[q], p[q].copy(), f["n"][q].copy()          # the cut faces of all sheets
    hid = q & ((np.abs(p[:, 2]) > 8) | (p[:, 1] > T.YMIR))             # only the middle sheet of our transistor ever opens to single atoms: in the others the bars are enough
    f = {k: v[~mine & ~hid] for k, v in f.items()}
    melt = melts(core)
    crystals = [cloud("core", dict(melt=melt, sw=(dep > .4).astype(np.float32), pos=core, sp=np.zeros(len(core), np.int8), n=nrm, tone=np.zeros(len(core), np.float32), ra=(.100 - .054 * sm(.2, 2.0)).astype(np.float32), face=(1 - sm(.2, 2.0)).astype(np.float32)), inner, live=True)]; others = []
    e = e[(dep[e] < 14).all(1) & (np.abs(core[e][:, :, 1]) < 5.2).all(1)]
    rb = (.0065 * sm(.1, 1.2)).astype(np.float32)
    for name, q, mat in (("bars", rows[0] == 0, inner), ("bars around", rows[0] != 0, solid)):
        crystals.append(bars(name, rows[1][q], rows[2][q], mat))
    crystals.append(rods("bonds", core, e[rb[e].min(1) > .003], rb, inner, melt))
    p = f["pos"]; near = (p[:, 0] < 2.5) & (np.abs(p[:, 2]) < 8)
    for name, q, live in (("near", near, True), ("front", ~near, False)):
        a, b = halves(name, {k: v[q] for k, v in f.items() if live or k not in ("face", "sw")}, solid, live); crystals.append(a); others.append(b)
    # what a ray sees when it slips between all the atoms: the haze itself
    back = bpy.data.materials.new("back"); k = G(back.node_tree)
    b = next(n for n in k.N if n.type == "BSDF_PRINCIPLED"); b.inputs["Base Color"].default_value = (0, 0, 0, 1); b.inputs["Specular IOR Level"].default_value = 0
    h = k.N.new("ShaderNodeGroup"); h.node_tree = haze; k.K.new(b.outputs[0], h.inputs[0]); camera_only(k, h.outputs[0], b, next(n for n in k.N if n.type == "OUTPUT_MATERIAL"))
    for m in (back, inner, solid):
        m.cycles.emission_sampling = "NONE"                           # nothing here is a lamp
    from fab.geo import Build
    q = Build(); x0, x1, y0, y1, z0, z1 = 1.0, 40, YEND + .4, 7.6, -2.7, 2.7
    q.quads([[[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
             [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]], back)
    q.object("back")
    slot()
    # ---- the rest of the row
    for o, side in zip(halves("row", r, solid), (crystals, others)):
        lib = bpy.data.collections.new(o.name)
        for c in list(o.users_collection):
            c.objects.unlink(o)
        lib.objects.link(o); side.append(o)
        for i in range(4):
            m = bpy.data.objects.new(f"{o.name} {i}", None); m.instance_type = "COLLECTION"; m.instance_collection = lib
            m.location = (96.0 * i, 0, 0); sc.collection.objects.link(m); side.append(m)
    cold, warm = bpy.data.collections.new("cold side"), bpy.data.collections.new("warm side")
    for c, obs in ((cold, crystals), (warm, others)):
        for o in obs:
            c.objects.link(o)
    # ---- light: a soft key that grazes the cut face from the upper left, a wide cool panel mirrored in the long polished side, a strip along the top edges
    for name, loc, to, size, color, fn, side in LAMPS:
        area(name, loc, to, size, color, fn, {"cold": cold, "warm": warm}.get(side))
    # ---- inside the crystal: a studio of soft light that only near neighbours can block
    bg = world_bg(); w = G(sc.world.node_tree)
    tc = w.N.new("ShaderNodeTexCoord"); dv = tc.outputs["Generated"]

    def lobe(d, p):
        d = np.array(d, float); d /= np.linalg.norm(d)
        return w.math("POWER", w.math("MULTIPLY_ADD", w.vec("DOT_PRODUCT", dv, tuple(d)), .5, .5, clamp=True), p)
    ahead = w.value(AHEAD, name="ahead")
    lit = w.vec("ADD", w.vec("SCALE", (1.0, .95, .89), w.math("MULTIPLY", lobe((-.55, .45, .72), 6), w.value(SOFT, name="lamp"))), w.vec("SCALE", (.045, .085, .17), .35))
    lit = w.vec("SCALE", lit, w.value(INS, name="inside"))
    lit = w.vec("ADD", lit, w.vec("SCALE", (.62, .82, 1.0), w.math("MULTIPLY", lobe((1, 0, .1), 5), ahead)))
    lp = w.N.new("ShaderNodeLightPath")
    veil, air, _ = dawn(w, dv, 400.0); far = toward(w, dv)             # the lens itself sees nothing of it, only the blue air of the first frames and the blue space behind the row
    space = w.math("MULTIPLY", w.value(SKY, name="space"), w.math("MULTIPLY_ADD", w.math("POWER", w.math("ADD", 1.0, w.math("POWER", w.math("DIVIDE", far, 11.0), 2.0)), -1.25), .36, .010))
    w.set(bg.inputs[0], w.mix(lp.outputs["Is Camera Ray"], lit, w.vec("ADD", w.vec("SCALE", air, veil), w.vec("SCALE", DEEP, space)), "VECTOR")); w.set(bg.inputs[1], 1.0)
    c = sc.cycles
    sc.cycles_curves.shape = "THICK_LINEAR"
    c.use_fast_gi = True; c.fast_gi_method = "REPLACE"; c.ao_bounces = c.ao_bounces_render = 1
    sc.world.light_settings.distance = .55; sc.world.light_settings.ao_factor = 1.0
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 3, 2, 2
    keyed(sc.render, "motion_blur_shutter", lambda t: ease(t, 44, 66, .50, .28) + ease(t, 96, 132, 0, .27))
    bake_camera(shot, 1, N, unit_m=1e-9, clip=(.03, 5000))


def grade(f):
    """Deep blacks and a clear light: the exposure opens a little once we look into the crystal."""
    return dict(look="AgX - Very High Contrast", exposure=ease(f, 46, 62, -.04, .20) + ease(f, 62, 96, 0, .10), sat=1.04, bloom=.05, vignette=ease(f, 254, 266, .14, 0.0))          # the last white is white up to the corners


META = dict(name="transistor", frames=(1, N), spp=12, mblur=True, grade=grade)
