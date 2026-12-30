"""Shot 'optics', reticle: the patterned mirror under its moving stage, linear motors, girders."""
import math
from pathlib import Path
import bpy
import numpy as np

from fab.geo import rrect
from . import optics_x_plan as pl
from .optics_x_kit import Kit, Nodes, basis, circle, rgba, rotx, rotz, slot, unit
from .optics_x_plan import P, RET_X, V

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work/assets/optics"
SLIT_R, SLIT_X = 140.0, 95.0                                    # radius of the light arc, where it stands in the world
X = np.array([1.0, 0, 0]); Y = np.array([0, 1.0, 0])


def _png(name):
    p = OUT / name
    if not p.exists():
        from . import optics_x_maskmap; optics_x_maskmap.main()
    im = bpy.data.images.load(str(p), check_existing=True); im.colorspace_settings.name = "Non-Color"; return im


def rainbow(qmax=6.0, n=1024):
    """Colour of all diffraction orders of a grating against q = pitch * |sin a + sin b| in micrometres, white lamp = 1."""
    lam = np.arange(390.0, 721.0, 3.0); g = lambda m, s1, s2: np.exp(-.5 * ((lam - m) * np.where(lam < m, s1, s2)) ** 2)
    xyz = np.stack([.362 * g(442, .0624, .0374) + 1.056 * g(599.8, .0264, .0323) - .065 * g(501.1, .049, .0382), .821 * g(568.8, .0213, .0247) + .286 * g(530.9, .0613, .0322), 1.217 * g(437, .0845, .0278) + .681 * g(459, .0385, .0725)])
    rgb = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]) @ xyz; rgb /= rgb.sum(1, keepdims=True)
    q = (np.arange(n) + .5) / n * qmax * 1000; out = np.zeros((n, 3))
    for m in range(1, 9):
        w = np.exp(-.5 * ((q[:, None] / m - lam) / 26.0) ** 2) / m ** .6; out += w @ rgb.T
    out /= np.percentile(out.max(1), 95); y = out @ [.2126, .7152, .0722]
    out = np.maximum(y[:, None] + (out - y[:, None]) * .78, 0)                                    # muted, like the real plates
    im = bpy.data.images.new("rainbow", n, 1, float_buffer=True); im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.c_[out, np.ones(n)].astype(np.float32).ravel()); im.pack(); return im


def plate_material(slit=4.2, sheen=.30, mirror=.09):
    m = bpy.data.materials.new("reticle"); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, g, e, ad = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeBsdfAnisotropic"), x.new("ShaderNodeEmission"), x.new("ShaderNodeAddShader")
    geo = x.new("ShaderNodeNewGeometry"); px, py, _ = x.xyz(geo.outputs["Position"])
    uv = x.v("ADD", x.v("SCALE", x.new("ShaderNodeUVMap").outputs[0], scale=1 / 152), (.5, .5, 0))
    ta = x.new("ShaderNodeTexImage", image=_png("reticle_a.png"), extension="EXTEND"); tb = x.new("ShaderNodeTexImage", image=_png("reticle_b.png"), extension="EXTEND", interpolation="Closest")
    x.K.new(uv, ta.inputs[0]); x.K.new(uv, tb.inputs[0]); vis, euv, amp = x.xyz(ta.outputs[0]); cx, cy, share = x.xyz(tb.outputs[0])
    x.K.new(x.v("SCALE", (.94, .98, 1.06), scale=x.m("MULTIPLY", vis, mirror)), g.inputs["Color"]); g.inputs["Roughness"].default_value = 0
    # the light arc stands still in the world while the pattern slides through it
    rr = x.m("SQRT", x.m("ADD", x.m("POWER", x.m("ADD", px, SLIT_R - SLIT_X), 2.0), x.m("MULTIPLY", py, py)))
    q = x.m("DIVIDE", x.m("ABSOLUTE", x.m("SUBTRACT", rr, SLIT_R)), 3.9); s = x.m("EXPONENT", x.m("MULTIPLY", x.m("POWER", q, 2.6), -1.0))          # soft across, the last tenth fades at both ends
    s = x.m("MULTIPLY", s, x.ramp(x.m("ABSOLUTE", py), 39, 53, 1, 0, True))
    halo = x.m("EXPONENT", x.m("MULTIPLY", x.m("ABSOLUTE", x.m("SUBTRACT", rr, SLIT_R)), -.09)); halo = x.m("MULTIPLY", halo, x.ramp(x.m("ABSOLUTE", py), 30, 74, 1, 0, True))
    arc = x.v("ADD", x.v("SCALE", (.90, .82, 1.0), scale=x.m("MULTIPLY", s, x.m("MULTIPLY", x.m("ADD", x.m("MULTIPLY", euv, .62), .36), slit))), x.v("SCALE", (.58, .42, 1.0), scale=x.m("MULTIPLY", halo, x.m("MULTIPLY", x.m("ADD", euv, .06), slit * .035))))
    # sheen: two far lamps, two crossed gratings per block
    tab = rainbow(); view = geo.outputs["Incoming"]; total = arc
    for lamp, col, wide in (((-700.0, 420.0, 700.0), (.95, .97, 1.0), .62), ((900.0, -260.0, 640.0), (1.0, .96, .98), .55)):
        s1, s2, _ = x.xyz(x.v("ADD", view, x.v("NORMALIZE", x.v("SUBTRACT", lamp, geo.outputs["Position"]))))
        for a, b, code, sh in ((s1, s2, cx, share), (s2, s1, cy, x.m("SUBTRACT", 1.0, share))):
            d = x.m("MULTIPLY", x.m("POWER", 40.0, code), .30 * 1.15)                           # pitch in micrometres
            t = x.new("ShaderNodeTexImage", image=tab, extension="EXTEND"); x.K.new(x.comb(x.m("DIVIDE", x.m("MULTIPLY", d, x.m("ABSOLUTE", a)), 6.0), .5), t.inputs[0])
            q = x.m("DIVIDE", b, wide); k = x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", x.m("MULTIPLY", q, q), -1.0)), x.m("MULTIPLY", x.m("MULTIPLY", amp, sh), sheen))
            total = x.v("ADD", total, x.v("SCALE", x.v("MULTIPLY", t.outputs[0], col), scale=k))
    x.K.new(total, e.inputs[0]); e.inputs[1].default_value = 1.0
    x.K.new(g.outputs[0], ad.inputs[0]); x.K.new(e.outputs[0], ad.inputs[1]); x.K.new(ad.outputs[0], out.inputs[0]); return m


def stage(M):
    """Everything that travels with the plate. Local z points down, the pattern lies at z = 0, x follows the scan."""
    k = Kit(); m = plate_material()
    with k.at((0, 0, 0), rotx(math.pi)):
        with k.at((0, 0, -6.35)):
            k.plate(rrect(152, 152, 1.5, 4), 6.35, m, c=.45, wall=M["glass"])
        k.rbox(149, 149, -26, -6.5, M["ceramic"], 3, .5)
        # chuck frame: dark ceramic with a stepped window
        with k.at((0, 0, -34)):
            k.plate(rrect(316, 306, 9, 6), 30, M["ceramic"], [rrect(166, 166, 5, 5)], 1.6)
        with k.at((0, 0, -30)):
            k.plate(rrect(190, 190, 7, 5), 27.2, M["ceramic2"], [rrect(161, 161, 4, 5)], .8)
        for s in (-1, 1):
            for y in (0,):                                                              # image sensors with their little windows
                with k.at((s * 116, y, -4)):
                    k.rbox(26, 44, 0, 3.2, M["alu"], 2, .5); k.rbox(14, 26, 3.2, 4.0, M["glass"], 1, .3); k.put("m3", [[0, -17.5, 3.2], [0, 17.5, 3.2]], scale=.8)
                    for i in range(7):
                        k.quads([[[-4.5, -9 + i * 3, 4.05], [4.5, -9 + i * 3, 4.05], [4.5, -7.8 + i * 3, 4.05], [-4.5, -7.8 + i * 3, 4.05]]], M["chrome"])
            k.put("m5", [[s * 144, y, -4] for y in (-134, -92, -46, 46, 92, 134)]); k.put("m5", [[x, s * 140, -4] for x in (-96, -48, 48, 96)])
        k.text("+X", 9, M["inkw"], (104, 118, -3.95), -math.pi / 2); k.text("CHUCK 2", 6.5, M["inkw"], (-112, -116, -3.95), 0)
        # carriage: milled aluminium, pocketed
        t0 = -112
        holes = [rrect(322, 312, 10, 5)]
        pk = [(sx * 193, y, 38, 62) for sx in (-1, 1) for y in (-150, -75, 0, 75, 150)]
        with k.at((0, 0, t0)):
            k.plate(rrect(452, 414, 14, 6), 100, M["milled"], holes, 1.8)
        for x, y, w, h in pk:
            with k.at((x, y, -12)):
                k.plate(rrect(w + 10, h + 8, 5, 5), 3.5, M["milled2"], [rrect(w, h - 6, 4, 5)], .7)
                k.put("m3", [[a * (w / 2 + 2.6), b * (h / 2 + .4), 3.5] for a in (-1, 1) for b in (-1, 1)], scale=.8)
        for s in (-1, 1):                                                               # long polished measuring bars
            with k.at((0, s * 181, -12)):
                k.rbox(418, 26, 0, 24, M["bar"], 1.2, .8)
                for x in (-170, 0, 170):
                    with k.at((x, s * 17, 0)):
                        k.rbox(26, 13, 0, 19, M["milled"], 2, .6); k.put("m5", [[0, 0, 19]], scale=.9)
            for sx in (-1, 1):                                                          # encoder heads at the corners
                with k.at((sx * 212, s * 206, -12), rotz(0 if sx > 0 else math.pi)):
                    k.rbox(46, 34, 0, 20, M["anod"], 3, .8); k.rbox(20, 20, 20, 22, M["glass"], 1.5, .4); k.put("m3", [[-18, -12, 20], [18, -12, 20], [-18, 12, 20], [18, 12, 20]])
                    k.put("plug", [[23, 0, 10]], n=(1, 0, 0), scale=.75)
                    k.cable([[40, 0, 10], [56, 2, 8], [66, 10, -10], [70, 20, -50]], 2.6, M["cab_black"], 8)
            # motor: row of copper windings on a cooled carrier
            with k.at((0, s * 262, -40)):
                k.rbox(440, 112, 0, 16, M["anod"], 5, 1.0); k.put("coil", [[-187 + i * 62.3, 0, 20] for i in range(7)])
                k.put("m5k", [[x, y, 16] for x in np.linspace(-210, 210, 8) for y in (-51, 51)])
            k.pipe([[-250, s * 212, -46], [226, s * 212, -46], [226, s * 212, -90]], 3.2, M["steel"], every=110, up=(0, 0, 1))
            k.pipe([[-250, s * 312, -46], [232, s * 312, -46], [232, s * 312, -90]], 3.2, M["steel"], every=110, up=(0, 0, 1), joints=(0,))
        # flat cable slab trailing behind
        for i in range(9):
            q = np.linspace(0, 1, 26); th = q * math.pi; R = 70 + i * 3.4
            c = np.stack([-226 - 120 * np.sin(th) * .5 - R * np.sin(th), np.zeros_like(q), -40 - R + R * np.cos(th)], 1)
            c = np.r_[[[-200, 0, -40]], c, [[-60, 0, -40 - 2 * R]]]; w = 70
            t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nn = np.cross(t, Y)
            ring = np.stack([c + Y * a * w + nn * b * .8 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
            k.loft(ring[::-1], M["cab_white"] if i % 4 == 2 else M["cab_black"], 30)
        # upper block with ribs, only half seen
        k.rbox(520, 380, -190, -112, M["alu"], 12, 2)
    return k


def rails(M):
    """The fixed part: motor magnets on their yokes, two long girders, cross beams, lines and looms."""
    k = Kit(); z0 = P["RET"][2]
    with k.at((0, 0, z0), rotx(math.pi)):
        for s in (-1, 1):
            with k.at((-190, s * 262, -88)):
                k.box(-820, 820, -48, 48, -22, 0, M["alu"], 1.2); n = 80
                k.put("magnet", [[-810 + i * 20.4, 0, 0] for i in range(n)], scale=1.0)
                k.put("m5", [[-800 + i * 81.6, y, 0] for i in range(20) for y in (-42.5, 42.5)], scale=.9)
            with k.at((-190, s * 366, -170)):                                            # girder: box section with a pocketed under side
                k.box(-820, 820, -40, 40, 0, 140, M["milled"], 2.5)
                L = 1640; c = [slot(120, 17, 10, (-820 + 82 + i * 164, 0)) for i in range(10)]
                with k.at((0, 0, 140)):
                    k.plate(np.array([[-818, -38], [818, -38], [818, 38], [-818, 38]], float), 9, M["milled3"], c, 1.0)
                k.put("m8", [[-820 + i * 164, 0, 149] for i in range(1, 10)])
                k.put("m5", [[-820 + 41 + i * 82, y, 149] for i in range(20) for y in (-30, 30)])
        for x in (-900, -560, 470):
            with k.at((x, 0, -196)):
                k.box(-34, 34, -330, 330, 0, 84, M["milled2"], 2.5)
                with k.at((0, 0, 84)):                                                  # pocketed under side with a row of bolts
                    k.plate(np.array([[-34, -330], [34, -330], [34, 330], [-34, 330]], float), 8, M["milled3"], [slot(96, 15, 9, (0, y), math.pi / 2) for y in np.linspace(-248, 248, 5)], 1.0)
                k.put("m8", [[0, y, 92] for y in np.linspace(-310, 310, 6)]); k.put("m5", [[x_, y, 92] for x_ in (-26, 26) for y in np.linspace(-300, 300, 13)])
        for i, y in enumerate((-196, -178, 184, 202)):
            k.pipe([[-990, y, -96], [-300, y, -96], [-270, y, -150]], 4, M["steel"], every=120, up=(0, 0, 1), joints=(0,) if i % 2 else ())
        t = np.linspace(-980, 300, 34); g = np.random.default_rng(6)
        k.loom(np.c_[t, 226 + 3 * np.sin(t / 60), np.full(34, -128)], 9, 1.7, [M["cab_white"], M["cab_orange"], M["cab_white"], M["cab_black"]], 22, 9, (range(3, 32, 4), M["ptfe"]))
        k.loom(np.c_[t, -226 + 3 * np.sin(t / 70), np.full(34, -128)], 8, 1.7, [M["cab_white"], M["cab_orange"], M["cab_black"]], 18, 10, (range(2, 32, 4), M["ptfe"]))
        k.box(-1050, 1200, -430, 430, -330, -318, M["dark"], 1)
        with k.at((-1008, 0, 0), basis((1, 0, 0), (0, 0, -1))):                          # bulkhead where rails, lines and looms arrive
            k.plate(np.array([[-430, -118], [430, -118], [430, 330], [-430, 330]], float), 16, M["milled2"], [circle(34, 40, (x_, 250)) for x_ in (-190, -95, 0, 95, 190)] + [slot(150, 20, 10, (x_, 20)) for x_ in (-90, 90)], 1.6)
            k.put("m5", [[x_, y, 16] for x_ in np.linspace(-410, 410, 15) for y in (-104, 316)])
    return k
