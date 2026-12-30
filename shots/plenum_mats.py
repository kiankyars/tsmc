"""Plenum: surfaces and printed labels."""
import math
from pathlib import Path
import numpy as np
import bpy
from fab.core import WORK
from shots import plenum_move as mv
from fab.mats import pbr, emitter, srgb, as_image, _new
from shots import plenum_glow as pg

ASSETS = WORK / "assets" / "plenum"


class NT:
    """Tiny helper so node setups read like formulas."""

    def __init__(self, nt):
        self.nt, self.N, self.K = nt, nt.nodes, nt.links

    def node(self, typ, **inputs):
        n = self.N.new(typ)
        for k, v in inputs.items():
            self.put(n.inputs[k.replace("_", " ")], v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.K.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.N.new("ShaderNodeVectorMath"); n.operation = op
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs[3], scale)
        return n.outputs[1] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs[0]

    def rng(self, v, a, b, c, d, clamp=True):
        n = self.N.new("ShaderNodeMapRange"); n.clamp = clamp
        for i, q in enumerate((v, a, b, c, d)):
            self.put(n.inputs[i], q)
        return n.outputs[0]

    def mix(self, f, a, b, color=True):
        n = self.N.new("ShaderNodeMix"); n.data_type = "RGBA" if color else "FLOAT"
        ia, ib, o = (6, 7, 2) if color else (2, 3, 0)
        self.put(n.inputs[0], f); self.put(n.inputs[ia], a); self.put(n.inputs[ib], b)
        return n.outputs[o]

    def noise(self, vec, scale, detail=4, rough=.55, dist=0.0):
        n = self.N.new("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], vec); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough; n.inputs["Distortion"].default_value = dist
        return n.outputs[0]


def add_glow(m, name):
    """Light of the rooms below on this surface: see plenum_glow."""
    n = NT(m.node_tree); b = next(q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED")
    p = pg.place(n, clock=name in ("blades", "bell"))
    c, e = pg.glow(n, p, pg.FORMULAS[name](p), extra=pg.sheen(p) if name == "cowl" else None)
    n.put(b.inputs["Emission Color"], c); n.put(b.inputs["Emission Strength"], e)
    m["glow"] = name; m.cycles.emission_sampling = "NONE"
    return m


def dusty(m):
    """A little dust on whatever faces up: matt, pale, in soft drifts."""
    n = NT(m.node_tree); b = next(q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED")
    g = n.node("ShaderNodeNewGeometry"); s = n.node("ShaderNodeSeparateXYZ"); n.K.new(g.outputs["Normal"], s.inputs[0])
    P = g.outputs["Position"]
    k = n.math("MULTIPLY", n.rng(n.noise(P, 2.3, 5, .62), .42, .72, .05, 1.0), n.rng(s.outputs[2], .55, .98, .25, 1.0))
    k = n.math("MULTIPLY", k, n.rng(n.noise(P, 38, 3, .6), .3, .7, .12, .42))
    col, r, me = (b.inputs[q] for q in ("Base Color", "Roughness", "Metallic"))
    a, c = col.links[0].from_socket, r.links[0].from_socket
    n.put(col, n.mix(k, a, (.40, .385, .36, 1))); n.put(r, n.mix(k, c, .85, color=False)); n.put(me, n.math("SUBTRACT", 1.0, n.math("MULTIPLY", k, .75)))
    return m


def light_only(name, formula=None, veil=0.0, height=None):
    """A surface that is nothing but light. veil: how much of it is there at all; veils and wires thin out right before the lens.
    height: {frame: height of the lens above our filter}."""
    m = bpy.data.materials.new(name); nt = m.node_tree; nt.nodes.clear(); n = NT(nt)
    out, em = n.node("ShaderNodeOutputMaterial"), n.node("ShaderNodeEmission")
    f = formula or name
    p = pg.place(n, clock=f == "blades")
    if f == "paper":
        v = n.node("ShaderNodeValue"); v.label = "lens above the paper"
        for k, h in height.items():
            v.outputs[0].default_value = h; v.outputs[0].keyframe_insert("default_value", frame=k)
        c, e = pg.glow(n, p, pg.paper(p, pg.Sock(n, v.outputs[0])), gold=False, dark=False)
    else:
        c, e = pg.glow(n, p, pg.FORMULAS[f](p, 1.0) if veil else pg.FORMULAS[f](p))
    n.put(em.inputs[0], c); n.put(em.inputs[1], e)
    sh = em.outputs[0]
    if veil:
        ms = n.node("ShaderNodeMixShader"); tr = n.node("ShaderNodeBsdfTransparent")
        n.put(ms.inputs[0], (pg.sstep(p.d, .050, .260) * veil).s); n.K.new(tr.outputs[0], ms.inputs[1]); n.K.new(sh, ms.inputs[2]); sh = ms.outputs[0]
    n.K.new(sh, out.inputs[0])
    m["glow"] = f; m.cycles.emission_sampling = "NONE"
    return m


def fades(m, a, b):
    """Thin things vanish between a and b metres instead of shimmering."""
    n = NT(m.node_tree); out = next(q for q in m.node_tree.nodes if q.type == "OUTPUT_MATERIAL"); src = out.inputs[0].links[0].from_socket
    ms = n.node("ShaderNodeMixShader"); tr = n.node("ShaderNodeBsdfTransparent")
    n.put(ms.inputs[0], pg.sstep(pg.Sock(n, n.node("ShaderNodeCameraData").outputs["View Distance"]), b, a).s)
    n.K.new(tr.outputs[0], ms.inputs[1]); n.K.new(src, ms.inputs[2]); n.K.new(ms.outputs[0], out.inputs[0])
    return m


def sheet_metal(name, color, rough=.34, spangle=.006, tilt=.05, wave=.0012, wave_scale=2.6, metal=1.0, tone=.10, var=.05, brushed=None, rand=.05, flake=1.0):
    """Zinc-coated or stainless sheet: crystal spangle, faint oil-canning, value and gloss drift, each copy a little different."""
    m, nt, b = _new(name)
    n = NT(nt)
    col = srgb(color) if isinstance(color, str) else (*color[:3], 1.0)
    tc = n.node("ShaderNodeTexCoord"); P = tc.outputs["Object"]
    oi = n.node("ShaderNodeObjectInfo"); rnd = oi.outputs["Random"]
    off = n.vmath("ADD", P, n.vmath("SCALE", (31.7, 17.3, 9.1), scale=rnd))
    big = n.noise(off, 1.7, 4)
    f = n.math("ADD", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", big, .5), tone * 2))
    f = n.math("MULTIPLY", f, n.rng(rnd, 0, 1, 1 - rand, 1 + rand))
    r = n.math("ADD", rough, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(off, 4.1, 5), .5), var * 4))
    geo = n.node("ShaderNodeNewGeometry")
    nrm = geo.outputs["Normal"]
    if spangle:
        vo = n.N.new("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 1 / spangle; vo.inputs["Randomness"].default_value = 1
        n.K.new(off, vo.inputs["Vector"])
        cam = n.node("ShaderNodeCameraData")
        fade = n.rng(cam.outputs["View Distance"], spangle * 220, spangle * 650, 1.0, 0.0)      # below a pixel it only makes noise
        d = n.vmath("SUBTRACT", vo.outputs["Color"], (.5, .5, .5))
        nrm = n.vmath("NORMALIZE", n.vmath("ADD", nrm, n.vmath("SCALE", d, scale=n.math("MULTIPLY", fade, tilt * 2))))
        sep = n.node("ShaderNodeSeparateColor"); n.K.new(vo.outputs["Color"], sep.inputs[0])
        f = n.math("MULTIPLY", f, n.math("ADD", 1.0, n.math("MULTIPLY", n.math("MULTIPLY", n.math("SUBTRACT", sep.outputs[0], .5), .16 * flake), fade)))
        r = n.math("ADD", r, n.math("MULTIPLY", n.math("MULTIPLY", n.math("SUBTRACT", sep.outputs[1], .5), .10 * flake), fade))
    if brushed:
        st = n.vmath("MULTIPLY", off, brushed)
        r = n.math("ADD", r, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(st, 60, 3), .5), .16))
    if wave:
        bp = n.node("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = wave
        n.K.new(n.noise(off, wave_scale, 2, .4), bp.inputs["Height"]); n.K.new(nrm, bp.inputs["Normal"]); nrm = bp.outputs[0]
    n.K.new(nrm, b.inputs["Normal"])
    n.K.new(n.vmath("SCALE", col[:3], scale=f), b.inputs["Base Color"])
    n.K.new(n.math("MAXIMUM", r, .06), b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = metal
    m["clay"] = col[:3]
    return m


def painted(name, color, rough=.42, bump=.0004, tone=.05, var=.05, spec=.5, rand=.03):
    """Epoxy paint on steel: faint orange peel, soft value drift."""
    m, nt, b = _new(name)
    n = NT(nt)
    col = srgb(color) if isinstance(color, str) else (*color[:3], 1.0)
    P = n.node("ShaderNodeTexCoord").outputs["Object"]
    rnd = n.node("ShaderNodeObjectInfo").outputs["Random"]
    off = n.vmath("ADD", P, n.vmath("SCALE", (13.1, 7.7, 21.3), scale=rnd))
    a = n.noise(off, .9, 5)
    f = n.math("MULTIPLY", n.math("ADD", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", a, .5), tone * 2.5)), n.rng(rnd, 0, 1, 1 - rand, 1 + rand))
    n.K.new(n.vmath("SCALE", col[:3], scale=f), b.inputs["Base Color"])
    n.K.new(n.math("ADD", rough, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(off, 5.3, 4), .5), var * 4)), b.inputs["Roughness"])
    b.inputs["Specular IOR Level"].default_value = spec
    if bump:
        cam = n.node("ShaderNodeCameraData")
        bp = n.node("ShaderNodeBump"); bp.inputs["Distance"].default_value = bump
        n.K.new(n.rng(cam.outputs["View Distance"], 1.5, 6, 1, 0), bp.inputs["Strength"])
        n.K.new(n.noise(off, 160, 2), bp.inputs["Height"]); n.K.new(bp.outputs[0], b.inputs["Normal"])
    m["clay"] = col[:3]
    return m


# ------------------------------------------------------------------------------------------------ labels
def _font(size, kind="din"):
    from PIL import ImageFont
    f = dict(din="/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", cond="/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
             arial="/System/Library/Fonts/Supplemental/Arial.ttf", bold="/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             mono="/System/Library/Fonts/Supplemental/Andale Mono.ttf")[kind]
    return ImageFont.truetype(f, size)


def _load(p):
    im = bpy.data.images.load(str(p), check_existing=True)
    return im


def unit_ids():
    """Atlas of 16 x 32 printed unit numbers."""
    p = ASSETS / "unit_ids_v2.png"
    if not p.exists():
        from PIL import Image, ImageDraw
        ASSETS.mkdir(parents=True, exist_ok=True)
        cw, ch = 256, 96
        im = Image.new("RGB", (cw * 16, ch * 32), (232, 233, 230)); d = ImageDraw.Draw(im)
        rng = np.random.default_rng(4)
        for r in range(32):
            for c in range(16):
                x, y = c * cw, r * ch
                d.rectangle([x + 2, y + 2, x + cw - 3, y + ch - 3], outline=(60, 62, 66), width=2)
                d.text((x + cw / 2, y + 33), f"{'ABCDEFGH'[r // 4]}{r % 4 + 1}-{c + 1:02d}", font=_font(50), fill=(18, 20, 24), anchor="mm")
                bx = x + 16
                while bx < x + cw - 18:                          # bar code strip
                    w = int(rng.integers(1, 5)); d.rectangle([bx, y + 64, bx + w, y + ch - 12], fill=(18, 20, 24)); bx += w + int(rng.integers(2, 6))
        im.save(p)
    return _load(p)


def stickers():
    """One sheet with the other printed plates. Returns (image, {name: (u0, v0, u1, v1)})."""
    W, H = 1024, 1024
    R = dict(plate=(0, 0, 512, 320), warn=(512, 0, 896, 192), flow=(0, 320, 512, 448), rotor=(512, 192, 1024, 704), port=(0, 448, 512, 576),
             tag=(0, 576, 256, 704), danger=(256, 576, 512, 832), arrow=(0, 832, 512, 960), black=(960, 0, 1024, 64), lock=(0, 704, 256, 832))
    p = ASSETS / "stickers_v4.png"
    if not p.exists():
        from PIL import Image, ImageDraw
        ASSETS.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (W, H), (200, 200, 198)); d = ImageDraw.Draw(im)
        ink = (24, 26, 30)
        # rating plate
        x, y, X, Y = R["plate"]; d.rectangle([x, y, X, Y], fill=(196, 198, 200)); d.rectangle([x + 8, y + 8, X - 8, Y - 8], outline=ink, width=3)
        d.text((x + 24, y + 18), "FAN FILTER UNIT", font=_font(38), fill=ink)
        for i, (a, b) in enumerate((("MODEL", "FFU 1200-EC"), ("POWER", "1~ 230 V  50/60 Hz  155 W"), ("AIR VOLUME", "2200 m³/h at 0.45 m/s"), ("SPEED", "300-1200 rpm"), ("FILTER", "ULPA U15  t = 69 mm"), ("MASS", "38 kg"))):
            yy = y + 72 + i * 38
            d.line([x + 20, yy - 4, X - 20, yy - 4], fill=(90, 92, 96), width=1)
            d.text((x + 24, yy), a, font=_font(22, "arial"), fill=ink); d.text((x + 190, yy), b, font=_font(24, "bold"), fill=ink)
        # yellow warning
        x, y, X, Y = R["warn"]; d.rectangle([x, y, X, Y], fill=(236, 186, 20)); d.rectangle([x + 6, y + 6, X - 6, Y - 6], outline=ink, width=4)
        d.polygon([(x + 78, y + 34), (x + 134, y + 134), (x + 22, y + 134)], outline=ink, width=7)
        d.polygon([(x + 84, y + 60), (x + 66, y + 98), (x + 79, y + 98), (x + 70, y + 126), (x + 96, y + 88), (x + 82, y + 88), (x + 92, y + 60)], fill=ink)
        d.text((x + 152, y + 30), "WARNING", font=_font(46), fill=ink)
        for i, s in enumerate(("Rotating fan inside.", "Isolate power before", "opening the housing.")):
            d.text((x + 152, y + 84 + i * 28), s, font=_font(23, "arial"), fill=ink)
        # flow direction
        x, y, X, Y = R["flow"]; d.rectangle([x, y, X, Y], fill=(232, 233, 230)); d.text((x + 130, y + 36), "AIR FLOW", font=_font(60), fill=(20, 74, 140))
        d.polygon([(x + 40, y + 24), (x + 84, y + 24), (x + 84, y + 66), (x + 106, y + 66), (x + 62, y + 108), (x + 18, y + 66), (x + 40, y + 66)], fill=(20, 74, 140))
        # rotor disc
        x, y, X, Y = R["rotor"]; d.rectangle([x, y, X, Y], fill=(150, 152, 155)); c = ((x + X) // 2, (y + Y) // 2)
        d.ellipse([c[0] - 250, c[1] - 250, c[0] + 250, c[1] + 250], fill=(206, 208, 210), outline=ink, width=4)
        d.ellipse([c[0] - 90, c[1] - 90, c[0] + 90, c[1] + 90], fill=(188, 190, 193), outline=ink, width=3)
        for k in range(3):
            a = math.radians(k * 120 - 90); q = (c[0] + 168 * math.cos(a), c[1] + 168 * math.sin(a))
            d.polygon([(q[0] + 34 * math.cos(a + t), q[1] + 34 * math.sin(a + t)) for t in (math.pi / 2, -math.pi / 2, -math.pi / 2 + 1.1)], fill=(190, 30, 30))
        d.text((c[0], c[1] + 130), "230 V  1~  155 W", font=_font(30), fill=ink, anchor="mm")
        # controller face
        x, y, X, Y = R["port"]; d.rectangle([x, y, X, Y], fill=(226, 227, 225))
        d.text((x + 20, y + 14), "FFU CONTROL", font=_font(34), fill=ink)
        for i, s in enumerate(("RUN", "COM", "ALM")):
            d.ellipse([x + 290 + i * 74, y + 22, x + 312 + i * 74, y + 44], outline=ink, width=2); d.text((x + 301 + i * 74, y + 62), s, font=_font(20, "arial"), fill=ink, anchor="mm")
        d.text((x + 20, y + 62), "COM IN", font=_font(22, "arial"), fill=ink); d.text((x + 20, y + 92), "COM OUT", font=_font(22, "arial"), fill=ink)
        d.rectangle([x + 150, y + 56, x + 250, y + 116], outline=ink, width=2)
        x, y, X, Y = R["tag"]; d.rectangle([x, y, X, Y], fill=(236, 186, 20)); d.text(((x + X) // 2, (y + Y) // 2), "FP-07", font=_font(74), fill=ink, anchor="mm")
        # lock-out tag
        x, y, X, Y = R["danger"]; d.rectangle([x, y, X, Y], fill=(238, 238, 234)); d.rectangle([x, y, X, y + 84], fill=(196, 28, 28))
        d.text(((x + X) // 2, y + 42), "DO NOT START", font=_font(33), fill=(245, 245, 240), anchor="mm")
        for i, s in enumerate(("Unit off for service", "Filter change", "Date  04-12", "Bay   C3")):
            d.text((x + 18, y + 102 + i * 36), s, font=_font(24, "arial"), fill=ink)
        x, y, X, Y = R["arrow"]; d.rectangle([x, y, X, Y], fill=(24, 120, 60)); d.text((x + 28, y + 26), "PCW  SUPPLY", font=_font(60), fill=(240, 242, 238))
        d.polygon([(x + 400, y + 44), (x + 450, y + 44), (x + 450, y + 24), (x + 494, y + 64), (x + 450, y + 104), (x + 450, y + 84), (x + 400, y + 84)], fill=(240, 242, 238))
        x, y, X, Y = R["black"]; d.rectangle([x, y, X, Y], fill=(12, 12, 13))
        x, y, X, Y = R["lock"]; d.rectangle([x, y, X, Y], fill=(238, 238, 234)); d.text((x + 128, y + 34), "CATWALK", font=_font(40), fill=ink, anchor="mm"); d.text((x + 128, y + 84), "MAX 2.0 kN/m2", font=_font(30), fill=(196, 28, 28), anchor="mm")
        im.save(p)
    return _load(p), {k: (a / W, 1 - d_ / H, c / W, 1 - b / H) for k, (a, b, c, d_) in R.items()}


STENCILS = ("TR-04", "TR-05", "C3", "C4", "D3", "D4", "SWL 2.0 t", "MAU-2 SUPPLY", "PCW-S  >>>", "PCW-R  <<<", "CDA  >>>", "N2  >>>", "FIRE WATER", "4M", "E3-W", "DUCT MA-07")


def stencils():
    """White lettering on transparent, one string per row. Returns (image, {text: (u0, v0, u1, v1, aspect)})."""
    from PIL import Image, ImageDraw
    p = ASSETS / "stencils_v1.png"
    W, h = 1024, 96
    H = h * len(STENCILS)
    R = {}
    im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im); f = _font(84)
    for i, t in enumerate(STENCILS):
        x0, y0, x1, y1 = d.textbbox((12, i * h + h / 2), t, font=f, anchor="lm")
        d.text((12, i * h + h / 2), t, font=f, fill=255, anchor="lm")
        R[t] = (4 / W, 1 - (i + 1) * h / H, (x1 + 8) / W, 1 - i * h / H, (x1 + 4) / h)
    if not p.exists():
        ASSETS.mkdir(parents=True, exist_ok=True); im.save(p)
    img = _load(p); img.colorspace_settings.name = "Non-Color"
    return img, R


def stencil_mat(img, name="stencil", color=(.62, .64, .65), wear=.35):
    m, nt, b = _new(name)
    n = NT(nt)
    t = n.node("ShaderNodeTexImage"); t.image = img; t.interpolation = "Smart"
    n.K.new(n.node("ShaderNodeUVMap").outputs[0], t.inputs[0])
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = .5
    k = n.rng(n.noise(n.node("ShaderNodeTexCoord").outputs["Object"], 26, 4, .7), .30, .46, 1 - wear, 1)
    n.K.new(n.math("MULTIPLY", t.outputs[0], k), b.inputs["Alpha"])
    m["clay"] = color
    return m


def sticker_mat(img, name="stickers", rough=.42):
    m, nt, b = _new(name)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; t.interpolation = "Smart"
    nt.links.new(t.outputs[0], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = rough
    m["clay"] = (.6, .6, .55)
    return m


def id_mat(img, name="unit_id"):
    """Label quad with UV 0..1; each instance reads its own cell of the atlas from the instancer attribute `i_id`."""
    m, nt, b = _new(name)
    n = NT(nt)
    uv = n.node("ShaderNodeUVMap"); uv.uv_map = "UVMap"
    at = n.N.new("ShaderNodeAttribute"); at.attribute_type = "INSTANCER"; at.attribute_name = "i_id"
    k = n.math("ROUND", at.outputs["Fac"])
    cx, cy = n.math("MODULO", k, 16.0), n.math("FLOOR", n.math("DIVIDE", k, 16.0))
    s = n.node("ShaderNodeSeparateXYZ"); n.K.new(uv.outputs[0], s.inputs[0])
    c = n.node("ShaderNodeCombineXYZ")
    n.K.new(n.math("DIVIDE", n.math("ADD", s.outputs[0], cx), 16.0), c.inputs[0])
    n.K.new(n.math("DIVIDE", n.math("ADD", s.outputs[1], n.math("SUBTRACT", 31.0, cy)), 32.0), c.inputs[1])
    t = n.node("ShaderNodeTexImage"); t.image = img; t.interpolation = "Smart"
    n.K.new(c.outputs[0], t.inputs[0]); n.K.new(t.outputs[0], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = .4
    m["clay"] = (.7, .7, .68)
    return m


def attr_emitter(name, color, strength, attr="i_glow", camera=None):
    """Emission scaled by a per-instance number."""
    m = bpy.data.materials.new(name); nt = m.node_tree; nt.nodes.clear()
    n = NT(nt)
    out, e = n.node("ShaderNodeOutputMaterial"), n.node("ShaderNodeEmission")
    e.inputs[0].default_value = srgb(color) if isinstance(color, str) else (*color[:3], 1)
    at = n.N.new("ShaderNodeAttribute"); at.attribute_type = "INSTANCER"; at.attribute_name = attr
    s = n.math("MULTIPLY", at.outputs["Fac"], strength)
    if camera is not None:
        lp = n.node("ShaderNodeLightPath")
        s = n.mix(lp.outputs["Is Camera Ray"], s, n.math("MULTIPLY", at.outputs["Fac"], camera), color=False)
    n.K.new(s, e.inputs[1]); n.K.new(e.outputs[0], out.inputs[0])
    m["clay_emit"] = float(camera or strength) * .3
    return m


def spun_print():
    """The printed disc on the motor cap, drawn out into rings by the rotation."""
    m, nt, b = _new("hub_ring"); n = NT(nt)
    p = pg.place(n)
    r = p.r
    v = .10 + .30 * pg.sstep(r, .0405, .0385) * pg.sstep(r, .0165, .0185) + .10 * (pg.wavy(r, 900.0, 3.0) - .5)
    v = v - .16 * pg.sstep(r, .0265, .0280) * pg.sstep(r, .0325, .0305)
    red = pg.sstep(r, .0335, .0345) * pg.sstep(r, .0372, .0362) * .55
    n.put(b.inputs["Base Color"], n.mix(red.s, n.node("ShaderNodeCombineXYZ", X=v.s, Y=v.s, Z=(v * 1.02).s).outputs[0], (.24, .030, .024, 1)))
    b.inputs["Roughness"].default_value = .34
    m["clay"] = (.2, .2, .2)
    return m


def make():
    """All surfaces used in the shot."""
    M = {}
    M["cowl"] = add_glow(sheet_metal("cowl", (.60, .615, .635), rough=.36, spangle=.0042, tilt=.012, wave=.0006, wave_scale=2.6, flake=.35), "cowl")
    M["frame"] = add_glow(sheet_metal("frame", (.52, .535, .55), rough=.42, spangle=0, wave=.0004, tone=.06), "ledge")
    M["ledge"] = add_glow(sheet_metal("ledge", (.62, .635, .65), rough=.34, spangle=0, wave=0, tone=.05), "ledge")
    M["alu"] = sheet_metal("alu", (.62, .635, .65), rough=.34, spangle=0, wave=0, tone=.05)
    M["bell"] = add_glow(sheet_metal("bell", (.70, .71, .72), rough=.24, spangle=0, wave=.0003, tone=.04), "bell")
    M["wire"] = add_glow(sheet_metal("wire", (.66, .67, .68), rough=.22, spangle=0, wave=0, tone=.03, var=.02), "wire")
    M["hook"] = sheet_metal("hook", (.66, .67, .68), rough=.22, spangle=0, wave=0, tone=.03, var=.02)
    dusty(M["cowl"])
    M["zinc"] = sheet_metal("zinc", (.55, .56, .57), rough=.36, spangle=0, wave=0, tone=.08)
    M["rod"] = fades(sheet_metal("rod", (.55, .56, .57), rough=.36, spangle=0, wave=0, tone=.08), 16, 34)
    M["duct"] = sheet_metal("duct", (.56, .575, .59), rough=.33, spangle=.014, tilt=.06, wave=.0026, wave_scale=1.3, tone=.08)
    M["grating"] = sheet_metal("grating", (.21, .215, .22), rough=.55, spangle=0, wave=0, tone=.10)
    M["stainless"] = sheet_metal("stainless", (.58, .575, .56), rough=.26, spangle=0, wave=.0004, tone=.05)
    M["steel"] = painted("steel", (.29, .31, .335), rough=.44)
    M["steel2"] = painted("steel2", (.36, .38, .40), rough=.42)
    M["dim"] = painted("dim", (.080, .086, .095), rough=.50)
    M["white"] = painted("white", (.70, .71, .71), rough=.38, bump=.0002)
    M["panel"] = add_glow(painted("panel", (.60, .615, .62), rough=.45, bump=0, tone=.04), "panel")
    M["black"] = painted("black", (.022, .023, .025), rough=.46, tone=.05)
    M["rubber"] = painted("rubber", (.018, .018, .019), rough=.55, tone=.05, bump=0)
    M["grey_cable"] = painted("grey_cable", (.16, .17, .18), rough=.5, bump=0)
    M["blue_cable"] = painted("blue_cable", (.045, .12, .25), rough=.45, bump=0)
    M["red"] = painted("red", (.30, .022, .016), rough=.38)
    M["yellow"] = painted("yellow", (.62, .36, .02), rough=.42)
    M["blades"] = light_only("blades"); M["veil"] = light_only("veil", "blades", veil=.30); M["slit"] = light_only("slit")
    M["paper"] = light_only("paper", height={f: float(mv.cam(f)["loc"][2]) - mv.Z_FILTER for f in range(mv.F0 - 1, mv.F1 + 2)})
    M["seal"] = add_glow(painted("seal", (.10, .16, .22), rough=.30, bump=0), "ledge")
    M["hub"] = add_glow(painted("hub", (.060, .062, .066), rough=.40, bump=0), "hub")
    M["hub_ring"] = spun_print()
    M["concrete"] = painted("concrete", (.24, .235, .225), rough=.85, bump=.002, tone=.16)
    M["void"] = pbr("void", (.004, .004, .004), rough=1, spec=0, breakup=0, tint_var=0)
    img, M["_rect"] = stickers()
    M["sticker"] = sticker_mat(img)
    M["uid"] = id_mat(unit_ids())
    img, M["_sten"] = stencils()
    M["stencil"] = stencil_mat(img); M["ink"] = stencil_mat(img, "ink", (.03, .035, .04), .1)
    M["label_white"] = painted("label_white", (.66, .67, .66), rough=.4, bump=0); M["label_green"] = painted("label_green", (.02, .16, .06), rough=.4, bump=0)
    M["label_yellow"] = painted("label_yellow", (.62, .38, .02), rough=.4, bump=0)
    return M
