"""Materials. Real surfaces are never one flat value: every base material carries subtle breakup."""
import math
import bpy


def _new(name):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return m, nt, b


def srgb(h):
    """'#rrggbb' or (r,g,b) 0-255 -> linear rgba."""
    if isinstance(h, str):
        h = h.lstrip("#"); h = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (*[f(c / 255) for c in h], 1.0)


def pbr(name, color, rough=0.5, metal=0.0, breakup=0.08, scale=3.0, bump=0.0, bump_scale=200.0, coat=0.0, coat_rough=0.05,
        ior=1.5, emit=None, emit_strength=0.0, trans=0.0, alpha=1.0, spec=0.5, tint_var=0.03, coords="Object", film=0.0, film_ior=1.33):
    """General surface. color: hex or linear tuple. breakup varies roughness, tint_var varies value."""
    m, nt, b = _new(name)
    N, K = nt.nodes, nt.links
    col = srgb(color) if isinstance(color, str) else (*color[:3], 1.0)
    I = b.inputs
    I["Base Color"].default_value = col
    I["Roughness"].default_value, I["Metallic"].default_value, I["IOR"].default_value = rough, metal, ior
    I["Specular IOR Level"].default_value = spec
    I["Coat Weight"].default_value, I["Coat Roughness"].default_value = coat, coat_rough
    I["Transmission Weight"].default_value, I["Alpha"].default_value = trans, alpha
    if film:
        I["Thin Film Thickness"].default_value, I["Thin Film IOR"].default_value = film, film_ior
    if emit is not None:
        I["Emission Color"].default_value = srgb(emit) if isinstance(emit, str) else (*emit[:3], 1.0)
        I["Emission Strength"].default_value = emit_strength
    if breakup or tint_var or bump:
        tc = N.new("ShaderNodeTexCoord")
    if breakup or tint_var:
        nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale; nz.inputs["Detail"].default_value = 6
        nz.inputs["Roughness"].default_value = 0.6
        K.new(tc.outputs[coords], nz.inputs["Vector"])
        if breakup:
            mr = N.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.3, 0.7
            mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = max(0.0, rough - breakup), min(1.0, rough + breakup)
            K.new(nz.outputs[0], mr.inputs["Value"]); K.new(mr.outputs[0], I["Roughness"])
        if tint_var:
            hs = N.new("ShaderNodeHueSaturation"); hs.inputs["Color"].default_value = col
            mv = N.new("ShaderNodeMapRange"); mv.inputs["From Min"].default_value, mv.inputs["From Max"].default_value = 0.25, 0.75
            mv.inputs["To Min"].default_value, mv.inputs["To Max"].default_value = 1 - tint_var, 1 + tint_var
            K.new(nz.outputs[0], mv.inputs["Value"]); K.new(mv.outputs[0], hs.inputs["Value"]); K.new(hs.outputs[0], I["Base Color"])
    if bump:
        nb = N.new("ShaderNodeTexNoise"); nb.inputs["Scale"].default_value = bump_scale; nb.inputs["Detail"].default_value = 3
        bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = 0.01
        K.new(tc.outputs[coords], nb.inputs["Vector"]); K.new(nb.outputs[0], bp.inputs["Height"]); K.new(bp.outputs[0], I["Normal"])
    return m


def emitter(name, color, strength, camera_strength=None):
    """Light-emitting surface. camera_strength lets a lamp look calmer to the lens than the light it throws."""
    m = bpy.data.materials.new(name); nt = m.node_tree; N, K = nt.nodes, nt.links
    N.clear()
    out, e = N.new("ShaderNodeOutputMaterial"), N.new("ShaderNodeEmission")
    e.inputs[0].default_value = srgb(color) if isinstance(color, str) else (*color[:3], 1.0)
    e.inputs[1].default_value = strength
    if camera_strength is not None:
        lp = N.new("ShaderNodeLightPath"); mx = N.new("ShaderNodeMix"); mx.data_type = "FLOAT"
        mx.inputs[2].default_value, mx.inputs[3].default_value = strength, camera_strength
        K.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); K.new(mx.outputs[0], e.inputs[1])
    K.new(e.outputs[0], out.inputs[0])
    return m


def image_mat(name, img, rough=0.5, metal=0.0, emit=0.0, alpha=False, interp="Smart", noncolor=False, extension="REPEAT"):
    """Material from a bpy image, numpy array (h,w,3|4 in 0..1, top row first) or file path. UV mapped."""
    m, nt, b = _new(name)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = as_image(name, img, noncolor); t.interpolation = interp; t.extension = extension
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    if emit:
        nt.links.new(t.outputs[0], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = emit
    if alpha:
        nt.links.new(t.outputs[1], b.inputs["Alpha"])
    return m


def as_image(name, img, noncolor=False, float_buffer=False):
    import numpy as np
    if isinstance(img, bpy.types.Image):
        return img
    if isinstance(img, (str, bytes)) or hasattr(img, "__fspath__"):
        im = bpy.data.images.load(str(img), check_existing=True)
    else:
        a = np.asarray(img, np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, -1)
        if a.shape[-1] == 3:
            a = np.concatenate([a, np.ones((*a.shape[:2], 1), np.float32)], -1)
        im = bpy.data.images.new(name, a.shape[1], a.shape[0], alpha=True, float_buffer=float_buffer)
        im.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
        im.update()
    if noncolor:
        im.colorspace_settings.name = "Non-Color"
    return im


def haze(density, color, height=None, base=0.0, sun_dir=None, sun_color=None, sun_pow=6.0, start=0.0, materials=None, max_opacity=1.0):
    """Aerial perspective without noise: fades every material toward the air colour with distance from the lens.

    density: extinction per scene unit (0.0002 = strong haze over kilometres when the unit is metres).
    height: if given, haze thins out with altitude (scale height), measured from `base`.
    sun_dir/sun_color: air glows toward this direction. Call once, after all materials exist.
    """
    g = bpy.data.node_groups.new("Haze", "ShaderNodeTree")
    g.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketShader")
    g.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    N, K = g.nodes, g.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    cam, geo, lp = N.new("ShaderNodeCameraData"), N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeLightPath")

    def m(op, a, b=None, c=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                K.new(v, n.inputs[i])
        return n.outputs[0]
    d = m("MAXIMUM", m("SUBTRACT", cam.outputs["View Distance"], start), 0.0)
    if height:
        sp, si = N.new("ShaderNodeSeparateXYZ"), N.new("ShaderNodeSeparateXYZ")
        K.new(geo.outputs["Position"], sp.inputs[0]); K.new(geo.outputs["Incoming"], si.inputs[0])
        zp = m("SUBTRACT", sp.outputs[2], base)
        zc = m("ADD", zp, m("MULTIPLY", si.outputs[2], cam.outputs["View Distance"]))
        ep, ec = m("EXPONENT", m("DIVIDE", m("MULTIPLY", zp, -1.0), height)), m("EXPONENT", m("DIVIDE", m("MULTIPLY", zc, -1.0), height))
        dz = m("SUBTRACT", zp, zc)
        flat = m("LESS_THAN", m("ABSOLUTE", dz), 0.02 * height)
        safe = m("ADD", dz, m("MULTIPLY", flat, height))
        mean = m("DIVIDE", m("MULTIPLY", m("SUBTRACT", ec, ep), height), safe)
        mx = N.new("ShaderNodeMix"); mx.data_type = "FLOAT"
        K.new(flat, mx.inputs[0]); K.new(mean, mx.inputs[2]); K.new(ec, mx.inputs[3])
        d = m("MULTIPLY", d, mx.outputs[0])
    f = m("SUBTRACT", 1.0, m("EXPONENT", m("MULTIPLY", d, -density)))
    f = m("MULTIPLY", m("MULTIPLY", f, max_opacity), lp.outputs["Is Camera Ray"])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = srgb(color) if isinstance(color, str) else (*color[:3], 1.0)
    if sun_dir is not None:
        dot = N.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
        ln = math.sqrt(sum(v * v for v in sun_dir)); dot.inputs[1].default_value = [-v / ln for v in sun_dir]
        K.new(geo.outputs["Incoming"], dot.inputs[0])
        t = m("POWER", m("MAXIMUM", dot.outputs["Value"], 0.0), sun_pow)
        mc = N.new("ShaderNodeMix"); mc.data_type = "RGBA"
        mc.inputs[6].default_value = em.inputs[0].default_value
        mc.inputs[7].default_value = srgb(sun_color) if isinstance(sun_color, str) else (*sun_color[:3], 1.0)
        K.new(t, mc.inputs[0]); K.new(mc.outputs[2], em.inputs[0])
    ms = N.new("ShaderNodeMixShader")
    K.new(f, ms.inputs[0]); K.new(gi.outputs[0], ms.inputs[1]); K.new(em.outputs[0], ms.inputs[2]); K.new(ms.outputs[0], go.inputs[0])
    for mat in (materials or bpy.data.materials):
        nt = mat.node_tree
        if nt is None:
            continue
        for out in [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]:
            src = out.inputs["Surface"]
            if not src.is_linked or src.links[0].from_node.type == "GROUP" and src.links[0].from_node.node_tree.name.startswith("Haze"):
                continue
            h = nt.nodes.new("ShaderNodeGroup"); h.node_tree = g
            nt.links.new(src.links[0].from_socket, h.inputs[0]); nt.links.new(h.outputs[0], src)
    return g
