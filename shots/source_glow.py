"""Glowing gas without noise: the light a ray gathers through a round cloud is looked up in a table, not sampled.

A cloud is a sphere object. Its shader works out how close the ray passes to the centre (b) and where along the ray that happens as
seen from the ray's start (t0), both in units of the cloud radius. A picture indexed by (b, t0) holds the exact line integral of any
radial profile, so it also works with the lens inside the cloud and in mirror reflections.
"""
import math
import numpy as np
import bpy


def table(profile, nu=384, nv=192, ns=1200):
    """profile(r) -> (..., 3) emission per unit length, r in 0..1. -> float image (nv, nu, 3), v ascending."""
    u = (np.arange(nu) + .5) / nu
    s = np.linspace(-1, 1, ns)
    r = np.sqrt(u[:, None] ** 2 + s[None] ** 2)
    rho = np.where(r[..., None] < 1, profile(np.minimum(r, 1.0)), 0.0)
    ds = s[1] - s[0]
    seg = (rho[:, 1:] + rho[:, :-1]) / 2 * ds
    cum = np.concatenate([np.cumsum(seg[:, ::-1], 1)[:, ::-1], np.zeros((nu, 1, 3))], 1)       # integral from s to +1
    t0 = 2 * (np.arange(nv) + .5) / nv - 1
    k = (-t0 + 1) / 2 * (ns - 1); i = np.clip(k.astype(int), 0, ns - 2); f = (k - i)[None, :, None]
    out = cum[:, i] * (1 - f) + cum[:, i + 1] * f
    return out.transpose(1, 0, 2).astype(np.float32)


def gaussians(parts):
    """parts: (width, amount, colour). The projected centre brightness of each part equals `amount`."""
    def p(r):
        o = 0
        for w, a, c in parts:
            o = o + (a / (w * math.sqrt(math.pi)) * np.exp(-(r / w) ** 2))[..., None] * np.asarray(c, float)
        edge = np.clip((1 - r) / .25, 0, 1); edge = edge * edge * (3 - 2 * edge)
        return o * edge[..., None]
    return p


def shell(r0=.72, w_out=.011, w_in=.022, w_trail=.10, rim=(1.0, .17, .49), trail=(.50, .16, 1.0), trail_amt=.36, fill=(.36, .16, 1.0), fill_amt=.03, halo=.14, w_halo=.07, c_halo=(.55, .18, 1.0)):
    """Limb-brightened shell: a thin magenta front, a violet trail inside it, a thin filling, and a faint haze that runs ahead of the front."""
    def p(r):
        out = np.exp(-((r - r0) / w_out) ** 2)
        g = np.where(r > r0, out, np.exp(-((r0 - r) / w_in) ** 2))
        t = np.where(r > r0, out, np.exp(-((r0 - r) / w_trail) ** 2)) * trail_amt
        f = fill_amt * np.clip((r0 + .02 - r) / .12, 0, 1)
        h = np.where(r > r0, halo * np.exp(-(r - r0) / w_halo), halo * np.exp(-((r0 - r) / w_in) ** 2))
        o = g[..., None] * np.asarray(rim, float) + t[..., None] * np.asarray(trail, float) + f[..., None] * np.asarray(fill, float) + h[..., None] * np.asarray(c_halo, float)
        return o * np.clip((1 - r) / .12, 0, 1)[..., None]
    return p


BALL = dict(wobble=.22, wobble_scale=.9, mottle=.12, mottle_scale=1.5, r0=.62)                   # uneven outline, uneven brightness: only just enough to be alive


def ball():
    """Lit hydrogen around a small plasma, as it really looks: blue-violet inside, pink outside, a gently brighter edge at most, no threads, and a soft end."""
    def p(r):
        a = .95 * np.exp(-(r / .20) ** 2)[..., None] * np.array((.46, .46, 1.0)) + .60 * np.exp(-(r / .38) ** 2)[..., None] * np.array((.52, .28, 1.0))
        a = a + .19 * np.exp(-((r - .56) / .20) ** 2)[..., None] * np.array((1.0, .30, .60)) + .10 * np.exp(-(r / .62) ** 4)[..., None] * np.array((.95, .32, .74))
        e = np.clip((1 - r) / .45, 0, 1); return a * (e * e * (3 - 2 * e))[..., None]
    return p


def float_image(name, a):
    """a: (h, w, 3) linear floats, bottom row first."""
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"                  # must come before the pixels, setting it later clears them
    im.pixels.foreach_set(np.concatenate([a, np.ones((h, w, 1), np.float32)], -1).astype(np.float32).ravel())
    im.update(); im.pack()
    return im


class Cloud:
    """One glowing ball of gas. Key centre, radius, strength and colour per frame.

    mirror: how strongly it shows in mirrors (0 = seen by the lens only), camera=False: seen in mirrors only, far_mirror: only in mirrors more than 100 mm away.
    wobble: uneven outline, folds: finer folds on top of it. mottle, veil: uneven brightness and soft bright creases, computed where the ray enters
    and leaves the shell r0, so front and back move against each other. rays: streaks that point away from the centre.
    Everything is computed in the space of the sphere object: its growth during the open shutter then cancels the flight of the camera, as it should."""

    def __init__(self, name, profile, wobble=0.0, wobble_scale=1.4, seed=0.0, mirror=1.0, far_mirror=False, mottle=0.0, mottle_scale=2.2, r0=.8, folds=0.0, folds_scale=3.6, veil=0.0, rays=0.0, rays_scale=5.0, camera=True):
        lut = table(profile)
        self.peak = float(lut[-1].max())
        lut = lut / self.peak
        img = float_image(name + "_lut", lut)
        m = bpy.data.materials.new(name); nt = m.node_tree; N, K = nt.nodes, nt.links
        N.clear()

        def val(v, label):
            n = N.new("ShaderNodeValue"); n.outputs[0].default_value = v; n.label = label; return n.outputs[0]

        def ma(op, a, b=None, c=None):
            n = N.new("ShaderNodeMath"); n.operation = op
            for i, v in enumerate((a, b, c)):
                if v is None: continue
                if isinstance(v, (int, float)): n.inputs[i].default_value = v
                else: K.new(v, n.inputs[i])
            return n.outputs[0]

        def vm(op, a, b=None, out=0, scale=None):
            n = N.new("ShaderNodeVectorMath"); n.operation = op
            for i, v in enumerate((a, b)):
                if v is None: continue
                if isinstance(v, (tuple, list)): n.inputs[i].default_value = v
                else: K.new(v, n.inputs[i])
            if scale is not None:
                (K.new(scale, n.inputs["Scale"]) if not isinstance(scale, (int, float)) else setattr(n.inputs["Scale"], "default_value", scale))
            return n.outputs[out]

        def noise(p, scale, detail, off, dist=0.0):
            n = N.new("ShaderNodeTexNoise"); n.noise_dimensions = "4D"; n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Distortion"].default_value = dist
            K.new(vm("ADD", p, off), n.inputs["Vector"]); K.new(self.W, n.inputs["W"])
            return n.outputs[0]
        geo, lp = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeLightPath")
        self.R, self.S, self.W = val(1.0, "radius"), val(0.0, "strength"), val(seed, "boil")
        self.seed = seed; self.info = dict(wobble=wobble, wobble_scale=wobble_scale, mirror=mirror, far_mirror=far_mirror, mottle=mottle, mottle_scale=mottle_scale, r0=r0, seed=seed, camera=camera)
        inv = ma("DIVIDE", 1.0, self.R)
        p = N.new("ShaderNodeTexCoord").outputs["Object"]
        I = geo.outputs["Incoming"]
        th = ma("MULTIPLY", vm("DOT_PRODUCT", p, I, out=1), -1.0)                 # exit point past the closest approach
        pc = vm("ADD", p, vm("SCALE", I, scale=th))                               # closest approach, d = -I
        b0 = b = vm("LENGTH", pc, out=1)
        if wobble:
            k = ma("MULTIPLY", ma("SUBTRACT", noise(pc, wobble_scale, 1.5, (seed, seed * .7, seed * 1.3)), .5), wobble)
            if folds: k = ma("ADD", k, ma("MULTIPLY", ma("SUBTRACT", noise(pc, folds_scale, 2, (seed * .4, -seed, seed * 2.3)), .5), folds))
            b = ma("MULTIPLY", b, ma("ADD", 1.0, k))
        t0 = ma("SUBTRACT", ma("MULTIPLY", lp.outputs["Ray Length"], inv), th)
        uv = N.new("ShaderNodeCombineXYZ")
        K.new(b, uv.inputs[0]); K.new(ma("MULTIPLY_ADD", t0, .5, .5), uv.inputs[1])
        tx = N.new("ShaderNodeTexImage"); tx.image = img; tx.interpolation = "Cubic"; tx.extension = "EXTEND"
        K.new(uv.outputs[0], tx.inputs["Vector"])
        mir = ma("MULTIPLY", lp.outputs["Is Singular Ray"], mirror)
        if far_mirror: mir = ma("MULTIPLY", mir, ma("GREATER_THAN", lp.outputs["Ray Length"], 100.0))
        vis = ma("MAXIMUM", lp.outputs["Is Camera Ray"], mir) if camera else mir            # in the shader too: with motion blur Cycles forgets an object's visibility when it jumps between distant frames
        s = ma("MULTIPLY", ma("MULTIPLY", self.S, vis), geo.outputs["Backfacing"])
        if mottle:
            h = ma("SQRT", ma("MAXIMUM", ma("SUBTRACT", r0 * r0, ma("MULTIPLY", b, b)), 0.0))
            off = (seed + 9, seed * .3, -seed)
            ends = [vm(op, pc, vm("SCALE", I, scale=h)) for op in ("ADD", "SUBTRACT")]
            n1, n2 = (noise(q, mottle_scale, 3, off) for q in ends)
            s = ma("MULTIPLY", s, ma("MAXIMUM", ma("ADD", 1.0, ma("MULTIPLY", ma("SUBTRACT", ma("ADD", n1, n2), 1.0), 2 * mottle)), 0.0))
            if veil:
                cr = []
                for q, n in zip(ends, (n1, n2)):
                    c = ma("DIVIDE", ma("SUBTRACT", noise(q, 2.6, 3, (-seed, seed + 5, seed * .6), .7), .5), .055)
                    w = N.new("ShaderNodeMapRange"); w.interpolation_type = "SMOOTHSTEP"; K.new(n, w.inputs["Value"]); w.inputs["From Min"].default_value, w.inputs["From Max"].default_value = .42, .62
                    cr.append(ma("MULTIPLY", ma("EXPONENT", ma("MULTIPLY", ma("MULTIPLY", c, c), -1.0)), w.outputs["Result"]))
                s = ma("MULTIPLY", s, ma("ADD", 1.0 - .3 * veil, ma("MULTIPLY", ma("ADD", *cr), veil)))
        if rays:
            n = ma("SUBTRACT", noise(vm("NORMALIZE", pc), rays_scale, 3, (seed, -seed * .5, seed * 1.9)), .5)
            fade = ma("MULTIPLY", ma("MINIMUM", ma("DIVIDE", b0, .25), 1.0), ma("SUBTRACT", 1.0, ma("POWER", ma("MINIMUM", ma("DIVIDE", b0, r0), 1.0), 4.0)))
            s = ma("MULTIPLY", s, ma("MAXIMUM", ma("ADD", 1.0, ma("MULTIPLY", ma("MULTIPLY", n, fade), 2 * rays)), 0.0))
        tint = N.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs[0].default_value = 1.0
        K.new(tx.outputs[0], tint.inputs[6]); tint.inputs[7].default_value = (1, 1, 1, 1); self.T = tint.inputs[7]; tint.label = "tint"
        e, tr, ad, out = N.new("ShaderNodeEmission"), N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeAddShader"), N.new("ShaderNodeOutputMaterial")
        K.new(tint.outputs[2], e.inputs[0]); K.new(s, e.inputs[1])
        K.new(e.outputs[0], ad.inputs[0]); K.new(tr.outputs[0], ad.inputs[1]); K.new(ad.outputs[0], out.inputs[0])
        m.cycles.emission_sampling = "NONE"
        self.mat = m
        self.ob = _ball(name, m)
        self.ob["cloud"] = 1
        for k in ("visible_diffuse", "visible_shadow", "visible_transmission", "visible_volume_scatter"):
            setattr(self.ob, k, False)
        if mirror <= 0: self.ob.visible_glossy = False
        if not camera: self.ob.visible_camera = False
        CLOUDS.append(self)

    def key(self, f, radius, strength, centre=(0, 0, 0), tint=None, boil=None):
        on = strength > 1e-6
        self.ob.hide_render = not on; self.ob.keyframe_insert("hide_render", frame=f)
        self.ob.location = centre; self.ob.scale = (radius,) * 3
        self.ob.keyframe_insert("location", frame=f); self.ob.keyframe_insert("scale", frame=f)
        self.R.default_value = radius; self.R.keyframe_insert("default_value", frame=f)
        self.S.default_value = max(strength, 0.0); self.S.keyframe_insert("default_value", frame=f)
        if tint is not None:
            self.T.default_value = (*tint, 1.0); self.T.keyframe_insert("default_value", frame=f)
        if boil is not None:
            self.W.default_value = self.seed + boil; self.W.keyframe_insert("default_value", frame=f)


CLOUDS = []


def _ball(name, mat, n=48):
    th = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False); ph = np.linspace(0, math.pi, n + 1)
    V = np.stack([np.sin(ph)[:, None] * np.cos(th), np.sin(ph)[:, None] * np.sin(th), np.repeat(np.cos(ph)[:, None], 2 * n, 1)], -1).reshape(-1, 3) * 1.004
    a = (np.arange(n)[:, None] * 2 * n + np.arange(2 * n)[None]); b = np.arange(n)[:, None] * 2 * n + (np.arange(2 * n)[None] + 1) % (2 * n)
    F = np.stack([a, a + 2 * n, b + 2 * n, b], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist()); me.materials.append(mat); me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob
