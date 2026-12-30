"""Shot 'optics', illuminator: the dish of field facets and the sequin disc of pupil facets."""
import math
import bpy
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from fab.geo import instances, rrect
from . import optics_x_plan as pl
from .optics_x_kit import Kit, Nodes, basis, circle, rgba, rotx, rotz, slot, unit
from .optics_x_plan import P, V, normal


# ------------------------------------------------------------------ mirrors that carry an image of the light
def star_mirror(name, source, refl=(.46, .46, .50), reach=(95.0, 26.0), across=(9.0, .85), core=.62, power=15.0, halo=(.7, .9), wide=(.018, 6.0), full=0.0, shuffle=0.0, flash=(), others=1.0):
    """A sharp dark mirror with one small clean picture of the light source in it. Where the picture stands follows from the true mirror direction (lens, tilt of
    the piece, source), so it slides over the mirror when either moves. It is emission, hence free of noise. UV = (across, along) in millimetres.
    others: how much of it the other mirrors and surfaces get to see."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, g, e, ad = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeBsdfAnisotropic"), x.new("ShaderNodeEmission"), x.new("ShaderNodeAddShader")
    g.inputs["Color"].default_value = rgba(refl); g.inputs["Roughness"].default_value = 0
    geo = x.new("ShaderNodeNewGeometry"); R = x.v("REFLECT", x.v("SCALE", geo.outputs["Incoming"], scale=-1.0), geo.outputs["Normal"])
    D = x.v("SUBTRACT", R, x.v("NORMALIZE", x.v("SUBTRACT", tuple(source), geo.outputs["Position"])))

    def axis(v):
        t = x.new("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD"); t.inputs[0].default_value = v; return x.v("DOT_PRODUCT", D, t.outputs[0])
    u, v, _ = x.xyz(x.new("ShaderNodeUVMap").outputs[0]); rnd = x.new("ShaderNodeObjectInfo").outputs["Random"]; da, db = axis((1.0, 0, 0)), axis((0, 1.0, 0))
    r2 = x.m("FRACT", x.m("MULTIPLY", rnd, 37.7)); r3 = x.m("FRACT", x.m("MULTIPLY", rnd, 91.3))
    v0 = x.m("MULTIPLY", x.m("TANH", x.m("ADD", x.m("MULTIPLY", db, reach[0] / reach[1]), x.m("MULTIPLY", x.m("SUBTRACT", r2, .5), shuffle))), reach[1])
    u0 = x.m("MULTIPLY", x.m("SINE", x.m("ADD", x.m("MULTIPLY", da, across[0]), x.m("MULTIPLY", rnd, 40.0 if shuffle else 0.0))), across[1])
    a, b = x.m("SUBTRACT", u, u0), x.m("SUBTRACT", v, v0); d = x.m("SQRT", x.m("ADD", x.m("MULTIPLY", a, a), x.m("MULTIPLY", b, b)))
    k = x.m("ADD", .55, x.m("MULTIPLY", r3, .75)); c = x.m("MULTIPLY", k, core)
    sun = x.m("MULTIPLY", x.ramp(d, x.m("MULTIPLY", c, .78), x.m("MULTIPLY", c, 1.22), 1, 0, True), power)
    corona = x.m("MULTIPLY", x.m("EXPONENT", x.m("DIVIDE", d, -halo[1])), halo[0]); q = x.m("DIVIDE", b, wide[1]); soft = x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", x.m("MULTIPLY", q, q), -1.0)), wide[0])
    tot = x.v("ADD", x.v("SCALE", (.90, .84, 1.0), scale=sun), x.v("ADD", x.v("SCALE", (.46, .26, 1.0), scale=corona), x.v("SCALE", (.62, .50, 1.0), scale=soft)))
    if full:                                                                                # a few pieces look straight into the source: light runs along them and dies away toward the tips
        w = x.m("DIVIDE", b, 11.0); lit = x.m("MULTIPLY", x.m("GREATER_THAN", rnd, 1 - full), x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", x.m("MULTIPLY", w, w), -1.0)), 1.5))
        tot = x.v("ADD", tot, x.v("SCALE", (.86, .80, 1.0), scale=lit))
    if flash:
        t = x.new("ShaderNodeValue")
        for f, w in flash:
            t.outputs[0].default_value = w; t.outputs[0].keyframe_insert("default_value", frame=f)
        tot = x.v("SCALE", tot, scale=t.outputs[0])
    x.K.new(tot, e.inputs[0]); x.K.new(x.m("ADD", others, x.m("MULTIPLY", x.new("ShaderNodeLightPath").outputs["Is Camera Ray"], 1.0 - others)), e.inputs[1])
    x.K.new(g.outputs[0], ad.inputs[0]); x.K.new(e.outputs[0], ad.inputs[1]); x.K.new(ad.outputs[0], out.inputs[0]); return m


def band_mirror(name, source=(456.0, 7.0, 718.0), refl=(.010, .010, .012), own=.16, band=(40.0, .30, -.00045), width=(17.0, 46.0, .7), level=1.9, glow=.22, flash=(), dark=()):
    """All strips of the dish together mirror one large quiet picture: the arc of light, a slanting band with a soft glow on a far plane (source = its middle). The mirror direction is
    that of the smooth dish plus a sixth of what each strip is tilted by itself, so every strip shows its own piece, slightly shifted. Pure emission: no noise."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, g, e, ad = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeBsdfAnisotropic"), x.new("ShaderNodeEmission"), x.new("ShaderNodeAddShader")
    g.inputs["Color"].default_value = rgba(refl); g.inputs["Roughness"].default_value = 0
    geo = x.new("ShaderNodeNewGeometry"); pos = geo.outputs["Position"]; c, B = P["FF"], basis(normal("FF")); L = V(*source); n_ = unit(c - L)
    wx = unit(np.cross(V(0, 0, 1), -n_)); W = (wx, np.cross(-n_, wx), -n_); rel = x.v("SUBTRACT", pos, tuple(c)); dot = lambda a, b: x.v("DOT_PRODUCT", a, tuple(b))
    Ns = x.v("NORMALIZE", x.v("ADD", x.v("ADD", x.v("SCALE", tuple(B[:, 0]), scale=x.m("MULTIPLY", dot(rel, B[:, 0]), -1 / pl.DISH_R)), x.v("SCALE", tuple(B[:, 1]), scale=x.m("MULTIPLY", dot(rel, B[:, 1]), -1 / pl.DISH_R))), tuple(B[:, 2])))
    N = x.v("NORMALIZE", x.v("ADD", x.v("SCALE", Ns, scale=1 - own), x.v("SCALE", geo.outputs["Normal"], scale=own))); R = x.v("REFLECT", x.v("SCALE", geo.outputs["Incoming"], scale=-1.0), N)
    t = x.m("DIVIDE", dot(x.v("SUBTRACT", tuple(L), pos), W[2]), dot(R, W[2])); H = x.v("ADD", x.v("SUBTRACT", pos, tuple(L)), x.v("SCALE", R, scale=t)); u, v = dot(H, W[0]), dot(H, W[1])
    q = x.m("SUBTRACT", v, x.m("ADD", band[0], x.m("ADD", x.m("MULTIPLY", u, band[1]), x.m("MULTIPLY", x.m("MULTIPLY", u, u), band[2]))))
    d = x.m("MAXIMUM", x.m("DIVIDE", q, -width[2]), q); bell = lambda s: x.m("EXPONENT", x.m("MULTIPLY", x.m("POWER", x.m("DIVIDE", d, s), 2.0), -1.0))         # a little crisper above than below
    z = x.m("ADD", x.m("MULTIPLY", bell(width[0]), level), x.m("MULTIPLY", bell(width[1]), glow)); rnd = x.new("ShaderNodeObjectInfo").outputs["Random"]; core = x.m("MULTIPLY", z, x.m("ADD", .88, x.m("MULTIPLY", rnd, .24))); w = x.m("MINIMUM", x.m("MULTIPLY", z, 1.1 / level), 1.0)
    tint = x.v("ADD", x.v("SCALE", (.97, .95, 1.0), scale=w), x.v("SCALE", (.66, .54, 1.0), scale=x.m("SUBTRACT", 1.0, w)))
    tot = x.v("ADD", x.v("SCALE", tint, scale=core), x.v("SCALE", (.92, .95, 1.0), scale=x.ramp(q, -330, 60, .030, .006)))
    if dark:                                                                               # from here to there it stops lighting other things and is only a picture for the lens
        o = x.new("ShaderNodeValue").outputs[0]; lp = x.new("ShaderNodeLightPath")
        for f, w in zip(dark, (1.0, 0.0)):
            o.default_value = w; o.keyframe_insert("default_value", frame=f)
        tot = x.v("SCALE", tot, scale=x.m("MAXIMUM", x.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Singular Ray"]), o))
    if flash:
        k = x.new("ShaderNodeValue")
        for f, w in flash:
            k.outputs[0].default_value = w; k.outputs[0].keyframe_insert("default_value", frame=f)
        tot = x.v("SCALE", tot, scale=k.outputs[0])
    x.K.new(tot, e.inputs[0]); x.K.new(g.outputs[0], ad.inputs[0]); x.K.new(e.outputs[0], ad.inputs[1]); x.K.new(ad.outputs[0], out.inputs[0]); return m


# ------------------------------------------------------------------ field facet mirror
def crescent(M, w=3.3, l=60.0, Rc=pl.FAC_R, foot=19.0):
    """One field facet: polished top (local z up), beveled edges, slimmer neck, foot and actuator pin."""
    k = Kit(); n = 33; y = np.linspace(-l / 2, l / 2, n); xc = np.sqrt(Rc ** 2 - y ** 2) - (Rc + math.sqrt(Rc ** 2 - (l / 2) ** 2)) / 2
    f = 900.0; z = lambda x, y: (x * x + y * y) / (2 * f)
    b = .24; u = np.linspace(-w / 2 + b, w / 2 - b, 3); X, Y = xc[:, None] + u[None], np.repeat(y[:, None], 3, 1)
    Z = z(X, Y); N = np.stack([-X / f, -Y / f, np.ones_like(X)], -1)
    i = (np.arange(n - 1)[:, None] * 3 + np.arange(2)[None]).ravel()
    k.add(np.stack([X, Y, Z], -1).reshape(-1, 3), N.reshape(-1, 3), np.stack([i, i + 1, i + 4, i + 3], 1).ravel(), np.full(len(i), 4), M["facet"],
          np.stack([np.repeat(u[None], n, 0), Y], -1).reshape(-1, 2)[np.stack([i, i + 1, i + 4, i + 3], 1).ravel()])
    prof = [(w / 2 - b, 0), (w / 2, -b), (w / 2, -4.2), (w / 2 - .75, -4.9), (w / 2 - .75, -foot), (-w / 2 + .75, -foot), (-w / 2 + .75, -4.9), (-w / 2, -4.2), (-w / 2, -b), (-w / 2 + b, 0)]
    R = np.stack([np.stack([xc + p, y, z(xc, y) + q], -1) for p, q in prof], 1)      # (n, prof, 3)
    k.loft(R[:, :5], M["blade_edge"], 50, closed=False); k.loft(R[:, 5:], M["blade_edge"], 50, closed=False)
    for e, s in ((0, 1), (-1, -1)):
        k.add(R[e], np.tile([0, -1.0 * s, 0], (len(prof), 1)), np.arange(len(prof))[::s], [len(prof)], M["blade_edge"])
    return k.object("crescent")


def field_facets(M):
    F = pl.facets(); B = basis(normal("FF")); c = P["FF"]; n = F["n"]
    src = [crescent(M), crescent(M, l=57.4), crescent(M, l=54.8)]
    r = np.random.default_rng(3); Rd = pl.DISH_R
    x, y = F["x"], F["y"]; loc = np.stack([x, y, (x * x + y * y) / (2 * Rd)], -1); pos = c + loc @ B.T

    def rot(t):
        Q = [B @ basis(unit(V(-x[i] / Rd + t[i, 0], -y[i] / Rd + t[i, 1], 1))) for i in range(n)]
        return Ro.from_matrix(np.array(Q)).as_euler("xyz")
    t0 = 8 + 10 * (x - x.min()) / (x.max() - x.min()) + r.normal(0, .7, n)              # the re-aim runs once down the field: every strip's piece of the picture slides a little
    switching("facets", src, pos, rot(F["tilt"]), rot(F["tilt2"]), t0, r.choice(3, n, p=[.5, .3, .2]))
    k = Kit(); cs = lambda R, a, z: np.c_[R * np.cos(a), R * np.sin(a), np.full(np.shape(a), z)]
    with k.at(c, B):
        rr = np.linspace(0, 212, 9)
        k.turn(np.c_[rr, rr ** 2 / (2 * Rd) - 19.5], M["deck"], 96, 60)
        for s in (-1, 1):                                                                 # beside the columns: carrier rail with the drives of the outer blades, their leads, a flat harness
            with k.at((0, s * 157, 0)):
                k.rbox(244, 22, -14, -2.5, M["deck2"], 2, .7); k.put("m3", [[q, s * 7, -2.5] for q in np.arange(-114, 115, 19)], scale=.8)
                for i, q in enumerate(np.arange(-108, 109, 12.0)):
                    k.disc_at((q, -s * 4, 0), 3.6, -2.5, 3.0, M["alu"], .6); k.disc_at((q, -s * 4, 0), 1.5, 3.0, 4.6, M["steel"], .3)
                    k.cable([[q, -s * 4, 4.2], [q + 1, s * 2, 7.0], [q + 3, s * 10, 4.0], [q + 6, s * 17, 1.0], [q + 14, s * 20, 1.0]], .8, M[("cab_white", "cab_orange", "cab_white", "cab_black")[i % 4]], 6)
            t = np.linspace(-96, 96, 20); k.loom(np.c_[t, s * (178 + 1.2 * np.sin(t / 17)), np.full(20, .5)], 3.6, 1.0, [M["cab_white"], M["cab_orange"], M["cab_white"], M["cab_black"]], 11, 40 + s, (range(1, 19, 3), M["ptfe"]), segs=5)
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False) + .05; k.put("m3k", cs(196, a, 1.9))
        # turned ring: lip, groove, land, step, outer flange
        k.turn([[205, -2], [205, 9.2], [206.2, 10.4], [216, 10.4], [217, 9.4], [217, 5.4], [219, 5.4], [219, 9.4], [220, 10.4], [227.6, 10.4], [228.6, 9.4], [228.6, 3.0], [229.2, 2.4],
                [255, 2.4], [256.2, 1.2], [256.2, -9], [257, -9.8], [268, -9.8], [269, -10.8], [269, -25], [268, -26]], M["turned"], 192, 30)
        k.turn([[268, -26], [205, -26], [205, -2]], M["alu"], 192, 30)
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False); k.put("m3", cs(211, a, 10.4), scale=.8)
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False) + .13; k.put("m5", cs(243, a, 2.4))
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False) + .02; k.put("m3k", cs(263, a, -9.8))
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False) + .26; k.put("dowel", cs(249.5, a, 2.4), scale=.8)
        k.ticks(230.4, 232.6, 360, M["ink"], .22, 2.45, 10, 2.2)
        for d in range(0, 360, 10):
            q = math.radians(d); k.text(str(d), 3.0, M["ink"], (237.6 * math.cos(q), 237.6 * math.sin(q), 2.45), q - math.pi / 2)
        for j, q in enumerate(np.radians([28, 100, 152, 208, 265, 331])):                 # hold-down clamps bridging the groove
            with k.at((222 * math.cos(q), 222 * math.sin(q), 10.4), rotz(q)):
                k.rbox(24, 15, 0, 6.5, M["milled"], 2, .6); k.put("m3", [[-6, 0, 6.5], [6, 0, 6.5]])
        for j, q in enumerate(np.radians([14, 128, 184, 233, 300])):                      # position sensors with their leads
            with k.at((247 * math.cos(q), 247 * math.sin(q), 2.4), rotz(q + math.pi)):
                k.put("smd", [[0, 0, 0]]); k.put("m3", [[-7.5, 4.6, 11], [-7.5, -4.6, 11]], scale=.6)
                g = np.random.default_rng(j)
                for e in (-3.5, 0, 3.5):
                    k.cable([[-11, e, 5], [-17, e * 1.2, 5], [-23, e * 1.6, -3], [-27, e * 2 + 3, -16], [-29, e * 2 + 16, -30]], .95, M[("cab_white", "cab_orange", "cab_black")[int(abs(e)) % 3]], 7)
        # cooling line and harness hugging the flange
        turn = math.radians(46); k_at = k.at((0, 0, 0), rotz(turn)); k_at.__enter__()
        q = np.radians(np.linspace(20, 284, 70)); tail = lambda w, z0: np.array([[(278 + d) * math.cos(w), (278 + d) * math.sin(w), z] for d, z in ((.3, z0 - 4), (1.5, z0 - 11), (3, z0 - 22), (3.5, z0 - 60), (3.5, -230))])
        k.tube(np.r_[tail(math.radians(18.6), -4)[::-1], cs(278, q, -4), tail(math.radians(285.4), -4)], 4, M["steel"], segs=14)
        for d in (34, 62, 90, 118, 146, 174, 202, 230, 258, 279):
            w = math.radians(d); k.put("pclip", [[278 * math.cos(w), 278 * math.sin(w), -4]], spin=w + math.pi / 2)
        for d in (76, 188):
            w = math.radians(d); k.put("vcr", [[278 * math.cos(w), 278 * math.sin(w), -4]], n=(-math.sin(w), math.cos(w), 0))
        q = np.radians(np.linspace(16, 290, 60)); up_ = lambda w: np.array([[r_ * math.cos(w), r_ * math.sin(w), z] for r_, z in ((284, -27), (285, -44), (285, -90), (285, -230))])
        k.loom(np.r_[up_(math.radians(14))[::-1], cs(283, q, -20), up_(math.radians(292))], 6, 1.35, [M["cab_white"], M["cab_white"], M["cab_orange"], M["cab_black"]], 16, 4, (range(3, 58, 6), M["ptfe"]))
        k_at.__exit__(None, None, None)
        with k.at((0, 0, 0), rotz(math.pi)):
            k.text("FFM  A-11  0932", 5.0, M["ink"], (243, 40, 2.45), -math.pi / 2 + math.atan2(40, 243))
        for s in (-1, 1):                                                              # ribs between the columns
            with k.at((0, s * 76.5, -10)):
                k.rbox(300, 2.6, -8, 4, M["edge"], 1, .4)
        # centre spine: dark, numbered, screwed down
        k.rbox(368, 16, -15, -6.0, M["anod"], 2, .6)
        k.put("m3k", np.c_[np.linspace(-172, 172, 14), np.zeros(14), np.full(14, -6.0)])
        for i in range(13):
            k.text(f"{i * 7 + 1:02d}", 3.4, M["inkw"], (-158.8 + i * 26.46, 0, -5.95), -math.pi / 2)
        # support: spider beams behind the ring, three flexure mounts
        for d in (62, 180, 298):
            with k.at((0, 0, 0), rotz(math.radians(d))):
                k.box(262, 330, -34, 34, -58, -36, M["milled"], 2.0); k.box(276, 300, -26, 26, -36, -26, M["steel"], .8); k.put("m8", [[318, -20, -36], [318, 20, -36]])
                if d != 62:
                    k.box(296, 326, -22, 22, -260, -58, M["alu"], 2.0)
                else:                                                                   # the one near the reticle stage reaches back to the wall instead
                    k.box(296, 344, -22, 22, -88, -58, M["milled2"], 2.0)
    return k


def switching(name, sources, pos, r0, r1, t0, index, dur=6.0):
    """Instances that turn from one orientation to another at their own frame (geometry nodes, motion-blur safe)."""
    ob = instances(name, sources, pos, rot=r0, index=index, attrs=dict(i_rot1=np.asarray(r1, np.float32), i_t0=np.asarray(t0, np.float32)))
    ng = ob.modifiers["inst"].node_group; N, L = ng.nodes, ng.links
    ip = next(n for n in N if n.bl_idname == "GeometryNodeInstanceOnPoints"); e0 = ip.inputs["Rotation"].links[0].from_socket

    def attr(nm, t):
        a = N.new("GeometryNodeInputNamedAttribute"); a.data_type = t; a.inputs["Name"].default_value = nm; return a.outputs["Attribute"]
    e = N.new("FunctionNodeEulerToRotation"); L.new(attr("i_rot1", "FLOAT_VECTOR"), e.inputs[0])
    tm = N.new("GeometryNodeInputSceneTime"); mr = N.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHERSTEP"
    t = attr("i_t0", "FLOAT"); ad = N.new("ShaderNodeMath"); ad.operation = "ADD"; ad.inputs[1].default_value = dur; L.new(t, ad.inputs[0])
    L.new(tm.outputs["Frame"], mr.inputs[0]); L.new(t, mr.inputs[1]); L.new(ad.outputs[0], mr.inputs[2])
    mx = N.new("ShaderNodeMix"); mx.data_type = "ROTATION"; L.new(mr.outputs[0], mx.inputs[0])
    ia, ib = [s for s in mx.inputs if s.type == "ROTATION"][:2]; o = [s for s in mx.outputs if s.type == "ROTATION"][0]
    L.new(e0, ia); L.new(e.outputs[0], ib); L.new(o, ip.inputs["Rotation"])
    return ob


# ------------------------------------------------------------------ pupil facet mirror
def pupil_facets(M):
    B = basis(normal("PF")); c = P["PF"]; r = np.random.default_rng(8); k = Kit(); s = 4.75
    zs = lambda q: q * q / (2 * 40000)
    k.turn([[0, 0], [s * .5, zs(s * .5)], [s - .3, zs(s)]], M["button"], 28, 60); k.turn([[s - .3, zs(s)], [s, -.3], [s, -4.6], [s - .7, -5.2], [2.2, -5.2], [2.2, -15]], M["edge"], 28, 50)
    srcs = [k.object("button")]
    for mat in ("button_a", "button_b"):                                                  # the same button with the light on it
        q = Kit(); h = 28; w = np.linspace(0, 2 * np.pi, h, endpoint=False); R_ = np.stack([np.stack([t * np.cos(w), t * np.sin(w), np.full(h, zs(t))], -1) for t in (1e-3, s * .5, s - .3)])
        i = (np.arange(2)[:, None] * h + np.arange(h)[None]).ravel(); j = (np.arange(2)[:, None] * h + (np.arange(h)[None] + 1) % h).ravel(); f = np.stack([i, i + h, j + h, j], 1).ravel(); v_ = R_.reshape(-1, 3)
        q.add(v_, np.tile([0, 0, 1.0], (len(v_), 1)), f, np.full(len(i), 4), M[mat], v_[f][:, :2]); q.turn([[s - .3, zs(s)], [s, -.3], [s, -4.6], [s - .7, -5.2], [2.2, -5.2], [2.2, -15]], M["edge"], 28, 50); srcs.append(q.object("button_lit"))
    p = []
    for j in range(-20, 21):
        for i in range(-20, 21):
            q = (i * 10.3 + (j % 2) * 5.15, j * 8.92)
            if 14 < math.hypot(*q) < 149:
                p.append(q)
    p = np.array(p); n = len(p); a, t = r.uniform(0, 2 * np.pi, n), .105 * np.sqrt(r.uniform(0, 1, n))
    Q = np.array([B @ basis(unit(V(t[i] * math.cos(a[i]) - p[i, 0] / 900, t[i] * math.sin(a[i]) - p[i, 1] / 900, 1))) for i in range(n)])
    R_, A_ = np.hypot(*p.T) / 149, np.arctan2(p[:, 1], p[:, 0]); pole = np.abs(((A_ + math.pi / 4) % (math.pi / 2)) - math.pi / 4) < math.radians(21)
    lit = pole & (R_ > .52) & (R_ < .95); idx = np.where(lit & (r.uniform(0, 1, n) < .93), np.where(r.uniform(0, 1, n) < .55, 1, 2), 0)
    instances("pupil", srcs, c + np.c_[p, (p ** 2).sum(1) / 1800] @ B.T, rot=Ro.from_matrix(Q).as_euler("xyz"), index=idx)
    k = Kit(); cs = lambda R, a, z: np.c_[R * np.cos(a), R * np.sin(a), np.full(np.shape(a), z)]
    with k.at(c, B):
        rr = np.linspace(0, 156, 7); k.turn(np.c_[rr, rr ** 2 / 1800 - 15], M["deck"], 96, 60)
        k.turn([[156, -4], [156, 14], [157.4, 15.4], [166, 15.4], [167, 14.4], [167, 9], [167.8, 8.2], [196, 8.2], [197.4, 6.8], [197.4, -8], [198.2, -8.8], [214, -8.8], [215, -9.8], [215, -40]], M["turned"], 160, 30)
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False); k.put("m3", cs(161.6, a, 15.4), scale=.8)
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False) + .1; k.put("m5", cs(184, a, 8.2))
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False) + .1; k.put("m3k", cs(206, a, -8.8))
        k.ticks(169.6, 171.8, 180, M["ink"], .3, 8.25, 5, 2.0)
        for q in np.radians([20, 95, 143, 262, 310]):
            with k.at((189 * math.cos(q), 189 * math.sin(q), 8.2), rotz(q + math.pi)):
                k.put("smd", [[0, 0, 0]])
                for e in (-3.5, 0, 3.5):
                    k.cable([[-11, e, 5], [-18, e, 4], [-25, e * 1.4, -8], [-30, e * 1.6, -30], [-27, e * 1.8, -52], [-10, e * 2, -63], [45, e * 2, -63]], .95, M["cab_white" if e else "cab_orange"], 7)
        q = np.radians(np.linspace(-56, 126, 34)); k.tube(cs(224, q, -14), 4, M["steel"], segs=12)      # cooling line only on the far side: the lens passes close on the other
        for d in (-34, 0, 34, 68, 100):
            w = math.radians(d); k.put("pclip", [[224 * math.cos(w), 224 * math.sin(w), -14]], spin=w + math.pi / 2)
        w = math.radians(17); k.put("vcr", [[224 * math.cos(w), 224 * math.sin(w), -14]], n=(-math.sin(w), math.cos(w), 0))
        for d in (-58, 128):                                                              # both ends of the line in a manifold block
            with k.at((0, 0, 0), rotz(math.radians(d))):
                k.box(212, 237, -12, 12, -27, -1, M["milled"], 1.2); k.put("m3", [[217, -7, -1], [232, 7, -1]])
                k.tube([[224, 0, -27], [224, 0, -64], [150, 0, -64]], 4, M["steel"], segs=12, fillet=16)
        k.text("PFM  B-04  1187", 6.0, M["ink"], (0, -190, 8.25), 0)
        k.turn([[215, -40], [120, -40]], M["alu"], 96, 30)
        for q in np.radians([30, 150, 270]):
            with k.at((0, 0, 0), rotz(q)):
                k.box(196, 262, -30, 30, -64, -42, M["milled"], 2.0); k.put("m8", [[246, -18, -42], [246, 18, -42]])
    return k


def baffle(M):
    """Light trap hanging between the dish and the projection box: ribbed plate the blades look down on."""
    k = Kit(); a, b = V(352, 0, 700), V(326, 0, 948); up = unit(b - a); n = unit(np.cross(V(0, 1, 0), up)); n = n if n[0] > 0 else -n; L = np.linalg.norm(b - a)
    B = np.stack([np.cross(up, n), up, n], 1)                                             # local x across the machine, y up the plate, z toward the dish
    sx = 1 if B[1, 0] > 0 else -1; y0, y1 = sorted((140 * sx, 300 * sx))
    with k.at(a, B):
        hs = [circle(15, 28, (x, L - 34)) for x in np.arange(y0 + 34, y1 - 20, 46)]
        k.plate(np.array([[y0, 0], [y1, 0], [y1, L], [y0, L]], float), 12, M["milled3"], hs, 1.2)
        for q in np.arange(16, L - 62, 23):
            k.box(y0 + 6, y1 - 6, q - 1.8, q + 1.8, 12, 27, M["milled"], .7)
        for x in (y0 + 8, y1 - 8):
            k.box(x - 5, x + 5, 4, L - 58, 12, 30, M["milled"], .9)
        k.put("m5", [[x, L - 8, 12] for x in np.arange(y0 + 20, y1 - 10, 46)]); k.put("m3", [[x, L - 56, 12] for x in np.arange(y0 + 11, y1 - 10, 23)])
    return k
