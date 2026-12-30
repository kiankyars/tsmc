"""Twilight sky, far mountains and the air between: one sky function drives world, haze and glow so the horizon always melts."""
import math
import numpy as np
import bpy
from .exterior_nodes import G, material

LOW_H, LOW_D = 60.0, 5.6e-4       # evening haze: depth of the layer, density at the ground
GLOW_AZ = -34.0           # degrees from +Y (boulevard) toward +X: where the sun went down
SKY_GAIN = 1.0
LIGHT_GAIN, MIRROR_GAIN = 2.05, 1.25      # what the dome gives the land and the water compared with what the lens sees: a soft grad filter on the sky


def _dome_group():
    """The part of the sky that no frame shows (everything above six degrees) and that lights the land: a pale evening dome, nearly neutral, with the
    afterglow standing high in the west. Whites stay white under it, west walls turn a little warm, only what is hidden from the sky goes blue."""
    g0 = bpy.data.node_groups.new("ExtDome", "ShaderNodeTree"); g0.interface.new_socket("Dir", in_out="INPUT", socket_type="NodeSocketVector"); g0.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor"); g = G(g0)
    gi, go = g0.nodes.new("NodeGroupInput"), g0.nodes.new("NodeGroupOutput"); x, y, z = g.xyz(g.v("NORMALIZE", gi.outputs[0])); az = math.radians(GLOW_AZ); h = g.m("SQRT", g.add(g.add(g.mul(x, x), g.mul(y, y)), 1e-6))
    c = g.div(g.add(g.mul(x, math.sin(az)), g.mul(y, math.cos(az))), h); narrow = g.pow(g.remap(c, -.25, 1.0), 4.2); wide = g.pow(g.remap(c, -1.0, 1.0), 1.6); w = g.fmix(g.remap(z, .05, .20), narrow, wide)
    t = g.pow(g.max(z, 0.0), .42); k = lambda deg: math.sin(math.radians(deg)) ** .42
    cool = g.ramp(t, [(0, (.150, .136, .152)), (k(1.7), (.132, .134, .174)), (k(5.5), (.100, .117, .176)), (k(10), (.091, .110, .171)), (k(20), (.083, .103, .164)), (k(45), (.070, .089, .147)), (1, (.058, .077, .132))], "B_SPLINE")
    hot = g.ramp(t, [(0, (.44, .200, .105)), (k(.8), (.45, .215, .125)), (k(1.8), (.36, .220, .180)), (k(4.4), (.29, .232, .225)), (k(9), (.235, .212, .222)), (k(20), (.160, .163, .196)), (k(45), (.092, .107, .155)), (1, (.058, .077, .132))], "B_SPLINE")
    g.K.new(g.mix(w, cool, hot), go.inputs[0]); return g0


def _sky_group():
    """Direction -> clear-sky radiance (no clouds)."""
    g0 = bpy.data.node_groups.new("ExtSky", "ShaderNodeTree")
    g0.interface.new_socket("Dir", in_out="INPUT", socket_type="NodeSocketVector")
    g0.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    g0.interface.new_socket("Warm", in_out="OUTPUT", socket_type="NodeSocketFloat")
    g = G(g0)
    gi, go = g0.nodes.new("NodeGroupInput"), g0.nodes.new("NodeGroupOutput")
    x, y, z = g.xyz(g.v("NORMALIZE", gi.outputs[0]))
    az = math.radians(GLOW_AZ)
    h = g.m("SQRT", g.add(g.add(g.mul(x, x), g.mul(y, y)), 1e-6))
    c = g.div(g.add(g.mul(x, math.sin(az)), g.mul(y, math.cos(az))), h)          # cos of azimuth from the glow
    warm = g.pow(g.remap(c, -0.25, 1.0), 4.2)
    e = g.max(z, 0.0)                                                             # sine of elevation, 0.1 = 5.7 deg
    # elevation axis stretched near the horizon, where all the colour is
    t = g.pow(e, 0.42)
    k = lambda deg: math.sin(math.radians(deg)) ** 0.42
    cool = g.ramp(t, [(0, (.128, .122, .152)), (k(.7), (.134, .128, .166)), (k(1.7), (.112, .124, .184)), (k(3.2), (.082, .110, .196)), (k(5.5), (.062, .098, .194)), (k(10), (.054, .091, .190)),
                      (k(20), (.046, .083, .178)), (k(45), (.035, .066, .146)), (1, (.027, .053, .122))], "B_SPLINE")
    hot = g.ramp(t, [(0, (.44, .188, .092)), (k(.45), (.47, .205, .106)), (k(1.0), (.39, .200, .146)), (k(1.8), (.265, .180, .186)), (k(2.8), (.172, .160, .220)), (k(4.4), (.122, .150, .250)),
                     (k(8), (.078, .118, .228)), (k(18), (.054, .091, .190)), (k(45), (.036, .067, .148)), (1, (.027, .053, .122))], "B_SPLINE")
    col = g.mix(warm, cool, hot)
    # below the horizon: darkening ground bounce, only seen by light rays
    g.K.new(col, go.inputs[0]); g.K.new(warm, go.inputs[1])
    return g0


def far_air(g, sky):
    """Colour of the air over the far plain: the sun is gone, the layer near the ground sees the dome and only a part of the glow."""
    return g.mix(.60, sky, (.100, .104, .134))


def horizon(g, sg, x, y, z):
    """The sky with that layer in front of it, seen edge-on: one soft step from the hazy land to the glow. Returns (colour, sky node)."""
    s, l = g.N.new("ShaderNodeGroup"), g.N.new("ShaderNodeGroup"); s.node_tree = l.node_tree = sg; g.K.new(g.vec(x, y, z), s.inputs[0]); g.K.new(g.vec(x, y, .004), l.inputs[0])
    return g.mix(g.remap(z, -.0035, .0085, 0, 1, smooth=True), far_air(g, l.outputs[0]), s.outputs[0]), s


def world():
    sg = _sky_group()
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    g = G(nt)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    d = g._one("tc", "ShaderNodeTexCoord").outputs["Generated"]
    x, y, z = g.xyz(d); seen, s = horizon(g, sg, x, y, z)
    # thin high cloud: a flat sheet 9 km up, seen almost edge-on
    zz = g.max(z, 0.012)
    k = g.div(9.0, g.add(zz, 0.035))
    px, py = g.mul(x, k), g.mul(y, k)
    a = math.radians(24)
    u = g.add(g.mul(px, math.cos(a)), g.mul(py, math.sin(a))); v = g.sub(g.mul(py, math.cos(a)), g.mul(px, math.sin(a)))
    p = g.vec(g.mul(u, .010), g.mul(v, .034), 3.7)
    big = g.noise(p, 1.0, 2, .5)
    fib = g.noise(g.vec(g.mul(u, .034), g.mul(v, .16), 1.3), 1.0, 7, .62, distort=.9)
    cl = g.mul(g.remap(big, .44, .70, 0, 1, True), g.remap(fib, .36, .78, 0, 1, True))
    cl = g.mul(cl, g.mul(g.remap(z, .012, .05, 0, 1, True), g.remap(z, .5, .25)))
    lit = g.mix(s.outputs[1], (.200, .225, .300), (.80, .47, .42))
    lit = g.mix(g.remap(z, .02, .22), lit, (.150, .185, .270))
    dm = nt.nodes.new("ShaderNodeGroup"); dm.node_tree = _dome_group(); g.K.new(d, dm.inputs[0])
    cam, mir = g.lp("Is Camera Ray"), g.lp("Is Glossy Ray"); sky = g.mix(cam, dm.outputs[0], seen)
    col = g.mix(g.mul(g.mul(cl, g.max(cam, mir)), .62), sky, lit)
    # first stars: tiny, sparse, only high in the darkest blue
    st = g.voronoi(g.v("SCALE", d, scale=150.0), 1.0, "F1")
    pick = g.white(g.v("FLOOR", g.v("SCALE", d, scale=150.0)))
    star = g.mul(g.mul(g.lt(st, .045), g.gt(pick, .955)), g.remap(z, .055, .13))
    col = g.v("ADD", col, g.vscale((.5, .55, .7), g.mul(star, g.lp("Is Camera Ray"))))
    col = g.mix(g.mul(g.one(g.lp("Is Camera Ray")), g.remap(z, 0.0, -0.02)), col, (.020, .026, .036))
    gain = g.fmix(g.lp("Is Camera Ray"), g.fmix(g.lp("Is Glossy Ray"), LIGHT_GAIN, MIRROR_GAIN), SKY_GAIN)
    bg = g.node("ShaderNodeBackground", {0: col, 1: gain})
    g.K.new(bg.outputs[0], out.inputs[0])
    w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 512
    return sg


def haze(density=1.2e-4, height=900.0, start=120.0, skip=()):
    """Aerial perspective: fades every material to the colour of the sky just above the horizon in that direction.
    Camera rays only, no noise. Same idea as fab.mats.haze, but tied to this sky so the far plain dissolves into it."""
    sg = bpy.data.node_groups["ExtSky"]
    h = bpy.data.node_groups.new("ExtHaze", "ShaderNodeTree")
    h.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketShader")
    h.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    g = G(h)
    gi, go = h.nodes.new("NodeGroupInput"), h.nodes.new("NodeGroupOutput")
    _, _, zp = g.xyz(g.pos())
    ix, iy, iz = g.xyz(g.geo("Incoming"))                            # towards the camera
    D = g.dist()
    zc = g.add(zp, g.mul(iz, D))
    ea = lambda q: g.m("EXPONENT", g.div(g.mul(g.max(q, 0.0), -1.0), height))
    mean = g.mul(g.add(g.add(ea(zp), ea(zc)), g.mul(ea(g.mul(g.add(zp, zc), .5)), 4.0)), 1 / 6.0)      # Simpson along the ray
    tau = g.mul(g.mul(g.max(g.sub(D, start), 0.0), mean), density)
    sk = h.nodes.new("ShaderNodeGroup"); sk.node_tree = sg
    g.K.new(g.vec(g.mul(ix, -1.0), g.mul(iy, -1.0), .004), sk.inputs[0])
    # evening haze: an even layer sixty metres deep over the whole plain. Looking down on the campus it is hardly there, towards the horizon it takes everything
    # in one long gradient: fields, houses and the lamps of the roads alike. No pattern in it, or it stacks into lines at this angle.
    eb = lambda q: g.m("EXPONENT", g.div(g.max(q, 0.0), -LOW_H)); path = g.div(g.mul(g.abs(g.sub(eb(zp), eb(zc))), LOW_H), g.max(g.abs(g.sub(zc, zp)), 1.0))
    tau = g.add(tau, g.mul(g.mul(g.mul(path, D), LOW_D), g.remap(D, 500.0, 3200.0, smooth=True))); f = g.one(g.m("EXPONENT", g.mul(tau, -1.0)))
    # near air is lit by the pale dome above, only far air takes the horizon colour
    col = g.mix(g.pow(f, .8), (.070, .081, .112), far_air(g, sk.outputs[0]))
    f = g.mul(f, g.lp("Is Camera Ray"))
    g.K.new(g.smix(f, gi.outputs[0], g.emission(col, SKY_GAIN)), go.inputs[0])
    for m in bpy.data.materials:
        nt = m.node_tree
        if nt is None or m.name in skip or m.get("nohaze"):
            continue
        for o in [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]:
            s = o.inputs["Surface"]
            if not s.is_linked:
                continue
            n = nt.nodes.new("ShaderNodeGroup"); n.node_tree = h
            nt.links.new(s.links[0].from_socket, n.inputs[0]); nt.links.new(n.outputs[0], s)
    return h


def mountains(seed=5):
    """Two very faint ridges on the right-hand side, 24-36 km out. Flat cards coloured by the sky itself."""
    from fab.geo import Build
    r = np.random.default_rng(seed)
    sg = bpy.data.node_groups["ExtSky"]
    for k, (dist, top, a0, a1, dark) in enumerate(((36000, 1550, 2, 62, .86), (25000, 840, 12, 66, .74))):
        n = 900
        a = np.radians(np.linspace(a0, a1, n)); t = np.linspace(0, 1, n)
        z = np.zeros(n)
        for o in range(9):
            fr = 2.1 * 1.9 ** o; ph = r.uniform(0, 1000)
            xs = np.arange(0, int(fr * 3) + 4); v = r.standard_normal(len(xs))
            from scipy.interpolate import CubicSpline
            z += CubicSpline(xs, v)(t * fr * 2 + .5) * .5 ** o
        z = (z - z.min()) / (z.max() - z.min())
        env = np.clip(t / .35, 0, 1) ** 1.5 * np.clip((1 - t) / .12, 0, 1) ** .6 * .8 + .2 * np.clip(t / .5, 0, 1)
        z = top * (.25 + .75 * z) * env
        x, y = dist * np.sin(a), dist * np.cos(a)
        b = Build()
        m, g, done = material(f"mount{k}")
        ix, iy, iz = g.xyz(g.geo("Incoming")); el = g.mul(iz, -1.0); back, _ = horizon(g, sg, g.mul(ix, -1.0), g.mul(iy, -1.0), el)      # the same sky as behind it, a little darker and bluer with height: the foot dissolves
        k_ = g.remap(el, .001, .017, 0, 1, smooth=True); done(g.emission(g.vscale(g.mix(g.mul(k_, .30), back, (.110, .130, .190)), g.fmix(k_, 1.0, dark)), 1.0)); m["nohaze"] = True
        q = np.stack([np.c_[x[:-1], y[:-1], 0 * x[:-1] - 300], np.c_[x[1:], y[1:], 0 * x[1:] - 300], np.c_[x[1:], y[1:], z[1:]], np.c_[x[:-1], y[:-1], z[:-1]]], 1)
        b.quads(q, m); o = b.object(f"mountains{k}")
        o.visible_diffuse = o.visible_shadow = False
