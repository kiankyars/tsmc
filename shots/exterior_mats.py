"""Exterior materials. Outdoor surfaces: weathering, joints, puddles, leaves, water, glass."""
import math
import bpy
from .exterior_nodes import G, material, grid_lines, lin

MT = {}


def _wall(name, col, rough=.45, joint_u=1.0, joint_v=5.6, var=.05, joint=.55, dirt=.10):
    """Coated steel sandwich panels: vertical modules, thin dark joints, faint per-panel value steps, rain streaks."""
    m, g, done = material(name)
    x, y, z = g.xyz(g.pos()); nx, ny, _ = g.xyz(g.geo("True Normal"))
    u = g.fmix(g.gt(g.abs(nx), .7), x, y)                                  # run along the wall
    cell = g.vec(g.floor(g.div(u, joint_u)), g.floor(g.div(z, joint_v)), g.gt(g.abs(nx), .7))
    tone = g.remap(g.white(cell), 0, 1, 1 - var, 1 + var * .6)
    lines = grid_lines(g, u, z, joint_u, joint_v, .014, .018)
    streak = g.noise(g.vec(g.mul(u, 1.3), g.mul(z, .05), g.mul(nx, 7)), 1.0, 5, .6)
    broad = g.noise(g.vec(g.mul(u, .06), g.mul(z, .12), 4.0), 1.0, 3, .5)
    d = g.mul(g.remap(streak, .42, .75, 0, dirt), g.remap(broad, .35, .65, .3, 1.4))
    c = g.vscale(lin(col)[:3], g.mul(tone, g.one(d)))
    c = g.mix(g.mul(lines, joint), c, (.03, .032, .035))
    return done(g.principled(c, g.remap(streak, .3, .7, rough - .06, rough + .1), spec=.45))


def _galv(name, base=(.52, .54, .565), rough=.36, metal=.75, spangle=True, rust=0.0):
    """Hot-dip galvanised or stainless sheet: patchy zinc bloom, slightly different section to section."""
    m, g, done = material(name)
    o = g.obj()
    a = g.noise(o, .55, 4, .6); b = g.noise(o, 7.0, 3, .6)
    x, y, z = g.xyz(o)
    sect = g.white(g.vec(g.floor(g.div(x, 2.4)), g.floor(g.div(y, 2.4)), g.rnd()))
    v = g.mul(g.remap(a, .3, .7, .80, 1.10), g.remap(sect, 0, 1, .86, 1.08))
    c = g.vscale(base, v)
    if rust:
        r = g.noise(g.vec(g.mul(x, 1.7), g.mul(y, 1.7), g.mul(z, .5)), 1.0, 6, .65)
        c = g.mix(g.remap(r, .58, .74, 0, rust), c, (.16, .062, .022))
    ro = g.add(g.remap(b, .3, .7, rough - .07, rough + .09), g.remap(sect, 0, 1, -.03, .05))
    return done(g.principled(c, ro, metal))


def _paint(name, col, rough=.42, dirt=.18, metal=0.0):
    m, g, done = material(name)
    n = g.noise(g.obj(), 1.4, 5, .62)
    c = g.mix(g.remap(n, .45, .78, 0, dirt), col, (.07, .062, .052))
    return done(g.principled(c, g.remap(n, .3, .7, rough - .05, rough + .12), metal, spec=.45))


def deck(name="deck", hero=False, base=(.36, .352, .335), pitch=(8.4, 12.5)):
    """Roof deck: cast screed over membrane, saw-cut joints, tide marks, damp patches and shallow puddles."""
    m, g, done = material(name)
    p = g.pos(); x, y, z = g.xyz(p)
    wob = g.mul(g.sub(g.noise(p, .35, 2), .5), .05)
    lines = grid_lines(g, g.add(x, wob), g.add(y, wob), pitch[0], pitch[1], .022, .022)
    halo = grid_lines(g, x, y, pitch[0], pitch[1], .16, .16)
    cell = g.vec(g.floor(g.div(x, pitch[0])), g.floor(g.div(y, pitch[1])), 1.0)
    slab = g.remap(g.white(cell), 0, 1, .86, 1.09)
    big = g.noise(p, .045, 5, .62, distort=.6)
    mid = g.noise(p, .55, 6, .66, distort=.8)
    fine = g.noise(p, 9.0, 4, .7)
    v = g.mul(g.mul(slab, g.remap(big, .3, .7, .80, 1.12)), g.mul(g.remap(mid, .3, .72, 1.08, .80), g.remap(fine, .25, .75, .93, 1.06)))
    c = g.vscale(base, v)
    c = g.mix(g.remap(g.noise(p, .16, 5, .7), .60, .76, 0, .5), c, (.19, .155, .115))          # rust and algae tide marks
    # puddles: low spots, darker, mirror-smooth, with a damp rim
    # standing water after rain: few, broad, round-edged; the concrete round it stays damp for half a metre
    low = g.add(g.mul(g.noise(g.vec(x, y, 0.0), .075, 2, .45, distort=.25), .92), g.mul(g.noise(p, .55, 2, .45), .08)); lo, hi = .625, .650
    if hero:
        wb = g.mul(g.sub(g.noise(g.vec(x, y, 3.0), .30, 2, .45), .5), 2.6)
        for x0, y0, r, sx in ((86.4, 253.6, 1.9, .62), (99.4, 257.4, 1.5, .70), (95.6, 266.0, 2.1, .55), (84.6, 245.2, 1.6, .8), (98.8, 247.0, 1.7, .6), (89.4, 236.0, 2.4, .6)):
            dx, dy = g.sub(x, x0), g.mul(g.sub(y, y0), sx); low = g.max(low, g.remap(g.add(g.m("SQRT", g.add(g.mul(dx, dx), g.mul(dy, dy))), wb), r - 1.0, r + 1.0, .70, .58))
        # what only shows from below forty metres: exposed aggregate, blow holes, hairline cracks with a pale leached edge
        c = g.vscale(c, g.remap(g.noise(p, 78.0, 3, .75), .30, .70, .84, 1.13)); c = g.vscale(c, g.remap(g.noise(p, 2.6, 5, .72, distort=.5), .32, .68, .88, 1.08))
        dot = g.voronoi(p, 4.6, "F1"); pit = g.mul(g.lt(dot, g.remap(g.noise(p, 3.1, 1), .45, .75, .0, .085)), .62); c = g.mix(pit, c, (.075, .07, .065))
        q = g.v("ADD", p, g.vscale(g.v("SUBTRACT", g.noise(p, .9, 4, .6, color=True), (.5, .5, .5)), .85)); ed = g.voronoi(q, .42, "DISTANCE_TO_EDGE"); some = g.remap(g.noise(p, .12, 2, .5), .46, .58, 0, 1, True)
        c = g.mix(g.mul(some, g.remap(ed, .0, .024, .42, 0)), c, (.55, .54, .51)); c = g.mix(g.mul(some, g.remap(ed, .0010, .0042, .86, 0)), c, (.045, .043, .040))
    damp, wet = g.remap(low, lo - .035, hi, 0, 1, True), g.remap(low, hi - .004, hi + .006, 0, 1, True)
    c = g.vscale(c, g.remap(damp, 0, 1, 1.0, .66)); c = g.vscale(c, g.remap(wet, 0, 1, 1.0, .90))
    c = g.mix(g.mul(halo, .22), c, (.12, .11, .10)); c = g.mix(g.mul(lines, .85), c, (.035, .034, .033))
    ro = g.fmix(damp, g.remap(mid, .3, .7, .78, .62), .34); ro = g.fmix(wet, ro, .045)
    nrm = None
    if hero:
        h = g.add(g.mul(fine, .35), g.mul(g.noise(p, 45.0, 3, .7), .65))
        nrm = g.bump(h, g.fmix(wet, .42, .015), .012)
    return done(g.principled(c, ro, normal=nrm, spec=.5, ior=1.45))


def asphalt(name="asphalt", base=(.052, .053, .056), lane=3.5):
    m, g, done = material(name)
    p = g.pos()
    uv = g.uv(); s, t, _ = g.xyz(uv)                       # s along the road, t across, metres
    big = g.noise(p, .07, 4, .6); mid = g.noise(p, .8, 5, .65); fine = g.noise(p, 24.0, 2, .6)
    wear = g.m("COSINE", g.mul(g.div(t, lane), 4 * math.pi))        # two polished wheel tracks a lane
    seam = g.noise(g.vec(g.mul(s, .05), g.mul(t, .9), 2.0), 1.0, 3, .5)
    v = g.mul(g.mul(g.remap(big, .3, .7, .82, 1.2), g.remap(mid, .3, .7, .92, 1.1)), g.mul(g.mad(wear, .06, 1.0), g.remap(seam, .3, .7, .92, 1.1)))
    c = g.vscale(base, v)
    cell = g.vec(g.floor(g.div(s, 13.0)), g.floor(g.div(t, lane)), 7.0)                      # cut-out repairs
    patch = g.mul(g.gt(g.white(cell), .93), g.mul(g.gt(g.frac(g.div(s, 13.0)), .2), g.lt(g.frac(g.div(s, 13.0)), .72)))
    c = g.mix(g.mul(patch, .55), c, (.028, .029, .031))
    return done(g.principled(c, g.remap(mid, .3, .7, .55, .80), spec=.5))


def road_paint(name, col):
    m, g, done = material(name)
    p = g.pos(); n = g.noise(p, 3.5, 6, .72); b = g.noise(p, .25, 3, .6)
    worn = g.remap(g.add(g.mul(n, .6), g.mul(b, .4)), .50, .66, 0, .75)
    return done(g.principled(g.mix(worn, col, (.07, .07, .072)), .55))


def pavers(name="pavers", base=(.30, .295, .285), pitch=.6):
    m, g, done = material(name)
    p = g.pos(); x, y, _ = g.xyz(p)
    ln = grid_lines(g, x, y, pitch * 2, pitch, .012, .012)
    cell = g.white(g.vec(g.floor(g.div(x, pitch * 2)), g.floor(g.div(y, pitch)), 3.0))
    n = g.noise(p, .3, 5, .65)
    c = g.vscale(base, g.mul(g.remap(cell, 0, 1, .86, 1.1), g.remap(n, .3, .7, .72, 1.14)))
    return done(g.principled(g.mix(g.mul(ln, .5), c, (.07, .068, .062)), .72))


def concrete(name="concrete", base=(.33, .325, .31), streak=.35, rough=.75):
    m, g, done = material(name)
    p = g.pos(); x, y, z = g.xyz(p)
    n = g.noise(p, .5, 6, .66); s = g.noise(g.vec(g.mul(x, 1.1), g.mul(y, 1.1), g.mul(z, .08)), 1.0, 5, .6)
    c = g.vscale(base, g.mul(g.remap(n, .3, .7, .82, 1.12), g.remap(s, .4, .75, 1.0, 1 - streak)))
    return done(g.principled(c, rough))


def ground(name="ground"):
    """Everything not built on: rough grass, dry patches, bare laterite, damp hollows. World space, several scales."""
    m, g, done = material(name)
    p = g.pos()
    a = g.noise(p, .0045, 4, .6, distort=.5); b = g.noise(p, .030, 5, .62, distort=.7); c = g.noise(p, .28, 5, .68); d = g.noise(p, 2.2, 3, .7)
    grass = g.mix(g.remap(b, .32, .68), (.058, .088, .030), (.110, .126, .046))
    dry = g.mix(g.remap(c, .3, .7), (.165, .138, .072), (.215, .180, .105))
    soil = g.mix(g.remap(c, .3, .7), (.110, .062, .034), (.170, .110, .068))
    k = g.mix(g.remap(g.add(g.mul(a, .5), g.mul(b, .5)), .50, .62, 0, .85, True), grass, dry)
    k = g.mix(g.remap(g.add(g.mul(a, .35), g.mul(c, .65)), .60, .68, 0, .8, True), k, soil)
    v = g.mul(g.remap(c, .25, .75, .70, 1.25), g.remap(d, .25, .75, .72, 1.25))
    return done(g.principled(g.vscale(k, v), .92, spec=.2))


def lawn(name="lawn", a=(.060, .108, .030), b=(.112, .150, .046)):
    m, g, done = material(name)
    p = g.pos()
    n1 = g.noise(p, .055, 5, .62, distort=.5); n2 = g.noise(p, .9, 5, .7); n3 = g.noise(p, 7.0, 3, .7)
    c = g.mix(g.remap(n1, .34, .66), a, b)
    c = g.mix(g.remap(g.add(g.mul(n1, .4), g.mul(n2, .6)), .56, .68, 0, .45), c, (.150, .125, .060))
    x, y, _ = g.xyz(p); r = g.m("SQRT", g.add(g.mul(x, x), g.mul(y, y))); lane = g.mix(g.lt(r, 93.5), g.add(g.mul(x, .93), g.mul(y, .37)), r); lane = g.remap(g.m("SINE", g.mul(lane, 2 * math.pi / 4.6)), -.35, .35, .945, 1.055, True)          # mown in lanes of 2.3 m, round the pond and straight elsewhere
    n4 = g.noise(p, .16, 4, .62, distort=.6); dry = g.remap(g.noise(g.v("ADD", p, (310.0, 90.0, 0.0)), .075, 4, .66, distort=.8), .56, .70, 0, .42, True); c = g.mix(dry, c, (.158, .142, .066))                   # tired and drier patches
    return done(g.principled(g.vscale(c, g.mul(g.mul(lane, g.remap(n4, .30, .70, .84, 1.16)), g.mul(g.remap(n2, .25, .75, .78, 1.2), g.remap(n3, .25, .75, .70, 1.28)))), .9, spec=.2))


def leaf(name, dark, light, transl=.42):
    """Leaf cards: two tones by cluster (UV.x), per-tree tint, light bleeding through."""
    m, g, done = material(name)
    u, v, _ = g.xyz(g.uv())
    r = g.rnd()
    c = g.v("MULTIPLY", g.vscale(g.mix(u, dark, light), g.remap(v, .30, 1.0, .92, 2.05)), g.mix(g.remap(v, .45, 1.0), (1.04, 1.0, .92), (.95, 1.02, 1.32)))                       # v = height in the crown; the top is lit by the cold sky alone
    c = g.hsv(c, g.remap(r, 0, 1, .478, .515), g.remap(g.frac(g.mul(r, 7.31)), 0, 1, .82, 1.08), g.remap(g.frac(g.mul(r, 3.77)), 0, 1, .72, 1.22))
    d = g.smix(transl, g.diffuse(c), g.translucent(g.hsv(c, .49, 1.12, 1.35)))
    return done(g.smix(g.mul(g.fresnel(1.42), .55), d, g.glossy((.9, .95, 1.0), .42)))


def bark(name="bark"):
    m, g, done = material(name)
    n = g.noise(g.obj(), 2.6, 5, .65)
    return done(g.diffuse(g.mix(g.remap(n, .3, .7), (.075, .060, .046), (.170, .145, .115))))


def water(name="water", wind=30.0, slope=.055, body=(.010, .030, .022), scale=1.0, gust=(.35, 1.45)):
    """Turbid green water. Ripple slopes come from height differences over a fixed 4 cm step, not screen space,
    so glitter and streaks have the right shape at any distance."""
    m, g, done = material(name)
    x, y, _ = g.xyz(g.pos())
    a = math.radians(wind); ca, sa = math.cos(a), math.sin(a)
    u = g.mul(g.add(g.mul(x, ca), g.mul(y, sa)), scale); v = g.mul(g.sub(g.mul(y, ca), g.mul(x, sa)), scale)
    patch = g.remap(g.noise(g.vec(g.mul(u, .020), g.mul(v, .034), 2.0), 1.0, 3, .55), .40, .68, *gust, True)        # gusts darken and break the surface in patches

    tm = g.time()

    def slopes(freq, seed, e, speed):
        uu = g.sub(u, g.mul(tm, speed)); w = g.add(seed, g.mul(tm, speed * freq * .35))                 # ripples travel downwind and change as they go
        q = lambda du, dv: g.noise(g.vec(g.mul(g.add(uu, du), freq), g.mul(g.add(v, dv), freq * .55), w), 1.0, 2.0, .5)
        n0 = q(0.0, 0.0)
        return g.div(g.sub(q(e, 0.0), n0), e), g.div(g.sub(q(0.0, e), n0), e)
    s1u, s1v = slopes(2.6, 3.1, .04, .45)          # ~0.4 m wavelets
    s2u, s2v = slopes(.75, 9.4, .10, .8)          # ~1.4 m chop
    su, sv = g.add(g.mul(s1u, 1.0), g.mul(s2u, 1.5)), g.add(g.mul(s1v, 1.0), g.mul(s2v, 1.5))
    k = g.mul(patch, slope)
    su, sv = g.mul(su, k), g.mul(sv, k)
    nx, ny = g.sub(g.mul(su, ca), g.mul(sv, sa)), g.add(g.mul(su, sa), g.mul(sv, ca))
    nrm = g.v("NORMALIZE", g.vec(g.mul(nx, -1), g.mul(ny, -1), 1.0))
    murk = g.noise(g.vec(x, y, 0.0), .03, 3, .55)
    col = g.vscale(body, g.remap(murk, .3, .7, .75, 1.35))
    f = g.fresnel(1.333, nrm)
    return done(g.smix(f, g.diffuse(col), g.glossy((1, 1, 1), .035, nrm)))


def glass(name, tint, refl=1.0, rough=.02):
    """Window pane: Fresnel mirror over a tinted hole. No refraction, no caustics, no noise."""
    m, g, done = material(name)
    f = g.sat(g.mul(g.fresnel(1.52), refl))
    m["nohaze"] = True
    return done(g.smix(f, g.transparent(tint), g.glossy((.95, .97, 1.0), rough)))


def interior(name="interior", gain=1.0):
    """Rooms seen through windows. Painted light: UV.x = brightness, UV.y = colour temperature 0 cool .. 1 warm.
    Emits to the eye and to mirrors only, so it never adds noise; real lamps do the lighting outside."""
    m, g, done = material(name)
    u, v, _ = g.xyz(g.uv())
    c = g.ramp(v, [(0, (.80, .92, 1.0)), (.35, (1.0, .97, .92)), (.7, (1.0, .80, .56)), (1, (1.0, .60, .30))])
    mir = g.lp("Is Glossy Ray"); vis = g.max(g.lp("Is Camera Ray"), mir); u = g.min(u, g.fmix(mir, 99.0, 1.3))                     # a mirror sees the lit room, not the bare tubes: those would glitter in the water
    return done(g.emission(c, g.mul(g.mul(u, gain), vis)))


CARFADE = (210.0, 380.0)                                                       # metres: vehicle lamps are modelled up close and one-pixel dots further out


def lampface(name, col, strength, light=False, fade=None, mirror=1.0):
    """Visible face of a lamp. Seen by lens and reflections; the throw comes from a real light next to it. fade = (near, far): goes dark where a one-pixel dot takes over."""
    m, g, done = material(name, light)
    vis = g.max(g.lp("Is Camera Ray"), g.mul(g.lp("Is Glossy Ray"), mirror))
    if fade: vis = g.mul(vis, g.remap(g.dist(), *fade, 1.0, 0.0, smooth=True))
    return done(g.emission(col, g.mul(strength, vis)))


def pv(name="pv"):
    """Solar modules: near-black cells, silver grid, glass on top. UV in metres."""
    m, g, done = material(name)
    u, v, _ = g.xyz(g.uv())
    frame = grid_lines(g, u, v, 1.0, 1.7, .022, .022); cells = grid_lines(g, u, v, .16667, .17, .0035, .0035)
    c = g.mix(g.white(g.vec(g.floor(u), g.floor(g.div(v, 1.7)), 0.0)), (.012, .018, .040), (.020, .028, .055))
    c = g.mix(g.mul(cells, .35), c, (.20, .22, .25)); c = g.mix(frame, c, (.42, .43, .45))
    return done(g.principled(c, g.fmix(frame, .10, .35), g.mul(frame, .8), spec=.5))


def corrugated(name, col, pitch=.45, axis=0, depth=.5, dirt=.16):
    """Profiled sheet roof: ribs as shading normal, dirt in the valleys, sheets of slightly different age."""
    m, g, done = material(name)
    p = g.obj(); x, y, z = g.xyz(p)
    u, w = (x, y) if axis == 0 else (y, x)
    ph = g.frac(g.div(u, pitch))
    rib = g.remap(g.abs(g.sub(ph, .5)), .14, .24, 1, 0, True)
    sheet = g.white(g.vec(g.floor(g.div(u, pitch * 2)), g.floor(g.div(w, 11.0)), g.rnd()))
    n = g.noise(g.vec(g.mul(u, .9) if axis == 0 else g.mul(w, .10), g.mul(w, .10) if axis == 0 else g.mul(u, .9), 0.0), 1.0, 5, .62)
    v = g.mul(g.remap(sheet, 0, 1, .94, 1.04), g.mul(g.remap(rib, 0, 1, .84, 1.02), g.one(g.remap(n, .45, .8, 0, dirt))))
    return done(g.principled(g.vscale(col, v), .48, normal=g.bump(rib, .8, .05), spec=.4))


def scrubber_shell(name="frp"):
    """FRP vessel: beige gelcoat, rust and acid stain running down from the crown."""
    m, g, done = material(name)
    x, y, z = g.xyz(g.obj())
    r = g.rnd()
    s = g.noise(g.vec(g.mul(x, 2.2), g.mul(y, 2.2), g.add(g.mul(z, .22), g.mul(r, 31.0))), 1.0, 6, .66)
    top = g.remap(z, 4.6, 8.2, 0, 1, True)
    c = g.mix(g.remap(g.noise(g.obj(), .8, 3), .3, .7), (.60, .55, .40), (.66, .61, .465))
    c = g.vscale(c, g.remap(r, 0, 1, .86, 1.08))
    c = g.mix(g.mul(g.remap(s, .50, .70, 0, .62), g.add(.15, g.mul(top, .85))), c, (.24, .105, .035))
    return done(g.principled(c, .46, spec=.5))


def frit(name="frit"):
    """Canopy glass with a white ceramic dot pattern: catches the sky on top, glows with the light of the road below."""
    m, g, done = material(name)
    x, y, z = g.xyz(g.pos()); r = g.m("SQRT", g.add(g.mul(x, x), g.mul(y, y)))
    lampl = g.max(g.remap(g.abs(g.sub(r, 87.0)), 0, 3.2, 1, .28, True), g.max(g.remap(g.abs(g.sub(r, 97.5)), 0, 3.4, 1, .28, True), g.remap(g.abs(g.sub(r, 104.5)), 0, 3.4, 1, .28, True)))
    n = g.noise(g.pos(), .22, 3)
    glow = g.mul(g.mul(lampl, g.remap(n, .3, .7, .85, 1.12)), .085)
    glow = g.mul(glow, g.max(g.lp("Is Camera Ray"), g.lp("Is Glossy Ray")))
    body = g.sadd(g.smix(.45, g.diffuse((.34, .37, .37)), g.transparent((.55, .60, .60))), g.emission((1.0, .70, .38), glow))
    m["nohaze"] = True
    return done(g.smix(g.sat(g.mul(g.fresnel(1.5), 1.2)), body, g.glossy((1, 1, 1), .06)))


def pent_wall(name="pent_wall", col=(.33, .335, .335), pitch=.30):
    m, g, done = material(name)
    x, y, z = g.xyz(g.obj()); nx, _, _ = g.xyz(g.geo("True Normal"))
    nn = g.v("ABSOLUTE", g.geo("True Normal")); ax = g.node("ShaderNodeVectorTransform", {0: g.geo("True Normal")}, vector_type="NORMAL", convert_from="WORLD", convert_to="OBJECT").outputs[0]; axx, _, _ = g.xyz(ax)
    u = g.fmix(g.gt(g.abs(axx), .7), x, y)
    ph = g.frac(g.div(u, pitch)); rib = g.remap(g.abs(g.sub(ph, .5)), .12, .22, 1, 0, True)
    st = g.noise(g.vec(g.mul(u, 1.1), g.mul(z, .12), 2.0), 1.0, 5, .62); sheet = g.white(g.vec(g.floor(g.div(u, 1.2)), 0.0, 5.0))
    v = g.mul(g.mul(g.remap(rib, 0, 1, .80, 1.05), g.remap(sheet, 0, 1, .93, 1.05)), g.remap(st, .42, .78, 1.0, .72))
    return done(g.principled(g.vscale(col, v), .5, spec=.4))


def text_plate(name, lines, size=(512, 160), fg=(20, 22, 26), bg=(236, 236, 230), rough=.4, alpha=False, scale=.8):
    """Printed label. Real words in a real typeface."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from fab.mats import as_image
    im = Image.new("RGBA", size, (*bg, 0 if alpha else 255)); d = ImageDraw.Draw(im); n = len(lines); hh = size[1] / n
    for i, t in enumerate(lines):
        fs = int(hh * scale)
        for f in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
            try: font = ImageFont.truetype(f, fs, index=1 if f.endswith("ttc") else 0); break
            except OSError: continue
        w = d.textlength(t, font=font)
        if w > size[0] * .94: font = ImageFont.truetype(f, int(fs * size[0] * .94 / w), index=1 if f.endswith("ttc") else 0); w = d.textlength(t, font=font)
        d.text(((size[0] - w) / 2, hh * (i + .5)), t, font=font, fill=(*fg, 255), anchor="lm")
    img = as_image(name, np.asarray(im, np.float32) / 255)
    m, g, done = material(name)
    c = g.image(img, g.uv(), "Cubic", "EXTEND"); al = g.image(img, g.uv(), "Cubic", "EXTEND", True)
    if not alpha: return done(g.principled(c, rough))
    wear = g.remap(g.noise(g.pos(), 5.0, 6, .72), .46, .66, 1, .25)
    return done(g.smix(g.mul(al, wear), g.transparent(), g.principled(c, .6)))


def carpaint(name, col, metal=.0):
    m, g, done = material(name); n = g.noise(g.obj(), 2.0, 4)
    return done(g.principled(g.vscale(col, g.remap(n, .3, .7, .92, 1.04)), .28, metal, Coat_Weight=.8, Coat_Roughness=.05))


def make():
    """Create the shared set."""
    MT.clear()
    MT["white"] = _wall("wall_white", (.66, .665, .66))
    MT["plain"] = _wall("wall_plain", (.60, .60, .59), joint_u=2.3, joint_v=5.6)
    MT["lgrey"] = _wall("wall_lgrey", (.34, .355, .37), joint_u=50.0)
    MT["mgrey"] = _wall("wall_mgrey", (.20, .205, .21), joint_u=50.0)
    MT["char"] = _wall("wall_char", (.060, .064, .066), rough=.40, joint_u=50.0)
    MT["slate"] = _wall("wall_slate", (.175, .200, .235), rough=.42, joint_u=50.0); MT["brown"] = _wall("wall_brown", (.118, .100, .080), rough=.42, joint_u=50.0)
    MT["dark"] = _wall("wall_dark", (.058, .061, .068), rough=.30, joint_u=1.5, joint_v=4.2, joint=.7, var=.38)
    MT["dgrey"] = _wall("wall_dgrey", (.135, .137, .142), rough=.42, joint_u=1.2, joint_v=1.05, var=.08)
    MT["silver"] = _wall("wall_silver", (.40, .415, .43), rough=.34, joint_u=1.5, joint_v=1.2)
    MT["galv"] = _galv("galv")
    MT["galv_r"] = _galv("galv_rust", rust=.8)
    MT["galvb"] = _galv("galvb", (.50, .51, .505), .34, .80); MT["galvs"] = _galv("galvs", (.66, .665, .64), .24, .92)
    MT["cream"] = _paint("cream", (.56, .47, .24), .5, .2); MT["yellowp"] = _paint("yellowp", (.55, .36, .05), .45, .15); MT["tankc"] = _paint("tankc", (.72, .70, .655), .38, .14)
    m, g, done = material("openg"); u, v, _ = g.xyz(g.uv()); ln = grid_lines(g, u, v, .040, .10, .0075, .011); done(g.smix(ln, g.transparent(), g.principled((.30, .31, .32), .5, .5))); MT["openg"] = m
    MT["rack"] = _galv("rack", (.36, .375, .39), .48, .55, rust=.25)
    MT["wsteel"] = _paint("wsteel", (.62, .635, .63), .40, .22)
    MT["screen"] = _wall("screen", (.42, .43, .425), joint_u=1.0, joint_v=6.0)
    MT["yellow"] = _paint("yellow", (.62, .36, .035), .5, .30)
    MT["red"] = _paint("redp", (.45, .030, .022), .45, .2)
    MT["blue"] = _paint("bluep", (.19, .235, .265), .45, .25)
    MT["black"] = _paint("blackp", (.018, .018, .020), .6, .1)
    MT["grate"] = _galv("grate", (.24, .25, .26), .55, .4)
    MT["deck"] = deck(base=(.47, .455, .42)); MT["deckh"] = deck("deck_hero", True)
    MT["grey"] = _paint("greyp", (.30, .31, .32), .5, .2)
    MT["proof"] = corrugated("pent_roof", (.63, .625, .60), .45, 0)
    MT["proof2"] = corrugated("pent_roof2", (.63, .625, .60), .45, 1)
    MT["pwall"] = pent_wall()
    MT["ledge"] = concrete("ledge", (.150, .100, .062), .1, .9); MT["frit"] = frit(); MT["conep"] = _paint("conep", (.75, .11, .02), .5, .15)
    MT["pallet"] = _paint("pallet", (.30, .20, .11), .8, .3); MT["tarp"] = _paint("tarp", (.045, .16, .42), .45, .12); MT["hose"] = _paint("hosep", (.10, .16, .27), .4, .1); MT["ledrim"] = lampface("ledrim", (1.0, .97, .92), 5.0)
    MT["tag"] = text_plate("tag", ["SEX-4071"], (512, 240), scale=.62); MT["stencil"] = text_plate("stencil", ["R4  C07"], (1024, 296), (232, 228, 214), (232, 228, 214), .6, True, .92)
    MT["soil"] = concrete("soil", (.15, .105, .07), .1, .95); MT["gravel"] = concrete("gravel", (.235, .215, .185), .12, .92); MT["bank"] = lawn("bank", (.050, .072, .022), (.120, .110, .045)); MT["stone"] = concrete("stone", (.25, .24, .22), .2, .6); MT["stoneb"] = concrete("stoneb", (.26, .19, .16), .2, .6); MT["stonec"] = concrete("stonec", (.13, .15, .125), .2, .55)
    for k, c, me in (("white", (.62, .63, .63), 0), ("white2", (.58, .575, .55), 0), ("silver", (.38, .39, .40), .5), ("grey", (.10, .105, .11), .4), ("black", (.012, .012, .014), 0), ("red", (.30, .020, .018), .1), ("blue", (.020, .045, .15), .2), ("beige", (.36, .31, .24), .3)): MT["cp_" + k] = carpaint("cp_" + k, c, me)
    m, g, done = material("carglass"); done(g.principled((.012, .014, .016), .05, spec=.6)); MT["carglass"] = m
    MT["headdim"] = lampface("headdim", (1.0, .95, .86), 7.0, fade=CARFADE); MT["taildim"] = lampface("taildim", (1.0, .03, .012), 7.0, fade=CARFADE); MT["lens"] = _paint("lensp", (.16, .15, .15), .2, .05)
    MT["frp"] = scrubber_shell()
    MT["asphalt"] = asphalt(); MT["asphalt2"] = asphalt("asphalt2", (.085, .085, .086), 3.2)
    MT["pw"], MT["py"], MT["pg"] = road_paint("paint_w", (.62, .62, .60)), road_paint("paint_y", (.60, .33, .03)), road_paint("paint_g", (.035, .22, .13))
    MT["pr"] = road_paint("paint_r", (.42, .055, .060)); MT["sgreen"] = lampface("sgreen", (.03, 1.0, .50), 60.0); MT["sred"] = lampface("sred", (1.0, .03, .012), 60.0); MT["pavers"] = pavers(); MT["concrete"] = concrete(); MT["kerb"] = concrete("kerb", (.40, .395, .38), .2)
    MT["ground"] = ground(); MT["lawn"] = lawn(); MT["sedum"] = lawn("sedum", (.070, .080, .022), (.130, .110, .040))
    MT["leafA"] = leaf("leafA", (.070, .108, .036), (.185, .250, .080))
    MT["leafB"] = leaf("leafB", (.096, .146, .044), (.235, .305, .095))
    MT["leafC"] = leaf("leafC", (.108, .130, .052), (.255, .260, .112))
    MT["bark"] = bark(); MT["wetline"] = _paint("wetline", (.026, .024, .020), .30, .3)
    MT["lake"] = water("water_lake", 30.0, .050, (.012, .028, .026), .6, gust=(.25, 2.0))
    MT["glass"] = glass("glass_win", (.80, .88, .90)); MT["teal"] = glass("glass_teal", (.70, .86, .86), 1.25); MT["cglass"] = glass("glass_canopy", (.62, .72, .72), 1.2, .08)
    MT["room"] = interior()
    MT["pv"] = pv()
    MT["tank"] = _paint("tankwhite", (.70, .71, .71), .35, .12)
    MT["net"] = concrete("net", (.060, .085, .120), .45, .9); MT["rust"] = _galv("rustst", (.22, .15, .11), .7, .2, rust=.9)
    MT["ledw"] = lampface("ledw", (1.0, .72, .42), 17.0, mirror=.15); MT["timberc"] = _paint("timberc", (.34, .23, .14), .5, .25); [MT.__setitem__("no" + q, text_plate("no" + q, [q], (256, 256), (236, 238, 236), (30, 32, 35), .5, False, .80)) for q in ("51", "52", "53", "55", "57", "58", "60", "61")]
    MT["led"] = lampface("led", (1.0, .97, .92), 60.0); MT["ledsoft"] = lampface("ledsoft", (1.0, .97, .92), 9.0)
    MT["warm"] = lampface("warmlamp", (1.0, .60, .28), 45.0); MT["beacon"] = lampface("beacon", (1.0, .035, .012), 80.0)
    MT["head"] = lampface("headlamp", (1.0, .95, .86), 90.0, fade=CARFADE); MT["tail"] = lampface("taillamp", (1.0, .025, .010), 26.0, fade=CARFADE)
    return MT
