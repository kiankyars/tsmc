"""The pond: a calm dark mirror in a lawn bowl, stones along the water, a garden path."""
import math
import numpy as np
import bpy
from fab.geo import Build, spheres
from . import exterior_plan as P
from .exterior_nodes import material
from .exterior_bld import pol, BOWL, CANOPY



def wall_w(deg):
    """1 where the arcade faces the water, 0 on the open lawn side."""
    deg = np.where(deg < -90, deg + 360, deg); return P.smooth(deg, CANOPY["a0"] - 6, CANOPY["a0"] + 12) * (1 - P.smooth(deg, CANOPY["a1"] - 14, CANOPY["a1"] + 7))


def bowl_z(r, a):
    """Height of the lawn round the water, and the arcade weight."""
    wall = wall_w(np.degrees(a)); rs = P.shore_r(a); t = np.clip((r - rs) / (79.0 - rs), 0, 1); t2 = np.clip((r - rs) / (93.0 - rs), 0, 1)
    low = BOWL + .16 + .56 * t ** .7
    hi = BOWL + .16 + (-BOWL - .12) * (t2 * t2 * (3 - 2 * t2) * .6 + .4 * t2)
    return np.where(r < rs, BOWL - .9 * np.clip((rs - r) / 7, 0, 1) - .02, low * wall + hi * (1 - wall)), wall


def _walk():
    t = np.linspace(math.radians(120), math.radians(292), 150); off = 9.5 + 3.4 * np.sin(t * 2.3 + 1.2) + 5.0 * P.smooth(np.degrees(t), 150, 215) * (1 - P.smooth(np.degrees(t), 235, 285)); return t, P.shore_r(t) + off


def walk():
    """Centre line of the footpath on the lawn side of the water."""
    t, rp = _walk(); return pol(rp, np.degrees(t))


def bowl(T):
    b = Build(); a = np.linspace(-math.pi, math.pi, 481); rs = P.shore_r(a); n = len(a)
    k = np.r_[np.linspace(-8, 4, 25)]; R = np.stack([0 * rs, rs * .5] + [rs + v for v in k] + [rs + 4 + (79.0 - rs - 4) * t for t in np.linspace(.06, 1, 15)] + [np.full(n, v) for v in np.linspace(80.5, 94, 10)]); A = np.broadcast_to(a, R.shape); Z, W = bowl_z(R, A)
    lump = .05 * np.sin(A * 37 + R * .7) * np.sin(R * .9 + 2 * A) * np.clip((R - rs - .5) / 4, 0, 1); Z = Z + lump
    X, Y = R * np.cos(A), R * np.sin(A); j = 2 + len(k) + 15; b.grid(X[:j], Y[:j], Z[:j], T["lawn"])
    Wm = W[-1] < .02
    for i in range(n - 1):
        if Wm[i] or Wm[i + 1]:
            sl = slice(j - 1, len(R)); q = np.stack([np.stack([X[sl, i], Y[sl, i], Z[sl, i]], 1), np.stack([X[sl, i + 1], Y[sl, i + 1], Z[sl, i + 1]], 1)], 0); b.quads(np.stack([q[0, :-1], q[0, 1:], q[1, 1:], q[1, :-1]], 1), T["lawn"])
    zt = Z[j - 1]                                                      # retaining wall where the lawn stops below the road
    for i in range(n - 1):
        if W[-1, i] > .02 or W[-1, i + 1] > .02:
            if CANOPY["a0"] + 1.5 < math.degrees(a[i]) < CANOPY["a1"] - 1.5: continue
            p, q = (X[j - 1, i], Y[j - 1, i]), (X[j - 1, i + 1], Y[j - 1, i + 1]); b.quads([[(*q, zt[i + 1] - .3), (*p, zt[i] - .3), (*p, .95), (*q, .95)]], T["concrete"])
    # rounded river boulders all along the water
    rng = np.random.default_rng(2); m = 3600; an = rng.uniform(-math.pi, math.pi, m); rr = P.shore_r(an) + rng.normal(.30, .42, m); s = rng.uniform(.18, .62, m) * (1 + .5 * (rng.random(m) < .06)); zz = np.where(rr < P.shore_r(an), BOWL, bowl_z(rr, an)[0])
    a3 = rng.uniform(0, 3.14, m); c, sn = np.cos(a3), np.sin(a3); O = 0 * c; Rm = np.stack([np.stack([c, -sn, O], 1), np.stack([sn, c, O], 1), np.stack([O, O, O + 1], 1)], 1)
    for q, mt in enumerate(("stone", "stoneb", "stonec")): w = np.arange(m) % 3 == q; b.boxes(np.c_[rr * np.cos(an), rr * np.sin(an), zz + s * .10][w], np.c_[s, s * rng.uniform(.65, .95, m), s * rng.uniform(.5, .8, m)][w], T[mt], s[w] * .24, rot=Rm[w])
    # garden path across the lawn side, stepping stones of light
    t, rp = _walk()
    for s0, s1, mt, dz in ((-.9, .9, "pavers", .05), (-1.05, -.9, "kerb", .10), (.9, 1.05, "kerb", .10)):
        z0, z1 = bowl_z(rp + s0, t)[0] + dz, bowl_z(rp + s1, t)[0] + dz; p0, p1 = pol(rp + s0, np.degrees(t)), pol(rp + s1, np.degrees(t)); A_, B_ = np.c_[p0, z0], np.c_[p1, z1]; b.quads(np.stack([A_[:-1], B_[:-1], B_[1:], A_[1:]], 1), T[mt])
    b.object("bowl"); return np.c_[pol(rp - 1.35, np.degrees(t)), bowl_z(rp - 1.35, t)[0]][3::6]


def reach(g, x, y, ix, iy):
    """Metres of water between a point and the far shore, in the direction we look (the shore as its plain ellipse)."""
    (A, B), (cx, cy), t = P.LAKE_AX, P.LAKE_C, math.radians(P.LAKE_ROT); ct, st = math.cos(t), math.sin(t); h = g.m("SQRT", g.add(g.add(g.mul(ix, ix), g.mul(iy, iy)), 1e-9)); dx, dy = g.div(g.mul(ix, -1.0), h), g.div(g.mul(iy, -1.0), h)
    turn = lambda a, b: (g.div(g.add(g.mul(a, ct), g.mul(b, st)), A), g.div(g.sub(g.mul(b, ct), g.mul(a, st)), B)); u, v = turn(g.sub(x, cx), g.sub(y, cy)); du, dv = turn(dx, dy)
    a, b, c = g.add(g.mul(du, du), g.mul(dv, dv)), g.add(g.mul(u, du), g.mul(v, dv)), g.sub(g.add(g.mul(u, u), g.mul(v, v)), 1.0)
    return g.max(g.div(g.sub(g.m("SQRT", g.max(g.sub(g.mul(b, b), g.mul(a, c)), 0.0)), b), a), 0.0)


def mirror(name="water_pond", wind=28.0, pond=True, size=1.0):
    """Still water. A pond this small, seen this steeply, would show an empty patch of zenith; what makes it water to the eye is the picture a visitor at the railing
    gets. So the mirrored ray starts almost level at the far shore and reaches its true height 65 m further out: the arcade, the lit floors and the dark tower stand
    upside down on the far and the right side, as far into the water as they are high, and the evening sky lies in front of them. Two slow swells make the picture waver,
    the finest ripples are a roughness and never a normal, so nothing can glitter or crawl; a breath of wind dulls a patch or two. No colour and no light of its own."""
    m, g, done = material(name); x, y, _ = g.xyz(g.pos()); ds, tm = g.attr("ds"), g.time(); a = math.radians(wind); ca, sa = math.cos(a), math.sin(a)
    u, v = g.add(g.mul(x, ca), g.mul(y, sa)), g.sub(g.mul(y, ca), g.mul(x, sa)); lee = g.remap(ds, .5, 26.0 * size, 0, 1, True); ix, iy, iz = g.xyz(g.geo("Incoming")); flat = g.m("SQRT", g.add(g.add(g.mul(ix, ix), g.mul(iy, iy)), 1e-9))
    paw = g.mul(g.remap(g.noise(g.vec(g.mul(g.sub(u, g.mul(tm, .22)), .012 / size), g.mul(v, .034 / size), g.mul(tm, .006)), 1.0, 2.0, .45), .47, .70, 0, 1, True), g.remap(ds, 4.0, 20.0 * size, 0, 1, True))       # where the evening air touches the surface

    def swell(L, sp, e, seed, k):
        q = lambda du, dv: g.noise(g.vec(g.div(g.add(g.sub(u, g.mul(tm, sp)), du), L), g.div(g.add(v, dv), L * 1.9), g.add(seed, g.mul(tm, sp / L * .30))), 1.0, 1.0, .4)
        n0 = q(0.0, 0.0); return g.mul(g.div(g.sub(q(e, 0.0), n0), e / L), k), g.mul(g.div(g.sub(q(0.0, e), n0), e / L), k)
    (a1, b1), (a2, b2) = swell(6.5, .32, .9, 3.1, .0062), swell(2.3, .22, .35, 9.7, .0042); amp = g.fmix(lee, .45, 1.0); su, sv = g.mul(g.add(a1, a2), amp), g.mul(g.add(b1, b2), amp)
    if pond:
        s = reach(g, x, y, ix, iy); up = g.mul(iz, g.min(g.add(.05, g.div(s, 65.0)), 1.0)); k = g.remap(s, 25.0, 105.0, 0, 1, True); ro = g.fmix(g.remap(s, 0.0, 60.0), .050, .084)
    else: up = g.max(g.mul(iz, .62), g.mul(flat, .15)); k = g.remap(ds, 10.0, 70.0, .1, .7, True); ro = .075
    half = g.v("NORMALIZE", g.v("ADD", g.geo("Incoming"), g.v("NORMALIZE", g.vec(g.mul(ix, -1.0), g.mul(iy, -1.0), up))))
    nrm = g.v("NORMALIZE", g.v("ADD", half, g.vec(g.mul(g.sub(g.mul(su, ca), g.mul(sv, sa)), -1.0), g.mul(g.add(g.mul(su, sa), g.mul(sv, ca)), -1.0), 0.0)))
    R = g.remap(g.div(iz, flat), .42, .82, .36, .24) if pond else .30; tint = g.vscale(g.mix(k, (1.0, .84, .81) if pond else (1.0, .92, .92), (.60, .72, .92)), g.fmix(paw, 1.17 if pond else 1.08, .98 if pond else .84))                       # rose where the low sky is mirrored, blue towards our feet
    body = g.vscale((.013, .021, .018), g.remap(g.noise(g.vec(x, y, 0.0), .05, 3, .55), .3, .7, .75, 1.3)); shoal = g.m("EXPONENT", g.mul(g.max(ds, 0.0), -.75)); body = g.mix(g.mul(shoal, .55), body, (.050, .046, .034))      # the bed shows through for the first metre
    return done(g.smix(R, g.diffuse(body), g.glossy(tint, g.add(ro, g.mul(paw, .075)), nrm)))


def pond(T):
    T["pond"] = mirror(); a = np.linspace(-math.pi, math.pi, 361); rs = P.shore_r(a) + .55; t = np.r_[np.linspace(0, .8, 9), 1 - .2 * (1 - np.linspace(0, 1, 13)[1:]) ** 1.6]; R = t[:, None] * rs[None]; A = np.broadcast_to(a, R.shape)
    b = Build(); b.grid((R * np.cos(A))[::-1], (R * np.sin(A))[::-1], np.full(R.shape, BOWL), T["pond"]); o = b.object("pond"); me = o.data; n = len(me.vertices); co = np.zeros(n * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    at = me.attributes.new("ds", "FLOAT", "POINT"); at.data.foreach_set("value", (P.shore_r(np.arctan2(co[:, 1], co[:, 0])) - np.hypot(co[:, 0], co[:, 1])).astype(np.float32))
    b = Build(); L = lambda d, z: np.c_[(P.shore_r(a) + d) * np.cos(a), (P.shore_r(a) + d) * np.sin(a), z]; q0, q1 = L(-.35, np.full(361, BOWL + .012)), L(.95, bowl_z(P.shore_r(a) + .95, a)[0] + .03); q0, q1 = q0[::-1], q1[::-1]           # wet gravel: the thin dark line where water meets land
    b.quads(np.stack([q0[:-1], q0[1:], q1[1:], q1[:-1]], 1), T["wetline"]); b.object("waterline"); return o


def light_ring(T, col, scale=1.0):
    """Gone: the coloured ring round the water. Kept as a name because the shot calls it."""
    return []


def fog(T, layers=0):
    """Gone: the mist on the water."""
