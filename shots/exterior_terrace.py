"""Roof gardens on the two lower terraces of the curved office: timber lookout, planters, benches lit from below, parasols, a pergola."""
import math
import numpy as np
from .exterior_nodes import material
from .exterior_bld import pol

D2R = math.pi / 180
ZB, ZC = 22.12, 13.32
# planters: (r0, r1, a0, a1, z, density of trees)
BEDS = [(126.4, 130.6, 52.0, 56.3, ZB, 1), (126.4, 130.6, 57.9, 62.6, ZB, 1), (134.2, 139.4, 51.3, 57.6, ZB, 2), (134.2, 139.4, 59.4, 65.0, ZB, 2),
        (120.6, 124.0, 38.8, 43.0, ZC, 1), (120.6, 124.0, 44.8, 48.6, ZC, 1), (126.8, 129.8, 38.6, 48.8, ZC, 1.4)]
STRIPS = [(118.1, 119.5, 67.4, 88.6, ZB), (113.6, 114.8, 51.4, 95.6, ZC)]                       # narrow planting along the parapets
H = .46


def timber(name="timber", base=(.215, .120, .062)):
    """Hardwood boards, silvered here and there. UV in metres, boards run along u."""
    m, g, done = material(name); u, v, _ = g.xyz(g.uv()); q = g.div(v, .145); k = g.floor(q); f = g.frac(q)
    gap = g.max(g.lt(f, .055), g.lt(g.frac(g.div(g.add(u, g.mul(g.white(g.vec(k, 1.0, 2.0)), 3.6)), 3.6)), .0025))
    tone = g.remap(g.white(g.vec(k, g.floor(g.div(g.add(u, g.mul(g.white(g.vec(k, 1.0, 2.0)), 3.6)), 3.6)), 5.0)), 0, 1, .66, 1.28)
    gr = g.noise(g.vec(g.mul(u, 1.4), g.mul(v, 42.0), k), 1.0, 3, .6); worn = g.noise(g.pos(), .7, 4, .6)
    c = g.vscale(base, g.mul(tone, g.remap(gr, .3, .7, .82, 1.15))); c = g.mix(g.remap(worn, .45, .75, 0, .45), c, (.20, .180, .155)); c = g.mix(gap, c, (.012, .010, .009))
    return done(g.principled(c, g.remap(worn, .3, .7, .42, .66), spec=.5))


def sector(b, top, side, r0, r1, a0, a1, z0, z1, step=.8):
    """Raised piece of a ring. Top UV in metres along and across the arc."""
    n = max(1, int(abs(a1 - a0) * D2R * r1 / step)); A = np.linspace(a0, a1, n + 1); p, q = pol(r0, A), pol(r1, A); h = lambda c, z: np.c_[c, np.full(len(c), z)]
    s = A * D2R * (r0 + r1) / 2; o = 0 * s; uv = np.stack([np.c_[s[:-1], o[1:]], np.c_[s[:-1], o[1:] + r1 - r0], np.c_[s[1:], o[1:] + r1 - r0], np.c_[s[1:], o[1:]]], 1)
    b.quads(np.stack([h(p[:-1], z1), h(q[:-1], z1), h(q[1:], z1), h(p[1:], z1)], 1), top, uv)
    if z1 - z0 > .02:
        b.quads(np.stack([h(q[:-1], z0), h(q[1:], z0), h(q[1:], z1), h(q[:-1], z1)], 1), side); b.quads(np.stack([h(p[1:], z0), h(p[:-1], z0), h(p[:-1], z1), h(p[1:], z1)], 1), side)
        b.quads([[(*p[0], z0), (*q[0], z0), (*q[0], z1), (*p[0], z1)], [(*q[-1], z0), (*p[-1], z0), (*p[-1], z1), (*q[-1], z1)]], side)


def bed(b, T, r0, r1, a0, a1, z):
    k = .20; d = math.degrees(k / r0); sector(b, T["wsteel"], T["wsteel"], r0, r1, a0, a1, z, z + H); sector(b, T["soil"], T["soil"], r0 + k, r1 - k, a0 + d, a1 - d, z, z + H + .012)


def bench(b, T, r0, a0, a1, z, lamps):
    """Timber seat along a planter with a warm line of light under its front edge."""
    sector(b, T["timber"], T["timber"], r0, r0 + .52, a0, a1, z + .40, z + .47); sector(b, T["rack"], T["rack"], r0 + .14, r0 + .52, a0 + .05, a1 - .05, z, z + .40)
    n = max(2, int((a1 - a0) * D2R * r0 / .9)); A = np.linspace(a0 + .05, a1 - .05, n + 1); p, q = pol(r0 + .05, A), pol(r0 + .13, A)
    b.quads(np.stack([np.c_[p[:-1], np.full(n, z + .395)], np.c_[p[1:], np.full(n, z + .395)], np.c_[q[1:], np.full(n, z + .33)], np.c_[q[:-1], np.full(n, z + .33)]], 1), T["ledwt"])
    L = (a1 - a0) * D2R * r0; m = max(1, int(L / 2.4))
    for a in a0 + (np.arange(m) + .5) * (a1 - a0) / m: c = pol(r0 - .55, a); lamps.append((c[0], c[1], z + .62, 0, 0, "seat"))


def parasol(b, T, x, y, z, r=1.55, rot=0.0):
    b.cyls([[x, y, z]], [[x, y, z + 2.75]], .032, T["rack"], 8); b.cyls([[x, y, z]], [[x, y, z + .09]], .34, T["concrete"], 16)
    if int(rot * 10) % 4 == 1: b.lathe([(.05, 1.05), (.15, 1.2), (.17, 1.7), (.11, 2.4), (.03, 2.85)], T["canvas2"], 14, center=(x, y, z))                       # folded for the night
    else:
        a = rot + np.arange(9) * math.pi / 4; e = np.c_[x + r * np.cos(a), y + r * np.sin(a), np.full(9, z + 2.22)]; t = np.array([x, y, z + 2.80]); m = e * .52 + t * .48 - [0, 0, .045]; e2 = e - [0, 0, .20]                # eight sagging panels in two tones, a valance
        for q, mt in ((slice(0, None, 2), "canvas"), (slice(1, None, 2), "canvas2")):
            b.quads(np.stack([e[:-1], e[1:], m[1:], m[:-1]], 1)[q], T[mt]); b.quads((np.stack([m[:-1], m[1:], np.broadcast_to(t, (8, 3)), np.broadcast_to(t, (8, 3))], 1) + np.array([[0, 0, 0], [0, 0, 0], [.004, 0, 0], [-.004, 0, 0]]))[q], T[mt]); b.quads(np.stack([e2[:-1], e2[1:], e[1:], e[:-1]], 1)[q], T[mt])
        b.cyls(e[:-1] + [0, 0, .03], m[:-1] + [0, 0, .035], .028, T["char"], 5); b.cyls(m[:-1] + [0, 0, .035], np.broadcast_to(t, (8, 3)) + [0, 0, .035], .028, T["char"], 5); b.cyls([t], [t + [0, 0, .16]], .05, T["char"], 8)
    b.cyls([[x, y, z + .70]], [[x, y, z + .74]], .44, T["wsteel"], 20)
    for k in range(4): u = rot + .5 + k * math.pi / 2; c = (x + .78 * math.cos(u), y + .78 * math.sin(u)); b.cyls([[*c, z]], [[*c, z + .45]], .19, T["timber"], 12)


def bollard(b, T, r, a, z, lamps):
    c = pol(r, a); b.cyls([[*c, z]], [[*c, z + .92]], .055, T["rack"], 10); b.cyls([[*c, z + .92]], [[*c, z + .97]], .075, T["ledwt"], 12, False); b.cyls([[*c, z + .97]], [[*c, z + 1.0]], .085, T["rack"], 12); lamps.append((c[0], c[1], z + 1.02, 0, 0, "seat"))


def build(b, T, lamps):
    from .exterior_mats import lampface, _paint
    T["timber"] = T.get("timber") or timber(); T["canvas"] = T["tankc"]; T["canvas2"] = _paint("canvas2", (.33, .31, .27), .7, .1); T["ledwt"] = lampface("ledwt", (1.0, .70, .38), 34.0, fade=(240.0, 420.0))      # centimetre strips: from afar only their glow on the floor is left, or they would flicker
    for r0, r1, a0, a1, z, _ in BEDS:
        bed(b, T, r0, r1, a0, a1, z); m = max(2, int((a1 - a0) * D2R * r0 / 4.5))
        for a in a0 + (np.arange(m) + .5) * (a1 - a0) / m: c = pol(r0 + .5, a); lamps.append((c[0], c[1], z + H + .12, 0, 0, "plant"))
    for r0, r1, a0, a1, z in STRIPS: bed(b, T, r0, r1, a0, a1, z)
    rails(b, T)
    # upper terrace: paving, a lookout over the lake, a way through to the wing behind
    sector(b, T["pavers"], T["pavers"], 117.6, 140.4, 50.6, 65.8, ZB, ZB + .012); sector(b, T["timber"], T["timber"], 118.0, 123.8, 51.2, 64.8, ZB, ZB + .16)
    sector(b, T["pavers"], T["pavers"], 119.7, 122.6, 66.2, 89.2, ZB, ZB + .012)
    for a0, a1 in ((52.1, 56.2), (58.0, 62.5)): bench(b, T, 125.8, a0, a1, ZB, lamps)
    bench(b, T, 133.6, 51.5, 57.4, ZB, lamps); bench(b, T, 133.6, 59.6, 64.8, ZB, lamps)
    for a in (53.0, 55.4, 57.8, 60.2, 62.6): parasol(b, T, *pol(121.4 + .5 * math.sin(a), a), ZB + .16, 1.55, a)
    for a in (51.4, 57.0, 63.8): bollard(b, T, 124.6, a, ZB, lamps)
    for a in (58.5, 65.4): bollard(b, T, 138.6, a, ZB, lamps)
    for a in np.arange(68, 89, 3.4): bollard(b, T, 119.75, a, ZB, lamps)
    # lower terrace: timber deck with a pergola
    sector(b, T["pavers"], T["pavers"], 113.1, 130.4, 37.6, 49.5, ZC, ZC + .012); sector(b, T["timber"], T["timber"], 113.6, 118.6, 38.2, 48.8, ZC, ZC + .16); sector(b, T["pavers"], T["pavers"], 115.0, 116.6, 50.4, 96.4, ZC, ZC + .012)
    for a0, a1 in ((38.9, 42.9), (44.9, 48.5)): bench(b, T, 120.0, a0, a1, ZC, lamps)
    bench(b, T, 126.2, 39.0, 48.4, ZC, lamps)
    for a in (45.2, 47.4): parasol(b, T, *pol(115.8, a), ZC + .16, 1.55, a)
    for a in (43.9, 49.2): bollard(b, T, 122.4, a, ZC, lamps)
    for a in np.arange(52, 96, 3.6): bollard(b, T, 115.05, a, ZC, lamps)
    A = np.linspace(38.7, 43.7, 4)
    for r in (114.2, 118.0):
        for a in A: c = pol(r, a); b.boxes([[*c, ZC + 1.45]], [[.14, .14, 2.6]], T["wsteel"], .01, rotz=math.radians(a))
        p = np.c_[pol(r, A), np.full(4, ZC + 2.78)]; d = np.diff(p, axis=0); b.boxes((p[1:] + p[:-1]) / 2, np.c_[np.linalg.norm(d, axis=1) + .2, np.full(3, .12), np.full(3, .18)], T["wsteel"], .01, rotz=np.arctan2(d[:, 1], d[:, 0]))
    s = np.arange(38.4, 44.0, .19); b.boxes(np.c_[pol(116.1, s), np.full(len(s), ZC + 2.94)], [[4.6, .055, .14]], T["timber"], .004, rotz=np.radians(s))
    for a in (40.0, 42.4): c = pol(116.1, a); b.boxes([[*c, ZC + 2.80]], [[1.6, .06, .05]], T["ledwt"], .004, rotz=math.radians(a + 90)); lamps.append((c[0], c[1], ZC + 2.7, 0, 0, "seat"))


def rails(b, T):
    for r, a0, a1, z in ((117.75, 50.9, 65.6, ZB), (113.25, 37.9, 49.4, ZC), (113.3, 50.6, 96.0, ZC), (117.8, 66.4, 89.0, ZB)):
        n = max(2, int((a1 - a0) * D2R * r / 1.5)); A = np.linspace(a0, a1, n + 1); c = pol(r, A); p = np.c_[c, np.full(n + 1, z + 1.18)]; b.cyls(p[:-1], p[1:], .035, T["wsteel"], 6); b.cyls(p[:-1] - [0, 0, .45], p[1:] - [0, 0, .45], .018, T["rack"], 5); b.cyls(np.c_[c, np.full(n + 1, z)], p, .025, T["wsteel"], 6)


def greens(F):
    """Shrubs, grasses and small multi-stem trees for the planters."""
    from .exterior_detail import slab_greens
    slab_greens(F)
    r_ = np.random.default_rng(31)
    for r0, r1, a0, a1, z, dens in BEDS:
        ar = (r1 - r0) * (a1 - a0) * D2R * r0; n = int(ar * 1.15); a = r_.uniform(a0 + .35, a1 - .35, n); r = r_.uniform(r0 + .55, r1 - .55, n); x, y = r * np.cos(a * D2R), r * np.sin(a * D2R); w = np.sin(a * 2.1 + r0) + r_.normal(0, .5, n); k = w > .1
        F.add("shrub", x[k], y[k], z + H, (.42, .85)); F.add("grass", x[~k], y[~k], z + H, (.8, 1.5), .12)
        m = max(2, int(ar / 16 * dens)); a = a0 + .7 + (a1 - a0 - 1.4) * (np.arange(m) + r_.uniform(.25, .75, m)) / m; r = r_.uniform(r0 + 1.3, r1 - 1.3, m); F.add(["oval", "tier"], r * np.cos(a * D2R), r * np.sin(a * D2R), z + H - .05, (.34, .52), .04)
        m = max(1, int(ar / 30)); a = r_.uniform(a0 + .8, a1 - .8, m); r = r_.uniform(r0 + 1.2, r1 - 1.2, m); F.add("scrub", r * np.cos(a * D2R), r * np.sin(a * D2R), z + H, (.5, .85))
    for r0, r1, a0, a1, z in STRIPS:
        a = np.arange(a0 + .3, a1 - .3, .52); F.add(["shrub", "hedge", "grass"], *(pol((r0 + r1) / 2, a).T + r_.normal(0, .08, (2, len(a)))), z + H, (.40, .68), .06, rot=(a + 90) * D2R)
