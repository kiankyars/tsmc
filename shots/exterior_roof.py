"""Roof plant. A kit is one full roof in local coordinates: u 0..250 along the long side, v 0..186 along the ducts, z 0 = deck.

Big sheet-metal runs are welded into one mesh per kit; everything that repeats (scrubbers, lamps, screens, cones) is an instance.
"""
import math
import numpy as np
import bpy
from fab.geo import Build, fillet_path
from . import exterior_mats as X
from .exterior_nodes import sparkle

LU, LV = 250.0, 186.0


# --------------------------------------------------------------------------------------------- ducts
def duct(b, T, pts, r, mat="galv", ring=2.9, segs=20, fillet=None, off=0.0, caps=True, ringmat=None, rw=.07, rh=.045):
    """Round sheet-metal duct with flanged joints. r may be one radius or one per point (then no fillets)."""
    P = np.asarray(pts, float)
    if np.ndim(r) == 0:
        Q = fillet_path(P, fillet if fillet else r * 1.6, 7) if len(P) > 2 else P
        b.tube(Q, r, T[mat], segs, 0, caps)
        R = np.full(len(Q), float(r))
    else:
        Q, R = P, np.asarray(r, float); b.tube(Q, R, T[mat], segs, 0, caps)
    d = np.diff(Q, axis=0); L = np.linalg.norm(d, axis=1); s = np.r_[0, np.cumsum(L)]
    if ring and s[-1] > ring:
        t = np.arange(ring * .5 + off % ring, s[-1] - .2, ring)
        i = np.clip(np.searchsorted(s, t) - 1, 0, len(d) - 1); f = (t - s[i]) / L[i]
        c = Q[i] + d[i] * f[:, None]; dn = d[i] / L[i][:, None]; rr = R[i] + (R[i + 1] - R[i]) * f
        b.cyls(c - dn * rw / 2, c + dn * rw / 2, rr + rh, T[ringmat or mat], segs)
    return s[-1]




def rack(b, T, u0, u1, v, z, mat="rack", post=.18, braces=True):
    """Portal frames under a duct bundle at every v."""
    v = np.asarray(v, float); n = len(v)
    for u in (u0, u1):
        b.boxes(np.c_[np.full(n, u), v, np.full(n, z / 2)], [[post, post, z]], T[mat], .012)
        b.boxes(np.c_[np.full(n, u), v, np.full(n, .02)], [[.42, .42, .04]], T[mat], .008)
        b.boxes(np.c_[np.full(n, u), v, np.full(n, .10)], [[.62, .62, .14]], T["concrete"], .02)
    b.boxes(np.c_[np.full(n, (u0 + u1) / 2), v, np.full(n, z + .09)], [[u1 - u0 + .5, .16, .20]], T[mat], .012)
    if braces and n > 1:
        for u in (u0, u1):
            k = np.arange(0, n - 1, 4)
            b.cyls(np.c_[np.full(len(k), u), v[k], np.full(len(k), .3)], np.c_[np.full(len(k), u), v[k + 1], np.full(len(k), z - .1)], .035, T[mat], 6)
        for u in (u0, u1): b.boxes([[u, (v[0] + v[-1]) / 2, z - .05]], [[.10, v[-1] - v[0], .14]], T[mat], .01)






def cable_tray(b, T, u, v0, v1, z, axis=0, w=.5):
    """Ladder tray with a lid on some lengths and cables showing on others."""
    f = (lambda x, y, zz: np.c_[x, y, zz]) if axis == 0 else (lambda x, y, zz: np.c_[y, x, zz])
    sz = (lambda a, c, d: [[a, c, d]]) if axis == 0 else (lambda a, c, d: [[c, a, d]])
    m, L = (v0 + v1) / 2, v1 - v0
    for s in (-1, 1): b.boxes(f([u + s * w / 2], [m], [z]), sz(.03, L, .10), T["rack"], .004)
    v = np.arange(v0 + .2, v1, .45); b.boxes(f(np.full(len(v), u), v, np.full(len(v), z - .03)), sz(w, .035, .025), T["rack"], .003)
    for k in range(6): b.boxes(f([u - w * .38 + k * w * .15], [m], [z + .012 + .008 * (k % 3)]), sz(.045, L - .1, .035), T["black"] if k % 4 else T["grey"], .006)
    q = np.arange(v0, v1 - 6, 18.0) + 3; b.boxes(f(np.full(len(q), u), q + 3, np.full(len(q), z + .07)), sz(w + .04, 6.5, .02), T["galv"], .004)
    p = np.arange(v0 + 1, v1, 3.0); b.boxes(f(np.full(len(p), u), p, np.full(len(p), z / 2 - .02)), sz(.06, .06, max(z - .04, .05)), T["rack"], .005)


# ----------------------------------------------------------------------------------------- roof furniture
def penthouse(b, T, u0, u1, v0, v1, h, rng, lamps, lit=.7):
    """Long low plant room: ribbed white roof, grey ribbed walls, flashings, doors, louvres, lamps."""
    b.quads([[(u0, v0, 0), (u1, v0, 0), (u1, v0, h), (u0, v0, h)], [(u1, v0, 0), (u1, v1, 0), (u1, v1, h), (u1, v0, h)], [(u1, v1, 0), (u0, v1, 0), (u0, v1, h), (u1, v1, h)], [(u0, v1, 0), (u0, v0, 0), (u0, v0, h), (u0, v1, h)]], T["pwall"])
    c = (u0 + u1) / 2; e = .35
    b.quads([[(u0 - e, v0 - e, h), (c, v0 - e, h + .45), (c, v1 + e, h + .45), (u0 - e, v1 + e, h)], [(c, v0 - e, h + .45), (u1 + e, v0 - e, h), (u1 + e, v1 + e, h), (c, v1 + e, h + .45)]], T["proof2"])
    for u in (u0 - e, u1 + e): b.boxes([[u, (v0 + v1) / 2, h - .06]], [[.10, v1 - v0 + 2 * e, .28]], T["wsteel"], .015)
    for v, s in ((v0 - e, 1), (v1 + e, -1)):
        b.quads([[(u0 - e, v, h - .2), (u1 + e, v, h - .2), (c, v, h + .45), (c, v, h + .45)][::s]], T["wsteel"]); b.boxes([[c, v, h - .10]], [[u1 - u0 + 2 * e, .08, .24]], T["wsteel"], .01)
    b.boxes([[c, (v0 + v1) / 2, h + .47]], [[.5, v1 - v0 + 2 * e, .06]], T["wsteel"], .01)
    b.boxes([[c, (v0 + v1) / 2, .12]], [[u1 - u0 + .16, v1 - v0 + .16, .24]], T["concrete"], .02)
    n = max(2, int((v1 - v0) / 14))
    for side, u in ((-1, u0), (1, u1)):
        for v in np.linspace(v0 + 5, v1 - 5, n) + rng.uniform(-2, 2, n):
            k = rng.random()
            if k < .4:
                b.boxes([[u + side * .03, v, 1.15]], [[.08, 1.0, 2.1]], T["grey"], .015); b.boxes([[u + side * .35, v, 2.45]], [[.7, 1.4, .06]], T["wsteel"], .01)
                lamps.append((u + side * .25, v + .9, 2.7, side, 0, "wall"))
            elif k < .8:
                b.boxes([[u + side * .04, v, 2.4]], [[.10, 3.0, 1.7]], T["grey"], .015); zz = np.arange(1.65, 3.2, .17); b.boxes(np.c_[np.full(len(zz), u + side * .11), np.full(len(zz), v), zz], [[.08, 2.8, .03]], T["wsteel"], .004)
        for v in np.arange(v0 + 3, v1 - 2, 6.3): b.cyls([[u + side * .1, v, .1]], [[u + side * .1, v, h - .1]], .055, T["wsteel"], 8)
    for v in rng.uniform(v0 + 6, v1 - 6, 3): b.cyls([[c + rng.uniform(-4, 4), v, h]], [[c, v, h + 1.6]], .018, T["rack"], 5)


def screen_run(place, u0, u1, v, n, rot, kind="screen"):
    """Parapet screen bays (5 m) between two points."""
    p, q = np.array([u0, v], float), np.array(u1, float)
    L = np.linalg.norm(q - p); k = max(1, int(round(L / 5.0))); d = (q - p) / L
    for i in range(k): c = p + d * (i + .5) * L / k; place.append((kind, *c, 0.0, rot, L / k / 5.0))


def handrail(b, T, pts, h=1.1, mat="yellow", toe=True):
    P = np.asarray(pts, float)
    for a, c in zip(P[:-1], P[1:]):
        L = np.linalg.norm(c - a)
        if L < .05: continue
        for z in (h, h * .52): b.cyls([a + [0, 0, z]], [c + [0, 0, z]], .024, T[mat], 7)
        n = max(1, int(round(L / 1.5))); q = a + (c - a) * np.linspace(0, 1, n + 1)[:, None]; b.cyls(q, q + [0, 0, h], .024, T[mat], 7)
        if toe: b.boxes([(a + c) / 2 + [0, 0, .06]], [[L, .012, .11]], T[mat], .002, rotz=math.atan2(c[1] - a[1], c[0] - a[0]))


def farm_lying(b, T, place, lamps, rng, u, v0, dr, n):
    """Three to four long cross-flow scrubbers side by side, a manifold across their heads, a pipe bridge over their tails."""
    m = max(3, int(round(sum(n) * .7))); p = 6.1; w = v0 + 3.4 + np.arange(m) * p; L = m * p + 1.0; c = u + dr * 5.6
    for v in w: place.append(("lying", c, v, 0.0, 0.0 if dr > 0 else math.pi, 1.0))
    uu = u - dr * 4.3; r = .95; duct(b, T, [(uu, w[0] - 3.4, .1), (uu, w[0] - 3.4, 1.9), (uu, w[-1] + 1.6, 1.9)], r, ring=1.9, fillet=r * 1.6, caps=False); flange(b, T, (uu, w[-1] + 1.6, 1.9), (0, 1, 0), r, "galv"); curb(b, T, uu, w[0] - 3.4, 2 * r + .6, 2 * r + .6, .22)
    for v in w: duct(b, T, [(uu, v, 1.9), (c - dr * 6.1, v, 1.9)], .60, ring=0, segs=20); b.boxes([[uu + dr * 1.35, v, 1.9]], [[.24, 1.44, 1.44]], T["rack"], .02)
    q = np.arange(w[0] - 1, w[-1] + 2, 4.8); b.boxes(np.c_[np.full(len(q), uu), q, np.full(len(q), .46)], [[r * 2.1, .16, .92]], T["rack"], .01)
    x = c + dr * 3.1; a, e = v0 + .2, v0 + L                                               # pipe bridge with legs between the vessels
    legs = np.r_[a, (w[1:] + w[:-1]) / 2, e]; k = len(legs)
    for s in (-.55, .55): b.boxes(np.c_[np.full(k, x + s), legs, np.full(k, 2.35)], [[.14, .14, 4.7]], T["rack"], .01); b.boxes([[x + s, (a + e) / 2, 4.62]], [[.10, e - a, .16]], T["rack"], .01)
    b.boxes(np.c_[np.full(k, x), legs, np.full(k, 4.62)], [[1.2, .12, .16]], T["rack"], .01); b.boxes(np.c_[np.full(k, x), legs, np.full(k, .10)], [[1.6, .5, .20]], T["concrete"], .025)
    for o, r_, mt in ((-.36, .11, "wsteel"), (-.08, .085, "galv"), (.16, .06, "galv"), (.40, .14, "galvb")): b.tube([(x + o, a - .5, .1), (x + o, a - .5, 4.72 + r_), (x + o, e + .5, 4.72 + r_), (x + o, e + .5, .1)], r_, T[mt], 12, max(.2, r_ * 1.7))
    for v in w: b.tube([(x - .36, v, 4.83), (x - .36, v, 3.7), (x - .36, v - .2, 3.3)], .045, T["galv"], 8, .12)
    x0, x1 = sorted((u - dr * 6.2, u + dr * 14.0)); y0, y1 = v0 - 1.4, v0 + L + 1.0
    for q0, q1, w0, w1 in ((x0, x1, y0, y0 + .2), (x0, x1, y1 - .2, y1), (x0, x0 + .2, y0, y1), (x1 - .2, x1, y0, y1)): b.box(q0, q1, w0, w1, 0, .24, T["concrete"], .02); b.box(q0, q1, w0, w1, .24, .255, T["yellow"], .004)
    for v in (w[1:] + w[:-1]) / 2: b.boxes([[c - dr * 2.0, v, .32]], [[8.4, .8, .04]], T["grate"], .005)
    lamps.append((x, v0 + L * .22, 5.3, -dr, 0, "flood")); lamps.append((x, v0 + L * .80, 5.3, -dr, 0, "flood"))
    for q in (.22, .80): b.cyls([[x, v0 + L * q, 4.6]], [[x, v0 + L * q, 5.5]], .04, T["wsteel"], 8); b.boxes([[x - dr * .1, v0 + L * q, 5.45]], [[.34, .42, .12]], T["ledrim"], .02)

def lying(T):
    """Cross-flow scrubber on a skid: ribbed box of cream plastic with a rounded top, inlet cone at -x, fan and stack at +x."""
    b = Build(); W, z0, z1, L = 1.38, .62, 3.35, 4.1; a = np.linspace(0, math.pi / 2, 7); c = .62
    half = np.r_[[(0, z0), (W, z0)], np.c_[W - c + c * np.cos(a), z1 - c + c * np.sin(a)], [(0, z1 + .02)]]; sec = np.r_[half, half[-2:0:-1] * [-1, 1]]; k = len(sec); j = (np.arange(k) + 1) % k
    def shell(x0, x1, s=1.0, mat="frp"):
        q = np.r_[sec] * s + [0, (1 - s) * (z0 + z1) / 2]; b.quads(np.stack([np.c_[np.full(k, x0), q], np.c_[np.full(k, x1), q], np.c_[np.full(k, x1), q[j]], np.c_[np.full(k, x0), q[j]]], 1)[:, ::-1], T[mat]); d = np.array([[1.0, 0, 0]])
        for x, sg in ((x0, -1), (x1, 1)): b.add(np.c_[np.full(k, x), q], np.tile(d * sg, (k, 1)), np.arange(k)[::sg], [k], T[mat])
    shell(-L, L)
    for x in np.linspace(-L, L, 8): shell(x - .045, x + .045, 1.045)
    b.boxes([[0, s * 1.15, .36] for s in (-1, 1)], [[2 * L + .8, .20, .30]], T["rack"], .02); b.boxes(np.c_[np.linspace(-L, L, 5), np.zeros(5), np.full(5, .36)], [[.16, 2.5, .24]], T["rack"], .01); b.boxes(np.c_[np.repeat(np.linspace(-L, L, 5), 2), np.tile([-1.15, 1.15], 5), np.full(10, .11)], [[.6, .6, .22]], T["concrete"], .03)
    b.cyls([[-L - 2.0, 0, 1.9]], [[-L, 0, 1.95]], .60, T["galvb"], 32, True, 1.12); b.cyls([[-L - .06, 0, 1.95]], [[-L + .02, 0, 1.95]], 1.26, T["galvb"], 32)
    b.cyls([[L, 0, 2.0]], [[L + .9, 0, 2.0]], 1.05, T["galvb"], 32, True, .78); b.cyls([[L + 1.45, -.52, 1.9]], [[L + 1.45, .52, 1.9]], 1.12, T["grey"], 34); b.boxes([[L + 1.45, 0, .55]], [[2.0, 1.7, .5]], T["concrete"], .04); b.cyls([[L + 1.45, .55, 1.9]], [[L + 1.45, 1.5, 1.9]], .33, T["grey"], 20)
    b.lathe([(.98, 2.9), (.98, 3.0), (.70, 3.05), (.68, 6.2), (.75, 6.2), (.75, 6.32), (.68, 6.32), (.66, 9.4), (.72, 9.4), (.72, 9.52), (.60, 9.52), (.60, 8.4)], T["tankc"], 36, center=(L + 1.95, 0, 0)); b.cyls([[L + 1.95, 0, 8.5]], [[L + 1.95, 0, 8.52]], .61, T["black"], 24); b.cyls([[L + 1.95, 0, 1.9]], [[L + 1.95, 0, 2.95]], .74, T["grey"], 28)
    for x in (-2.6, .2, 2.7): b.cyls([[x, -W - .02, 2.0]], [[x, -W - .20, 2.0]], .36, T["frp"], 24); b.cyls([[x, -W - .20, 2.0]], [[x, -W - .27, 2.0]], .44, T["wsteel"], 24)
    for x in (-1.4, 1.5): b.cyls([[x, 0, z1]], [[x, 0, z1 + .20]], .40, T["frp"], 24); b.cyls([[x, 0, z1 + .20]], [[x, 0, z1 + .27]], .48, T["wsteel"], 24)
    b.boxes([[.4, W + .55, 1.0]], [[2.6, .8, 1.5]], T["frp"], .06); b.tube([(.4, W + .55, 1.7), (.4, W + .55, 3.75), (.4, .5, 3.75), (3.0, .5, 3.75), (3.0, .5, 3.3)], .07, T["wsteel"], 10, .18); b.tube([(-.6, W + .55, 1.7), (-.6, W + .55, 3.62), (-3.1, .4, 3.62), (-3.1, .4, 3.3)], .055, T["galv"], 10, .15)
    b.box(-3.6, 3.6, -W - .95, -W - .12, 2.95, 3.0, T["grate"], .004); handrail(b, T, [(-3.6, -W - .95, 3.0), (3.6, -W - .95, 3.0)], mat="cream"); q = np.linspace(-3.5, 3.5, 5); b.cyls(np.c_[q, 0 * q - W - .9, 0 * q + 2.95], np.c_[q, 0 * q - W - .05, 0 * q + 2.1], .04, T["rack"], 6); ladder(b, T, 3.95, -W - .55, 0, 3.0, 1, False)
    b.quads([[(-.60, -W - .02, 2.62), (.60, -W - .02, 2.62), (.60, -W - .02, 3.10), (-.60, -W - .02, 3.10)]], T["tag"])
    return b.object("p_lying")

def links(plan):
    """A cross duct from every exhaust group to the big header next to it, where the plan names none."""
    for bank_ in plan["bank"]:
        us, v0, v1, taps, _ = bank_
        for f in plan["farm"]:
            u, a, dr, n = f[:4]; um = u - dr * 4.3; k = 0 if um < us[0] else len(us) - 1; d = um - us[k]; mid = a + sum(n) * 2.6
            if (us[0] < um < us[-1]) or abs(d) > 13 or not v0 + 8 < mid < v1 - 6 or any(t[4] == k and a - 5 < t[0] < a + sum(n) * 5.3 + 6 for t in taps): continue
            taps.append((mid, 1 if d > 0 else -1, um, 1.15, k))


def farm(b, T, place, lamps, rng, u, v0, dr, n=(3, 3), style=0, pitch=5.3):
    """Exhaust group. u = centre of the front row, dr = +1/-1 is the side the bends and stacks are on.
    style 0: two rows of upright vessels, U-bends thrown away from the header side, white stacks on a steel platform. 1: the same with a bay not built yet and fewer stacks. 2: long lying scrubbers, each with its own fan and stack."""
    if style == 2: return farm_lying(b, T, place, lamps, rng, u, v0, dr, n)
    def vs(n, o): return np.concatenate([v0 + o + np.arange(n[0]) * pitch, v0 + o + n[0] * pitch + 2.6 + np.arange(n[1]) * pitch]) + pitch / 2
    F, R = vs(n, 0), vs(n, 1.5); L = R[-1] + pitch / 2 - v0; gone = {} if style == 0 else {(1, len(R) - 2), (0, 0)}
    for i, (w, uu) in enumerate(((F, u), (R, u + dr * 8.8))):
        for j, v in enumerate(w):
            if (i, j) in gone: b.lathe([(2.75, 0), (2.75, .5), (0, .5)], T["concrete"], 40, center=(uu, v, 0)); b.boxes([[uu, v, .53]], [[1.5, 1.5, .06]], T["rack"], .01); q = np.arange(8) / 8 * 2 * math.pi; b.cyls(np.c_[uu + 2.3 * np.cos(q), v + 2.3 * np.sin(q), 0 * q + .5], np.c_[uu + 2.3 * np.cos(q), v + 2.3 * np.sin(q), 0 * q + .72], .03, T["rack"], 6)
            else: place.append(("scrub", uu, v, 0.0, -dr * math.pi / 2, 1.0))
    # manifolds feeding both rows, low and dark, with a branch per vessel
    for i, (uu, w) in enumerate(((u - dr * 4.3, F), (u + dr * 6.05, R))):
        r = .95 if i == 0 else .62
        duct(b, T, [(uu, w[0] - 3.4, .1), (uu, w[0] - 3.4, 1.7), (uu, w[-1] + 1.6, 1.7)], r, ring=1.9, fillet=r * 1.6, caps=False); flange(b, T, (uu, w[-1] + 1.6, 1.7), (0, 1, 0), r, "galv"); curb(b, T, uu, w[0] - 3.4, 2 * r + .6, 2 * r + .6, .22)
        for j, v in enumerate(w):
            t = u if w is F else u + dr * 8.8; e = t - dr * 2.1
            if (i, j) in gone: e = uu + dr * (r + .75); flange(b, T, (e, v, 1.7), (dr, 0, 0), r * .72, "galv")
            duct(b, T, [(uu, v, 1.7), (e, v, 1.7)], r * .72, ring=0, segs=16)
        q = np.arange(w[0] - 1, w[-1] + 2, 4.8); b.boxes(np.c_[np.full(len(q), uu), q, np.full(len(q), .4)], [[r * 2.1, .16, .8]], T["rack"], .01)
    # stack platform, 3 m up, open grating
    a, e = sorted((u + dr * 14.9, u + dr * 20.3)); z = 3.0; m = max(2, int(L / 4.8)); pv = np.linspace(v0 + .4, v0 + L - .4, m + 1)
    for uu in (a, (a + e) / 2, e): b.boxes(np.c_[np.full(m + 1, uu), pv, np.full(m + 1, z / 2)], [[.2, .2, z]], T["rack"], .012); b.boxes([[uu, v0 + L / 2, z - .13]], [[.16, L, .26]], T["rack"], .01)
    b.boxes(np.c_[np.full(m + 1, (a + e) / 2), pv, np.full(m + 1, z - .16)], [[e - a, .16, .24]], T["rack"], .01)
    b.quads([[(a - .1, v0, z), (e + .1, v0, z), (e + .1, v0 + L, z), (a - .1, v0 + L, z)]], T["openg"], np.array([[(0, 0), (e - a + .2, 0), (e - a + .2, L), (0, L)]]))
    handrail(b, T, [(a, v0, z), (e, v0, z), (e, v0 + L, z), (a, v0 + L, z), (a, v0, z)], mat="cream")
    ladder(b, T, (a + e) / 2 + 1.4, v0 - .3, 0, z, cage=False)
    k = max(3, int(round((n[0] + n[1]) * (.85 if style == 0 else .5)))); sv = np.linspace(v0 + 2.6, v0 + L - 2.6, k) + rng.uniform(-.6, .6, k)
    for v in sv: place.append(("stack", (a + e) / 2 - dr * .3, v, z, 0 if dr > 0 else math.pi, 1.0))
    duct(b, T, [((a + e) / 2 - dr * .3, v0 + .8, 1.5), ((a + e) / 2 - dr * .3, v0 + L - .8, 1.5)], 1.02, ring=1.9)
    for v in np.r_[F[::2], R[1::2]]: duct(b, T, [(u + dr * 12.9, v, 1.3), ((a + e) / 2 - dr * 1.0, v, 1.3)], .66, ring=0, segs=16)
    # bund with a yellow lip, pumps, control cabinets
    x0, x1 = sorted((u - dr * 6.2, u + dr * 14.0)); y0, y1 = v0 - 1.4, v0 + L + 1.2
    for q0, q1, w0, w1 in ((x0, x1, y0, y0 + .2), (x0, x1, y1 - .2, y1), (x0, x0 + .2, y0, y1), (x1 - .2, x1, y0, y1)): b.box(q0, q1, w0, w1, 0, .24, T["concrete"], .02); b.box(q0, q1, w0, w1, .24, .255, T["yellow"], .004)
    for v in F[::2]: pump(b, T, u - dr * 2.4, v + 2.4, rng)
    for v in R[1::2]: pump(b, T, u + dr * 6.6, v + 2.5, rng)
    for j in range(3): b.boxes([[u + dr * 13.0, v0 + 1.2 + j * 1.0 + (L - 6) * (j == 2), 1.05]], [[.55, .9, 1.9]], T["wsteel"], .02)
    b.boxes([[u + dr * 4.95, v0 + L / 2, .32]], [[.9, L, .04]], T["grate"], .005); q = np.arange(v0 + .6, v0 + L, 1.6); b.boxes(np.c_[0 * q + u + dr * 4.95, q, 0 * q + .15], [[.8, .08, .30]], T["rack"], .005)      # walkway between the rows
    lamps.append((u + dr * 14.6, v0 + L * .25, 4.9, -dr, 0, "flood")); lamps.append((u + dr * 14.6, v0 + L * .78, 4.9, -dr, 0, "flood")); lamps.append((u - dr * 5.4, v0 + L * .5, 3.6, dr, 0, "wall"))
    for q in (.25, .78): b.cyls([[u + dr * 14.7, v0 + L * q, z]], [[u + dr * 14.7, v0 + L * q, 5.2]], .04, T["wsteel"], 8); b.boxes([[u + dr * 14.55, v0 + L * q, 5.1]], [[.34, .42, .12]], T["ledrim"], .02)
    return (v0 - 5, v0 + L + 3)


def run(b, T, Q, R, mat, segs=40, ring=1.92, off=.5, rw=.08, rh=.075, caps=False, every=0):
    """Duct along dense points with a radius for each: sheets with flanged joints at even spacing, whatever the diameter."""
    Q, R = np.asarray(Q, float), np.asarray(R, float); b.tube(Q, R, T[mat], segs, 0, caps); d = np.diff(Q, axis=0); L = np.linalg.norm(d, axis=1); s = np.r_[0, np.cumsum(L)]
    t = np.arange(off, s[-1] - .15, ring)
    if not len(t): return s[-1]
    i = np.clip(np.searchsorted(s, t) - 1, 0, len(d) - 1); f = (t - s[i]) / L[i]; c = Q[i] + d[i] * f[:, None]; dn = d[i] / L[i][:, None]; rr = R[i] + (R[i + 1] - R[i]) * f
    b.cyls(c - dn * rw / 2, c + dn * rw / 2, rr + rh, T[mat], segs); return s[-1]

def flange(b, T, c, d, r, mat="galvb", cover=True):
    """Bolted pair of flanges at c, facing along d; with a blind cover it closes a duct for good."""
    c, d = np.asarray(c, float), np.asarray(d, float) / np.linalg.norm(d); h = np.array([-d[1], d[0], 0.0]); h /= np.linalg.norm(h); w = np.cross(d, h); e = .055 + .012 * r
    b.cyls([c], [c + d * e], r + .115, T[mat], 40); n = max(12, int(r * 22)); th = np.arange(n) / n * 2 * math.pi; q = c + (np.cos(th)[:, None] * h + np.sin(th)[:, None] * w) * (r + .068)
    if cover:
        b.cyls([c + d * (e + .010)], [c + d * (2 * e + .010)], r + .115, T["wsteel"], 40)
        for s in (-1, 1): b.boxes([c + h * s * r * .42 + d * (2 * e + .045)], [[abs(h[0]) * .05 + abs(d[0]) * .07 + .001, abs(h[1]) * .05 + abs(d[1]) * .07 + .001, r * 1.62]], T["wsteel"], .006)                   # stiffeners
        for s in (-1, 1): b.tube([c + h * s * .09 + w * r * .60 + d * (2 * e + .01), c + h * s * .09 + w * r * .60 + d * (2 * e + .09)], .010, T["rack"], 6)
    b.cyls(q - d * .025, q + d * ((2 * e + .035) if cover else e + .03), .020, T["rack"], 6)

def curb(b, T, u, v, w, d, h=.32, mat="concrete"):
    """Raised frame in the deck where something goes through it, with a sheet collar."""
    b.boxes([[u, v, h / 2]], [[w, d, h]], T[mat], .035); b.boxes([[u, v, h + .012]], [[w + .07, d + .07, .024]], T["wsteel"], .006); b.boxes([[u, v, .012]], [[w + .34, d + .34, .024]], T["skin"], .008)

def drop(b, T, x, v, s, z, r, mat="galvb", far=0.0):
    """End of a duct: a last straight, a wide elbow, down through the roof in a curb."""
    a = far + r * 1.75; P = fillet_path(np.array([(x, v, z), (x, v + s * a, z), (x, v + s * a, .18)], float), r * 1.6, 9); run(b, T, P, np.full(len(P), r * .995), mat, 32, 1.15, .4, .06, .055)
    curb(b, T, x, v + s * a, 2 * r + .62, 2 * r + .62); b.lathe([(r + .20, .34), (r + .16, .37), (r + .02, .56), (r, .56)], T["wsteel"], 36, center=(x, v + s * a, 0))

def end_frame(b, T, u0, u1, v, z, posts=3, back=1):
    """Heavy portal across the end of a rack: everything on the rack stops here."""
    x = np.linspace(u0, u1, posts); n = len(x); b.boxes(np.c_[x, 0 * x + v, 0 * x + z / 2], [[.24, .24, z]], T["rack"], .014); b.boxes(np.c_[x, 0 * x + v, 0 * x + .13], [[.74, .74, .26]], T["concrete"], .035); b.boxes(np.c_[x, 0 * x + v, 0 * x + .275], [[.46, .46, .03]], T["rack"], .006)
    q = np.concatenate([np.c_[x + a * .16, 0 * x + v + c * .16, 0 * x + .29] for a in (-1, 1) for c in (-1, 1)]); b.cyls(q, q + [0, 0, .07], .022, T["rack"], 6)
    for zz in (z - .12, z - .78): b.boxes([[(u0 + u1) / 2, v, zz]], [[u1 - u0 + .5, .20, .22]], T["rack"], .012)
    b.cyls(np.c_[x, 0 * x + v + back * .1, 0 * x + z - .25], np.c_[x, 0 * x + v + back * 2.6, 0 * x + .25], .055, T["rack"], 8); b.boxes(np.c_[x, 0 * x + v + back * 2.6, 0 * x + .10], [[.5, .5, .20]], T["concrete"], .03)


def header(b, T, rng, u, v0, v1, r=1.62, zb=2.5, jog=None, taps=(), groups=.75, south="cap", north="cap", steps=()):
    """Main exhaust header. It grows from its far end, a cone after every few branches, lies flat on portal frames and ends as such ducts do: down through the roof, in a turn to its neighbour, or behind a bolted cover.
    steps: (v, radius) from the south, the radius applies up to that v. south/north: 'cap', 'down', ('turn', x of the neighbour)."""
    P = [(u, v0), (u, v1)]
    if jog: vj, du = jog; P = [(u, v0), (u, vj), (u + du, vj + abs(du) * 1.25), (u + du, v1)]
    F = fillet_path(np.c_[np.array(P, float), np.zeros(len(P))], 3.2, 7) if jog else np.c_[np.array(P, float), np.zeros(2)]; at = lambda v: np.interp(v, F[:, 1], F[:, 0])
    kv, kr = [v0 - 9], [steps[0][1] if steps else r]
    for (v, q), (_, q2) in zip(steps, [*steps[1:], (0, r)]): kv += [v, v + 1.9 * abs(q2 - q) + .55]; kr += [q, q2]
    kv.append(v1 + 9); kr.append(r); rad = lambda v: np.interp(v, kv, kr)
    V = np.unique(np.r_[F[:, 1], [k for k in kv if v0 < k < v1]]); Q = np.c_[at(V), V, zb + rad(V)]; run(b, T, Q, rad(V), "galvb")
    for k in kv[1:-1]: b.cyls([[at(k), k - .05, zb + rad(k)]], [[at(k), k + .05, zb + rad(k)]], rad(k) + .10, T["galvb"], 40)
    for v, s, kind in ((v0, -1, south), (v1, 1, north)):
        x, q = float(at(v)), float(rad(v)); z = zb + q
        if kind == "none": continue
        if kind == "down": drop(b, T, x, v, s, z, q)
        elif isinstance(kind, tuple): c = kind[1]; m = (x + c) / 2; w = abs(c - x) / 2; th = np.linspace(0, math.pi, 25); b_ = np.c_[x + (c - x) * (1 - np.cos(th)) / 2, v + s * (.6 + w * np.sin(th)), np.full(25, z)]; run(b, T, np.r_[[(x, v, z)], b_, [(c, v, z)]], np.full(27, q), "galvb", 40, 1.24, .3, .06, .06)
        else:
            flange(b, T, (x, v, z), (0, s, 0), q); b.cyls([[x + .1, v - s * .45, zb + .05]], [[x + .1, v - s * .45, zb - .55]], .045, T["wsteel"], 10); b.boxes([[x + .1, v - s * .45, zb - .42]], [[.16, .10, .12]], T["rack"], .015); b.tube([(x + .1, v - s * .45, zb - .52), (x + .1, v - s * .45, .12), (x + .1, v + s * .3, .06)], .03, T["wsteel"], 8, .10)
            y = v + s * .30; b.quads([[(x - .34, y, z - .13), (x + .34, y, z - .13), (x + .34, y, z + .19), (x - .34, y, z + .19)][::1 if s < 0 else -1]], T["tag"])
    # portal frames every half bay, wide enough for the full size
    vs = np.arange(v0 + .7, v1, 4.8); xs = at(vs); n = len(vs); R_ = rad(vs); w = R_ + .42
    for s in (-1, 1):
        b.boxes(np.c_[xs + s * w, vs, np.full(n, zb / 2)], [[.20, .22, zb]], T["rack"], .012); b.boxes(np.c_[xs + s * w, vs, np.full(n, .12)], [[.66, .66, .24]], T["concrete"], .03); b.boxes(np.c_[xs + s * w, vs, np.full(n, .26)], [[.42, .42, .04]], T["rack"], .008)
        k = np.arange(0, n - 1, 3); b.cyls(np.c_[xs[k] + s * w[k], vs[k], np.full(len(k), .4)], np.c_[xs[k + 1] + s * w[k + 1], vs[k + 1], np.full(len(k), zb - .1)], .04, T["rack"], 6)
        b.boxes(np.c_[xs + s * R_ * .72, vs, zb + .06 + R_ * .09], np.c_[np.full(n, .5), np.full(n, .16), .10 + R_ * .20], T["rack"], .01)                    # saddles
    b.boxes(np.c_[xs, vs, np.full(n, zb - .13)], np.c_[2 * w + .3, np.full(n, .18), np.full(n, .26)], T["rack"], .012)
    # goosenecks: groups of two to four rise from curbs beside the header and enter its flank
    v = v0 + rng.uniform(5, 9)
    while v < v1 - 6:
        if rng.random() < groups:
            s = rng.choice([-1, 1]); q = rng.choice([.26, .34, .42]); m = int(rng.integers(2, 5)); x = float(at(v)); rv = float(rad(v)); z = zb + rv; off = rv + 1.35 + rng.uniform(0, .5)
            if abs(rad(v + m * 1.6) - rv) < .02:
                for j in range(m):
                    vv = v + j * (q * 2 + .62); duct(b, T, [(x + s * off, vv, .28), (x + s * off, vv, z + .35 * rv / 1.62), (x + s * (rv - .25), vv, z + .35 * rv / 1.62)], q, "galvb", ring=1.2, segs=16, fillet=q * 1.7, caps=False)
                    b.boxes([[x + s * off, vv, .16]], [[q * 2 + .55, q * 2 + .45, .32]], T["wsteel"], .03); b.cyls([[x + s * off, vv, 1.5]], [[x + s * off, vv, 1.62]], q + .09, T["rack"], 16)
            v += m * 1.6
        v += rng.uniform(7, 15)
    # dampers with actuators, access doors
    for v in np.arange(v0 + rng.uniform(14, 24), v1 - 8, 38.4):
        x, q = float(at(v)), float(rad(v)); z = zb + q; b.boxes([[x, v, z]], [[2 * q + .34, .44, 2 * q + .34]], T["rack"], .03); b.boxes([[x + q + .45, v, z + .2]], [[.5, .4, .46]], T["grey"], .03); b.cyls([[x - q - .3, v, z]], [[x - q - .16, v, z]], .2, T["wsteel"], 14)
    for v in rng.uniform(v0 + 5, v1 - 5, 5): x, q = float(at(v)), float(rad(v)); b.boxes([[x + .2 * q, v, zb + 2 * q + .012]], [[.40 * q, .82, .06]], T["wsteel"], .015); b.boxes([[x + .05, v, zb + 2 * q + .055]], [[.05, .16, .05]], T["rack"], .01)
    for v, s, xe, re in taps:                                                    # big tees that leave the header sideways and drop to a manifold
        x, q = float(at(v)), float(rad(v)); re = min(re, q * .80); z = zb + q; duct(b, T, [(x, v, z + .1), (xe, v, z + .1), (xe, v, 1.6)], re, "galvb", ring=1.7, segs=28, fillet=re * 1.6); b.cyls([[x + s * (q - .1), v, z + .1]], [[x + s * (q + .35), v, z + .1]], re + .16, T["galvb"], 28)


def piperack(b, T, rng, u, v0, v1, w=4.6, z=2.35, n=8, tray=2, lean=0):
    """Service rack between two headers: pipes of every trade, trays, hangers, between two end frames. Every pipe turns down through the roof behind its frame, in one curb, tidily in rows."""
    vs = np.arange(v0 + 4.8, v1 - 2.4, 4.8); m = len(vs)
    for s in (-1, 1): b.boxes(np.c_[np.full(m, u + s * w / 2), vs, np.full(m, (z + .7) / 2)], [[.14, .14, z + .7]], T["rack"], .01); b.boxes(np.c_[np.full(m, u + s * w / 2), vs, np.full(m, .07)], [[.44, .44, .14]], T["concrete"], .025); b.boxes([[u + s * w / 2, (v0 + v1) / 2, z + .62]], [[.10, v1 - v0, .14]], T["rack"], .008)
    for zz in (z, z + .62): b.boxes(np.c_[np.full(m, u), vs, np.full(m, zz - .07)], [[w, .12, .14]], T["rack"], .008)
    for v, s in ((v0, 1), (v1, -1)): end_frame(b, T, u - w / 2, u + w / 2, v, z + .74, 3, -s); curb(b, T, u - .35, v + s * -1.05, w - 1.3, 1.55, .26)
    x = u - w / 2 + .35; mats = ["galvb", "wsteel", "galv", "wsteel", "galv", "tank", "wsteel", "galvb"]; yel = int(rng.integers(0, 3 * n))
    for k in range(n):
        r = rng.choice([.06, .085, .11, .16, .21], p=[.2, .25, .25, .2, .1]); zz = (z if k % 3 else z + .62) + r; row = .55 + .50 * (k % 3); a, e = v0 - row, v1 + row; mt = "yellowp" if k == yel else mats[int(rng.integers(len(mats)))]; f_ = max(r * 1.6, .16)
        p = [(x, a, .15), (x, a, zz)]
        if rng.random() < .35: vl = rng.uniform(v0 + 15, v1 - 15); p += [(x, vl, zz), (x, vl, zz + 1.2 - r), (x, vl + 1.6, zz + 1.2 - r), (x, vl + 1.6, zz)]                        # expansion loop
        b.tube(p + [(x, e, zz), (x, e, .15)], r, T[mt], 12, f_)
        for v in (a, e): b.lathe([(r + .09, .27), (r + .07, .30), (r + .012, .40), (r, .40)], T["rack"], 14, center=(x, v, 0))
        f = np.arange(v0 + 2, v1, 5.8); b.cyls(np.c_[np.full(len(f), x), f - .03, np.full(len(f), zz)], np.c_[np.full(len(f), x), f + .03, np.full(len(f), zz)], r + .045, T["rack"], 10)
        if rng.random() < .5: vv = rng.uniform(v0 + 5, v1 - 5); b.cyls([[x, vv, zz + r]], [[x, vv, zz + r + .42]], .03, T["rack"], 6); b.cyls([[x, vv, zz + r + .42]], [[x, vv, zz + r + .46]], .16, T["red"] if rng.random() < .35 else T["grey"], 14)
        x += r + rng.uniform(.32, .5)
        if x > u + w / 2 - 1.5: break
    for k in range(tray):
        c = u + w / 2 - .45 - k * .75; zt = z + .10 if k else z + .74; cable_tray(b, T, c, v0, v1, zt, 0, .55)
        for v, s in ((v0, -1), (v1, 1)):                                          # the tray turns down with its cables, into a box on the deck
            y = v + s * .12
            for q in (-1, 1): b.boxes([[c + q * .275, y, zt / 2 + .06]], [[.03, .10, zt + .10]], T["rack"], .004)
            q = np.arange(.4, zt, .45); b.boxes(np.c_[0 * q + c, 0 * q + y, q], [[.55, .025, .035]], T["rack"], .003); g = np.arange(6); b.boxes(np.c_[c - .55 * .38 + g * .55 * .15, 0 * g + y + s * .04, 0 * g + zt / 2 + .04], [[.045, .035, zt]], T["black"], .006); b.boxes([[c, y + s * .06, .20]], [[.78, .46, .40]], T["wsteel"], .02)


def ring_rack(b, T, rng, side, z=3.1):
    """The 7 m wide service rack that runs round the roof just inside the parapet. Lagged and galvanised lines on shoes, a joint every six metres, one curb at either end where they all go down."""
    ax, c, a, e = dict(W=(0, 5.6, 11, LV - 11), E=(0, LU - 5.6, 11, LV - 11), S=(1, 5.4, 14, LU - 14), N=(1, LV - 5.4, 14, LU - 14))[side]; w = 5.6
    f = (lambda x, y, zz: np.c_[x, y, zz]) if ax == 0 else (lambda x, y, zz: np.c_[y, x, zz]); sz = (lambda p, q, r: [[p, q, r]]) if ax == 0 else (lambda p, q, r: [[q, p, r]])
    vs = np.r_[a, np.arange(a + 4.8, e - 2, 4.8), e]; m = len(vs); O = np.ones(m)
    for s in (-1, 1): b.boxes(f(O * (c + s * w / 2), vs, O * z / 2), sz(.18, .18, z), T["rack"], .01); b.boxes(f(O * (c + s * w / 2), vs, O * .07), sz(.5, .5, .14), T["concrete"], .025); b.boxes(f([c + s * w / 2], [(a + e) / 2], [z - .08]), sz(.14, e - a, .2), T["rack"], .01)
    b.boxes(f(O * c, vs, O * (z - .08)), sz(w, .14, .18), T["rack"], .01)
    for v, s in ((a, -1), (e, 1)): b.boxes(f([c - .5], [v + s * 1.0], [.14]), sz(w - 1.2, 1.7, .28), T["concrete"], .035)
    x = c - w / 2 + .5; k_ = 0
    while x < c + w / 2 - 1.3:
        r = rng.choice([.10, .15, .22, .32, .45], p=[.25, .25, .25, .15, .1]); x += r; q = .55 + .45 * (k_ % 3); mt = rng.choice(["galvb", "wsteel", "galv", "wsteel", "tank"]); zz = z + .02 + r; k_ += 1
        b.tube(f(np.full(4, x), np.array([a - q, a - q, e + q, e + q]), np.array([.2, zz, zz, .2])), r, T[mt], 14, max(r * 1.55, .2)); k = np.arange(a + 2 + rng.uniform(0, 3), e, 5.9); K = np.ones(len(k)); b.cyls(f(K * x, k - .035, K * zz), f(K * x, k + .035, K * zz), r + .05, T["rack"], 14)
        x += r + rng.uniform(.16, .34)
    b.quads([np.concatenate([f([c + w / 2 - 1.05], [a], [z + .02]), f([c + w / 2 - .1], [a], [z + .02]), f([c + w / 2 - .1], [e], [z + .02]), f([c + w / 2 - 1.05], [e], [z + .02])])[::1 if ax == 0 else -1]], T["openg"], np.array([[(0, 0), (.95, 0), (.95, e - a), (0, e - a)][::1 if ax == 0 else -1]]))


def pump(b, T, u, v, rng):
    b.boxes([[u, v, .12]], [[1.3, .6, .24]], T["concrete"], .02); b.cyls([[u - .45, v, .46]], [[u + .12, v, .46]], .17, T["grey"], 14); b.cyls([[u + .2, v, .46]], [[u + .42, v, .46]], .22, T["grey"], 14)
    b.tube([(u + .42, v, .46), (u + .75, v, .46), (u + .75, v, 1.5)], .06, T["galv"], 8, .12)


def ladder(b, T, u, v, z0, z1, axis=0, cage=True):
    f = (lambda a, c, z: (u + a, v + c, z)) if axis == 0 else (lambda a, c, z: (u + c, v + a, z))
    for s in (-.22, .22): b.cyls([f(s, 0, z0)], [f(s, 0, z1 + 1.0)], .024, T["yellow"], 6)
    z = np.arange(z0 + .3, z1, .3); b.cyls(np.array([f(-.22, 0, q) for q in z]), np.array([f(.22, 0, q) for q in z]), .013, T["rack"], 5)
    if cage and z1 - z0 > 4:
        a = np.linspace(math.pi, 2 * math.pi, 9)
        for q in np.arange(z0 + 2.4, z1 + .9, .9): b.tube(np.array([f(.36 * math.cos(t), .1 + .70 * math.sin(t), q) for t in a]), .014, T["yellow"], 5)
        for t in a[1::2]: b.cyls([f(.36 * math.cos(t), .1 + .70 * math.sin(t), z0 + 2.4)], [f(.36 * math.cos(t), .1 + .70 * math.sin(t), z1 + .9)], .010, T["yellow"], 5)


def ahu(b, T, u, v, L, rng, rot=False):
    """Air handler: panelled casing, intake louvres, service doors, sheet-metal connections."""
    W, H = 2.8, 2.9; s = (W, L) if not rot else (L, W)
    b.boxes([[u, v, .25 + H / 2]], [[*s, H]], T["wsteel"], .05); b.boxes([[u, v, .12]], [[s[0] + .1, s[1] + .1, .24]], T["rack"], .02)
    n = int(L / 1.3)
    for k in range(n):
        t = -L / 2 + (k + .5) * L / n; p = (u + W / 2 + .01, v + t) if not rot else (u + t, v - W / 2 - .01); d = (.03, L / n - .1, H - .3) if not rot else (L / n - .1, .03, H - .3)
        b.boxes([[*p, .25 + H / 2]], [d], T["screen"], .01); q = (.06, .05, .16) if not rot else (.05, .06, .16); b.boxes([[p[0] + (.03 if not rot else L / n * .38), p[1] + (L / n * .38 if not rot else -.03), 1.5]], [q], T["black"], .01)
    e = (u, v - L / 2 - .02) if not rot else (u - L / 2 - .02, v); zz = np.arange(.5, H, .2)
    b.boxes(np.c_[np.full(len(zz), e[0]), np.full(len(zz), e[1]), zz], [(W - .3, .08, .05) if not rot else (.08, W - .3, .05)], T["grey"], .006)


def drain(b, T, u, v):
    b.boxes([[u, v, .015]], [[.62, .62, .03]], T["grate"], .006); b.boxes([[u, v, .05]], [[.34, .34, .07]], T["rack"], .02)


# --------------------------------------------------------------------------------------------- instanced parts
def parts(T):
    """name -> object. Origins at deck level."""
    out = {}
    # ---- acid exhaust scrubber: cream vessel at 0, bright U-bend up, over and down to its fan on the +y side
    b = Build(); R = 2.32
    b.lathe([(2.75, 0), (2.75, .5), (0, .5)], T["concrete"], 40)
    b.lathe([(R, .5), (R, .60), (R + .13, .60), (R + .13, .72), (R, .72), (R, 2.6), (R + .10, 2.6), (R + .10, 2.76), (R, 2.76), (R, 5.3), (R + .10, 5.3), (R + .10, 5.46), (R, 5.46), (R, 6.75), (R + .10, 6.75), (R + .10, 6.9), (R, 6.9), (R - .22, 7.38), (R - .85, 7.95), (1.02, 8.22), (1.02, 8.45)], T["frp"], 56)
    b.lathe([(.90, 8.42), (1.14, 8.42), (1.14, 8.54), (.90, 8.54)], T["galvb"], 36)
    th = np.arange(24) / 24 * 2 * math.pi; b.cyls(np.c_[1.06 * np.cos(th), 1.06 * np.sin(th), 0 * th + 8.38], np.c_[1.06 * np.cos(th), 1.06 * np.sin(th), 0 * th + 8.6], .028, T["rack"], 6)
    rb, rd, yd = 1.95, .875, 3.9; bend = [(0, rb - rb * math.cos(t), 9.0 + rb * math.sin(t)) for t in np.linspace(0, math.pi, 21)]
    pts = np.array([(0, 0, 8.5)] + bend + [(0, yd, 2.9)]); b.tube(pts, rd, T["galvs"], 34)
    for i in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21):                           # welded lobster-back seams
        d = pts[min(i + 1, len(pts) - 1)] - pts[i - 1]; d /= np.linalg.norm(d); b.cyls([pts[i] - d * .022], [pts[i] + d * .022], rd + .028, T["galvs"], 34)
    for z in (8.9, 6.9, 4.9): b.cyls([[0, yd, z - .05]], [[0, yd, z + .05]], rd + .10, T["galvb"], 34)
    b.lathe([(rd, 2.95), (rd + .12, 2.95), (rd + .12, 2.82), (.80, 2.4)], T["galvb"], 30, center=(0, yd, 0))
    b.cyls([[-.55, yd, 1.55]], [[.55, yd, 1.55]], 1.18, T["grey"], 34); b.cyls([[-1.25, yd, 1.55]], [[-.6, yd, 1.55]], .36, T["grey"], 20); b.cyls([[-1.85, yd, 1.55]], [[-1.25, yd, 1.55]], .32, T["grey"], 20); b.cyls([[-1.86, yd, 1.55]], [[-1.80, yd, 1.55]], .36, T["grey"], 20)
    b.boxes([[-.5, yd, .28]], [[3.3, 2.1, .56]], T["concrete"], .04); b.boxes([[-1.4, yd, .88]], [[1.4, .9, .7]], T["rack"], .02)
    # crown platform: open grating, yellow-cream rail, ladder
    a = np.linspace(math.radians(128), math.radians(412), 37); ra, rc = R + .06, R + .98; z = 6.4
    q = np.stack([np.c_[ra * np.cos(a[:-1]), ra * np.sin(a[:-1]), 0 * a[1:] + z], np.c_[rc * np.cos(a[:-1]), rc * np.sin(a[:-1]), 0 * a[1:] + z], np.c_[rc * np.cos(a[1:]), rc * np.sin(a[1:]), 0 * a[1:] + z], np.c_[ra * np.cos(a[1:]), ra * np.sin(a[1:]), 0 * a[1:] + z]], 1)
    s_ = a * rc; uv = np.stack([np.c_[0 * a[1:], s_[:-1]], np.c_[0 * a[1:] + .92, s_[:-1]], np.c_[0 * a[1:] + .92, s_[1:]], np.c_[0 * a[1:], s_[1:]]], 1); b.quads(q, T["openg"], uv)
    for zz, r_ in ((1.1, .028), (.58, .022), (.04, .05)): b.tube(np.c_[rc * np.cos(a), rc * np.sin(a), 0 * a + z + zz], r_, T["cream"], 7)
    k = a[::3]; b.cyls(np.c_[rc * np.cos(k), rc * np.sin(k), 0 * k + z], np.c_[rc * np.cos(k), rc * np.sin(k), 0 * k + z + 1.1], .028, T["cream"], 7); b.cyls(np.c_[R * np.cos(k), R * np.sin(k), 0 * k + z - 1.0], np.c_[rc * np.cos(k), rc * np.sin(k), 0 * k + z - .05], .04, T["rack"], 6)
    ladder(b, T, -R - .55, -1.2, .3, 6.5, 1, False)
    for t, z, r in ((-1.25, 1.55, .40), (-1.25, 4.1, .40), (.65, 6.1, .28), (3.5, 3.5, .33)):             # manways with bolted lids
        d = np.array([math.cos(t), math.sin(t), 0]); c = d * R + [0, 0, z]; b.cyls([c - d * .1], [c + d * .18], r, T["frp"], 24); b.cyls([c + d * .18], [c + d * .25], r + .08, T["wsteel"], 24)
        th = np.arange(12) / 12 * 2 * math.pi; s = np.cross(d, [0, 0, 1]); q = c + d * .275 + (np.cos(th)[:, None] * s + np.sin(th)[:, None] * np.array([0, 0, 1])) * (r + .04); b.cyls(q - d * .02, q + d * .025, .018, T["rack"], 6)
    for x, y, r in ((R + .30, .55, .075), (R + .34, .25, .055), (-1.5, R + .02, .08), (1.5, R + .05, .06)):
        b.tube([(x, y, .5), (x, y, 6.0), (x * .8, y * .8, 6.0)], r, T["wsteel"] if r < .06 else T["galvb"], 10, .2); z = np.array([1.5, 3.2, 4.8]); b.boxes(np.c_[0 * z + x, 0 * z + y, z], [[.26, .2, .06]], T["rack"], .008)
    b.boxes([[1.9, -2.35, 1.0]], [[.75, .36, 1.4]], T["wsteel"], .02); b.boxes([[1.9, -2.54, 1.35]], [[.5, .02, .36]], T["black"], .005)
    b.quads([[(-.60, -R - .03, 4.5), (.60, -R - .03, 4.5), (.60, -R - .03, 5.06), (-.60, -R - .03, 5.06)]], T["tag"], np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]]))
    out["scrub"] = b.object("p_scrub"); out["lying"] = lying(T)
    # ---- white exhaust stack, 9 m, slight taper, open top; stands on the platform
    b = Build(); b.lathe([(1.35, 0), (1.35, .10), (.98, .10), (.96, .5), (.955, 3.0), (1.02, 3.0), (1.02, 3.12), (.95, 3.12), (.925, 6.0), (.99, 6.0), (.99, 6.12), (.92, 6.12), (.895, 8.86), (.95, 8.86), (.95, 9.0), (.84, 9.0), (.84, 7.6)], T["tankc"], 44)
    b.cyls([[0, 0, 7.7]], [[0, 0, 7.72]], .85, T["black"], 32); th = np.arange(16) / 16 * 2 * math.pi; b.cyls(np.c_[1.2 * np.cos(th), 1.2 * np.sin(th), 0 * th + .08], np.c_[1.2 * np.cos(th), 1.2 * np.sin(th), 0 * th + .2], .035, T["rack"], 6)
    b.cyls([[0, .9, 1.7]], [[0, 1.25, 1.7]], .16, T["galvb"], 14); b.boxes([[.7, .75, .7]], [[.35, .3, 1.0]], T["wsteel"], .02)
    for t in (.6, 2.7, 4.8): b.cyls([[1.75 * math.cos(t), 1.75 * math.sin(t), .05]], [[.93 * math.cos(t), .93 * math.sin(t), 3.05]], .035, T["rack"], 6)
    out["stack"] = b.object("p_stack")
    # ---- lattice-framed stack with platforms
    b = Build(); r, H, s = .60, 17.5, 1.15
    b.cyls([[0, 0, .3]], [[0, 0, H]], r, T["galv"], 28); zz = np.arange(2.2, H, 2.4); b.cyls(np.c_[0 * zz, 0 * zz, zz - .05], np.c_[0 * zz, 0 * zz, zz + .05], r + .06, T["galv"], 28); b.cyls([[0, 0, H - .02]], [[0, 0, H + .02]], r * .9, T["black"], 20)
    for sx in (-1, 1):
        for sy in (-1, 1): b.boxes([[sx * s, sy * s, 7.4]], [[.15, .15, 14.8]], T["rack"], .012); b.boxes([[sx * s, sy * s, .1]], [[.6, .6, .2]], T["concrete"], .02)
    for k, z in enumerate(np.arange(0, 14.7, 2.45)):
        for sx, sy, ex, ey in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
            b.cyls([[sx * s, sy * s, z + .1]], [[ex * s, ey * s, z + 2.5 if z < 13 else z + 2.0]], .035, T["rack"], 6); b.boxes([[(sx + ex) * s / 2, (sy + ey) * s / 2, z + 2.4]], [[2 * s if sy == ey else .1, 2 * s if sx == ex else .1, .12]], T["rack"], .01)
    for z in (5.0, 10.0, 14.6):
        w = 1.75
        for x0, x1, y0, y1 in ((-w, w, -w, -.7), (-w, w, .7, w), (-w, -.7, -.7, .7), (.7, w, -.7, .7)): b.box(x0, x1, y0, y1, z, z + .05, T["grate"], .004)
        handrail(b, T, [(-w, -w, z), (w, -w, z), (w, w, z), (-w, w, z), (-w, -w, z)])
    ladder(b, T, 0, -1.95, 0, 14.6)
    out["lattice"] = b.object("p_lattice")
    # ---- parapet screen, 5 m bay, inside towards +y
    b = Build()
    b.boxes([[-2.5, 0, 1.75], [2.5, 0, 1.75]], [[.17, .17, 3.5]], T["wsteel"], .02); b.boxes([[0, 0, z] for z in (3.42, 1.35)], [[5.0, .13, .16]], T["wsteel"], .015); b.boxes([[0, 0, .55]], [[5.0, .10, .12]], T["wsteel"], .012)
    b.boxes([[0, -.05, 1.95]], [[4.82, .05, 2.75]], T["screen"], .008); x = np.linspace(-2.1, 2.1, 7); b.boxes(np.c_[x, 0 * x + .0, 0 * x + 1.95], [[.05, .05, 2.75]], T["wsteel"], .005)
    b.cyls([[-2.5, .05, 2.9]], [[-2.5, 1.35, .15]], .045, T["wsteel"], 7); b.boxes([[-2.5, 1.4, .1]], [[.4, .4, .2]], T["concrete"], .02)
    out["screen"] = b.object("p_screen")
    # ---- open parapet rail, 5 m bay
    b = Build(); x = np.linspace(-2.5, 2.5, 3)[:-1]; b.boxes(np.c_[x, 0 * x, 0 * x + 1.15], [[.10, .10, 2.3]], T["wsteel"], .012); b.boxes([[0, 0, z] for z in (2.26, 1.62, 1.05)], [[5.0, .08, .09]], T["wsteel"], .01)
    b.boxes([[0, 0, .25]], [[5.0, .25, .5]], T["concrete"], .03)
    out["rail"] = b.object("p_rail")
    # ---- roof lamp on a post
    b = Build(); b.cyls([[0, 0, 0]], [[0, 0, 4.2]], .05, T["wsteel"], 10); b.boxes([[0, 0, .08]], [[.4, .4, .16]], T["concrete"], .02); b.boxes([[0, .22, 4.18]], [[.30, .52, .07]], T["wsteel"], .02); b.quads([[(-.12, .02, 4.13), (-.12, .44, 4.13), (.12, .44, 4.13), (.12, .02, 4.13)]], T["led"]); b.boxes([[0, .10, 4.222]], [[.12, .16, .02]], T["rack"], .004)
    out["rlamp"] = b.object("p_rlamp")
    b = Build(); b.cyls([[0, 0, 0]], [[0, 0, 1.92]], .035, T["wsteel"], 8); b.tube([(0, 0, 1.90), (.16, 0, 1.98), (.34, 0, 1.94)], .026, T["wsteel"], 7); b.lathe([(.17, 1.80), (.15, 1.90), (.05, 1.95)], T["wsteel"], 16, center=(.42, 0, 0)); b.lathe([(0, 1.80), (.13, 1.82)][::-1], T["ledw"], 14, center=(.42, 0, 0)); b.lathe([(.05, 1.952), (.02, 1.975), (0, 1.98)], T["ledrim"], 10, center=(.42, 0, 0))
    out["racklamp"] = b.object("p_racklamp")
    # ---- mushroom vent, cone, roll of hose, covered pallet, hose cabinet
    b = Build(); b.boxes([[0, 0, .15]], [[1.1, 1.1, .3]], T["concrete"], .03); b.cyls([[0, 0, .3]], [[0, 0, 1.0]], .38, T["galv"], 20, False); b.lathe([(.62, 1.05), (.66, 1.05), (.62, 1.18), (0, 1.35)], T["galv"], 24)
    out["cowl"] = b.object("p_cowl")
    b = Build(); b.boxes([[0, 0, .02]], [[.36, .36, .04]], T["black"], .01); b.lathe([(.14, .04), (.03, .70), (0, .70)], T["conep"], 16); b.lathe([(.108, .28), (.072, .45)], T["tank"], 16)
    out["cone"] = b.object("p_cone")
    b = Build(); r_ = np.random.default_rng(3)
    b.boxes([[0, 0, .08]], [[1.2, 1.0, .14]], T["pallet"], .01); X, Y = np.meshgrid(np.linspace(-.72, .72, 19), np.linspace(-.62, .62, 17)); R = np.maximum(np.abs(X) / .58, np.abs(Y) / .50); Z = np.where(R < 1, 1.05, np.maximum(1.05 - (R - 1) * 4.0, .04)) + r_.normal(0, .022, X.shape); b.grid(X, Y, Z, T["cover"])
    out["pallet"] = b.object("p_pallet")
    b = Build(); b.boxes([[0, 0, .75]], [[.75, .28, 1.0]], T["red"], .02); b.boxes([[0, 0, .12]], [[.5, .2, .24]], T["grey"], .01); b.boxes([[0, -.145, .8]], [[.55, .01, .6]], T["wsteel"], .004)
    out["hosebox"] = b.object("p_hosebox")
    return out


def deck_mat(name, base=(.385, .356, .315), hero=False, pitch=(8.4, 12.5)):
    """Aged roof deck: concrete topping in saw-cut fields, sheets of coating lapped over it, dirt that ran with the water and stayed where it stood."""
    m, g, done = X.material(name); p = g.v("ADD", g.pos(), (3.3, 4.7, 0.0)); x, y, z = g.xyz(p)                                          # moved, so that no joint runs through the hatch
    lines = X.grid_lines(g, x, y, pitch[0], pitch[1], .020, .020); halo = X.grid_lines(g, x, y, pitch[0], pitch[1], .13, .13)
    slab = g.remap(g.white(g.vec(g.floor(g.div(x, pitch[0])), g.floor(g.div(y, pitch[1])), 1.0)), 0, 1, .90, 1.07)
    # laps: strips 1.4 m wide along y, their ends staggered; every strip has aged a little differently
    i = g.floor(g.div(x, 2.1)); r = g.white(g.vec(i, 3.0, 9.0)); w = g.add(y, g.mul(r, 11.0)); sheet = g.white(g.vec(i, g.floor(g.div(w, 12.6)), 5.0)); fx, fy = g.mul(g.frac(g.div(x, 2.1)), 2.1), g.mul(g.frac(g.div(w, 12.6)), 12.6)
    lap = g.max(g.lt(fx, .014), g.lt(fy, .014)); edge = g.max(g.remap(fx, .014, .10, .8, 0, True), g.remap(fy, .014, .10, .8, 0, True))
    broad = g.noise(p, .05, 3, .5); mid = g.noise(p, .62, 5, .60); run_ = g.noise(g.vec(g.mul(x, 1.15), g.mul(y, .30), 4.0), 1.0, 5, .66, distort=.6); grit = g.noise(p, 34.0, 3, .72)
    c = g.vscale(base, g.mul(g.mul(slab, g.remap(sheet, 0, 1, .975, 1.02)), g.mul(g.remap(broad, .3, .7, .86, 1.10), g.mul(g.remap(mid, .3, .7, .92, 1.06), g.remap(grit, .28, .72, .90, 1.08)))))
    c = g.mix(g.mul(g.remap(run_, .54, .76, 0, .34, True), g.remap(broad, .42, .62, 0, 1, True)), c, (.17, .145, .115))
    c = g.mix(g.mul(edge, .13), c, (.16, .145, .12)); c = g.mix(g.mul(lap, .30), c, (.12, .112, .10))
    # repairs: a rectangle of new coating in some fields
    cx, cy = g.div(x, 5.7), g.div(y, 4.3); q1, q2 = g.white(g.vec(g.floor(cx), g.floor(cy), 21.0)), g.white(g.vec(g.floor(cx), g.floor(cy), 22.0)); u, v = g.abs(g.sub(g.frac(cx), g.remap(q1, 0, 1, .35, .65))), g.abs(g.sub(g.frac(cy), .5)); hw, hh = g.remap(q2, 0, 1, .07, .20), g.remap(q1, 0, 1, .10, .28)
    on = g.gt(g.white(g.vec(g.floor(cx), g.floor(cy), 23.0)), .80); ins = g.mul(on, g.mul(g.lt(u, hw), g.lt(v, hh))); rim = g.mul(on, g.sub(g.mul(g.lt(u, g.add(hw, .006)), g.lt(v, g.add(hh, .008))), g.mul(g.lt(u, hw), g.lt(v, hh))))
    c = g.mix(g.mul(ins, .60), c, g.vscale(g.vec(.36, .35, .33), g.remap(q2, 0, 1, .62, 1.22))); c = g.mix(g.mul(rim, .5), c, (.10, .095, .085))
    # rust: bolts and offcuts that lay here
    sp = g.voronoi(p, .55, "F1"); some = g.lt(g.noise(p, .55, 1, .5), .44); c = g.mix(g.mul(some, g.remap(g.add(sp, g.mul(g.sub(g.noise(p, 9.0, 4, .7), .5), .10)), .035, .085, .80, 0, True)), c, (.20, .075, .022))
    low = g.add(g.mul(g.noise(g.vec(x, y, 0.0), .075, 2, .45, distort=.25), .92), g.mul(g.noise(p, .55, 2, .45), .08)); lo, hi = .625, .650
    if hero:
        wb = g.mul(g.sub(g.noise(g.vec(x, y, 3.0), .42, 5, .58, distort=.5), .5), 6.5)
        for x0, y0, r_, sx in ((85.6, 252.0, 1.7, .62), (100.2, 256.2, 1.2, .55), (96.0, 267.6, 1.8, .55), (84.6, 243.2, 1.5, .8), (99.4, 246.4, 1.5, .6), (89.4, 235.0, 2.2, .6)):
            dx, dy = g.sub(x, x0 + 3.3), g.mul(g.sub(y, y0 + 4.7), sx); low = g.max(low, g.remap(g.add(g.m("SQRT", g.add(g.mul(dx, dx), g.mul(dy, dy))), wb), r_ - 1.0, r_ + 1.0, .70, .58))
        for x0, y0 in DRAINS:                                               # filth round the drains, fanning out against the flow
            dx, dy = g.sub(x, x0 + 3.3), g.sub(y, y0 + 4.7); d = g.m("SQRT", g.add(g.mul(dx, dx), g.mul(dy, dy))); a = g.m("ARCTAN2", dy, dx); fan = g.noise(g.vec(g.mul(g.m("COSINE", a), 2.3), g.mul(g.m("SINE", a), 2.3), g.add(g.mul(d, .45), x0)), 1.0, 5, .70)
            c = g.mix(g.mul(g.remap(g.div(d, g.remap(fan, .34, .68, .16, 1.55, True)), .15, 2.4, .62, 0, True), g.remap(mid, .30, .62, .45, 1, True)), c, (.10, .086, .068))
        fine = g.noise(p, 150.0, 2, .7); stone = g.voronoi(p, 62.0, "F1"); c = g.vscale(c, g.mul(g.remap(fine, .28, .72, .86, 1.12), g.remap(stone, .1, .7, 1.07, .94)))
        dot = g.voronoi(p, 5.2, "F1"); c = g.mix(g.mul(g.lt(dot, g.remap(g.noise(p, 3.1, 1), .45, .75, .0, .070)), .6), c, (.075, .07, .065))
        q = g.v("ADD", p, g.vscale(g.v("SUBTRACT", g.noise(p, .9, 4, .6, color=True), (.5, .5, .5)), .55)); ed = g.voronoi(q, .30, "DISTANCE_TO_EDGE"); few = g.remap(g.noise(p, .12, 2, .5), .50, .60, 0, 1, True)
        c = g.mix(g.mul(few, g.remap(ed, .0006, .0022, .80, 0)), c, (.060, .056, .050))
    damp, wet = g.remap(low, lo - .030, hi, 0, 1, True), g.remap(low, hi - .003, hi + .004, 0, 1, True); tide = g.remap(g.abs(g.sub(low, lo - .030)), .0, .0045, .26, 0, True)
    c = g.mix(tide, c, (.13, .11, .085)); c = g.vscale(c, g.remap(damp, 0, 1, 1.0, .80)); c = g.vscale(c, g.remap(wet, 0, 1, 1.0, .90))
    c = g.mix(g.mul(halo, .20), c, (.13, .12, .10)); c = g.mix(g.mul(lines, .88), c, (.030, .029, .028))
    ro = g.fmix(damp, g.remap(mid, .3, .7, .84, .70), .36); ro = g.fmix(wet, ro, .045); nrm = None
    if hero: nrm = g.bump(g.add(g.add(g.mul(grit, .45), g.mul(fine, .35)), g.add(g.mul(g.one(lap), .30), g.mul(g.one(lines), .8))), g.fmix(wet, .55, .015), .010)
    plain = g.principled(tuple(v * .86 for v in base), .85, spec=.3)                 # what bounced light sees: one colour, a twentieth of the work
    return done(g.smix(g.lp("Is Camera Ray"), plain, g.principled(c, ro, normal=nrm, spec=.45, ior=1.45)))

DRAINS = [(98.9, 262.9), (87.0, 245.0), (98.6, 236.4)]                          # world x, y of the drains in the strip we fall into

NEUTRAL = (1.0, .955, .885)                                                     # the one lamp colour up here; the hatch alone is warm

def lights(T, col, rl):
    """Lamps of the near roofs: one colour, soft edges, small differences in age. rl: (x, y, z, nx, ny, kind, ...)"""
    P_ = dict(post=(700, 160, .12), wall=(560, 166, .12), flood=(1500, 156, .22), rack=(300, 162, .13)); D, rng = {}, np.random.default_rng(3)
    for k, (w, a, s) in P_.items():
        for i, f in enumerate((1.0, .86, .93)): l = bpy.data.lights.new(f"roof_{k}{i}", "SPOT"); l.energy = w * f; l.color = NEUTRAL; l.spot_size = math.radians(a); l.spot_blend = 1.0; l.shadow_soft_size = s; D[k, i] = l
        if k in ("rack", "flood"):                                              # these hang an arm's length from pipes: the nearest metre is held back, or every lamp burns a white patch into the metal
            for i in range(3):
                D[k, i].use_nodes = True; nt = D[k, i].node_tree; e = next(n for n in nt.nodes if n.type == "EMISSION"); q = nt.nodes.new("ShaderNodeLightFalloff"); q.inputs["Strength"].default_value = 1.0; q.inputs["Smooth"].default_value = 2.0 if k == "rack" else 1.2; nt.links.new(q.outputs["Quadratic"], e.inputs["Strength"])
    for x, y, z, nx, ny, kind in (q[:6] for q in rl):
        o = bpy.data.objects.new("roof_lamp", D[kind, int(rng.integers(3))]); col.objects.link(o)
        if kind == "wall": x, y = x + .4 * nx, y + .4 * ny                           # a hand further off the wall: a soft scallop instead of a burnt dot
        o.location = (x, y, z); o.rotation_euler = (.6 * -ny, .6 * nx, 0) if kind == "flood" else (0, 0, 0)
    J = dict(post=.36, flood=.80, wall=.22); q = [q for q in rl if q[5] in J]; sparkle("roof_dots", [(a[0] + a[3] * .12, a[1] + a[4] * .12, a[2] + .10) for a in q], [J[a[5]] for a in q], NEUTRAL, fade=(26.0, 62.0))                         # from close above, a lamp is a dark housing over its pool of light


HATCH_U, HATCH_V = 106.4, 52.0                                                   # the open hatch in kit coordinates (exterior_plan.LAND)


# --------------------------------------------------------------------------------------------------- kits
def crossing(b, T, rng, u0, u1, v, r=.9, z=7.2):
    """A duct that bridges the open deck on goalposts."""
    duct(b, T, [(u0, v, 4.0), (u0, v, z), (u1, v, z), (u1, v, 1.7)], r, "galvb", ring=1.7, segs=28, fillet=r * 1.7)
    for u in np.linspace(u0 + 4, u1 - 4, max(2, int((u1 - u0) / 9))): b.boxes([[u, v - r - .3, (z - r) / 2], [u, v + r + .3, (z - r) / 2]], [[.2, .2, z - r]], T["rack"], .012); b.boxes([[u, v, z - r - .12]], [[.18, 2 * r + 1.0, .24]], T["rack"], .01)


def fill(b, T, place, lamps, rng, u0, u1, v0, v1, dens=1.0):
    """What collects on the open deck between the big plant: coolers, curbs, small vessels, cowls, crates."""
    c, w = (u0 + u1) / 2, u1 - u0; v = v0 + 3
    while v < v1 - 3:
        k = rng.random()
        if k < .22 * dens: ahu(b, T, c + rng.uniform(-.2, .2) * w, v + 2, min(7.0, w * .55), rng, True); v += 5
        elif k < .40 * dens:
            x = c + rng.uniform(-.25, .25) * w; b.boxes([[x, v + 2, .13]], [[6, 4.6, .26]], T["concrete"], .02); b.box(x - 3, x + 3, v - .3, v - .12, 0, .30, T["yellow"], .01); b.box(x - 3, x + 3, v + 4.12, v + 4.3, 0, .30, T["yellow"], .01)
            b.lathe([(.95, .2), (.95, 3.2), (.6, 3.5), (0, 3.6)], T["frp"], 28, center=(x - 1.2, v + 2, 0)); b.lathe([(.7, .2), (.7, 2.5), (0, 2.7)], T["tank"], 24, center=(x + 1.4, v + 2, 0)); pump(b, T, x + .2, v + .8, rng); v += 5
        elif k < .52 * dens: place.append(("lattice", c + rng.uniform(-.2, .2) * w, v + 2, 0, rng.integers(4) * math.pi / 2, .75)); v += 5
        elif k < .72 * dens:
            x = c + rng.uniform(-.3, .3) * w
            for q in range(int(rng.integers(2, 4))): place.append(("cowl", x + q * 2.2 - 2, v + 1, 0, 0, 1))
            v += 3
        v += rng.uniform(2, 9)
    for v in np.arange(v0 + 6, v1, 19.2): drain(b, T, c + rng.uniform(-.3, .3) * w, v)


def bank(b, T, rng, us, v0, v1, taps, jogs):
    """Parallel headers with service racks between them. Seen from the lake their near ends are what counts: small and staggered there, full size further up."""
    n = len(us); size = lambda k: 1.62 if k % 3 != 2 else 1.5; pair = 1 if n == 4 else 0; low = v0 + (9.5 if n == 4 else 4)
    for k, u in enumerate(us):
        r = size(k); own = [t[:4] for t in taps if t[4] == k]
        if k in (pair, pair + 1): v, st, so = low, [(low + 13 + 4 * (k - pair), 1.02), (low + 38 - 5 * (k - pair), 1.30)], ("turn", us[pair + 1]) if k == pair else "none"
        elif k == 0: v, st, so = v0 + 2.5, [(v0 + 11, .74), (v0 + 26, 1.08), (v0 + 47, 1.38)], "down"
        else: v, st, so = v0 + 1.2 + rng.uniform(0, 2), [(v0 + 17, .86), (v0 + 35, 1.22)], "cap"
        header(b, T, rng, u, v, v1 - (3 + 5.5 * ((k * 2 + 1) % 4)), r, jog=jogs.get(k), taps=own, south=so, north="down" if k % 2 else "cap", steps=st)
    for k, (a, e) in enumerate(zip(us[:-1], us[1:])): piperack(b, T, rng, (a + e) / 2 + rng.uniform(-.3, .3), v0 + (3 + 2.2 * (k % 2) if k != pair else low - v0 + 5.5), v1 - 6 - 3 * (k % 2), 4.4, 2.3 + rng.uniform(-.1, .2), 8)


def kit(T, name, plan, seed, hero=False):
    """-> (mesh object, placements, lamps). placements: (part, u, v, z, rotz, scale)."""
    rng = np.random.default_rng(seed); b = Build(); place, lamps = [], []; links(plan)
    if hero:                                                                     # the deck is open where the hatch stands
        a, c, d, e = HATCH_U - .73, HATCH_U + .73, HATCH_V - .50, HATCH_V + .50
        b.quads([[(0, 0, 0), (LU, 0, 0), (LU, d, 0), (0, d, 0)], [(0, e, 0), (LU, e, 0), (LU, LV, 0), (0, LV, 0)], [(0, d, 0), (a, d, 0), (a, e, 0), (0, e, 0)], [(c, d, 0), (LU, d, 0), (LU, e, 0), (c, e, 0)]], T["deckh"])
    else: b.quads([[(0, 0, 0), (LU, 0, 0), (LU, LV, 0), (0, LV, 0)]], T["deck"])
    for side in plan.get("ring", "WEN"): ring_rack(b, T, rng, side)
    for u0, u1, v0, v1 in plan["pent"]: penthouse(b, T, u0, u1, v0, v1, rng.uniform(4.0, 5.4), rng, lamps)
    for us, v0, v1, taps, jogs in plan["bank"]:
        bank(b, T, rng, us, v0, v1, taps, jogs)
        for q, (a, e) in enumerate(zip(us[:-1], us[1:])):                              # bulkhead lamps on short masts: lit pipework between the big ducts
            s = 1 if q % 2 else -1; c = (a + e) / 2 + 2.5 * s
            for v in np.arange(v0 + 9 + q * 6.4, v1 - 10, 19.2): place.append(("racklamp", c, v, 4.35, 0 if s < 0 else math.pi, 1)); lamps.append((c - .42 * s, v, 6.12, 0, 0, "rack"))
    for f, look in zip(plan["farm"], plan["style"]): farm(b, T, place, lamps, rng, *f, look)
    for q in plan.get("cross", ()): crossing(b, T, rng, *q)
    for q in plan["fill"]: fill(b, T, place, lamps, rng, *q)
    for u, v0, v1 in plan.get("walk", ()):
        b.boxes([[u, (v0 + v1) / 2, .16]], [[1.1, v1 - v0, .05]], T["grate"], .006); v = np.arange(v0 + .5, v1, 1.5); b.boxes(np.c_[np.full(len(v), u), v, np.full(len(v), .07)], [[1.0, .08, .14]], T["rack"], .005)
    for u, v in plan["post"]: lamps.append((u + .3, v, 4.13, 0, 0, "post")); place.append(("rlamp", u, v, 0, -math.pi / 2, 1))
    # parapet: white open-framed screens on the long sides, rails elsewhere
    sc = plan.get("screen", "NW")
    for side, args in dict(N=(0, (LU, LV - .6), LV - .6, 0, math.pi), W=(.6, (.6, LV), 0, 0, -math.pi / 2), S=(0, (LU, .5), .5, 0, 0), E=(LU - .5, (LU - .5, LV), 0, 0, math.pi / 2)).items(): screen_run(place, *args, "screen" if side in sc else "rail")
    q = np.arange(3.2, LU - 1, 3.2); b.boxes(np.c_[q, 0 * q + .75, 0 * q + .55], [[.28, .7, 1.1]], T["concrete"], .03); b.boxes(np.c_[q, 0 * q + LV - .75, 0 * q + .55], [[.28, .7, 1.1]], T["concrete"], .03)           # buttress posts inside the parapet
    if hero: hero_details(b, T, place, lamps, rng)
    return b.object("kit_" + name), place, lamps


def hero_details(b, T, place, lamps, rng):
    """The clear strip we fall into: u 97..117 round the open hatch. The hatch itself is exterior_hatch. Everything here has thickness, stands on something and goes somewhere."""
    U, V = HATCH_U, HATCH_V
    def paint(q, m="py"): b.quads(np.array([[(x, y, .004) for x, y in p] for p in q]), T[m])
    paint([[(99.2, 18), (99.3, 18), (99.3, 90), (99.2, 90)], [(115.2, 18), (115.3, 18), (115.3, 90), (115.2, 90)]])
    b.quads([[(104.0, 42.4, .005), (108.8, 42.4, .005), (108.8, 43.79, .005), (104.0, 43.79, .005)]], T["stencil"], np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]]))
    for x, y in DRAINS: drain(b, T, x + 14, y - 208)
    # a path of concrete slabs from the hatch to the duct side; two have shifted
    pv = np.array([(108.95 + .72 * k, V + .1) for k in range(5)] + [(112.55, V + .1 - .72 * k) for k in range(1, 36)] + [(112.55, V + .1 + .72 * k) for k in range(1, 14)]); m = len(pv); an, z = rng.normal(0, .008, m), np.full(m, .0275); pv = pv + rng.normal(0, .006, (m, 2))
    for k, a_, o in ((3, .10, (.05, .09)), (9, -.16, (-.12, .03)), (43, .07, (.08, -.02))): an[k] = a_; pv[k] += o
    b.boxes(np.c_[pv, z], [[.60, .60, .055]], T["kerb"], .007, rotz=an); q = pv[[4, 9]]; b.boxes(np.c_[q + [[.95, .2], [1.0, .1]], [.030, .030]], [[.60, .60, .055]] * 2, T["kerb"], .007, rotz=[.3, -.2]); b.boxes([[*(q[0] + [.98, .23]), .087]], [[.60, .60, .055]], T["kerb"], .007, rotz=.42)
    # service lines across the strip on rubber feet, up out of the roof on one side and down again on the other, with two stiles over them
    for y, r in ((63.6, .055), (63.85, .035), (64.05, .035)):
        b.tube([(98.4, y, .05), (98.4, y, .20), (116.5, y, .20), (116.5, y, .05)], r, T["galv"], 10, .13)
        for x in (98.4, 116.5): b.lathe([(r + .10, .02), (r + .05, .10), (r + .01, .12)], T["rack"], 14, center=(x, y, 0))
    q = np.arange(99.4, 116.4, 1.8); b.boxes(np.c_[q, np.full(len(q), 63.83), np.full(len(q), .07)], [[.16, .72, .14]], T["black"], .015)
    for u in (109.6, 103.0):
        v = 63.84
        for s in (-1, 1):
            for z_, o in ((.22, 1.02), (.44, .76)): b.boxes([[u, v + s * o, z_]], [[.80, .27, .04]], T["grate"], .006)
            for e in (-.42, .42): b.cyls([[u + e, v + s * 1.16, .0]], [[u + e, v + s * .50, .66]], .028, T["yellow"], 6); b.tube([(u + e, v + s * 1.05, .05), (u + e, v + s * 1.05, 1.15), (u + e, v + s * .45, 1.72), (u + e, v, 1.72)], .021, T["yellow"], 7, .12); b.cyls([[u + e, v + s * .46, .62]], [[u + e, v + s * .46, 1.72]], .021, T["yellow"], 6)
        b.boxes([[u, v, .66]], [[.84, 1.0, .04]], T["grate"], .006)
    b.boxes([[114.4, 60.6, .62]], [[.62, .38, .84]], T["wsteel"], .02); b.boxes([[114.4, 60.6, 1.055]], [[.70, .46, .03]], T["wsteel"], .006); b.boxes([[114.4, 60.6, .1]], [[.5, .3, .2]], T["concrete"], .02); b.boxes([[114.4, 60.405, .72]], [[.30, .01, .20]], T["tag"], .002); b.boxes([[114.62, 60.40, .55]], [[.03, .03, .12]], T["black"], .004)
    b.tube([(114.4, 60.80, .60), (114.4, 61.05, .60), (114.4, 61.05, .07), (114.4, 63.45, .07)], .022, T["galv"], 8, .10); q = np.array([61.6, 62.4, 63.1]); b.boxes(np.c_[0 * q + 114.4, q, 0 * q + .03], [[.12, .05, .06]], T["rack"], .006)
    place.append(("hosebox", 116.0, 47.6, 0, math.pi / 2, 1)); place.append(("pallet", 100.6, 66.8, 0, .05, 1)); place.append(("pallet", 102.1, 66.9, 0, -.03, .95))
    for u, v in ((116.3, 28.5), (99.0, 76.5), (116.3, 86.0)): place.append(("rlamp", u, v, 0, math.pi / 2 if u > 107 else -math.pi / 2, 1)); lamps.append((u + (-.3 if u > 107 else .3), v, 4.13, 0, 0, "post"))
    # lightning conductor: aluminium strap on little concrete feet, a grid over the whole strip
    def strap(p, q):
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; n = int(L / 1.0); t = np.linspace(.3, L - .3, n + 1); c = p + d * t[:, None]; ax = abs(d[0]) > .5; k = len(c)
        b.boxes(np.c_[c, np.full(k, .045)], [[.17, .17, .09]], T["concrete"], .015); b.boxes([[*(p + q) / 2, .098]], [[L, .042, .010] if ax else [.042, L, .010]], T["galvb"], .002)
    for u in (100.6, 114.1): strap((u, 16), (u, 156))
    for v in (37.6, 71.0, 92.6, 116.4, 138.0): strap((98.2, v), (117.0, v))
    # expansion joint covers
    for v in (24.6, 81.2, 128.0): b.boxes([[107.4, v, .018]], [[19.0, .34, .036]], T["galvb"], .008); q = np.arange(98.6, 116.6, .6); b.cyls(np.c_[q, 0 * q + v + .12, 0 * q + .034], np.c_[q, 0 * q + v + .12, 0 * q + .046], .018, T["rack"], 6)
    # vent goosenecks, capped risers, a manifold with handwheels
    for u, v, r, h in ((110.8, 73.6, .11, .95), (111.5, 73.6, .11, .95), (112.2, 73.6, .08, .7), (102.0, 77.5, .14, 1.1), (102.2, 39.2, .11, .9), (110.6, 41.0, .14, 1.0), (109.9, 41.0, .09, .8), (105.2, 86.5, .11, .9)):
        b.tube([(u, v, 0), (u, v, h), (u, v + r * 3.2, h), (u, v + r * 3.2, h - r * 2.6)], r, T["galv"], 14, r * 1.55); b.lathe([(r * 2.1, .02), (r * 1.25, .16), (r * 1.08, .22)], T["rack"], 18, center=(u, v, 0))
    for u in (104.6, 105.3, 106.0, 106.7): v = 77.0; b.cyls([[u, v, 0]], [[u, v, .62]], .075, T["galv"], 14); b.cyls([[u, v, .62]], [[u, v, .70]], .125, T["galvb"], 18); b.lathe([(.11, .84), (.11, .87), (.09, .87)], T["red"], 16, center=(u, v, 0)); b.cyls([[u, v, .7]], [[u, v, .86]], .014, T["rack"], 6); b.boxes([[u, v, .855]], [[.2, .016, .012]], T["red"], .003)
    b.cyls([[104.2, 77.0, .30]], [[107.1, 77.0, .30]], .06, T["galv"], 12)
    # split condensers on a rail, refrigerant lines in a small tray
    for k in range(6):
        u, v = 111.4, 85.6 + k * 1.75; b.boxes([[u, v, .86]], [[.42, 1.02, 1.30]], T["wsteel"], .03); b.cyls([[u - .22, v - .12, .92]], [[u - .235, v - .12, .92]], .43, T["black"], 28)
        b.boxes([[u, v, 1.525]], [[.46, 1.06, .035]], T["wsteel"], .01); b.tube([(u + .23, v + .4, .5), (u + .42, v + .4, .5), (u + .42, v + .4, .12)], .022, T["black"], 6, .05)
    b.boxes([[111.25, 90.0, .16], [111.55, 90.0, .16]], [[.07, 11.0, .10]], T["galvb"], .008); b.boxes([[111.85, 90.0, .10]], [[.22, 11.2, .10]], T["galv"], .01)
    # low covered tray and three lines crossing the strip on sleepers
    v = 97.6; b.boxes([[107.6, v, .30]], [[18.2, .42, .12]], T["galvb"], .008); q = np.arange(99.2, 116.6, 2.4); b.boxes(np.c_[q, 0 * q + v + .35, 0 * q + .10], [[.18, 1.5, .20]], T["concrete"], .02)
    for x in (98.4, 116.8): b.boxes([[x, v, .19]], [[.5, .6, .38]], T["wsteel"], .02)
    for o, r, mt in ((.42, .085, "wsteel"), (.72, .11, "galvb"), (.98, .05, "galv")): b.tube([(98.3, v + o, .04), (98.3, v + o, .20 + r), (116.9, v + o, .20 + r), (116.9, v + o, .04)], r, T[mt], 14, max(.14, r * 1.6))
    place.append(("cowl", 104.4, 91.2, 0, 0, 1)); place.append(("cowl", 107.0, 91.2, 0, 0, 1)); place.append(("hosebox", 99.6, 80.5, 0, -math.pi / 2, 1))


H4 = lambda u: [u, u + 10.4, u + 20.8, u + 31.2]
PLANS = dict(
    H=dict(ring="WENS", screen="NW",
           pent=[(12, 27, 18, 78), (12, 27, 86, 166), (150, 165, 14, 104), (150, 165, 114, 158), (234, 241, 20, 60)],
           bank=[(H4(63.8), 13.5, 176, [(33, -1, 57.6, 1.15, 0), (82, -1, 57.6, 1.15, 0), (136, -1, 57.6, 1.15, 0)], {1: (74, 1.6)}), ([170.4, 180.8, 191.2], 13.5, 174, [(40, 1, 199.0, 1.1, 2)], {0: (120, -1.7)})],
           farm=[(53.2, 20, -1, (3, 2)), (53.2, 66, -1, (2, 3)), (53.2, 112, -1, (3, 3)), (122.6, 28, 1, (3, 3)), (122.6, 88, 1, (2, 3)), (122.6, 130, 1, (3, 2)), (203.4, 24, 1, (3, 3)), (203.4, 82, 1, (3, 2)), (203.4, 126, 1, (2, 3))],
           style=(0, 2, 1, 1, 2, 0, 2, 0, 1),
           cross=[(96.5, 118.3, 108, .9)], fill=[(100, 115, 13, 27, .8), (99, 116, 101, 106, 1), (99, 116, 114, 174, 1), (30, 58, 50, 60, 1), (30, 58, 98, 108, 1), (122, 146, 68, 84, 1), (228, 240, 66, 170, 1)],
           walk=[(147.6, 14, 168), (167.4, 14, 170)], post=[(98.8, 20), (116.6, 118), (98.6, 140), (29, 56), (29, 110), (147, 60), (147, 128), (228, 70), (228, 124)]),
    A=dict(ring="WES", screen="NE",
           pent=[(14, 35, 24, 82), (14, 35, 92, 170), (122, 143, 12, 60), (122, 143, 68, 162)],
           bank=[(H4(72), 8, 178, [(40, -1, 64.0, 1.15, 0), (104, -1, 64.0, 1.15, 0)], {2: (90, -1.5)}), ([190, 200.4, 210.8], 10, 176, [(30, -1, 183.4, 1.1, 0), (120, -1, 183.4, 1.1, 0)], {})],
           farm=[(60.4, 26, -1, (3, 3)), (60.4, 82, -1, (3, 2)), (60.4, 130, -1, (2, 3)), (179.6, 20, -1, (3, 3)), (179.6, 78, -1, (2, 3)), (179.6, 122, -1, (3, 3))],
           style=(2, 0, 1, 1, 2, 0),
           cross=[(105, 119, 60, .8)], fill=[(107, 120, 12, 170, 1), (36, 58, 62, 84, 1), (145, 158, 14, 170, 1), (216, 240, 14, 170, 1.2)], walk=[(145, 14, 170)], post=[(108, 24), (108, 70), (108, 120), (146, 40), (146, 100), (146, 150), (217, 30), (217, 90), (217, 150), (38, 72)]),
    B=dict(ring="WEN", screen="SW",
           pent=[(34, 49, 12, 64), (34, 49, 74, 168), (222, 238, 20, 118), (222, 238, 126, 168)],
           bank=[(H4(106), 10, 176, [(36, -1, 98.0, 1.15, 0), (96, -1, 98.0, 1.15, 0), (60, 1, 144.6, 1.15, 3), (126, 1, 144.6, 1.15, 3)], {0: (112, 1.5), 3: (70, -1.6)})],
           farm=[(94, 18, -1, (3, 3)), (94, 74, -1, (3, 2)), (94, 122, -1, (3, 3)), (148.6, 24, 1, (3, 3)), (148.6, 84, 1, (2, 3)), (148.6, 132, 1, (3, 2)), (196, 30, 1, (2, 2)), (196, 112, 1, (3, 2))],
           style=(1, 2, 0, 0, 1, 2, 0, 2),
           fill=[(14, 33, 14, 170, 1.2), (51, 72, 14, 170, 1), (172, 190, 14, 170, 1), (196, 218, 62, 106, 1), (196, 218, 142, 170, 1)], walk=[(51.5, 14, 170), (171, 14, 170)], post=[(16, 40), (16, 110), (53, 26), (53, 88), (53, 150), (173, 40), (173, 100), (173, 160)]),
)
