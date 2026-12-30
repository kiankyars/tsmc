"""Shot 'optics', projection box: six off-axis aspheres in their cradles, the wall that carries them, floor, gas-lock funnel."""
import math
import numpy as np

from fab.geo import rrect
from .optics_x_kit import EYE, Kit, basis, ccw, circle, ellipse, inset, rotx, rotz, round_poly, slot, text_tris, unit
from .optics_x_plan import HALF, P, V, normal

WALL_Y = 306.0
SPEC = dict(M1=dict(R=1100, T=70, lobes=(12, 132, 252), marks=(-40, -66), name=-58), M2=dict(R=-900, T=62, lobes=(30, 150, 270)), M3=dict(R=-700, T=52), M4=dict(R=1200, T=64, lobes=(30, 150, 270)), M5=dict(R=-420, T=50, mesa=15), M6=dict(R=720, T=78, mesa=22, lobe=24, lobes=(90, 210, 330), gap=(63, 58)))
SER = dict(M1="0417", M2="0422", M3="0419", M4="0431", M5="0408", M6="0440")


def isogrid(outline, pitch=56.0, rib=4.4, r=3.6, keep=1.02):
    """Triangular pockets of a lightweighted blank, clipped to a convex outline; the six cells around the centre stay solid."""
    o = ccw(np.asarray(outline, float)); h = pitch * math.sqrt(3) / 2; out = []; n = int(np.abs(o).max() / h) + 2

    def clip(p):
        for a, b in zip(o, np.roll(o, -1, 0)):
            d = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0]); q = []
            for i in range(len(p)):
                j = (i + 1) % len(p)
                if d[i] >= 0:
                    q.append(p[i])
                if (d[i] >= 0) != (d[j] >= 0):
                    q.append(p[i] + (p[j] - p[i]) * d[i] / (d[i] - d[j]))
            if len(q) < 3:
                return None
            p = np.array(q)
        return p
    for j in range(-n, n):
        for i in range(-2 * n, 2 * n):
            x = (i + .5 * (j % 2)) * pitch; y = j * h
            for t in ([(x, y), (x + pitch, y), (x + pitch / 2, y + h)], [(x + pitch, y), (x + 1.5 * pitch, y + h), (x + pitch / 2, y + h)]):
                t = np.array(t)
                if np.hypot(*t.mean(0)) < keep * pitch * .6:
                    continue
                q = clip(t)
                if q is None:
                    continue
                q = q[np.hypot(*(q - np.roll(q, 1, 0)).T) > 1.5]                          # drop slivers, then pull in by half a rib and round
                if len(q) < 3:
                    continue
                e = q - np.roll(q, 1, 0); tn = e / np.linalg.norm(e, axis=1, keepdims=True); turn = (tn * np.roll(tn, -1, 0)).sum(1); q = q[turn < .985]
                if len(q) < 3:
                    continue
                q = inset(q, rib / 2); area = .5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]); side = np.linalg.norm(q - np.roll(q, 1, 0), axis=1).min()
                if area > 420 and side > 9:
                    out.append(round_poly(q, min(r, side * .28), 6))
    return out


def flats(r, a, lobes, lobe, off=13.0):
    """Body outline as it leaves the grinder: flat facets between flat-topped lobes. Radius over the angles a."""
    q, R = [], []
    for j, l in enumerate(lobes):
        gap = (lobes[(j + 1) % len(lobes)] - l) % 360 or 360; base = lambda d: float(np.interp(math.radians(l + d) % (2 * np.pi), a, r, period=2 * np.pi)) + off
        top = base(0) + lobe; u = math.degrees(17.0 / top); v = math.degrees(30.0 / top) + 2.0                # the clamp pad is 34 mm wide
        cut = np.linspace(v, gap - v, 2 + max(1, round((gap - 2 * v) * math.radians(1) * r.mean() / 62)))
        for d, h in ((-u, top), (u, top), *((c, base(c) + (0 if i in (0, len(cut) - 1) else 2.5)) for i, c in enumerate(cut))):
            q.append(l + d); R.append(h)
    q = np.radians(q); P_ = np.c_[np.array(R) * np.cos(q), np.array(R) * np.sin(q)]; Q_ = np.roll(P_, -1, 0); out = np.full(len(a), np.nan)
    for p0, p1 in zip(P_, Q_):
        e = p1 - p0; c = p0[0] * e[1] - p0[1] * e[0]; den = np.cos(a) * e[1] - np.sin(a) * e[0]; t = c / np.where(np.abs(den) < 1e-9, 1e-9, den)
        w = (t[:, None] * np.c_[np.cos(a), np.sin(a)] - p0) @ e / (e @ e); ok = (t > 0) & (w >= -1e-9) & (w <= 1 + 1e-9); out[ok] = t[ok]
    out = np.interp(np.arange(len(a)), np.flatnonzero(~np.isnan(out)), out[~np.isnan(out)], period=len(a)); k = np.exp(-(np.arange(-9, 10) / 3.0) ** 2 / 2); k /= k.sum()
    return np.convolve(np.r_[out[-9:], out, out[:9]], k, "valid")                         # edges broken with a 12 mm radius


def cee(a, out, inn, gap, rc=8.0):
    """Outline of a ring that is open from -gap[0] to +gap[1] degrees, corners rounded."""
    f = lambda arr, t: np.interp(np.asarray(t) % (2 * np.pi), a, arr, period=2 * np.pi); t0, t1 = math.radians(gap[1]), 2 * np.pi - math.radians(gap[0]); u = np.linspace(0, np.pi / 2, 7)

    def end(t, s):                                                                      # outer corner to inner corner
        d, e = rc * (1 - np.cos(u)), rc * (1 - np.sin(u)); rho = np.r_[f(out, t) - d, (f(inn, t) + d)[::-1]]; q = t + s * np.r_[e, e[::-1]] / rho
        return np.c_[rho * np.cos(q), rho * np.sin(q)]
    arc = lambda arr, t: np.c_[f(arr, t) * np.cos(t), f(arr, t) * np.sin(t)]
    return np.r_[arc(out, np.linspace(t0 + rc * 1.3 / f(out, t0), t1 - rc * 1.3 / f(out, t1), 200)), end(t1, -1), arc(inn, np.linspace(t1 - rc * 1.3 / f(inn, t1), t0 + rc * 1.3 / f(inn, t0), 200)), end(t0, 1)[::-1]]


def optic(k, M, key, R, T=64.0, mesa=18.0, lobes=(90, 210, 330), lobe=20.0, power=2.5, gap=None, marks=(-62, -86), name=-90):
    """Off-axis asphere. Local z = face normal, y along the wide side. Polished face on a raised mesa with a crisp edge."""
    hx, hy = HALF[key]; n = 320; a = np.linspace(0, 2 * np.pi, n, endpoint=False); ca, sa = np.cos(a), np.sin(a)
    r = (np.abs(ca / hx) ** power + np.abs(sa / hy) ** power) ** (-1 / power)
    zf = lambda x, y: (x * x + y * y) / (2 * R)
    edge = lambda rr: zf(rr * ca, rr * sa); top = edge(r).max(); ze = lambda rr: edge(rr) - top
    body = flats(r, a, lobes, lobe); ring = lambda rr, z: np.stack([rr * ca, rr * sa, np.broadcast_to(z, (n,))], -1); B = basis(normal(key))
    at = lambda q, arr: float(np.interp(math.radians(q) % (2 * np.pi), a, arr, period=2 * np.pi))
    with k.at(P[key], B):
        m = 22; g = np.linspace(0, 1, m) ** .9; ri = r - 1.2
        Rr = np.stack([ring(ri * t, zf(ri * t * ca, ri * t * sa) - top) for t in g])
        nn = np.stack([-Rr[..., 0] / R, -Rr[..., 1] / R, np.ones(Rr.shape[:2])], -1); nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
        q = (np.arange(m - 1)[:, None] * n + np.arange(n)[None]).ravel(); w = (np.arange(m - 1)[:, None] * n + (np.arange(n)[None] + 1) % n).ravel()
        k.add(Rr.reshape(-1, 3), nn.reshape(-1, 3), np.stack([q, q + n, w + n, w], 1).ravel(), np.full(len(q), 4), M["mirror"],
              (Rr.reshape(-1, 3)[:, :2] / [hx, hy])[np.stack([q, q + n, w + n, w], 1).ravel()])
        up = np.array([0, 0, 1.0]); e = ze(r - 1.2)
        rings = [ring(ri, e), ring(r - .5, e - .05), ring(r, e - .6), ring(r + .5, -mesa), ring(r + 1.8, -mesa - 1.8), ring(body - 4.6, -mesa - 2.4), ring(body - 1.3, -mesa - 3.6),
                 ring(body, -mesa - 6.5), ring(body, -T + 5), ring(body - 1.4, -T + 1.4), ring(body - 6, -T)]
        R_ = np.array(rings)[:, ::-1]; k.loft(R_[:5], M["amber2"], 40, n0=up); k.loft(R_[4:9], M["amber"], 33); k.loft(R_[8:], M["amber2"], 30)      # polished mesa and chamfers, ground body
        down = normal(key)[2] < 0; light = down                                          # the backs we look down on are lightweighted
        # sandblasted marks, wrapped onto the ground body
        xy = np.c_[body * ca, body * sa]; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1))]; tn = np.roll(xy, -4, 0) - np.roll(xy, 4, 0); tn /= np.linalg.norm(tn, axis=1, keepdims=True)
        up_ = -1 if down else 1; mid = -mesa - 6 - (T - mesa - 12) * .5; X3 = np.c_[xy, tn[:, 1], -tn[:, 0]]; X3 = np.r_[X3, X3[:1]]

        def mark(q, tri, at_, scale=1.0):
            """Flat triangles (n,3,2) laid on the body around angle q."""
            w = np.asarray(tri, float).reshape(-1, 2) * scale + at_; s_ = (np.interp(math.radians(q) % (2 * np.pi), np.r_[a, 2 * np.pi], ln) + up_ * w[:, 0]) % ln[-1]
            x, y, nx, ny = (np.interp(s_, ln, X3[:, c]) for c in range(4)); nn = np.c_[nx, ny, 0 * nx]
            k.add(np.c_[x + nx * .08, y + ny * .08, mid + up_ * w[:, 1]], nn, np.arange(len(w)), np.full(len(w) // 3, 3), M["frost"], w)
        box = lambda x0, x1, y0, y1: [[[x0, y0], [x1, y0], [x1, y1]], [[x0, y0], [x1, y1], [x0, y1]]]; txt = lambda t, size: (lambda v, f: v[f])(*text_tris(t, size))
        bits = np.random.default_rng(int(SER[key])).integers(0, 2, (12, 12)); bits[0] = 1; bits[:, 0] = 1; bits[-1, ::2] = 1; bits[-1, 1::2] = 0; bits[::2, -1] = 0; bits[1::2, -1] = 1
        mark(marks[0], [t for j, i in zip(*np.nonzero(bits)) for t in box(i, i + 1, j, j + 1)], (-25, -3.7), .62); mark(marks[0], txt(f"{key}-{SER[key]}", 6.4), (2.5, 1.5)); mark(marks[0], txt("BLANK 0417-2  R1", 2.6), (2.5, -3.0))
        mark(marks[1], [t for i in range(-7, 7) for t in box(i, i + 1, -.16, .16)] + box(-.16, .16, -7, 7), (0, 0)); mark(marks[1], txt("+Y", 3.4), (5.6, 4.2))
        if light:
            z3 = lambda p, z: np.c_[p, np.full(len(p), z)]; dep = T - mesa - 14
            with k.at((0, 0, -T), rotx(math.pi)):
                pk = isogrid((ring(r - 3, 0)[:, :2] * [1, -1])[::8]); k.cap(ccw(ring(body - 6, 0)[:, :2] * [1, -1]), [inset(h, -1.3) for h in pk], 0, M["amber3"])
                for h in pk:
                    k.loft([z3(inset(h, -1.3), 0), z3(h, -1.3)], M["amber4"], 50); k.loft([z3(h, -1.3), z3(h, 4 - dep), z3(inset(h, 1.2), 1.2 - dep), z3(inset(h, 4), -dep)], M["amber3"], 50, n1=up); k.cap(inset(h, 4), [], -dep, M["amber3"])
        else:
            k.cap(ring(body - 6, 0)[:, :2], [], -T, M["amber"], up=False)
        # cross bores in the ground sides: a lapped metal bush at the mouth, and the bore itself running into the glass
        for q in [l + e for l in lobes for e in (34, 60, 86)]:
            s_ = float(np.interp(math.radians(q) % (2 * np.pi), np.r_[a, 2 * np.pi], ln)); bx, by, nx, ny = (float(np.interp(s_, ln, X3[:, c])) for c in range(4)); big = (q - lobes[0]) % 120 == 60; rb = 5.2 if big else 3.4
            with k.at((bx, by, mid + (6 if big else -5) * up_), basis((nx, ny, 0), (0, 0, 1))):
                k.turn([[rb, -.4], [rb, .5], [rb + .5, 1.0], [rb + 2.6, 1.0], [rb + 3.2, .4], [rb + 3.2, -.6]], M["invar"], 32, 30); k.turn([[1e-3, .10], [rb + .1, .10]], M["black"], 24)
                k.turn([[rb + .2, -1.0], [rb + .2, -64 if big else -40], [1e-3, -64 if big else -40]], M["bore"], 24, 30)
        # cradle: machined ring under the body, lightened by a row of holes
        z0, z1 = -T - 36, -T - 11; out, inn, mid = r + 60, r - 1, r + 40; m_h = int(2 * np.pi * mid.mean() / 34)
        ah = (np.arange(m_h) + .5) * 2 * np.pi / m_h; rh = np.interp(ah, a, mid, period=2 * np.pi)
        near = np.array([min(abs((math.degrees(t) - q + 180) % 360 - 180) for q in lobes) for t in ah]); keep = near * r.mean() * math.pi / 180 > 46
        clear = lambda t, m=0.0: np.array([not gap or not -gap[0] - m < (math.degrees(q) + 180) % 360 - 180 < gap[1] + m for q in t]); keep &= clear(ah, 5.0)      # M6's ring is open where M1's mount passes
        hs = [circle(10.5, 28, (rr * math.cos(t), rr * math.sin(t))) for rr, t, ok in zip(rh, ah, keep) if ok]
        with k.at((0, 0, z0)):
            k.plate(cee(a, out, inn, gap), z1 - z0, M["milled"], hs, 1.4, deep=M["bored"]) if gap else k.plate(ring(out, 0)[:, :2], z1 - z0, M["milled"], [ring(inn, 0)[:, :2]] + hs, 1.4, deep=M["bored"])
        for q, s in ((-gap[0], 1), (gap[1], -1)) if gap else ():                            # screws in the two open ends
            q = math.radians(q); rq = float(np.interp(q % (2 * np.pi), a, r, period=2 * np.pi)); n_ = (-s * math.sin(q), s * math.cos(q), 0)
            k.put("m5", [[(rq + e) * math.cos(q), (rq + e) * math.sin(q), (z0 + z1) / 2] for e in (13, 46)], n=n_)
        if key == "M5":                                                                   # closed underneath: the polished floor would mirror the glass from below
            with k.at((0, 0, z0 - 4)):
                k.plate(ring(inn + 12, 0)[:, :2], 4, M["black"], [circle(5.0, 20, (x, y)) for x, y in ((-24, -30), (24, 30), (0, 0))], .5)
        ab = ah + np.pi / m_h; ab = ab[clear(ab, 2.5)]; m_b = len(ab); rb = np.interp(ab, a, r, period=2 * np.pi)
        for s, z in ((1, z1), (-1, z0)):
            k.put("m5", np.c_[(rb + 52) * np.cos(ab), (rb + 52) * np.sin(ab), np.full(m_b, z)], n=(0, 0, s), scale=.9)
            k.put("dowel", np.c_[(rb + 29) * np.cos(ab), (rb + 29) * np.sin(ab), np.full(m_b, z)][::3], n=(0, 0, s))
        # serial number engraved round the rim, front side
        for txt, size, q0 in ((f"{key}  {SER[key]}", 11.0, name), ("POB 3400-07" if key in ("M1", "M6") else "POB-07", 5.0, name - (40 if key in ("M1", "M6") else 46))):
            v, tr = text_tris(txt, size); q0 = math.radians(q0); R0 = float(np.interp(q0 % (2 * np.pi), a, out, period=2 * np.pi)); fl = 1 if normal(key)[2] > 0 else -1
            th = q0 + fl * v[:, 0] / R0; rr = np.interp(th % (2 * np.pi), a, out, period=2 * np.pi) + .06
            nn = np.stack([np.cos(th), np.sin(th), 0 * th], 1); tr = tr if fl > 0 else tr
            k.add(np.stack([rr * np.cos(th), rr * np.sin(th), (z0 + z1) / 2 + fl * v[:, 1]], 1), nn, tr.ravel(), np.full(len(tr), 3), M["ink"], v[tr.ravel()])
        # mounts at the lobes
        for j, qd in enumerate(lobes):
            t = math.radians(qd); rl = at(qd, body)
            if not clear([t])[0]:                                                       # that pad rests on a finger under M1's ring, never in view
                continue
            with k.at((0, 0, 0), rotz(t)):
                with k.at((rl - 12, 0, -T), rotx(math.pi)):
                    k.put("puck", [[0, 0, 0]]); k.box(-6, 6, -9, 9, 4, 12, M["steel"], .8)
                k.box(rl + 5, rl + 30, -18, 18, z1, -mesa + 3, M["milled"], 1.6); k.box(rl - 20, rl + 30, -12, 12, -mesa + 3, -mesa + 17, M["milled"], 1.6)
                fl = 1 if normal(key)[2] > 0 else -1
                with k.at((rl + 30.05, 0, (z1 - mesa) / 2 + 8 * fl), basis((1, 0, 0), (0, 0, fl))):
                    k.text(key, 15, M["ink"]); k.text(SER[key], 5.5, M["ink"], (0, -11.5, 0))
                k.put("cup", [[rl - 10, 0, -mesa - 3.0]], scale=.6)
                k.put("m5", [[rl + 12, -7, -mesa + 17], [rl + 12, 7, -mesa + 17]]); k.put("m5", [[rl + 30, y, z] for y in (-13, 13) for z in (z1 + 7, -mesa - 4)], n=(1, 0, 0), scale=.8)
                with k.at((rl - 6, 0, -mesa + 17)):
                    k.rbox(17, 17, 0, 15, M["anod"], 1.5, .7); k.put("m3", [[0, 0, 15]])
                rim = math.sqrt(at(qd + math.degrees(26 / rl), out) ** 2 - 26 ** 2)
                with k.at((rl + 17.5, 26, z1)):                                         # position sensor looking at the body
                    with k.at((0, 0, 0), rotz(math.pi)):
                        k.put("smd", [[0, 0, 0]])
                    w = rim - rl - 17.5
                    for e in (-3.5, 0, 3.5):
                        k.cable([[11, e, 5], [w - 5, e * .8, 4.4], [w + 1.6, e * .7, -.6], [w + 2.0, e * .6, -9], [w + 1.4, e * .5, -21], *([[w - 3.5, e * .5 + 5, -30]] if fl > 0 else [[w - 5, e * .5, -28.4], [w - 26, e * .5, -28.2], [w - 43, e * .5 + 3, -29], [w - 47, e * .5 + 10, -30]])], 1.0, M["cab_white" if e else "cab_orange"], 7)
                    k.box(w + .2, w + 3.4, -5, 5, -14, -10.5, M["steel"], .5)            # small clip on the rim
            for sg in (-1, 1):                                                          # contact-free actuators either side of the clamp
                ta = t + sg * 40.0 / rl; ra = float(np.interp(ta % (2 * np.pi), a, body, period=2 * np.pi)) + 20; w = float(np.interp(ta % (2 * np.pi), a, out, period=2 * np.pi)) - ra
                with k.at((ra * math.cos(ta), ra * math.sin(ta), z1), rotz(ta)):
                    k.put("vca", [[0, 0, 0]], scale=.95)
                    for e in (-1.6, 1.6):
                        k.cable([[11, e, 22], [max(16.5, w * .7), e, 17], [w + 1, e * 1.2, 5], [w + 2.2, e * 1.2, -8], [w + 1.4, e * 1.2, -21], *([[w - 3.5, e * 1.2 + 5, -30]] if fl > 0 else [[w - 5, e * 1.2, -28.4], [w - 26, e * 1.2, -28.2], [w - 43, e * 1.2 + 3, -29], [w - 47, e * 1.2 + 10, -30]])], .9, M["cab_white" if e > 0 else "cab_orange"], 7)
                    k.box(w + .2, w + 3.2, -3.6, 3.6, -13, -10, M["steel"], .5)
        # harness under the rim: collects every lead and leaves along the arms
        ax = {"M1": (-.845, .845), "M6": (-.55, .62), "M3": (-.55, 1.41), "M5": (-1.15, .55)}.get(key, (-.55, .55)); arm, sunk = (14, 6) if key == "M6" else (26, 0)                                               # M6's arm passes between M1's two
        for sg, x_ in ((1, ax[1]), (-1, ax[0])):
            th = np.radians(np.arange(-90 - 7 * sg, 58 if sg > 0 else -238, 9.0 * sg) if not gap else np.arange(gap[1] + 5, 90, 8.0) if sg > 0 else np.arange(-gap[0] - 3, -238, -9.0)); rr = np.interp(th % (2 * np.pi), a, out if fl > 0 else r + 73, period=2 * np.pi) - (7 if fl > 0 else 60); zh = z0 - 5.0 - .6 * sg
            C = np.c_[rr * np.cos(th), rr * np.sin(th), np.full(len(th), zh)]; x0 = x_ * hx; y0 = C[-1, 1]; zz = z0 - arm + sunk - 4.8; yw = WALL_Y - 18
            C = np.r_[C, [[x0 + (C[-1, 0] - x0) * .5, y0 + 15, z0 - 13], [x0 + (C[-1, 0] - x0) * .1, y0 + 34, zz + 2], [x0, y0 + 56, zz], [x0, (y0 + 56 + yw) / 2, zz], [x0, yw - 14, zz], [x0, yw + 4, zz]]]
            k.loom(C, 3.4, 1.0, [M["cab_white"], M["cab_orange"], M["cab_white"], M["cab_black"]], 10, 5 + int(sg), (range(2, len(C) - 2, 3), M["ptfe"]), segs=5)
            with k.at((x0, yw, zz), rotx(math.pi / 2)):
                k.disc(7.5, 0, 4, M["blackox"], .8, 24)
            if gap and sg < 0:                                                          # small junction box where the harness starts
                with k.at((rr[0] * math.cos(th[0]), rr[0] * math.sin(th[0]), z0), rotz(th[0]) @ rotx(math.pi)):
                    k.rbox(17, 26, 0, 11, M["blackox"], 2.5, .8); k.put("m3", [[0, -9.5, 11], [0, 9.5, 11]])
        # back of the blank: bonded inserts, flat leads, datum cross
        with k.at((0, 0, -T), rotx(math.pi)):
            for q in np.radians([] if light else [22, 68, 112, 158, 202, 248, 292, 338]):
                rr = np.interp(-q % (2 * np.pi), a, r, period=2 * np.pi) * .62; c = (rr * math.cos(q), rr * math.sin(q))
                k.put("puck", [[*c, 0]], scale=.62)
                L = np.interp(-q % (2 * np.pi), a, r, period=2 * np.pi) - 2
                with k.at((0, 0, 0), rotz(q)):
                    k.quads([[[rr + 9, -3.2, .12], [L, -3.2, .12], [L, 3.2, .12], [rr + 9, 3.2, .12]]], M["kapton"])
                    k.quads([[[rr + 9, y - .35, .16], [L, y - .35, .16], [L, y + .35, .16], [rr + 9, y + .35, .16]] for y in (-1.8, 0, 1.8)], M["copper"])
            for A_ in (0, math.pi / 2):
                with k.at((0, 0, 0), rotz(A_)):
                    k.quads([[[-13, -.35, .1], [13, -.35, .1], [13, .35, .1], [-13, .35, .1]]], M["inkw"])
            fl = 1 if key in ("M2", "M4", "M6") else -1
            k.text(f"{key}-{SER[key]}", 13 if key == "M6" else 9, M["inkw"], (0, 30 * fl, .1), math.pi)
        # arms back to the wall
        for x in ax:
            yb = float(np.interp(math.radians(90 + (-1 if x > 0 else 1) * 30), a, out * np.abs(np.sin(a)))) - 26; x0 = x * hx; L = WALL_Y - yb
            with k.at((x0, 0, z0 - arm + sunk)):
                k.plate(np.array([[-19, yb], [19, yb], [19, WALL_Y], [-19, WALL_Y]], float), arm, M["milled2"], [slot(L - 62, 9, 8, (0, yb + 31 + (L - 62) / 2), math.pi / 2)] if L > 92 else [], 1.6)
                for y in (yb + 13, WALL_Y - 27):
                    k.put("m5", [[-9, y, 0], [9, y, 0]], n=(0, 0, -1)); k.put("m5", [[-9, y, arm], [9, y, arm]] if y > yb + 20 else np.zeros((0, 3))) if y > yb + 20 else None
            k.box(x0 - 22, x0 + 22, WALL_Y - 18, WALL_Y, z0 - 52, z0 + 22, M["milled"], 1.4); k.put("m5", [[x0 + e * 16, WALL_Y - 18, z0 - 13 + g_ * 30] for e in (-1, 1) for g_ in (-1, 1)], n=(0, -1, 0))


def wall(M):
    """The machined plate behind the mirrors, bays of lightening holes between ribs, services in front and behind."""
    k = Kit(); g = np.random.default_rng(21); x0, x1, z0, z1 = -770, 874, 112, 1392; px, pz = 137.0, 128.0; nx, nz = 12, 10
    with k.at((0, WALL_Y + 34, 0), basis((0, -1, 0), (0, 0, 1))):
        holes, panels = [], []
        for i in range(nx):
            for j in range(nz):
                cx, cz = x0 + (i + .5) * px, z0 + (j + .5) * pz; u = g.random()
                if u < .56:
                    holes.append(circle(47, 44, (cx, cz)))
                elif u < .70:
                    holes += [slot(96, 15, 9, (cx, cz + s * 27)) for s in (-1, 1)]
                elif u < .80:
                    holes += [circle(18, 28, (cx + a * 27, cz + b * 27)) for a in (-1, 1) for b in (-1, 1)]
                else:
                    panels.append((cx, cz, int(g.integers(3))))
        k.plate(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float), 34, M["milled"], holes, 1.8)
        for i in range(nx + 1):
            k.box(x0 + i * px - 5, x0 + i * px + 5, z0 + 4, z1 - 4, 34, 50, M["milled3"], 1.0) if 0 < i < nx else None
        for j in range(1, nz):
            k.box(x0 + 4, x1 - 4, z0 + j * pz - 4, z0 + j * pz + 4, 34, 46, M["milled3"], 1.0)
        for i in range(nx):
            for j in range(nz):
                cx, cz = x0 + (i + .5) * px, z0 + (j + .5) * pz
                k.put("m5", [[cx + a * 57, cz + b * 53, 34] for a in (-1, 1) for b in (-1, 1)])
        for cx, cz, t in panels:
            t = 2 if t == 0 and abs(cx + 16) < 20 and abs(cz - 816) < 20 else t               # M1's arm passes just below this one: no room for its cables
            if t == 0:                                                                  # connector plate
                with k.at((cx, cz, 34)):
                    k.rbox(100, 92, 0, 5, M["anod"], 4, .7); k.put("m3", [[a * 44, b * 40, 5] for a in (-1, 1) for b in (-1, 1)])
                    for a in (-25, 25):
                        for b in (-20, 20):
                            k.put("plug", [[a, b, 5]], scale=1.2)
                            k.cable([[a, b, 34], [a, b - 2, 48], [a + 3, b - 22, 60], [a + 5, b - 60, 52], [a * .9, b - 104, 45], [a * .9, b - 122, 24]], 3.0, M[("cab_orange", "cab_white", "cab_black")[(a > 0) + (b > 0)]], 8)
                            with k.at((a * .9, b - 122, 33)):
                                k.disc(6.6, 0, 3.6, M["blackox"], .8, 24)
            elif t == 1:
                with k.at((cx, cz, 34)):
                    k.put("boss", [[0, 0, 0]], scale=1.9); k.put("m5", [[44 * math.cos(q), 44 * math.sin(q), 0] for q in np.arange(8) * math.pi / 4])
            else:
                with k.at((cx, cz, 34)):
                    k.rbox(104, 98, 0, 7, M["milled2"], 5, .8); k.put("m3", [[a * 45, b * 42, 7] for a in (-1, 0, 1) for b in (-1, 1)])
                    k.text("POB  %02d-%d" % (abs(int(cx)) % 97, abs(int(cz)) % 9), 8, M["ink"], (0, 10, 7.05)); k.text("ALIGN AXIS Y", 5, M["ink"], (0, -8, 7.05))
        # coolant lines and looms climbing the wall, in front of the ribs
        for i, (x, ztop) in enumerate(((-655, 1300), (-637, 1300), (-145, 1340), (-127, 1340), (300, 1250), (318, 1250), (456, 900), (742, 1300), (760, 1300))):
            k.pipe([[x, 116, 62], [x, 420 + 30 * i, 62], [x + 34, 480 + 30 * i, 62], [x + 34, ztop, 62], [x + 34, ztop, 20]], 4, M["steel"], every=130, up=(0, 0, 1), joints=(0,) if i % 2 == 0 else (2,))
        for i, (x, n, r) in enumerate(((-514, 26, 11), (-238, 22, 10), (178, 30, 12), (520, 20, 9), (668, 24, 10))):
            t = np.linspace(94, 1380, 36); k.loom(np.c_[x + 5 * np.sin(t / 130 + i), t, 60 + 2 * np.sin(t / 90)], r, 1.9, [M["cab_white"], M["cab_white"], M["cab_orange"], M["cab_black"]], n, 30 + i, (range(2, 35, 3), M["ptfe"]))
    # dim service space behind the holes
    k.box(-900, 1160, WALL_Y + 190, WALL_Y + 200, 60, 1450, M["dark"], 1)
    for x in (-690, -560, -430, -290, -150, 0, 130, 270, 410, 540, 680, 810):
        k.cyls([[x, WALL_Y + 100 + 20 * math.sin(x), 100]], [[x, WALL_Y + 100 + 20 * math.sin(x), 1420]], 13, M["steel"], 20)
    for z in (300, 640, 980, 1260):
        k.cyls([[-860, WALL_Y + 140, z]], [[1120, WALL_Y + 140, z]], 9, M["copper"] if z in (640,) else M["steel"], 16)
    return k


def port(k, M, kind, seed=0, side=1):
    """What sits in the big holes of the end wall, seen from inside: feedthroughs, pump guards, blanking covers. Local z = 0 is the wall face, hole radius 74."""
    g = np.random.default_rng(seed); a24 = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    k.turn([[73.4, -28], [73.4, -5], [74.6, -3.6], [84, -3.6], [84.8, -2.8], [84.8, 3.4], [86, 4.6], [97, 4.6], [98.2, 3.4], [98.2, 0]], M["turned"], 72, 30)
    k.put("m5", np.c_[91.5 * np.cos(a24), 91.5 * np.sin(a24), np.full(24, 4.6)], scale=.9)
    if kind == "feed":                                                                  # connector plate with a small harness
        k.disc(73.4, -34, -26, M["milled2"], .6, 64); w = [(0, 0)] + [(44 * math.cos(q), 44 * math.sin(q)) for q in np.arange(6) * math.pi / 3 + .3]
        for i, (x, y) in enumerate(w):
            with k.at((x, y, -26)):
                k.disc(15, 0, 3, M["steel"], .6, 32); k.put("m3", [[12 * math.cos(q), 12 * math.sin(q), 3] for q in np.arange(4) * math.pi / 2 + .6], scale=.7); k.put("plug", [[0, 0, 3]], scale=1.25)
            c = M[("cab_white", "cab_orange", "cab_black", "cab_white")[int(g.integers(4))]]; e = g.uniform(-6, 6, 2)
            k.cable([[x, y, 6], [x, y - 2, 20], [x * .8, y * .8 - 16, 34 + e[0] * .5], [x * .3 + side * 6 + e[0], -82 - abs(y) * .1, 30 + e[1] * .4], [side * 34 + e[0], -112 + e[1] * .5, 17 + e[1] * .4], [side * 74 + e[0] * .4, -128 + e[1], 13 + e[0] * .4],
                     [side * 93 + e[0] * .5, -156 + e[1], 11 + e[1] * .4], [side * 93 + e[0] * .5, -204, 10 + e[1] * .4]], 3.4, c, 8)
        with k.at((side * 35, -112, 17), basis((side * .94, -.34, 0), (0, 0, 1))):
            k.disc(13, -2, 2, M["ptfe"], .5, 24)
    elif kind == "pump":                                                                # punched guard in front of a pump
        h = [(i * 11.0 + (j % 2) * 5.5, j * 9.526) for j in range(-7, 8) for i in range(-7, 8)]
        with k.at((0, 0, -16)):
            k.plate(circle(73.2, 72), 1.4, M["steel"], [circle(4.7, 12, q) for q in h if 14 < math.hypot(*q) < 66], .25)
            k.disc(9, 1.4, 5, M["steel"], .6, 32); k.put("m5", [[0, 0, 5]], scale=.9)
        k.turn([[0, -120], [73.4, -120]], M["black"], 32); k.disc(24, -70, -40, M["turned"], 3, 48)
        for q in np.arange(18) * math.pi / 9:                                           # stationary guide vanes, just visible through the holes
            with k.at((0, 0, -56), rotz(q)):
                k.quads([[[24, -7, -5], [70, -11, -6], [70, 9, 8], [24, 5, 7]]], M["steel"])
    elif kind == "blank":
        k.disc(73.2, -10, -2, M["milled3"], .8, 72); k.put("m5k", [[60 * math.cos(q), 60 * math.sin(q), -2] for q in np.arange(8) * math.pi / 4])
        k.put("boss", [[0, 0, -2]], scale=1.3); k.text("DN160  %02d" % (seed + 3), 8, M["ink"], (0, 37, -1.95)); k.text("BLANK", 5, M["ink"], (0, -37, -1.95))


def side(M):
    k = Kit(); zs = (300, 510, 720, 930, 1140, 1310)
    kinds = {(-150, 300): "pump", (-150, 510): "feed", (-150, 720): "pump", (-150, 930): "blank", (-150, 1140): "feed", (60, 300): "feed", (60, 510): "blank", (60, 720): "feed", (60, 930): "pump", (60, 1140): "blank"}
    with k.at((-790, 0, 0), basis((1, 0, 0), (0, 0, 1))):                                # local x = world y, y = world z
        hs = [circle(74, 52, (x, z)) for x in (-150, 60) for z in zs] + [circle(22, 28, (x, z)) for x in (-262, 170, 262) for z in np.arange(260, 1260, 105)]
        k.plate(np.array([[-420, 90], [306, 90], [306, 1392], [-420, 1392]], float), 30, M["milled2"], hs, 2.0)
        for i, ((x, z), kd) in enumerate(kinds.items()):
            with k.at((x, z, 30)):
                port(k, M, kd, i, 1 if x < 0 else -1)
        k.put("m8", [[x, z, 30] for x in (-45, 215) for z in np.arange(250, 1300, 105)])
        for x in (-45, 215):
            k.box(x - 7, x + 7, 100, 1380, 30, 44, M["milled3"], 1.2)
        for x, n, sd in ((-57, 18, 61), (-33, 16, 62)):                                 # trunk looms either side of the rib
            z = np.linspace(92, 1386, 40); k.loom(np.c_[x + 1.5 * np.sin(z / 90 + n), z, np.full(40, 40.0)], 7, 1.9, [M["cab_white"], M["cab_orange"], M["cab_white"], M["cab_black"]], n, sd, (range(1, 39, 2), M["ptfe"]))
        # the corner we only see dim and soft from the dish: the wall runs on, then turns
        k.plate(np.array([[-806, 90], [-423, 90], [-423, 1392], [-806, 1392]], float), 30, M["milled2"], [circle(74, 52, (x, z)) for x in (-540, -716) for z in zs] + [circle(22, 28, (-452, z)) for z in np.arange(260, 1260, 105)], 2.0)
        for x in (-628, -420):
            k.box(x - 7, x + 7, 100, 1380, 30, 44, M["milled3"], 1.2); k.put("m8", [[x + e, z, 30] for z in np.arange(250, 1300, 105) for e in (-19,)])
        for i, (x, z, kd) in enumerate(((-540, 930, "blank"), (-540, 720, "pump"), (-716, 1140, "pump"), (-540, 1140, "feed"), (-716, 930, "blank"))):
            with k.at((x, z, 30)):
                port(k, M, kd, 20 + i, 1)
    with k.at((0, -806, 0), basis((0, 1, 0), (0, 0, 1))):                                # front of the vessel, local x = -world x: black absorber panels in a milled frame
        k.box(-900, 812, 60, 1450, -12, -2, M["dark"], 1)
        for x in np.arange(-800, 812, 176):
            k.box(x - 9, x + 9, 90, 1392, -2, 26, M["milled3"], 1.6); k.put("m5", [[x, z, 26] for z in np.arange(130, 1390, 84)])
            for j, z in enumerate(np.arange(200, 1390, 216)):
                if x < 790:
                    with k.at((x + 88, z, 0)):
                        k.rbox(148, 196, 0, 9, M["anod"], 9, 1.6, holes=[slot(100, 10, 8, (0, q)) for q in np.linspace(-66, 66, 5)]); k.put("m3", [[a * 66, b * 90, 9] for a in (-1, 1) for b in (-1, 1)])
        for z in (92, 308, 524, 740, 956, 1172, 1390):
            k.box(-800, 790, z - 7, z + 7, -2, 20, M["milled3"], 1.4)
        for x, r in ((420, 6), (440, 6), (468, 9)):
            k.cyls([[x, 92, 44]], [[x, 1392, 44]], r, M["steel"], 20)
    k.box(-1000, -990, -820, 420, 60, 1450, M["dark"], 1)
    with k.at((0, 0, 1452), rotx(math.pi)):                                             # lid between the front and the stage girder, seen from below; local y = -world y
        k.box(-1000, 1200, 410, 814, -14, -2, M["dark"], 1); g = np.random.default_rng(12)
        for i, x in enumerate(np.arange(-976, 700, 168)):
            k.box(x - 10, x + 10, 412, 806, -2, 34, M["milled2"], 1.8); k.put("m5", [[x, y, 34] for y in np.arange(428, 806, 58)])
            for y, w in ((512, 172), (706, 172)):
                with k.at((x + 84, y, 0)):
                    k.plate(rrect(140, w, 10, 5), 8, M["milled3"], [circle(50, 48)] if (i + (y > 600)) % 2 else [slot(92, 13, 9, (0, q)) for q in (-52, -18, 18, 52)], 1.2)
                    k.put("m3k", [[u * 62, v * (w / 2 - 9), 8] for u in (-1, 1) for v in (-1, 1)])
        k.box(-980, 700, 602, 616, -2, 26, M["milled3"], 1.4)
        x = np.linspace(-985, 690, 44); k.loom(np.c_[x, 636 + 3 * np.sin(x / 70), np.full(44, 44.0)], 9, 1.9, [M["cab_white"], M["cab_orange"], M["cab_black"], M["cab_white"]], 20, 88, (range(2, 42, 3), M["ptfe"]))
        for y in (440, 458):
            k.pipe([[-990, y, 46], [690, y, 46]], 4.5, M["steel"], every=168, up=(0, 0, 1))
    return k


def gland(k, M, x, y, z, q=0.0):
    """Hex bulkhead fitting where a line dives through a plate."""
    with k.at((x, y, z), rotz(q)):
        k.disc(13, 0, 2.2, M["steel"], .5, 32)
        for z0, z1, r in ((2.2, 9.5, 9.0), (10.3, 15, 7.4)):
            h = lambda r_, z_: np.c_[circle(r_ / math.cos(math.pi / 6), 6), np.full(6, z_)]
            k.loft([h(r - .7, z0), h(r, z0 + .7), h(r, z1 - .7), h(r - .7, z1)], M["steel"], 20); k.cap(h(r - .7, 0)[:, :2], [], z1, M["steel"])


def floor(M):
    """Bottom of the box: thick plate, ring flange and the cone that seals the vacuum with a stream of gas."""
    k = Kit(); cs = lambda R, a, z: np.c_[R * np.cos(a), R * np.sin(a), np.full(np.shape(a), z)]
    with k.at((0, 0, 70)):
        sl = [slot(170, 24, 12, (x, y), q) for x, y, q in ((-430, -250, .0), (-430, -170, 0), (-430, 210, 0), (330, -300, 0), (-640, -40, math.pi / 2), (-560, -40, math.pi / 2))]
        k.plate(rrect(1560, 830, 30, 6), 34, M["milled3"], [circle(262, 128)] + sl, 2)
        k.put("m8", [[x, y, 34] for x in np.arange(-720, 740, 104) for y in (-385, 385)]); k.put("m5", [[x, y, 34] for x in (-330, -300, 290) for y in np.arange(-330, 340, 60)])
        for y in (-330, 330):
            k.box(-740, 740, y - 9, y + 9, 34, 58, M["milled"], 1.2)
        with k.at((0, -612, 0)):                                                       # front bay of the floor: pocketed, bolted, a cable duct along it
            k.plate(rrect(1640, 384, 12, 5), 30, M["milled2"], [slot(150, 22, 11, (x, y)) for x in np.arange(-660, 700, 220) for y in (-96, 96)], 1.8)
            k.put("m8", [[x, y, 30] for x in np.arange(-780, 790, 130) for y in (-172, 172)]); k.box(-800, 800, -9, 9, 30, 46, M["milled"], 1.2)
            k.put("m5", [[x, y, 30] for x in np.arange(-770, 780, 110) for y in (-40, 40)])
        k.plate(np.array([[784, -415], [1180, -415], [1180, 330], [784, 330]], float), 30, M["milled2"], [], 1.8)
    # flange rings, then the cone itself with its steps
    k.turn([[118, 112], [118, 128], [119.4, 129.4], [150, 129.4], [151.4, 128], [151.4, 119], [152.4, 118], [214, 118], [215.4, 116.6], [215.4, 108], [216.4, 107], [276, 107], [277, 106], [277, 90]], M["turned"], 192, 30)
    k.turn([[118, 112], [118, 124], [116.6, 125.4], [104, 125.4], [102.6, 124], [102.6, 120]][::-1], M["cone"], 192, 28, up=True)
    # five turned rings stacked into a funnel: slope, land with its screws, a dark joint, the next ring standing a little proud
    r, z, prof, lands = 102.6, 122.0, [], []; tone = ("cone", "cone2", "cone", "cone3", "cone", "cone2")
    for i in range(6):
        q = r * .765; land, lip, gap = .070 * r, .030 * r, .013 * r; z1 = z - 1.385 * (r - q); e = .010 * r
        k.turn([[q + land + gap, z1 - .05 * r], [q + land + gap, z1 + .01 * r], [q + land + gap + e, z1 + .01 * r + 1.385 * e], [r - e * .6, z - lip - e * .4], [r, z - lip], [r, z - e], [r + e * .4, z]], M[tone[i]], 192, 24, up=True)
        k.turn([[q + land, z1 - .05 * r], [q + land + gap + .02, z1 - .05 * r]], M["black"], 96, up=True)                                  # bottom of the joint
        k.turn([[q, z1 - e], [q + e, z1], [q + land - e, z1], [q + land, z1 - e], [q + land, z1 - .05 * r]], M[tone[(i + 1) % 6]], 192, 24, up=True); lands.append((q + land * .5, z1, r)); r, z = q, z1
    k.turn([[16.4, 4.6], [16.4, 5.6], [17.0, 6.2], [r - 1.2, z - .8], [r, z]], M["cone3"], 160, 24, up=True)
    for i, (rl, zl, R_) in enumerate(lands[:4]):                                         # socket screws on the lands, fewer and smaller on the way down
        n_ = (30, 24, 18, 12)[i]; w = np.arange(n_) * 2 * np.pi / n_ + .06 + .05 * i; k.put("m3", cs(rl, w, zl), scale=(.95, .74, .56, .42)[i])
    for w in np.linspace(0, 2 * np.pi, 36, endpoint=False) + .04:                       # gas nozzles in the first slope
        u = np.array([math.cos(w), math.sin(w), 0]); nn = unit(-1.385 * u + V(0, 0, 1.0)); t = .52; c0, c1 = V(102.6, 0, 122.0 - .030 * 102.6), V(102.6 * (.765 + .083), 0, 122.0 - 1.385 * 24.1); m_ = c0 + (c1 - c0) * t
        with k.at(tuple(m_[0] * u + V(0, 0, m_[2]) + nn * .03), basis(nn)):
            k.turn([[.95, -.2], [.95, .25], [1.25, .45], [2.0, .45], [2.3, .2], [2.3, -.2]], M["steel"], 20); k.turn([[1e-3, .06], [1.0, .06]], M["black"], 14)
    # a thermocouple lead runs down one side, held by a clip on each land
    w = math.radians(152); u, v_ = V(math.cos(w), math.sin(w), 0), V(-math.sin(w), math.cos(w), 0); L_ = [(rl, zl) for rl, zl, _ in lands[:3]]
    pts = [152 * u + V(0, 0, 132) + 9 * v_, 128 * u + V(0, 0, 132.5) + 4 * v_, 108 * u + V(0, 0, 128.5), 101 * u + V(0, 0, 122)]
    for i, (rl, zl) in enumerate(L_):
        b_ = (-2.2, 1.6, -.8)[i] * v_; pts += [(rl + 7.0) * u + b_ + V(0, 0, zl + 8.6), (rl + 1.2) * u + b_ + V(0, 0, zl + 1.7), (rl - 3.6) * u + b_ + V(0, 0, zl + .2)]
        with k.at(tuple((rl + .4) * u + b_ + V(0, 0, zl)), rotz(w)):
            k.box(-1.7, 1.7, -5.2, 5.2, .0, 2.9, M["steel"], .4); k.put("m3", [[0, -3.6, 2.9]], scale=.42)
    pts += [(L_[-1][0] - 7.5) * u - .4 * v_ + V(0, 0, L_[-1][1] - 5.4)]; k.cable([list(q) for q in pts], .85, M["cab_orange"], 8)
    with k.at(tuple(pts[-1] + V(0, 0, -.6)), basis(unit(-1.385 * u + V(0, 0, 1.0)), tuple(u))):
        k.rbox(4.2, 6.4, -.5, 1.9, M["nickel"], .8, .3)
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False); k.put("m5", cs(135, a, 129.4), scale=.9)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False) + .1; k.put("m8", cs(184, a, 118))
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False) + .05; k.put("m5", cs(247, a, 107))
    for d in range(0, 360, 30):
        q = math.radians(d); k.text(str(d), 4.4, M["ink"], (145 * math.cos(q), 145 * math.sin(q), 129.45), q - math.pi / 2)
    k.text("DGL  N  0417", 9, M["ink"], (0, -204, 118.05), 0)
    for d in (38, 112, 158, 232, 290, 340):                                             # gas feeds
        q = math.radians(d); c, s = math.cos(q), math.sin(q)
        k.put("vcr", [[164 * c, 164 * s, 131]], n=(c, s, 0)); k.tube([[152 * c, 152 * s, 131], [312 * c, 312 * s, 131], [312 * c, 312 * s, 92]], 4, M["steel"], segs=12, fillet=17); gland(k, M, 312 * c, 312 * s, 104, q)
        with k.at((238 * c, 238 * s, 131), rotz(q)):                                     # standoff clip half way
            k.put("pclip", [[0, 0, 0]]); k.box(-4, 4, -8, 8, -24, -8, M["alu"], .5)
    for d in (15, 135, 255):
        q = math.radians(d)
        with k.at((132 * math.cos(q), 132 * math.sin(q), 129.4), rotz(q + math.pi)):
            k.put("smd", [[0, 0, 0]])
            for e in (-3.5, 0, 3.5):
                k.cable([[-11, e, 5], [-24, e, 4], [-42, e * 1.1, -5], [-60, e * 1.2, -9.2], [-76, e * 1.1 + 1, -9.4], [-86, e + 2.5, -9.8], [-95, e + 4, -16.5], [-106, e * .9 + 6, -20.6], [-150, e * .7 + 12, -21], [-172, e * .5 + 14, -20], [-181, e * .4 + 14, -30], [-182, e * .4 + 14, -44]], 1.0, M["cab_white" if e else "cab_orange"], 7)
            with k.at((-181.5, 14, -25.4)):
                k.disc(6.5, 0, 3.2, M["ptfe"], .8, 24)
    x = np.r_[np.linspace(-740, -318, 14), -304, -298, -297]; n = len(x)                # harness along the floor, down through an oval gland
    k.loom(np.c_[x, -300 + 8 * np.sin(np.linspace(0, 6, n)), np.r_[np.full(14, 114.0), 111, 101, 84]], 9, 1.9, [M["cab_white"], M["cab_orange"], M["cab_black"]], 22, 77, (range(1, 13, 2), M["ptfe"]))
    with k.at((-297, -302, 104)):
        k.turn([[13, 0], [13, 5], [14, 6], [19, 6], [20, 5], [20, 0]], M["blackox"], 40, 30, up=True)
    k.pipe([[-668, 140, 84], [-668, 140, 116], [-380, 140, 116], [-340, 190, 116], [-340, 312, 116]], 4, M["steel"], every=100, up=(0, 0, 1), joints=(1,)); k.pipe([[-694, 158, 84], [-694, 158, 116], [-372, 158, 116], [-322, 208, 116], [-322, 312, 116]], 4, M["steel"], every=100, up=(0, 0, 1)); gland(k, M, -668, 140, 104); gland(k, M, -694, 158, 104)
    ring = lambda x, y, R: k.turn([[R, 104], [R, 108.5], [R + 1, 109.5], [R + 5, 109.5], [R + 6, 108.5], [R + 6, 104]], M["blackox"], 36, 30, up=True)
    for x, y, R in ((-750, -57, 11), (-750, -33, 11), *((x, WALL_Y - 26, r + 3) for x, r in ((-514, 11), (-238, 10), (178, 12), (520, 9)))):
        with k.at((x, y, 0)):
            ring(x, y, R)
    k.turn([[0, 0], [150, 0]], M["wafer"], 96)
    return k


def tower(M):
    k = Kit()
    for key, s in SPEC.items():
        optic(k, M, key, **s)
    return k
