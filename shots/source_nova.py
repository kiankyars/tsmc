"""The glowing gas of the main pulse, computed as light summed along the lens's own lines of sight (thin gas: light only adds).

One smooth bubble of lit hydrogen, blue-violet inside and pale pink at its thin bright rim, a little lopsided and denser towards the bowl, with a faint second
front behind the first; in the middle the star with a corona of fine soft tracks, the tin ions that fly out. No bpy in here: runs on the processor.
"""
import math
import numba as nb
import numpy as np

from . import source_time as T

SENSOR = 36.0
HOT = np.array((-.16, .10, -1.0)) / math.sqrt(.16 ** 2 + .1 ** 2 + 1)         # the laser came from the bowl, so the cloud leans that way


@nb.njit(fastmath=True)
def sst(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ the bubble
LOBE = np.array([(-.55, .62, .56, .70), (.86, .30, .42, .52), (.10, -.93, .35, .62), (-.72, -.42, -.55, .50)])            # direction and strength of the brighter regions
IN = .73                                                  # a faint second front follows the first at this share of its radius


@nb.njit(inline="always")
def _lop(x, y, z, ax, ay, az):
    """Radius of the front in the direction (x, y, z), 1 on average, and how dense the gas is there. Smooth: nothing finer than an eighth of the way round."""
    h = x * ax + y * ay + z * az; p = .62 * x - .48 * y + .62 * z; q = -.30 * x + .86 * y + .41 * z; s = .81 * x + .35 * y - .47 * z
    r = 1.0 + .050 * h + .026 * (1.5 * p * p - .5) + .020 * (2.5 * q * q * q - 1.5 * q) + .013 * (35 * s * s * s * s - 30 * s * s + 3) / 8
    d = .78 + .44 * h
    for k in range(4):                                                                     # four large soft lobes
        d += LOBE[k, 3] * math.exp((x * LOBE[k, 0] + y * LOBE[k, 1] + z * LOBE[k, 2] - 1.0) / .20)
    return r, d


@nb.njit(parallel=True, fastmath=True)
def bubble(out, eye, X, Y, Z, tw, th, cen, R0, P, hot):
    """Adds the shell to out (h, w, 3). eye, cen, R0 in mm; X right, Y up, Z back; tw, th: half picture size at distance 1. P: brightness, thickness outside and inside, filling, melt."""
    br, wo, wi, fill, melt = P; h, w, _ = out.shape; ax, ay, az = hot
    ox, oy, oz = (eye[0] - cen[0]) / R0, (eye[1] - cen[1]) / R0, (eye[2] - cen[2]) / R0
    for j in nb.prange(h):
        sy = (1 - 2 * (j + .5) / h) * th
        for i in range(w):
            sx = (2 * (i + .5) / w - 1) * tw
            dx, dy, dz = X[0] * sx + Y[0] * sy - Z[0], X[1] * sx + Y[1] * sy - Z[1], X[2] * sx + Y[2] * sy - Z[2]
            l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
            b = ox * dx + oy * dy + oz * dz; q = b * b - (ox * ox + oy * oy + oz * oz - 1.30)
            if q <= 0: continue
            q = math.sqrt(q); t, t1 = max(-b - q, 0.0), -b + q; r_ = g_ = b_ = 0.0
            t += (((i * 73856093) ^ (j * 19349663)) & 1023) / 1023.0 * .004
            while t < t1:
                x, y, z = ox + t * dx, oy + t * dy, oz + t * dz; r = math.sqrt(x * x + y * y + z * z) + 1e-6
                R1, den = _lop(x / r, y / r, z / r, ax, ay, az); u = r / R1; v = u - 1.0
                v2 = u / IN - 1.0; st = max(.0024, min(.04, .20 * min(abs(v), 1.6 * abs(v2)))) if u > .50 else .04
                if v > 0: s = math.exp(-(v / wo) ** 2)
                else: s = math.exp(v / wi)
                s += .13 * (math.exp(-(v2 / .055) ** 2) if v2 > 0 else math.exp(v2 / .10))
                if s > 1e-4 or u < 1:
                    near = 1.0 if melt <= 0 else sst(0.0, melt, t)                                  # gas right at the lens melts away, or it would vanish from one frame to the next as we pass through the front
                    k = sst(.86, 1.0, u); g = br * den * s * st * near; f = br * fill * math.exp(-(u / .52) ** 2) * st * near if u < 1 else 0.0
                    r_ += g * (.31 + .69 * k) + f * .23; g_ += g * (.17 + .28 * k) + f * .23; b_ += g * (1.0 - .22 * k) + f
                t += st
            out[j, i, 0] += r_; out[j, i, 1] += g_; out[j, i, 2] += b_


# ------------------------------------------------------------------ the tracks
def _tracks(n=5600, seed=9):
    """Directions of the ions, how far each is seen (in radii of the star) and how bright it is. They leave in bundles, some dense, some loose."""
    r = np.random.default_rng(seed); k = 46; c = r.normal(size=(k, 3)) + .25 * HOT; c /= np.linalg.norm(c, axis=1, keepdims=True); share = r.gamma(1.3, 1.0, k); share /= share.sum(); wide = r.uniform(.07, .22, k)
    i = r.choice(k, n, p=share); d = c[i] + wide[i][:, None] * r.normal(size=(n, 3)); lone = r.random(n) < .30; d[lone] = r.normal(size=(int(lone.sum()), 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d, r.uniform(.30, .95, n) * r.uniform(.7, 1.1, k)[i], np.minimum(r.gamma(.7, 1.4, n), 4.0)


TR = _tracks()


@nb.njit(fastmath=True)
def tracks(out, eye, X, Y, Z, tw, cen, R, front, D, reach, amp, bri, wid, foc):
    """Draws every track as a faint soft line in space. It starts inside the star (radius R), fades with its own length, is gone at two and a half radii, and never overtakes the front."""
    h, w, _ = out.shape; k = w / 2 / tw; n = 40
    for m in range(len(reach)):
        px = py = 0.0; ok = False
        for a in range(n + 1):
            u = .55 + 2.35 * a / n; q = u * R
            vx, vy, vz = cen[0] + D[m, 0] * q - eye[0], cen[1] + D[m, 1] * q - eye[1], cen[2] + D[m, 2] * q - eye[2]
            z = -(vx * Z[0] + vy * Z[1] + vz * Z[2])
            if z < .05 * foc: ok = False; continue
            x = w / 2 + (vx * X[0] + vy * X[1] + vz * X[2]) / z * k; y = h / 2 - (vx * Y[0] + vy * Y[1] + vz * Y[2]) / z * k
            if ok:
                ln = math.hypot(x - px, y - py); c = max(1, int(ln / .8)); s = wid * (.75 + .35 * u); s = max(.55, min(s, .012 * w))
                e = bri * amp[m] * w / 2560 * math.exp(-(max(u - .9, 0.0) / reach[m]) ** 1.6) * (1 - sst(2.0, 2.9, u)) * (1 - sst(.55, .92, q / front)) * min(1.0, ln / c) / (s * 2.5)
                if e > 1e-6:
                    rr = int(2.6 * s) + 1
                    for i in range(c):
                        f = (i + .5) / c; cx, cy = px + (x - px) * f, py + (y - py) * f; ix, iy = int(cx), int(cy)
                        if ix < -rr or iy < -rr or ix >= w + rr or iy >= h + rr: continue
                        for jj in range(max(0, iy - rr), min(h, iy + rr + 1)):
                            for ii in range(max(0, ix - rr), min(w, ix + rr + 1)):
                                g = e * math.exp(-((ii + .5 - cx) ** 2 + (jj + .5 - cy) ** 2) / (2 * s * s))
                                out[jj, ii, 0] += g * .74; out[jj, ii, 1] += g * .72; out[jj, ii, 2] += g
            px, py, ok = x, y, True


@nb.njit(parallel=True, fastmath=True)
def zoom(im, cx, cy, k0, k1, n):
    """Motion blur of something that grows on the picture: average of n sizes between k0 and k1 around (cx, cy)."""
    h, w, _ = im.shape; o = np.zeros_like(im)
    for j in nb.prange(h):
        for i in range(w):
            for m in range(n):
                k = 1.0 / (k0 + (k1 - k0) * (m + .5) / n); x = min(max(cx + (i - cx) * k, 0.0), w - 1.001); y = min(max(cy + (j - cy) * k, 0.0), h - 1.001)
                a, b = int(x), int(y); x -= a; y -= b
                for c in range(3): o[j, i, c] += ((im[b, a, c] * (1 - x) + im[b, a + 1, c] * x) * (1 - y) + (im[b + 1, a, c] * (1 - x) + im[b + 1, a + 1, c] * x) * y) / n
    return o


# ------------------------------------------------------------------ timeline
def shots(f):
    """Plasmas alive at frame f: (centre mm, radius of the front mm, parameters, seed). Only the main pulse: the single shots before it are small soft balls (source_glow.ball)."""
    if f < T.F_MAIN - .6: return []
    c = T.disc_pos(T.F_MAIN); i = lambda x, y: float(np.interp(f, x, y))
    P = (i([217.4, 218, 219, 220, 222, 225, 228, 230, 232, 234, 240], [0, 1.2, 4.0, 5.0, 4.6, 3.5, 2.7, 1.9, 1.25, .75, .15]), .009, i([218, 222, 230], [.060, .044, .040]),
         i([218, 221, 226, 231, 236], [.40, .30, .25, .22, .15]), .13, i([218, 219, 220, 223, 228, 233, 240], [0, .032, .064, .080, .072, .024, 0]))
    return [((float(c[0]), 0.0, float(c[2])), T.shell_radius(f), P, 0)]


CORE = ((.10, 1.0, (.96, .95, 1.0)), (.18, .16, (.84, .84, 1.0)), (.30, .022, (.64, .62, 1.0)), (.48, .003, (.56, .40, 1.0)))          # width, brightness, colour


@nb.njit(parallel=True, fastmath=True)
def star(out, eye, X, Y, Z, tw, th, cen, W, C):
    """Adds the star: soft balls of light on top of each other. W: widths in mm, C (n, 3): brightness."""
    h, w, _ = out.shape; vx, vy, vz = cen[0] - eye[0], cen[1] - eye[1], cen[2] - eye[2]; v2 = vx * vx + vy * vy + vz * vz
    for j in nb.prange(h):
        sy = (1 - 2 * (j + .5) / h) * th
        for i in range(w):
            sx = (2 * (i + .5) / w - 1) * tw
            dx, dy, dz = X[0] * sx + Y[0] * sy - Z[0], X[1] * sx + Y[1] * sy - Z[1], X[2] * sx + Y[2] * sy - Z[2]
            t = (vx * dx + vy * dy + vz * dz) / math.sqrt(dx * dx + dy * dy + dz * dz); a = math.atan2(sy, sx)
            b2 = max(v2 - t * t, 0.0) * (1 + .045 * math.sin(2 * a + .7) + .030 * math.sin(3 * a + 2.1)) if t > 0 else 1e9                 # never quite round
            for k in range(len(W)):
                e = b2 / (W[k] * W[k])
                if e < 30:
                    e = math.exp(-e); out[j, i, 0] += C[k, 0] * e; out[j, i, 1] += C[k, 1] * e; out[j, i, 2] += C[k, 2] * e


def sun(f):
    """Widths and colours of the star of frame f for star()."""
    R, s, Rh, sh, c = T.sun(f); a, b = s / sum(p[1] for p in CORE), sh / sum(p[1] for p in T.HALO)
    return np.asarray(c, float), np.array([p[0] * R for p in CORE] + [p[0] * Rh for p in T.HALO]), np.array([np.asarray(p[2]) * p[1] * a for p in CORE] + [np.asarray(p[2]) * p[1] * b for p in T.HALO])


MARGIN = 1.06                                             # the pictures reach a little past the frame, so their edge never shows


def lens(f):
    c = T.cam(f); eye = np.asarray(c["loc"], float); z = eye - np.asarray(c["look"], float); z /= np.linalg.norm(z)
    x = np.cross(np.asarray(c["up"], float), z); x /= np.linalg.norm(x); y = np.cross(z, x)
    a = c["roll"]; x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    return eye, x, y, z, MARGIN * SENSOR / 2 / c["lens"]


def _on_picture(f, k, w):
    """Where plasma k of shots(f) is in the picture and how big: x, y, radius in pixels."""
    eye, x, y, z, tw = lens(f); o = shots(f)
    if k >= len(o): return None
    v = np.asarray(o[k][0]) - eye; d = -float(v @ z)
    if d <= 0: return None
    return (v @ x) / d / tw, -(v @ y) / d / tw, o[k][1] / d / tw


def plate(f, w=1280, h=540, shutter=.20):
    """The glowing gas of frame f as it should look after exposure, blurred along its growth like everything else in the picture."""
    out = np.zeros((h, w, 3), np.float32); eye, x, y, z, tw = lens(f); S = shots(f); D, reach, amp = TR
    for i, (cen, R, P, _) in enumerate(S):
        c = np.asarray(cen, float); a = np.zeros((h, w, 3), np.float32); bubble(a, eye, x, y, z, tw, tw * h / w, c, float(R), tuple(P[:5]), HOT)
        if P[5] > 0: tracks(a, eye, x, y, z, tw, c, T.star_radius(f), float(R), D, reach, amp, float(P[5]), .85 * w / 2560, float(np.linalg.norm(eye - c)))
        px = _on_picture(f, i, w)
        if shutter and px:
            size = px[2] * w / 2; p0, p1 = _on_picture(f - shutter / 2, i, w), _on_picture(f + shutter / 2, i, w)
            if p0 and p1:
                k0, k1 = p0[2] / px[2], p1[2] / px[2]; blur = abs(k1 - k0) * min(size, w)
                if blur > 1.0: a = zoom(a, (px[0] + 1) * w / 2 - .5, (px[1] + h / w) * w / 2 - .5, k0, k1, int(min(48, max(3, blur + 1))))
        out += a
    if S:
        c, W, C = sun(f); star(out, eye, x, y, z, tw, tw * h / w, c, W, C)
    return out
