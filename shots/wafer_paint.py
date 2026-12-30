"""Shot 6: exact-coverage painter for chip layout. Coordinates in um inside one exposure field, y up.

Every primitive is laid down with its true area coverage per texel, and noise only contains wavelengths the texel can hold.
The same layout painted at a coarser texel is therefore the average of the finer painting: zoom levels agree by construction.
"""
import math
import numpy as np
from scipy import sparse

P_LO, P_SPAN = 0.30, 40.0                                       # grating pitch code: d = P_LO * P_SPAN ** code, um


def code(d):
    return float(np.log(np.asarray(d, float) / P_LO) / np.log(P_SPAN))


def h01(ix, iy, seed):
    """Hash integer lattice points to 0..1."""
    x = (np.asarray(ix, np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.asarray(iy, np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64((seed * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF)
    x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9); x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB); x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class Canvas:
    def __init__(s, x0, y0, tau, w, h):
        s.x0, s.y0, s.tau, s.w, s.h = float(x0), float(y0), float(tau), int(w), int(h)
        s.x1, s.y1 = s.x0 + w * tau, s.y0 + h * tau
        s.rgb = np.zeros((h, w, 3), np.float32)                 # colour of the flat, seen in light that comes back up the lens
        s.pit = np.zeros((h, w, 2), np.float32)                 # pitch codes of the x and y gratings
        s.eff = np.zeros((h, w, 2), np.float32)                 # their strength 0..1

    # ---- 1D coverage -----------------------------------------------------
    def _edges(s, ax, i0, i1):
        o = s.x0 if ax == 0 else s.y0
        return o + s.tau * np.arange(i0, i1 + 1)

    def _range(s, ax, a, b):
        o, n = (s.x0, s.w) if ax == 0 else (s.y0, s.h)
        i0 = max(0, int(np.floor((a - o) / s.tau + 1e-9))); i1 = min(n, int(np.ceil((b - o) / s.tau - 1e-9)))
        return i0, i1

    def iv(s, ax, a, b):
        """Coverage of one interval."""
        i0, i1 = s._range(ax, a, b)
        if i1 <= i0:
            return None
        t = s._edges(ax, i0, i1)
        return i0, i1, (np.clip(np.minimum(b, t[1:]) - np.maximum(a, t[:-1]), 0, None) / s.tau).astype(np.float32)

    def per(s, ax, a, b, pitch, width, phase=0.0):
        """Coverage of lines of `width` repeating every `pitch` from a+phase, cut to a..b.
        Lines too fine for the texel melt into their mean instead of beating against the grid."""
        i0, i1 = s._range(ax, a, b)
        if i1 <= i0:
            return None
        t = np.clip(s._edges(ax, i0, i1), a, b)
        q = np.clip((pitch / s.tau - 2.2) / 1.8, 0, 1); q = q * q * (3 - 2 * q)
        mean = np.diff(t) * (width / pitch)
        if q <= 0:
            return i0, i1, (mean / s.tau).astype(np.float32)
        u = (t - a - phase) / pitch
        k = np.floor(u)
        F = k * width + np.minimum((u - k) * pitch, width)
        return i0, i1, ((mean + q * (np.diff(F) - mean)) / s.tau).astype(np.float32)

    def hit(s, x0, x1, y0, y1):
        return x1 > s.x0 and x0 < s.x1 and y1 > s.y0 and y0 < s.y1

    # ---- laying colour ---------------------------------------------------
    def put(s, cx, cy, rgb=None, e=None, a=1.0):
        """Blend a colour and/or a grating strength over coverage cx times cy."""
        if cx is None or cy is None:
            return
        i0, i1, vx = cx; j0, j1, vy = cy
        k = ((vy[:, None] * vx[None]) * a)[..., None]
        if rgb is not None:
            d = s.rgb[j0:j1, i0:i1]; d += k * (np.asarray(rgb, np.float32) - d)
        if e is not None:
            d = s.eff[j0:j1, i0:i1]; d += k * (np.asarray(e, np.float32) - d)

    def rect(s, x0, x1, y0, y1, rgb=None, e=None, a=1.0):
        s.put(s.iv(0, x0, x1), s.iv(1, y0, y1), rgb, e, a)

    def vlines(s, x0, x1, y0, y1, pitch, width, rgb=None, e=None, a=1.0, phase=0.0):
        s.put(s.per(0, x0, x1, pitch, width, phase), s.iv(1, y0, y1), rgb, e, a)

    def hlines(s, x0, x1, y0, y1, pitch, width, rgb=None, e=None, a=1.0, phase=0.0):
        s.put(s.iv(0, x0, x1), s.per(1, y0, y1, pitch, width, phase), rgb, e, a)

    def dots(s, x0, x1, y0, y1, px, py, wx, wy, rgb=None, e=None, a=1.0, fx=0.0, fy=0.0):
        s.put(s.per(0, x0, x1, px, wx, fx), s.per(1, y0, y1, py, wy, fy), rgb, e, a)

    def frame(s, x0, x1, y0, y1, w, rgb=None, e=None, a=1.0):
        """Outline of width w, inside the rectangle."""
        s.rect(x0, x1, y0, y0 + w, rgb, e, a); s.rect(x0, x1, y1 - w, y1, rgb, e, a)
        s.rect(x0, x0 + w, y0 + w, y1 - w, rgb, e, a); s.rect(x1 - w, x1, y0 + w, y1 - w, rgb, e, a)

    def scale(s, x0, x1, y0, y1, krgb=None, ke=None):
        """Multiply a region by arrays or numbers (texels whose centre lies inside)."""
        v = s.view(x0, x1, y0, y1)
        if krgb is not None:
            s.rgb[v] *= krgb if np.ndim(krgb) != 2 else krgb[..., None]
        if ke is not None:
            s.eff[v] *= ke if np.ndim(ke) != 2 else ke[..., None]

    def stamp(s, cx, cy, m, rgb=None, e=None, a=1.0):
        """Blend with an explicit coverage array whose lower left texel is (cx, cy) in texel indices."""
        j0, i0 = max(0, cy), max(0, cx); j1, i1 = min(s.h, cy + m.shape[0]), min(s.w, cx + m.shape[1])
        if j1 <= j0 or i1 <= i0:
            return
        k = m[j0 - cy:j1 - cy, i0 - cx:i1 - cx, None] * a
        if rgb is not None:
            d = s.rgb[j0:j1, i0:i1]; d += k * (np.asarray(rgb, np.float32) - d)
        if e is not None:
            d = s.eff[j0:j1, i0:i1]; d += k * (np.asarray(e, np.float32) - d)

    def poly(s, pts, rgb=None, e=None, a=1.0, sub=4):
        """Any polygon, supersampled coverage. Tiny ones collapse to their area."""
        from PIL import Image, ImageDraw
        p = np.asarray(pts, float)
        i0, i1 = s._range(0, p[:, 0].min(), p[:, 0].max()); j0, j1 = s._range(1, p[:, 1].min(), p[:, 1].max())
        if i1 <= i0 or j1 <= j0:
            return
        w, h = i1 - i0, j1 - j0
        if w * h > 4e7:
            sub = 1
        im = Image.new("L", (w * sub, h * sub), 0)
        q = (p - [s.x0 + i0 * s.tau, s.y0 + j0 * s.tau]) / s.tau * sub - .5
        ImageDraw.Draw(im).polygon([tuple(v) for v in q], fill=255)
        m = np.asarray(im, np.float32).reshape(h, sub, w, sub).mean((1, 3)) / 255
        s.stamp(i0, j0, m, rgb, e, a)

    def pitch(s, x0, x1, y0, y1, dx, dy):
        """Block level gratings: pitch in um along x and y. No blending: a texel belongs to one block."""
        s.pit[s.view(x0, x1, y0, y1)] = (code(dx), code(dy))

    def view(s, x0, x1, y0, y1):
        """Array slices for a rectangle (texels whose centre is inside)."""
        i0, i1 = (int(np.clip(np.ceil((v - s.x0) / s.tau - .5), 0, s.w)) for v in (x0, x1))
        j0, j1 = (int(np.clip(np.ceil((v - s.y0) / s.tau - .5), 0, s.h)) for v in (y0, y1))
        return slice(j0, max(j0, j1)), slice(i0, max(i0, i1))

    # ---- noise -------------------------------------------------------------
    def noise(s, seed, size, x0=None, x1=None, y0=None, y1=None, aspect=1.0):
        """Smooth random field, cell `size` um (times aspect in x), mean 0, roughly -1..1; vanishes when the texel cannot hold it."""
        x0 = s.x0 if x0 is None else x0; x1 = s.x1 if x1 is None else x1; y0 = s.y0 if y0 is None else y0; y1 = s.y1 if y1 is None else y1
        v = s.view(x0, x1, y0, y1); j0, j1, i0, i1 = v[0].start, v[0].stop, v[1].start, v[1].stop
        if i1 <= i0 or j1 <= j0:
            return np.zeros((max(0, j1 - j0), max(0, i1 - i0)), np.float32)
        fade = float(np.clip((size / s.tau - 0.8) / 1.2, 0, 1))
        if fade <= 0:
            return np.zeros((j1 - j0, i1 - i0), np.float32)
        Wx, a0, n = _bspline(s.x0 + s.tau * (np.arange(i0, i1) + .5), size * aspect)
        Wy, b0, m = _bspline(s.y0 + s.tau * (np.arange(j0, j1) + .5), size)
        V = h01(np.arange(a0, a0 + n)[None], np.arange(b0, b0 + m)[:, None], seed) * 2 - 1
        return ((Wy @ (Wx @ V.T).T) * (1.9 * fade)).astype(np.float32)

    def cells(s, seed, sx, sy, x0, x1, y0, y1):
        """A grid of rectangles sx by sy um, each with its own random value -1..1, averaged exactly over every texel."""
        v = s.view(x0, x1, y0, y1); j0, j1, i0, i1 = v[0].start, v[0].stop, v[1].start, v[1].stop
        if i1 <= i0 or j1 <= j0:
            return np.zeros((max(0, j1 - j0), max(0, i1 - i0)), np.float32)
        Wx, a0, n = _overlap(s.x0 + s.tau * i0, s.tau, i1 - i0, sx)
        Wy, b0, m = _overlap(s.y0 + s.tau * j0, s.tau, j1 - j0, sy)
        V = h01(np.arange(a0, a0 + n)[None], np.arange(b0, b0 + m)[:, None], seed) * 2 - 1
        return (Wy @ (Wx @ V.T).T).astype(np.float32)

    def runs(s, seed, sx, sy, x0, x1, y0, y1, fn=None, jitter=.85):
        """Rows sy um high, cut into pieces of very different length (sx on average), each with its own value -1..1 (or fn of it). Averages out by itself in coarse maps."""
        v = s.view(x0, x1, y0, y1); j0, j1, i0, i1 = v[0].start, v[0].stop, v[1].start, v[1].stop
        if i1 <= i0 or j1 <= j0:
            return np.zeros((max(0, j1 - j0), max(0, i1 - i0)), np.float32)
        Wy, b0, m = _overlap(s.y0 + s.tau * j0, s.tau, j1 - j0, sy)
        rows = np.arange(b0, b0 + m)[:, None]
        K = int(np.clip(math.ceil(5 * s.tau / sx), 2, 24))
        F = np.zeros((m, i1 - i0), np.float32)
        for k in range(K):
            x = (s.x0 + s.tau * (np.arange(i0, i1) + (k + .5) / K))[None] / sx + h01(rows, 7, seed + 5) * 9.0
            c = np.floor(x).astype(np.int64); c = c - (x - c < jitter * h01(c, rows, seed + 1))
            q = h01(c, rows, seed) * 2 - 1
            F += (fn(q) if fn else q).astype(np.float32)
        return (Wy @ (F / K)).astype(np.float32)

    def fbm(s, seed, size, octaves, gain=0.6, **k):
        out, amp, tot = 0.0, 1.0, 0.0
        for o in range(octaves):
            out = out + amp * s.noise(seed + 101 * o, size / 2.15 ** o, **k); tot += amp * amp; amp *= gain
        return out / np.sqrt(tot)


def _overlap(o, tau, n, size):
    """Sparse share of every cell (width size) in each of n texels starting at o. -> matrix, first cell, cell count"""
    e = o + tau * np.arange(n + 1)
    a0 = int(np.floor(e[0] / size)); m = int(np.floor(e[-1] / size - 1e-9)) - a0 + 1
    k = np.floor(e[:-1] / size).astype(np.int64)
    w = int(np.ceil(tau / size)) + 1
    r = np.repeat(np.arange(n), w); c = (k[:, None] + np.arange(w)[None]).ravel()
    lo, hi = np.maximum(c * size, e[r]), np.minimum((c + 1) * size, e[r + 1])
    q = np.maximum(hi - lo, 0) / tau
    ok = (q > 0) & (c - a0 >= 0) & (c - a0 < m)
    return sparse.csr_matrix((q[ok], (r[ok], c[ok] - a0)), shape=(n, m)), a0, m


def _bspline(p, size):
    """Sparse cubic B-spline weights from lattice (cell size) to positions p. -> matrix, first node, node count"""
    u = p / size
    k = np.floor(u).astype(np.int64); f = u - k
    a0, n = int(k.min()) - 1, int(k.max() - k.min()) + 4
    w = np.stack([(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6], 1)
    r = np.repeat(np.arange(len(p)), 4); c = (k[:, None] - 1 + np.arange(4)[None] - a0).ravel()
    return sparse.csr_matrix((w.ravel(), (r, c)), shape=(len(p), n)), a0, n
