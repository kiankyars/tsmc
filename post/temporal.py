"""Removes denoiser boil and shimmer: each frame is averaged with its neighbours along the real motion.

Neighbours only count where the motion agrees both ways (so nothing smears across edges) and where the colour is
close (so real changes, moving reflections and flashes survive).

  .venv/bin/python -m post.temporal SHOT [--radius 2] [--sigma .10]
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numba as nb
import numpy as np

from fab.look import read_exr, write_exr

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"


@nb.njit(fastmath=True, inline="always")
def _cr(t):
    t2, t3 = t * t, t * t * t
    return (-0.5 * t + t2 - 0.5 * t3, 1 - 2.5 * t2 + 1.5 * t3, 0.5 * t + 2 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _accumulate(acc, wsum, cur, nei, px, py, ok, sigma, base):
    """Add neighbour colour (Catmull-Rom sampled at px,py) weighted by similarity in log luminance."""
    h, w, _ = cur.shape
    for y in nb.prange(h):
        for x in range(w):
            if ok[y, x] == 0:
                continue
            sx, sy = px[y, x], py[y, x]
            ix, iy = int(np.floor(sx)), int(np.floor(sy))
            if ix < 1 or iy < 1 or ix > w - 3 or iy > h - 3:
                continue
            wx, wy = _cr(sx - ix), _cr(sy - iy)
            r = g = b = 0.0
            lo0 = lo1 = lo2 = 1e30; hi0 = hi1 = hi2 = -1e30
            for j in range(4):
                for i in range(4):
                    k = wx[i] * wy[j]
                    c = nei[iy - 1 + j, ix - 1 + i]
                    r += k * c[0]; g += k * c[1]; b += k * c[2]
                    if 0 < i < 3 and 0 < j < 3:
                        lo0, lo1, lo2 = min(lo0, c[0]), min(lo1, c[1]), min(lo2, c[2])
                        hi0, hi1, hi2 = max(hi0, c[0]), max(hi1, c[1]), max(hi2, c[2])
            r, g, b = min(max(r, lo0), hi0), min(max(g, lo1), hi1), min(max(b, lo2), hi2)   # no ringing
            q = cur[y, x]
            e = 0.0
            for a0, a1 in ((r, q[0]), (g, q[1]), (b, q[2])):
                d = np.log((a0 + 0.004) / (a1 + 0.004)); e += d * d
            k = base * np.exp(-e / (3 * sigma * sigma)) * ok[y, x]
            acc[y, x, 0] += k * r; acc[y, x, 1] += k * g; acc[y, x, 2] += k * b
            wsum[y, x] += k


@nb.njit(parallel=True, fastmath=True, cache=True)
def _bilin(v, px, py):
    h, w, n = v.shape
    out = np.zeros((h, w, n), np.float32)
    for y in nb.prange(h):
        for x in range(w):
            sx = min(max(px[y, x], 0.0), w - 1.001); sy = min(max(py[y, x], 0.0), h - 1.001)
            ix, iy = int(sx), int(sy); fx, fy = sx - ix, sy - iy
            for c in range(n):
                out[y, x, c] = ((v[iy, ix, c] * (1 - fx) + v[iy, ix + 1, c] * fx) * (1 - fy)
                                + (v[iy + 1, ix, c] * (1 - fx) + v[iy + 1, ix + 1, c] * fx) * fy)
    return out


def flow(vec, back):
    """Cycles vector pass -> pixel offset (x right, y down) to the previous or next frame."""
    if back:
        return np.stack([vec[..., 0], -vec[..., 1]], -1)
    return np.stack([-vec[..., 2], vec[..., 3]], -1)


def stabilise(rgb, vec, t, radius=2, sigma=0.10):
    """rgb, vec: dict frame -> array."""
    cur = rgb[t]
    h, w, _ = cur.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc, ws = cur.astype(np.float32).copy(), np.ones((h, w), np.float32)
    for back in (True, False):
        px, py, ok = xx.copy(), yy.copy(), np.ones((h, w), np.float32)
        for k in range(1, radius + 1):
            a, b = (t - k + 1, t - k) if back else (t + k - 1, t + k)
            if b not in rgb or b not in vec or a not in vec:
                break
            f = _bilin(flow(vec[a], back), px, py)
            nx, ny = px + f[..., 0], py + f[..., 1]
            r = _bilin(flow(vec[b], not back), nx, ny)
            err = np.hypot(nx + r[..., 0] - px, ny + r[..., 1] - py)
            mag = np.hypot(f[..., 0], f[..., 1])
            ok = np.nan_to_num(ok * np.clip(1.6 - err / (0.5 + 0.02 * mag), 0, 1) * ((nx > 1) & (ny > 1) & (nx < w - 3) & (ny < h - 3)))
            px, py = nx, ny
            _accumulate(acc, ws, cur, rgb[b], px, py, ok.astype(np.float32), sigma, {1: 0.9, 2: 0.65, 3: 0.4}.get(k, 0.3))
    return acc / ws[..., None]


def run(shot, radius=2, sigma=0.10, src=None, aux=None, dst=None, frames=None, keep=True):
    src, aux = Path(src or WORK / "frames" / shot), Path(aux or WORK / "aux" / shot)
    dst = Path(dst or WORK / "stable" / shot); dst.mkdir(parents=True, exist_ok=True)
    fr = sorted(int(p.stem) for p in src.glob("*.exr") if not p.name.startswith("."))
    want = [f for f in (frames or fr) if not (dst / f"{f:05d}.exr").exists()]
    rgb, vec = {}, {}
    with ThreadPoolExecutor(4) as ex:
        for t in want:
            need = [f for f in range(t - radius, t + radius + 1) if (src / f"{f:05d}.exr").exists()]
            for d in (rgb, vec):
                for k in [k for k in d if k not in need]:
                    del d[k]
            n1 = [f for f in need if f not in rgb]
            for f, r in zip(n1, ex.map(lambda f: read_exr(src / f"{f:05d}.exr")["rgb"], n1)):
                rgb[f] = np.nan_to_num(r, nan=0.0, posinf=1e4, neginf=0.0)
            n2 = [f for f in need if f not in vec and (aux / f"{f:05d}.exr").exists()]
            for f, r in zip(n2, ex.map(lambda f: read_exr(aux / f"{f:05d}.exr")["vec"], n2)):
                vec[f] = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
            out = stabilise(rgb, vec, t, radius, sigma)
            tmp = dst / f".tmp{os.getpid()}_{t:05d}.exr"
            write_exr(tmp, out); os.replace(tmp, dst / f"{t:05d}.exr")
    return len(want)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("shot"); ap.add_argument("--radius", type=int, default=2); ap.add_argument("--sigma", type=float, default=0.10)
    a = ap.parse_args(); t0 = time.time()
    n = run(a.shot, a.radius, a.sigma); print(f"{n} frames in {time.time() - t0:.1f}s")
