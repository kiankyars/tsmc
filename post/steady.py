"""Calms what still boils after cleaning: small lamp-lit spots that the denoiser draws a little differently in every frame while the picture hardly moves.

Every frame is compared with its neighbours along the real motion. Where a spot jumps up and down from frame to frame it is replaced by the mean of several frames;
where it is steady, or changes slowly in one direction (steam, a passing shadow, a reflection that wanders), the frame stays exactly as it is.

  .venv/bin/python -m post.steady SHOT --frames 1-200 --aux DIR --dst DIR [--radius 5]
"""
import argparse, os, time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd

from fab.look import read_exr, write_exr
from post import gather, temporal

ROOT = Path(__file__).resolve().parent.parent
K = .02                                                                     # light is averaged on a curve like that of the eye, so that one spark does not outweigh ten calm frames


def curve(x): return np.log1p(np.maximum(x, 0) / K).astype(np.float32)
def back(y): return np.expm1(y) * K


def warp(img, px, py):
    """Catmull-Rom without ringing, as in post/temporal.py."""
    h, w, _ = img.shape; acc, ws = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    temporal._accumulate(acc, ws, img, img, px, py, np.ones((h, w), np.float32), 1e3, 1.0); return acc / np.maximum(ws, 1e-6)[..., None], ws > 0


def tracks(vec, t, radius):
    """-> {frame: (x, y, trust)}: where each pixel of frame t lies in its neighbours."""
    h, w = vec[t].shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); out = {}
    for bk in (True, False):
        px, py, ok = xx, yy, np.ones((h, w), np.float32)
        for k in range(1, radius + 1):
            a, b = (t - k + 1, t - k) if bk else (t + k - 1, t + k)
            if a not in vec or b not in vec: break
            f = temporal._bilin(temporal.flow(vec[a], bk), px, py); nx, ny = px + f[..., 0], py + f[..., 1]; r = temporal._bilin(temporal.flow(vec[b], not bk), nx, ny)
            err = np.hypot(nx + r[..., 0] - px, ny + r[..., 1] - py); mag = np.hypot(f[..., 0], f[..., 1])
            ok = np.nan_to_num(ok * np.clip(1.6 - err / (.5 + .02 * mag), 0, 1) * np.clip(3 - mag / 12, 0, 1) * ((nx > 1) & (ny > 1) & (nx < w - 3) & (ny < h - 3))).astype(np.float32)      # nothing to gain where everything rushes
            px, py = nx.astype(np.float32), ny.astype(np.float32); out[b] = (px, py, ok)
    return out


def calm(rgb, vec, t, radius):
    """-> (frame, share of it that was replaced)"""
    cur = rgb[t]; h, w, _ = cur.shape; tr = tracks(vec, t, radius); fr = sorted([t, *tr]); X, W = [], []
    for f in fr:
        if f == t: X.append(cur); W.append(np.ones((h, w), np.float32)); continue
        x, ok = warp(rgb[f], tr[f][0], tr[f][1]); X.append(x); W.append(tr[f][2] * ok)
    X, W = np.stack(X), np.stack(W); L = X @ np.array([.3, .5, .2], np.float32); tau = np.array([np.exp(-.5 * ((f - t) / (radius * .62)) ** 2) for f in fr], np.float32)[:, None, None]
    # up and down between neighbours, against the slow way it goes: the middle frame against the mean of the two beside it
    n = np.zeros((h, w), np.float32); s = np.zeros((h, w), np.float32)
    for i in range(1, len(fr) - 1):
        q = np.minimum(np.minimum(W[i - 1], W[i + 1]), W[i]); d = L[i] - .5 * (L[i - 1] + L[i + 1]); s += q * d * d; n += q
    jit = np.sqrt(np.maximum(nd.gaussian_filter(s, 3), 0) / np.maximum(nd.gaussian_filter(n, 3), 1e-3) / 1.5)
    m = np.clip((jit - .05) / .07, 0, 1); m = nd.gaussian_filter(nd.maximum_filter(m, 7), 3); m = m * m * (3 - 2 * m) * np.clip((W.sum(0) - 1) / 3, 0, 1)
    # where something near passes over something far the motion (stored at half size) jumps in steps of two pixels: averaging there would cut the edge into little stairs
    v = vec[t]; jump = np.max([nd.maximum_filter(v[..., c], 5) - nd.minimum_filter(v[..., c], 5) for c in range(4)], axis=0)
    m *= 1 - np.clip(1.3 * nd.gaussian_filter(nd.maximum_filter(np.clip((jump - .6) / .8, 0, 1).astype(np.float32), 7), 1.5), 0, 1)
    # random jumping scores near 1, something that really travels (steam) near .5: that must not be averaged away
    e = np.zeros((h, w), np.float32); c = np.zeros((h, w), np.float32)
    for i in range(1, len(fr)):
        q = np.minimum(W[i - 1], W[i]); d = L[i] - L[i - 1]; e += q * d * d; c += q
    g = lambda a: np.maximum(nd.gaussian_filter(a, 5), 0); chance = (g(s) / np.maximum(g(n), 1e-3) / 1.5) / np.maximum(g(e) / np.maximum(g(c), 1e-3) / 2, 1e-6)
    m *= nd.gaussian_filter(nd.minimum_filter(np.clip((chance - .62) / .2, 0, 1), 5), 3)
    k = W * tau; mean = (X * k[..., None]).sum(0) / k.sum(0)[..., None]
    return cur + (mean - cur) * m[..., None], m


def run(shot, frames, aux, dst, radius=5, src=None, every=1):
    src, aux, dst = Path(src or ROOT / "work/stable" / shot), Path(aux), Path(dst); dst.mkdir(parents=True, exist_ok=True); rgb, vec = {}, {}; t0 = time.time()
    for t in range(frames[0], frames[1] + 1, every):
        need = [f for f in range(t - radius, t + radius + 1) if (src / f"{f:05d}.exr").exists() and (aux / f"{f:05d}.exr").exists()]
        for d in (rgb, vec):
            for f in [f for f in d if f not in need]: del d[f]
        for f in need:
            if f in rgb: continue
            rgb[f] = curve(np.nan_to_num(read_exr(src / f"{f:05d}.exr")["rgb"], nan=0.0, posinf=1e4)); v = np.nan_to_num(read_exr(aux / f"{f:05d}.exr")["vec"], nan=0.0, posinf=0.0, neginf=0.0); vec[f] = gather._up2(v, *rgb[f].shape[:2]) if v.shape[:2] != rgb[f].shape[:2] else v
        y, m = calm(rgb, vec, t, radius); y = np.where(m[..., None] > 1e-4, back(y), back(rgb[t])).astype(np.float32); tmp = dst / f".tmp{os.getpid()}_{t:05d}.exr"; write_exr(tmp, y, 15); os.replace(tmp, dst / f"{t:05d}.exr")
        print(f"[steady {t}] {100 * m.mean():.1f} % calmed, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("shot"); ap.add_argument("--frames", required=True); ap.add_argument("--aux", required=True); ap.add_argument("--dst", required=True); ap.add_argument("--radius", type=int, default=5); ap.add_argument("--src")
    a = ap.parse_args(); lo, hi = a.frames.rsplit("-", 1); run(a.shot, (int(lo), int(hi)), a.aux, a.dst, a.radius, a.src)
