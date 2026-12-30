"""Photosensitivity check on a finished video or frame list: counts large opposing brightness swings per second.

A flash = a pair of opposing changes of 10% or more of full relative luminance, where the darker side is below 0.80, going on at the same moment over at
least 25% of the picture's area (WCAG 2.x / Ofcom). More than three in any second fails. Also reports saturated-red swings, and, as a stricter
figure, how often single places flicker even if they do so one after the other, as they do when a pattern moves past.

  .venv/bin/python -m post.flash film.mp4"""
import subprocess, sys
import numpy as np


def frames(path, w=192, h=81):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
    p.wait()


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def swings(L, thr=0.10):
    """L: (n, pixels). For each pixel, times at which a swing of >= thr completes, with its direction."""
    n, m = L.shape
    ext = L[0].copy(); sign = np.zeros(m, np.int8); ev = np.zeros((n, m), np.int8)
    lo, hi = L[0].copy(), L[0].copy()
    for t in range(1, n):
        x = L[t]
        lo, hi = np.minimum(lo, x), np.maximum(hi, x)
        up = (x - lo >= thr) & (lo < 0.80) & (sign <= 0)
        dn = (hi - x >= thr) & (x < 0.80) & (sign >= 0)
        ev[t][up] = 1; ev[t][dn & ~up] = -1
        sign[up] = 1; sign[dn & ~up] = -1
        hi = np.where(up, x, hi); lo = np.where(dn & ~up, x, lo)
        hi = np.where(dn & ~up, x, hi); lo = np.where(up, x, lo)
    return ev


def report(L, fps=24, area=0.25):
    """-> (flashes per second that at least `area` of the picture goes through in the worst second, first frame of that second)"""
    ev = np.abs(swings(L)).astype(np.int32)
    c = np.concatenate([np.zeros((1, ev.shape[1]), np.int32), np.cumsum(ev, 0)])
    n = len(ev)
    q = np.array([np.quantile(c[min(n, t + fps)] - c[t], 1 - area) for t in range(n)]) / 2      # two opposing swings = one flash
    t = int(q.argmax())
    return float(q[t]), t, q


def together(L, fps=24, area=0.25, win=3):
    """The same, counting only swings that at least `area` of the picture makes within `win` frames, in the same direction. -> (flashes in the worst second, first frame)"""
    ev = swings(L); n = len(ev); k = np.ones(win); up, dn = (np.convolve((ev == s).mean(1), k)[:n] for s in (1, -1)); sw, last = np.zeros(n), 0
    for t in range(n):
        s = 1 if up[t] >= area and up[t] >= dn[t] else -1 if dn[t] >= area else 0
        if s and s != last: sw[t], last = 1, s
    c = np.concatenate([[0], np.cumsum(sw)]); q = np.array([c[min(n, t + fps)] - c[t] for t in range(n)]) / 2; t = int(q.argmax()); return float(q[t]), t


if __name__ == "__main__":
    fr = np.stack(list(frames(sys.argv[1])))
    L = lin(fr) @ np.array([.2126, .7152, .0722])
    w, at, q = report(L.reshape(len(L), -1)); g, ag = together(L.reshape(len(L), -1))
    R = lin(fr); red = np.clip((R[..., 0] / (R.sum(-1) + 1e-6) - 0.8) * 5, 0, 1) * R[..., 0]; wr, atr = together(red.reshape(len(red), -1))
    print(f"{len(fr)} frames. Flashes in the worst second: {g:.1f} at frame {ag} ({ag / 24:.1f}s); red: {wr:.1f}. {'OK' if g <= 3 and wr <= 3 else 'TOO MANY'}")
    print(f"flicker of single places, worst second: {w:.1f} at frame {at} ({at / 24:.1f}s); by second:", " ".join(f"{x:.1f}" for x in q[::24]))
