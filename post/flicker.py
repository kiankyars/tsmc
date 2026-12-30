"""Measures what the eye calls flicker: brightness change along the motion that is not steady.

For each frame t the prediction is the average of its two neighbours brought into place along the motion. What is left is boil,
popping or strobing. Prints the worst frames and can save a heat map.

  .venv/bin/python -m post.flicker DIR AUXDIR [--frames a-b] [--map out.png]
"""
import argparse
from pathlib import Path
import numpy as np
from fab.look import read_exr, tonemap
from post.temporal import _bilin, flow


def measure(src, aux, frames):
    src, aux, out, worst = Path(src), Path(aux), [], None
    L = lambda f: (tonemap(read_exr(src / f"{f:05d}.exr")["rgb"], "AgX - Medium High Contrast") @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    lum = {}
    for t in frames:
        if not all((src / f"{f:05d}.exr").exists() for f in (t - 1, t, t + 1)):
            continue
        for f in (t - 1, t, t + 1):
            if f not in lum:
                lum[f] = L(f)
        for f in [f for f in lum if f < t - 1]:
            del lum[f]
        v = np.nan_to_num(read_exr(aux / f"{t:05d}.exr")["vec"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if v.shape[:2] != lum[t].shape[:2]:                     # motion vectors are rendered at half size
            from post.gather import _up2
            v = _up2(v, *lum[t].shape[:2])
        h, w, _ = v.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fb, ff = flow(v, True), flow(v, False)
        a = _bilin(lum[t - 1], xx + fb[..., 0], yy + fb[..., 1])[..., 0]
        b = _bilin(lum[t + 1], xx + ff[..., 0], yy + ff[..., 1])[..., 0]
        e = np.abs(lum[t][..., 0] - (a + b) / 2)
        e = np.where(np.abs(a - b) > 0.12, 0, e)                # occlusions and real motion, not flicker
        out.append((t, float(e.mean() * 255), float(np.percentile(e, 99) * 255)))
        if worst is None or out[-1][1] > worst[0]:
            worst = (out[-1][1], t, e)
    return out, worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("aux"); ap.add_argument("--frames"); ap.add_argument("--map")
    a = ap.parse_args()
    fr = sorted(int(p.stem) for p in Path(a.src).glob("*.exr") if not p.name.startswith("."))
    if a.frames:
        lo, hi = map(int, a.frames.split("-")); fr = [f for f in fr if lo <= f <= hi]
    res, worst = measure(a.src, a.aux, fr)
    m = np.array([r[1] for r in res]); print(f"mean {m.mean():.3f}/255  worst frame {worst[1]}: {worst[0]:.3f}")
    print("top:", ", ".join(f"f{t} {x:.2f} (p99 {p:.1f})" for t, x, p in sorted(res, key=lambda r: -r[1])[:8]))
    if a.map:
        from fab.look import save_png
        save_png(a.map, np.repeat(np.clip(worst[2] * 12, 0, 1)[..., None], 3, -1))
