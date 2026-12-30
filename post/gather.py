"""Turns noisy frames into clean, steady ones: neighbouring noisy frames are combined along the motion BEFORE denoising.

A pixel at 16 samples that finds itself again in four neighbours is denoised as if it had about 60. Neighbours only count where
the motion agrees both ways and where a quick denoise of both frames shows the same colour, so moving reflections, flashes and
passing objects keep their own samples. Runs on the processor only, so it can work while the GPU is busy elsewhere.

  .venv/bin/python -m post.gather SHOT [--radius 2] [--sigma .16]        work/raw/SHOT + work/aux/SHOT -> work/stable/SHOT
"""
import argparse, os, sys, time
from pathlib import Path
import numba as nb
import numpy as np
import OpenEXR

from fab import queue
from fab.look import read_exr, write_exr
from post import temporal

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("FILM_WORK", ROOT / "work"))


def read_raw(path):
    """-> (h, w, 9) float32: noisy colour, albedo, normal."""
    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = {k: v.pixels for p in f.parts for k, v in p.channels.items()}
    def pick(layer, names):
        for n in names:
            ks = [next((k for k in ch if k.endswith(f"{layer}.{c}")), None) for c in n]
            if all(ks):
                return [ch[k] for k in ks]
        raise KeyError(f"{layer} missing in {path}: {sorted(ch)[:20]}")
    a = pick("Combined", ["RGB"]) + pick("Denoising Albedo", ["RGB", "XYZ"]) + pick("Denoising Normal", ["XYZ", "RGB"])
    return np.nan_to_num(np.stack(a, -1).astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _despike(c, k):
    """Single wild samples (fireflies) are pulled down to a few times the brightest of their neighbours."""
    h, w, n = c.shape
    out = c.copy()
    for y in nb.prange(1, h - 1):
        for x in range(1, w - 1):
            l = c[y, x, 0] * 0.21 + c[y, x, 1] * 0.72 + c[y, x, 2] * 0.07
            m = 0.0; s = 0.0
            for j in range(-1, 2):
                for i in range(-1, 2):
                    if i or j:
                        q = c[y + j, x + i]; v = q[0] * 0.21 + q[1] * 0.72 + q[2] * 0.07
                        s += v; m = max(m, v)
            lim = k * (0.35 * m + 0.65 * s / 8) + 0.02
            if l > lim and l > 0:
                f = lim / l
                out[y, x, 0] = c[y, x, 0] * f; out[y, x, 1] = c[y, x, 1] * f; out[y, x, 2] = c[y, x, 2] * f
    return out


@nb.njit(parallel=True, fastmath=True, cache=True)
def _gather(acc, ws, nk, dt, dk, px, py, ok, sigma, base, sub):
    """Nearest-pixel fetch (keeps the noise unblurred, which the denoiser needs), weighted by agreement of the quick denoises."""
    h, w, nc = nk.shape
    for y in nb.prange(h):
        for x in range(w):
            if ok[y, x] <= 0.02:
                continue
            fx, fy = px[y, x], py[y, x]
            u, v = int(np.floor(fx + 0.5)), int(np.floor(fy + 0.5))
            if u < 1 or v < 1 or u > w - 2 or v > h - 2:
                continue
            # Diving in, one pixel of the neighbour covers several of ours. Only the nearest of them may take it: copies would be noise in clumps, which the denoiser keeps as glitter
            a, b = max(x - 1, 0), min(x + 1, w - 1); gx = abs(px[y, b] - px[y, a]) / (b - a)
            a, b = max(y - 1, 0), min(y + 1, h - 1); gy = abs(py[b, x] - py[a, x]) / (b - a)
            if abs(fx - u) > 0.5 * gx or abs(fy - v) > 0.5 * gy:
                continue
            e = 0.0
            x0, y0 = int(np.floor(fx)), int(np.floor(fy))
            x0 = min(max(x0, 0), w - 2); y0 = min(max(y0, 0), h - 2)
            for c in range(3):                                   # distance to the range spanned by the 2x2 footprint
                a, b, q, r = dk[y0, x0, c], dk[y0, x0 + 1, c], dk[y0 + 1, x0, c], dk[y0 + 1, x0 + 1, c]
                lo, hi = min(min(a, b), min(q, r)), max(max(a, b), max(q, r))
                z = dt[y, x, c]
                d = 0.0
                if z < lo:
                    d = np.log((lo + 0.006) / (z + 0.006))
                elif z > hi:
                    d = np.log((z + 0.006) / (hi + 0.006))
                e += d * d
            e2 = 0.0
            for c in range(3):                                   # and, less strictly, the other way round: is the pixel we fetch like anything around us? Small bright things that rush past fail here
                lo, hi, z = 1e9, 0.0, dk[v, u, c]
                for j in range(max(y - 1, 0), min(y + 2, h)):
                    for i in range(max(x - 1, 0), min(x + 2, w)):
                        q = dt[j, i, c]; lo = min(lo, q); hi = max(hi, q)
                d = 0.0
                if z < lo:
                    d = np.log((lo + 0.006) / (z + 0.006))
                elif z > hi:
                    d = np.log((z + 0.006) / (hi + 0.006))
                e2 += d * d
            d2 = (fx - u) ** 2 + (fy - v) ** 2
            k = base * ok[y, x] * np.exp(-e / (2 * sigma * sigma) - e2 * 2.0) * np.exp(-d2 * sub)
            for c in range(nc):
                acc[y, x, c] += k * nk[v, u, c]
            ws[y, x] += k


@nb.njit(parallel=True, fastmath=True, cache=True)
def _up2(v, h, w):
    """Half-size motion vectors -> full size, in full-size pixels. Nearest across edges, bilinear inside."""
    hh, hw, n = v.shape
    sy, sx = hh / h, hw / w
    out = np.empty((h, w, n), np.float32)
    for y in nb.prange(h):
        for x in range(w):
            gx = min(max((x + 0.5) * sx - 0.5, 0.0), hw - 1.001); gy = min(max((y + 0.5) * sy - 0.5, 0.0), hh - 1.001)
            ix, iy = int(gx), int(gy); fx, fy = gx - ix, gy - iy
            a, b, c, d = v[iy, ix], v[iy, ix + 1], v[iy + 1, ix], v[iy + 1, ix + 1]
            spread = 0.0
            for i in range(n):
                spread = max(spread, max(max(a[i], b[i]), max(c[i], d[i])) - min(min(a[i], b[i]), min(c[i], d[i])))
            if spread > 1.5:
                q = v[int(gy + 0.5), int(gx + 0.5)]
                for i in range(n):
                    out[y, x, i] = q[i] * (w / hw if i % 2 == 0 else h / hh)
            else:
                for i in range(n):
                    out[y, x, i] = ((a[i] * (1 - fx) + b[i] * fx) * (1 - fy) + (c[i] * (1 - fx) + d[i] * fx) * fy) * (w / hw if i % 2 == 0 else h / hh)
    return out


def combine(raw, quick, vec, t, radius=3, sigma=0.16, sub=1.6):
    """-> (h,w,9) combined noisy colour, albedo, normal, and how many frames' worth of samples each pixel got.
    Inputs may be half floats: only one neighbour at a time is expanded."""
    F = np.float32
    cur, dt = raw[t].astype(F), quick[t].astype(F); h, w, _ = cur.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    acc, ws = cur.copy(), np.ones((h, w), F)
    for back in (True, False):
        px, py, ok = xx.copy(), yy.copy(), np.ones((h, w), F)
        for k in range(1, radius + 1):
            a, b = (t - k + 1, t - k) if back else (t + k - 1, t + k)
            if b not in raw or b not in vec or a not in vec:
                break
            f = temporal._bilin(temporal.flow(vec[a].astype(F), back), px, py)
            nx, ny = px + f[..., 0], py + f[..., 1]
            r = temporal._bilin(temporal.flow(vec[b].astype(F), not back), nx, ny)
            err = np.hypot(nx + r[..., 0] - px, ny + r[..., 1] - py); mag = np.hypot(f[..., 0], f[..., 1])
            ok = np.nan_to_num(ok * np.clip(1.6 - err / (0.5 + 0.02 * mag), 0, 1) * ((nx > 1) & (ny > 1) & (nx < w - 3) & (ny < h - 3)))
            px, py = nx, ny
            _gather(acc, ws, raw[b].astype(F), dt, quick[b].astype(F), px, py, ok.astype(F), sigma, 1.0, sub)
    return acc / ws[..., None], ws


def patience():
    """Step aside while the other project has the machine and memory is tight."""
    from fab import share
    n = 0
    while (q := queue.turn_state()) and q["state"] != "mine" and share.pressure() >= 2:
        if n == 0:
            print("[gather] memory is tight during the other project's turn, waiting", flush=True)
        n += 1; time.sleep(5)


def run(shot, radius=2, sigma=0.16, after=1, src=None, aux=None, dst=None, frames=None, threads=0, log=True, polite=True, follow=False, delete=False, fireflies=0.0):
    """follow: `frames` are still being rendered, wait for each one. delete: remove noisy frames and vectors that no later frame needs."""
    from post import oidn
    src, aux = Path(src or WORK / "raw" / shot), Path(aux or WORK / "aux" / shot)
    dst = Path(dst or WORK / "stable" / shot); dst.mkdir(parents=True, exist_ok=True)
    fr = sorted(frames or (int(p.stem) for p in src.glob("*.exr") if not p.name.startswith(".")))
    known = set(fr)
    want = [f for f in fr if not (dst / f"{f:05d}.exr").exists()]
    dn = oidn.Denoiser(threads=threads)
    raw, quick, vec, clean, cov = {}, {}, {}, {}, []
    done = 0

    def fetch(f):
        r = read_raw(src / f"{f:05d}.exr"); r[..., :3] = np.maximum(r[..., :3], 0)
        if fireflies: r[..., :3] = _despike(r[..., :3], fireflies)          # off by default: it also eats small lamps (measured on the cleanroom)
        p = aux / f"{f:05d}.exr"
        v = np.nan_to_num(read_exr(p)["vec"], nan=0.0, posinf=0.0, neginf=0.0) if p.exists() else np.zeros((4, 4, 4), np.float32)
        v = _up2(v, r.shape[0], r.shape[1]) if v.shape[:2] != r.shape[:2] else v
        return r, np.clip(v, -8192, 8192).astype(np.float16)               # a surface that passes the lens moves by any number of pixels; half floats would turn that into infinity

    def there(f):
        """Is this frame available? In follow mode wait until the renderer has written it."""
        p = src / f"{f:05d}.exr"
        while not p.exists():
            if not follow or f not in known or (WORK / "STOP").exists():
                return False
            time.sleep(1.0)
        return True

    def need(f0, f1):
        for f in range(f0, f1 + 1):
            if f not in raw and there(f):
                r, vec[f] = fetch(f)
                quick[f] = np.clip(dn.quick(r[..., :3], r[..., 3:6], r[..., 6:9]), 0, 6e4).astype(np.float16)
                raw[f] = np.clip(r, -6e4, 6e4).astype(np.float16)

    def cleaned(t):
        if t not in clean:
            need(t - radius, t + radius)
            m, n = combine(raw, quick, vec, t, radius, sigma)
            clean[t] = np.maximum(dn.full(m[..., :3], np.clip(m[..., 3:6], 0, 1), m[..., 6:9], oidn.BALANCED), 0)
            cov.append(float(n.mean()))
        return clean[t]

    for t in want:
        if polite:
            patience()
        t0 = time.time()
        near = [f for f in range(t - after, t + after + 1) if f in clean or there(f)]
        if follow and (WORK / "STOP").exists():
            break
        for f in near:
            cleaned(f)
        out = temporal.stabilise(clean, {k: vec[k].astype(np.float32) for k in clean if k in vec}, t, after, 0.10) if after else clean[t]
        if not np.isfinite(out).all():
            print(f"[gather {t}] {int((~np.isfinite(out)).any(-1).sum())} broken pixels replaced", flush=True); out = np.where(np.isfinite(out), out, np.nan_to_num(clean[t], nan=0.0, posinf=0.0, neginf=0.0))
        tmp = dst / f".tmp{os.getpid()}_{t:05d}.exr"; write_exr(tmp, out, 15); os.replace(tmp, dst / f"{t:05d}.exr"); done += 1
        if (j := src / f"{t:05d}.json").exists():
            (dst / j.name).write_text(j.read_text())
        if delete:
            for f in [f for f in known if f < t + 1 - radius - after]:
                for d in (src, aux):
                    (d / f"{f:05d}.exr").unlink(missing_ok=True)
        for d, r in ((raw, radius + after), (quick, radius + after), (vec, radius + after), (clean, after)):
            for k in [k for k in d if k < t + 1 - r]:
                del d[k]
        if log:
            print(f"[gather {t}] {time.time() - t0:.1f}s, {np.mean(cov[-3:]):.1f} frames' worth of samples per pixel", flush=True)
    return done, len(want)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("shot"); ap.add_argument("--radius", type=int, default=2); ap.add_argument("--sigma", type=float, default=0.16)
    ap.add_argument("--after", type=int, default=1); ap.add_argument("--src"); ap.add_argument("--aux"); ap.add_argument("--dst"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--follow", help="first..last frame, e.g. -35..240: keep up with a running render"); ap.add_argument("--delete", action="store_true"); ap.add_argument("--fireflies", type=float, default=0.0)
    a = ap.parse_args(); t0 = time.time()
    if a.threads:
        nb.set_num_threads(a.threads)
    fr = list(range(int(a.follow.split("..")[0]), int(a.follow.split("..")[1]) + 1)) if a.follow else None
    n, m = run(a.shot, a.radius, a.sigma, a.after, a.src, a.aux, a.dst, fr, threads=a.threads, follow=bool(a.follow), delete=a.delete, fireflies=a.fireflies)
    print(f"[gather] {a.shot}: {n}/{m} frames in {time.time() - t0:.1f}s", flush=True)
    sys.exit(0 if n == m else 1)
