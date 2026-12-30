"""python -m fab.fulllook SHOT 110,187,226 [--spp 12] [--scale 1]
Single frames at the full size of the film with half the memory of `fab.cli final`: the graphics card only renders the noisy picture, the processor cleans it when the scene is out of memory again.
Pictures: work/preview/SHOT/full/SHOT_00110.png. The film itself joins five neighbours before cleaning, so it is calmer and a little sharper than these."""
import argparse, importlib, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("shot"); ap.add_argument("frames"); ap.add_argument("--spp", type=int, default=12); ap.add_argument("--scale", type=float, default=1.0); a = ap.parse_args()
    fr = [f for r in a.frames.split(",") for f in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)]; d = ROOT / "work/preview" / a.shot / "full"; raw = d / "raw"; raw.mkdir(parents=True, exist_ok=True)
    for f in fr:                                                             # a fresh look every time
        for e in ("exr", "json"): (raw / f"{f:05d}.{e}").unlink(missing_ok=True)
    while (todo := [f for f in fr if not (raw / f"{f:05d}.exr").exists()]):
        r = subprocess.run([sys.executable, "-m", "fab.cli", "raw", a.shot, "--frames=" + ",".join(map(str, todo)), "--scale", str(a.scale), "--spp", str(a.spp), "--out", str(raw)], cwd=ROOT).returncode
        if r not in (0, 75): sys.exit(r)
        if r == 75: time.sleep(3)
    sys.path.insert(0, str(ROOT)); from fab import finish, look; from post import gather, oidn
    dn = oidn.Denoiser(threads=5); mod = importlib.import_module(f"shots.{a.shot}")
    for f in fr:
        m = gather.read_raw(raw / f"{f:05d}.exr"); m = m[0] if isinstance(m, tuple) else m
        x = np.maximum(dn.full(m[..., :3], np.clip(m[..., 3:6], 0, 1), m[..., 6:9], oidn.HIGH), 0); g = mod.META.get("grade", {}); g = dict(g(f) if callable(g) else g)
        look.save_png(str(d / f"{a.shot}_{f:05d}.png"), look.grade(finish.finish(a.shot, f, x, (x.shape[1], x.shape[0])), g, f)); print("FULL", d / f"{a.shot}_{f:05d}.png", flush=True)


if __name__ == "__main__":
    main()
