"""Shows a stretch of a shot the way the finished film will show it: noisy frames and motion vectors, cleaned together with their
neighbours, then graded. The only honest look at motion, flicker and smears.

  .venv/bin/python -m fab.check SHOT 40-70 [--scale .3125] [--spp 10] [--tag check] [--resume]

Costs 1.5 to 3 seconds of GPU time per frame at the usual size, so ask for 12 to 40 frames at a time. Writes work/preview/SHOT/
  TAG.mp4         the stretch at normal speed
  TAG_sheet.png   every frame of it
  TAG_diff.png    the frame that flickers most: what is left when the motion is taken out, white = 8 % of full brightness
and prints the flicker of the worst frames (up to about 1.0 of 255 is invisible). Exit code 75: run the same line again with --resume."""
import argparse, importlib, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot"); ap.add_argument("frames"); ap.add_argument("--scale", type=float, default=.3125); ap.add_argument("--spp", type=int, default=10)
    ap.add_argument("--tag", default="check"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--limit", type=int, default=260); ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args(); s = a.shot
    from . import finish, queue
    sys.argv[2:3] = [s]                                                     # queue.note() looks for the shot's name here
    lo, hi = map(int, a.frames.split("-"))
    if (Path(__file__).resolve().parent.parent / f"shots/{s}_prepare.py").exists():
        importlib.import_module(f"shots.{s}_prepare").prepare("raw", a.frames, 1, a.scale)
    from . import core
    root = core.WORK / "preview" / s / f"_{a.tag}"; R, A, D = (root / k for k in ("raw", "aux", "clean"))
    for d in (R, A, D):
        d.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            if d is D or not a.resume: p.unlink()
    with queue.slot():
        core.reset(); mod = importlib.import_module(f"shots.{s}"); mod.build(); meta = mod.META
        f0, f1 = meta["frames"]; f0 -= 35 if s == "exterior" else 0
        near = finish.rendered(s, range(max(f0, lo - 3), min(f1, hi + 3) + 1))
        with queue.gpu():
            queue.time_limit(a.limit, "this check"); t = time.time()
            n = len(core.render(near, R, a.scale, a.spp, None, None, raw=True, mblur=bool(meta.get("mblur", False)), stop=queue.turn_over, log=False))
            m = len(core.render(near, A, a.scale / 2, 1, None, None, aux=True, stop=queue.turn_over, log=False)) if n == len(near) else 0
            queue.signal.alarm(0); print(f"[check] {n} noisy frames and {m} motion fields of {len(near)} in {time.time() - t:.0f}s", flush=True)
    if m < len(near):
        print("[check] our turn on the GPU ended, run the same line again with --resume (exit code 75)", flush=True); sys.exit(75)
    import numpy as np
    from . import look
    from post import flicker, gather
    if near: gather.run(s, 2, .16, 1, src=R, aux=A, dst=D, frames=near, threads=4, log=False, polite=False)
    size = tuple(int(round(v * a.scale / 2) * 2) for v in (core.W, core.H)); g = meta.get("grade", {}); G = g if callable(g) else (lambda f: g); prev = root.parent; fr = range(lo, hi + 1)
    ims = [np.clip(look.grade(finish.finish(s, f, look.read_exr(D / f"{f:05d}.exr")["rgb"] if f in near else None, size), {**G(f), "grain": 0}, f), 0, 1) for f in fr]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", "24", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(prev / f"{a.tag}.mp4")], stdin=subprocess.PIPE)
    for im in ims: ff.stdin.write((im * 255).astype("uint8").tobytes())
    ff.stdin.close(); ff.wait()
    from PIL import Image, ImageDraw
    w = 1920 // a.cols; h = round(w * size[1] / size[0]); sh = Image.new("RGB", (a.cols * (w + 4), -(-len(ims) // a.cols) * (h + 4)))
    for i, (f, im) in enumerate(zip(fr, ims)):
        q = Image.fromarray((im * 255).astype("uint8")).resize((w, h), Image.LANCZOS); ImageDraw.Draw(q).text((4, 2), str(f), fill="white", stroke_width=2, stroke_fill="black"); sh.paste(q, (i % a.cols * (w + 4), i // a.cols * (h + 4)))
    sh.save(prev / f"{a.tag}_sheet.png"); print("MP4", prev / f"{a.tag}.mp4"); print("SHEET", prev / f"{a.tag}_sheet.png")
    res, worst = flicker.measure(D, A, [f for f in fr if f in near])
    if res:
        look.save_png(prev / f"{a.tag}_diff.png", np.repeat(np.clip(worst[2] * 12, 0, 1)[..., None], 3, -1)); print("DIFF", prev / f"{a.tag}_diff.png", "frame", worst[1])
        print(f"flicker: mean {np.mean([r[1] for r in res]):.2f} of 255; worst", ", ".join(f"f{t} {x:.2f} (99th percentile {p:.1f})" for t, x, p in sorted(res, key=lambda r: -r[1])[:6]))
    for d in (R, A, D):                                                     # the big files are not needed any more
        for p in d.iterdir(): p.unlink()


if __name__ == "__main__":
    from fab import queue
    try:
        main()
    finally:
        queue.note()
