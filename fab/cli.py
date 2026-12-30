"""Preview and render shots.

  .venv/bin/python -m fab.cli still SHOT --frames 1,60,120 [--scale .375] [--spp 32] [--crop x0,y0,x1,y1] [--tag name]
  .venv/bin/python -m fab.cli motion SHOT --step 6 [--scale .25] [--spp 8]      contact sheet + mp4 of the move
  .venv/bin/python -m fab.cli final SHOT --frames 1-240 [--spp 64]              full resolution EXR frames
  .venv/bin/python -m fab.cli raw   SHOT --frames 1-240 [--spp 16]              noisy frames + guides, cleaned later by post/gather.py
  .venv/bin/python -m fab.cli aux   SHOT --frames 1-240                         depth + motion vectors for the flicker filter
"""
import argparse, importlib, json, re, subprocess, sys, time
from pathlib import Path


def frames_arg(s, meta):
    """'1,60,120' or '1-240' or '1-240:6' or '-35-0' (the opening shot has frames before its first one)."""
    f0, f1 = meta["frames"]
    if s in (None, "all"):
        return list(range(f0, f1 + 1))
    out = []
    for part in s.split(","):
        a, b, st = re.fullmatch(r"\s*(-?\d+)(?:-(-?\d+))?(?::(\d+))?\s*", part).groups()
        out += range(int(a), int(b if b is not None else a) + 1, int(st or 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["still", "motion", "final", "raw", "aux"])
    ap.add_argument("shot")
    ap.add_argument("--frames"); ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--scale", type=float); ap.add_argument("--spp", type=int); ap.add_argument("--thr", type=float)
    ap.add_argument("--crop"); ap.add_argument("--tag", default="p"); ap.add_argument("--limit", type=int, default=170)
    ap.add_argument("--mblur", choices=["on", "off"]); ap.add_argument("--cols", type=int); ap.add_argument("--out"); ap.add_argument("--plan", help="JSON file: frame -> samples (raw mode)")
    a = ap.parse_args()
    from . import finish, queue
    if (Path(__file__).resolve().parent.parent / f"shots/{a.shot}_prepare.py").exists():          # heavy processor work of a shot, done before we take a scene slot
        importlib.import_module(f"shots.{a.shot}_prepare").prepare(a.mode, a.frames, a.step, a.scale)
    long = a.mode in ("raw", "aux")
    with queue.slot(light=a.mode in ("still", "motion"), batch=long):
        from . import core, look
        import numpy as np
        t0 = time.time()
        core.reset()
        mod = importlib.import_module(f"shots.{a.shot}")
        mod.build()
        meta = mod.META
        print(f"[build] {time.time() - t0:.1f}s", flush=True)
        g = meta.get("grade", {})
        g = g if callable(g) else (lambda f, _g=g: _g)
        crop = tuple(float(v) for v in a.crop.split(",")) if a.crop else None
        mb = {"on": True, "off": False}.get(a.mblur, bool(meta.get("mblur", False)))
        if a.mode in ("final", "raw", "aux"):
            out = Path(a.out) if a.out else core.WORK / {"final": "frames"}.get(a.mode, a.mode) / a.shot
            fr = finish.rendered(a.shot, frames_arg(a.frames, meta)); todo = list(fr)
            spp = {int(k): v for k, v in json.loads(Path(a.plan).read_text()).items()} if a.plan else a.spp or meta.get("spp", 64)
            while todo:
                with queue.gpu():
                    done = {int(q.stem) for q in core.render(todo, out, a.scale or 1.0, spp, a.thr, crop, aux=a.mode == "aux", raw=a.mode == "raw", mblur=mb, stop=queue.step_aside if long else queue.turn_over)}
                todo = [f for f in todo if f not in done]          # not by looking at the disk: used frames are deleted while we render
                if todo and not queue.lend():                      # the final render keeps its scene and only lends the GPU to a waiting preview
                    break
            print(f"[{a.mode}] {a.shot}: {len(fr) - len(todo)}/{len(fr)} frames done", flush=True)
            sys.exit(75 if todo else 0)          # 75 = our turn ended, run again to continue
        prev = core.WORK / "preview" / a.shot
        prev.mkdir(parents=True, exist_ok=True)
        if a.mode == "still":
            fr, scale, spp = frames_arg(a.frames, meta) if a.frames else [sum(meta["frames"]) // 2], a.scale or 0.375, a.spp or 32
        else:
            fr, scale, spp = list(range(meta["frames"][0], meta["frames"][1] + 1, a.step)), a.scale or 0.25, a.spp or 8
        tmp = prev / f"_exr_{a.tag}"
        subprocess.run(["rm", "-rf", str(tmp)])
        with queue.gpu():
            queue.time_limit(a.limit, "this preview")
            t = time.time()
            need = finish.rendered(a.shot, fr); ps = dict(zip(need, core.render(need, tmp, scale, spp, a.thr or 0.03, crop, mblur=mb, log=a.mode == "still")))
            queue.signal.alarm(0)
            print(f"[render] {len(need)} frame(s) in {time.time() - t:.1f}s", flush=True)
    size = tuple(int(round(v * scale / 2) * 2) for v in (core.W, core.H))
    imgs = [look.grade(finish.finish(a.shot, f, look.read_exr(ps[f])["rgb"] if f in ps else None, size, crop), {**g(f), **({"grain": 0} if a.mode == "motion" else {})}, f) for f in fr]
    if a.mode == "still":
        for f, im in zip(fr, imgs):
            p = prev / f"{a.tag}_{f:05d}.png"; look.save_png(p, im); print("PNG", p)
    if a.mode == "motion" or len(imgs) > 1:
        cols = a.cols or (3 if len(imgs) <= 9 else 4)
        hh, ww, _ = imgs[0].shape
        k = max(1, int(np.ceil(ww * cols / 1920)))
        small = [im[: hh // k * k, : ww // k * k].reshape(hh // k, k, ww // k, k, 3).mean((1, 3)) for im in imgs]
        rows = int(np.ceil(len(small) / cols)); sh, sw, _ = small[0].shape
        sheet = np.zeros((rows * (sh + 4), cols * (sw + 4), 3), np.float32)
        for i, im in enumerate(small):
            r, c = divmod(i, cols); sheet[r * (sh + 4):r * (sh + 4) + sh, c * (sw + 4):c * (sw + 4) + sw] = im
        p = prev / f"{a.tag}_sheet.png"; look.save_png(p, sheet); print("SHEET", p, "frames", fr if len(fr) < 40 else f"{fr[0]}..{fr[-1]} step {a.step}")
    if a.mode == "motion":
        hh, ww, _ = imgs[0].shape
        p = prev / f"{a.tag}_motion.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ww}x{hh}", "-r", str(24 / a.step),
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(p)], stdin=subprocess.PIPE)
        for im in imgs:
            ff.stdin.write((im * 255).astype("uint8").tobytes())
        ff.stdin.close(); ff.wait(); print("MP4", p)


if __name__ == "__main__":
    from fab import queue
    try:
        main()
    finally:
        queue.note()
