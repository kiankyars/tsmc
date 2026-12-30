"""Final render driver. Works through the shots, survives interruptions, shares the GPU in turns.

  .venv/bin/python -m fab.farm [--shots a,b] [--scale 1] [--root work] [--spp a=16,b=12-40] [--redo]

Two lines of work run side by side:
  GPU         noisy frames (work/raw) and motion vectors (work/aux), shot by shot, only while it is our turn
  processor   post/gather.py follows right behind, combines and denoises into work/stable, and deletes noisy frames once used
Every finished frame is kept, so it can be stopped and started at any time. Touch work/STOP to end it cleanly."""
import argparse, os, queue as pyqueue, shutil, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
PY = sys.executable
ENV = {**os.environ, "FAB_KERNELS": "FULL", "FAB_FINAL": "1", "FAB_STINT": os.environ.get("FAB_STINT", "200")}                      # compiled once per scene, then 17% faster per frame
MIN_FREE_GB = 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ranges(fr):
    out, a = [], None
    for f in fr:
        if a is not None and f == b + 1:
            b = f
        else:
            if a is not None:
                out.append((a, b))
            a = b = f
    if a is not None:
        out.append((a, b))
    return ",".join(f"{x}-{y}" for x, y in out)


def there(d, f):
    p = d / f"{f:05d}.exr"
    return p.exists() and p.stat().st_size > 1000


def missing(d, fr):
    return [f for f in fr if not there(d, f)]


def needed(d, sdir, fr, reach=3):
    """Noisy frames still to render: not on disk, and some clean frame within reach is unfinished (used ones were deleted on purpose)."""
    open_ = {t for t in fr if not there(sdir, t)}
    return [f for f in fr if not there(d, f) and any(t in open_ for t in range(f - reach, f + reach + 1))]


def stopped():
    return (WORK / "STOP").exists()


def run(mode, shot, todo, out, scale, extra=()):
    """Call fab.cli until todo() is empty. 75 = our turn ended or a long queue, so just go again."""
    fails = 0
    while (m := todo()) and not stopped():
        while shutil.disk_usage(ROOT).free < MIN_FREE_GB * 1e9 and not stopped():
            log("disk nearly full, waiting for the cleaning to catch up"); time.sleep(60)
        t = time.time(); n0 = len(m)
        with open(WORK / "logs" / f"{mode}_{shot}.log", "a") as lf:
            r = subprocess.run([PY, "-m", "fab.cli", mode, shot, f"--frames={ranges(m)}", "--scale", str(scale), "--out", str(out), *extra], cwd=ROOT, env=ENV,
                               stdout=lf, stderr=subprocess.STDOUT)
        n = n0 - len(todo())
        log(f"{mode} {shot}: +{n} in {time.time() - t:.0f}s, {n0 - n} left (exit {r.returncode})")
        if mode == "raw" and r.returncode == 0:                                 # all rendered; what is missing on disk by now has been used up by the cleaning
            return True
        fails = 0 if n or r.returncode == 75 else fails + 1
        if fails >= 3:
            log(f"GIVING UP on {mode} {shot}, see work/logs/{mode}_{shot}.log"); return False
        time.sleep(10 if fails else 1)
    return not todo()


def plan(shot, adir, fr, scale, lo, hi, out):
    """Samples per frame, by how much of the picture stands still enough for the eye to see detail: lo where everything rushes, hi where a third or more is calm."""
    import json
    import numpy as np
    from fab.look import read_exr
    share = {}
    for f in fr:
        if there(adir, f):
            v = np.nan_to_num(read_exr(adir / f"{f:05d}.exr")["vec"][::3, ::3, 2:4]); blur = np.hypot(v[..., 0], v[..., 1]) * 2 / scale * .5       # length of the smear in pixels of the final picture
            share[f] = float((blur < 4).mean())
    ks = sorted(share); s = np.array([share[k] for k in ks]); s = np.array([s[max(0, i - 3): i + 4].mean() for i in range(len(s))])                # no jumps between neighbours
    p = {k: int(round(lo + (hi - lo) * min(1.0, q / .33))) for k, q in zip(ks, s)}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(p)); log(f"samples {shot}: {np.mean(list(p.values())):.0f} on average, {min(p.values())} to {max(p.values())}")
    return p


def clean(shot, fr, rdir, adir, sdir, ways, threads):
    """Runs beside the renderer: waits for each noisy frame, cleans it, deletes what is no longer needed. One shot at a time on this machine: two cleanings at once need 6 GB and make everything swap."""
    import fcntl
    turn = open(WORK / "locks" / "cleaning", "a")
    while True:
        try:
            fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except OSError:
            if stopped():
                return
            time.sleep(2)
    t = time.time()
    with open(WORK / "logs" / f"gather_{shot}.log", "a") as lf:
        r = subprocess.run(["nice", "-n", "1", PY, "-m", "post.gather", shot, "--src", str(rdir), "--aux", str(adir), "--dst", str(sdir), "--threads", str(threads),
                            f"--follow={fr[0]}..{fr[-1]}", "--delete", "--radius", str(ways[0]), "--after", str(ways[1])], cwd=ROOT, env={**os.environ, "NUMBA_NUM_THREADS": str(threads)}, stdout=lf, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and not missing(sdir, fr)
    log(f"cleaned {shot}: {'ok' if ok else 'stopped' if stopped() else 'FAILED, noisy frames kept'} after {time.time() - t:.0f}s")
    turn.close()
    if ok:
        shutil.rmtree(rdir, ignore_errors=True); shutil.rmtree(adir, ignore_errors=True)


def main():
    sys.path.insert(0, str(ROOT))
    from fab.finish import rendered
    from post.timeline import CLEAN, CUT, PREROLL
    ap = argparse.ArgumentParser(); ap.add_argument("--shots"); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--root", default="work"); ap.add_argument("--spp", default=""); ap.add_argument("--redo", action="store_true"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    root = ROOT / a.root; (WORK / "logs").mkdir(parents=True, exist_ok=True)
    (WORK / "STOP").unlink(missing_ok=True)
    spp = dict(x.split("=") for x in a.spp.split(",") if x)
    pick = a.shots.split(",") if a.shots else [c[0] for c in CUT]
    (WORK / "locks").mkdir(exist_ok=True); (WORK / "locks" / "farm").write_text(str(os.getpid()))
    jobs = pyqueue.Queue()

    def cleaner():
        while (j := jobs.get()) is not None:
            if not stopped():
                clean(*j, a.threads)
    th = threading.Thread(target=cleaner); th.start()
    try:
        for shot in pick:
            _, f0, f1, _ = next(c for c in CUT if c[0] == shot)
            fr = rendered(shot, range(f0 - (PREROLL if shot == CUT[0][0] else 0), f1 + 1))
            rdir, adir, sdir = root / "raw" / shot, root / "aux" / shot, root / "stable" / shot
            if a.redo:
                for d in (rdir, adir, sdir):
                    shutil.rmtree(d, ignore_errors=True)
            if not missing(sdir, fr):
                log(shot, "already done"); continue
            ways = CLEAN.get(shot, (2, 1))
            if ways != (0, 0) and not run("aux", shot, lambda: needed(adir, sdir, fr), adir, a.scale / 2):
                continue
            jobs.put((shot, fr, rdir, adir, sdir, ways))
            extra, want = (), spp.get(shot, "")
            if "-" in want and ways != (0, 0):                                  # e.g. 12-40: samples by motion
                pf = root / "plan" / f"{shot}.json"
                if not pf.exists() or a.redo:
                    plan(shot, adir, fr, a.scale, *map(int, want.split("-")), pf)
                extra = ("--plan", str(pf))
            elif want:
                extra = ("--spp", want.split("-")[-1])
            if not run("raw", shot, lambda: needed(rdir, sdir, fr), rdir, a.scale, extra):
                (WORK / "STOP").touch(); log(shot, "is incomplete, stopping")
    finally:
        jobs.put(None); th.join()
    log("farm finished" if not stopped() else "farm stopped")


if __name__ == "__main__":
    main()
