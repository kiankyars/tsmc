"""Cuts the film together: grade, invisible seams, scale bar, rewind, encode.

  .venv/bin/python -m post.assemble --draft            small, fast, from whatever frames exist (work/draft/SHOT)
  .venv/bin/python -m post.assemble --final            2560x1080 from work/stable (or work/frames)
"""
import argparse, importlib, json, math, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fab import finish, look                                                  # noqa: E402
from post import caption, ink, rewind, titles                                      # noqa: E402
from post.timeline import CUT, FPS                                            # noqa: E402

WORK = Path(os.environ.get("FILM_WORK", ROOT / "work"))


def plan():
    """-> (list of film frames, number of frames of the fall, frame-to-frame speed of the way back). A film frame is a list of (shot, frame, weight), or a number: that frame of the way back up."""
    out = []
    for k, (shot, a, b, mix) in enumerate(CUT):
        seq = [[(shot, f, 1.0)] for f in range(a, b + 1)]
        if k and CUT[k - 1][3]:
            n = CUT[k - 1][3]
            tail = out[-n:]; del out[-n:]
            for i in range(n):
                w = (i + 1) / (n + 1)
                out.append([(s, f, q * (1 - w)) for s, f, q in tail[i]] + [(s, f, q * w) for s, f, q in seq[i]])
            seq = seq[n:]
        out += seq
    fwd = len(out)
    return out + list(range(rewind.N)), fwd, np.abs(np.diff([rewind.world(k) for k in range(rewind.N + 1)]))


def ease(u):
    """Slow start, very fast middle, soft landing (the first version of the way back; the soundtrack may still ask for it)."""
    a = np.clip(u, 0, 1)
    return a ** 2.2 / (a ** 2.2 + (1 - a) ** 3.0 + 1e-12)


class Source:
    def __init__(self, draft):
        self.draft, self.meta, self.cache = draft, {}, {}
        for shot in {c[0] for c in CUT}:
            try:
                self.meta[shot] = importlib.import_module(f"shots.{shot}").META
            except Exception as e:
                print("no module for", shot, e); self.meta[shot] = {}

    def dir(self, shot):
        if self.draft:
            return WORK / "draft" / shot
        st = WORK / "stable" / shot
        return st if st.exists() else WORK / "frames" / shot

    def path(self, shot, f):
        """The rendered frame, or the nearest there is; None where the frame is drawn without the renderer."""
        m = finish.light(shot)
        if m and m.only(f):
            return None
        d = self.dir(shot); p = d / f"{f:05d}.exr"
        if p.exists():
            return p
        have = sorted(int(q.stem) for q in d.glob("*.exr") if not q.name.startswith(".")) if d.exists() else []
        return d / f"{min(have, key=lambda k: abs(k - f)):05d}.exr" if have else None

    def graded(self, shot, f, size):
        p, m = self.path(shot, f), finish.light(shot)
        if p is None and not (m and m.only(f)):
            return np.full((size[1], size[0], 3), 0.18, np.float32)
        g = self.meta[shot].get("grade", {})
        g = dict(g(f) if callable(g) else g); e = titles.push(shot, f)
        if e:
            g["exposure"] = g.get("exposure", 0.0) + e; g["vignette"] = g.get("vignette", 0.0) * (1 - min(1.0, e / 3))
        x = look.read_exr(p)["rgb"] if p else None                 # a frame that mixes render and light is mixed at the size it was rendered in
        return look.grade(finish.finish(shot, f, x, size if x is None else (x.shape[1], x.shape[0])), {**g, "grain": 0.0}, f)

    def info(self, shot, f):
        m = finish.light(shot)
        if m and m.only(f):
            return dict(width_m=m.width_nm(f) * 1e-9)
        for d in (self.dir(shot), WORK / "frames" / shot, WORK / "draft" / shot):
            p = d / f"{f:05d}.json"
            if p.exists():
                j = json.loads(p.read_text()); return {**j, "width_m": m.width_m(f, j["width_m"])} if m else j
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--final", action="store_true"); ap.add_argument("--clean", action="store_true")
    ap.add_argument("--range"); ap.add_argument("--out"); ap.add_argument("--audio"); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--crf", type=float); ap.add_argument("--h264", help="x264 preset: with --final, a file that plays everywhere, or a quick one for checking")
    a = ap.parse_args()
    src = Source(not a.final)
    seq, fwd, speed = plan()
    probe = next((src.path(s, f) for fr in seq[:fwd] for s, f, _ in fr if src.path(s, f)), None)
    h, w, _ = look.read_exr(probe)["rgb"].shape
    lo, hi = map(int, a.range.split("-")) if a.range else (0, len(seq) - 1)
    out = Path(a.out or ROOT / ("work/draft.mp4" if not a.final else "descent.mp4"))
    print(f"{len(seq)} frames ({len(seq) / FPS:.1f}s), {w}x{h}, writing {lo}..{hi} to {out}", flush=True)
    if a.final and not a.range:                              # the finished film must not contain stand-ins: no grey card, no neighbour in place of a missing frame
        gone = sorted({(s, f) for fr in seq[:fwd] for s, f, _ in fr if not ((m := finish.light(s)) and m.only(f)) and not (src.dir(s) / f"{f:05d}.exr").exists()})
        if gone: sys.exit(f"{len(gone)} frames are missing, the first ones: {gone[:12]}")
    widths = [None] * len(seq)
    for i, fr in enumerate(seq[:fwd]):
        s, f, _ = max(fr, key=lambda q: q[2]); d = src.info(s, f); widths[i] = d["width_m"] if d else None
        if s == "cleanroom" and 218 <= f <= 238 and widths[i] and widths[i - 1]: widths[i] = min(widths[i], widths[i - 1])          # the camera swings past the box towards the window: measured at the middle of the picture the bar shrank there and grew again

    def make(i):
        if i >= fwd:
            return rewind.picture(src, i - fwd, (w, h)).astype(np.float32)
        acc = None
        for s, f, q in seq[i]:
            im = src.graded(s, f, (w, h))
            if im.shape[:2] != (h, w):
                from PIL import Image
                im = np.stack([np.asarray(Image.fromarray(im[..., c]).resize((w, h), Image.LANCZOS)) for c in range(3)], -1)
            acc = im * q if acc is None else acc + im * q
        return acc.astype(np.float32)

    enc = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        secs = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", a.audio], capture_output=True, text=True).stdout or 0)
        if abs(secs - len(seq) / FPS) > .02:
            print(f"WARNING: the sound is {secs:.2f}s long, the film {len(seq) / FPS:.2f}s: render the sound again", flush=True)
        enc += ["-ss", str(lo / FPS), "-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac_at", "-b:a", "320k", "-af", "apad", "-shortest"]
    vf = "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int"
    tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if a.final and not a.h264:
        enc += ["-vf", vf + ",format=yuv420p10le", "-c:v", "libx265", "-preset", "slow", "-tune", "grain", "-crf", str(a.crf or 17), "-tag:v", "hvc1",
                "-x265-params", "log-level=error:aq-mode=3:deblock=-1,-1:colorprim=bt709:transfer=bt709:colormatrix=bt709"]
    else:
        enc += ["-vf", vf + ":sws_dither=ed,format=yuv420p", "-c:v", "libx264", "-preset", a.h264 or "medium", "-crf", str(a.crf or 17)]
        if a.h264 and a.h264 != "veryfast":                                   # the copy that plays everywhere: 8 bits, so the dark violets need their bits and a little noise in the colour too
            enc += ["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:aq-mode=3:aq-strength=0.9:deblock=-1,-1:psy-rd=1.0,0.1:chroma-qp-offset=-4:ipratio=1.2:pbratio=1.1"]
    ff = subprocess.Popen(enc + tags + ["-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    rng = np.random.default_rng(5)
    inks, rough = (None, None) if a.clean else ink.plan(src, seq, fwd, WORK / ("ink_draft.json" if a.draft else "ink.json")); t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        futs, nxt = {}, lo
        for i in range(lo, hi + 1):
            while nxt <= hi and len(futs) < a.jobs + 2:
                futs[nxt] = ex.submit(make, nxt); nxt += 1
            im = futs.pop(i).result()
            n = look._grain(h, w, 7919 * (i + 1))[..., None]                  # one continuous grain over the whole film
            l = im @ np.array([.2126, .7152, .0722], np.float32)
            im = im + n * 0.0095 * (0.35 + 1.3 * np.sqrt(np.maximum(l, 0)) * (1 - l) + 0.25 * (1 - l))[..., None]
            if not a.clean and i < fwd:
                s, f, _ = max(seq[i], key=lambda q: q[2]); line, ta = titles.text(s, f); ba = titles.bar(s, f)
                bar, txt, top = caption.overlay(h, w, widths[i], line, ba, ta, titles.tens(s, f))
                for m in (bar, txt):
                    if m.max() > 0:
                        im = caption.paint(im, m, top, float(inks[i]), float(rough[i]))
            if a.h264 and a.h264 != "veryfast":
                q = rng.standard_normal((h // 2, w // 2, 3), np.float32) * (1.1 / 255); im = im + (q - q.mean(-1, keepdims=True)).repeat(2, 0).repeat(2, 1)
            im = np.clip(im, 0, 1) * 65535 + rng.random(im.shape, np.float32)
            ff.stdin.write(np.minimum(im, 65535).astype("<u2").tobytes())
            if (i - lo) % 48 == 47:
                print(f"  {i + 1 - lo}/{hi + 1 - lo}  {(i + 1 - lo) / (time.time() - t0):.1f} fps", flush=True)
    ff.stdin.close(); ff.wait()
    print("done", out, f"{out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
