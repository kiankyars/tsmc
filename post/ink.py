"""One ink for the scale bar and the line of text, decided for the whole film before it is cut together: near white (1) or near black (0), always the same for both lines,
and it only changes when the ground stays different for long enough. Decided frame by frame, the two lines changed at different times and blinked."""
import hashlib, json, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from fab import finish, look
from post import caption, titles

SWITCH, FRAMES = 15.0, 1                                 # what a change costs against a second of poor contrast, and how many frames it takes: a slow change passes through the grey of the ground, and the words are gone for a moment


def _ground(src, s, f):
    """What lies behind the words at this frame, in the finished picture: dark and bright parts of it, and how restless it is."""
    p, m = src.path(s, f), finish.light(s)
    if p is None and not (m and m.only(f)): return .18, .18, 0.0
    g = src.meta[s].get("grade", {}); g = dict(g(f) if callable(g) else g); g["exposure"] = g.get("exposure", 0.0) + titles.push(s, f)
    x = look.read_exr(p)["rgb"] if p else None; x = np.asarray(finish.finish(s, f, x, (2560, 1080) if x is None else (x.shape[1], x.shape[0])), np.float32)
    q = max(1, x.shape[0] // 270); h, w = x.shape[0] // q * q, x.shape[1] // q * q; x = np.minimum(x[:h, :w], 400).reshape(h // q, q, w // q, q, 3).mean((1, 3)).astype(np.float32)
    l = np.clip(look.grade(x, {**g, "grain": 0.0}, f), 0, 1) @ np.array([.2126, .7152, .0722], np.float32); h, w = l.shape; l = l[int(.868 * h): int(.970 * h), int(.027 * w): int(.235 * w)]
    return float(np.quantile(l, .2)), float(np.quantile(l, .8)), caption.busy(l)


def plan(src, seq, fwd, store):
    """-> (ink, restlessness of the ground) for every film frame."""
    want = []
    for i, fr in enumerate(seq[:fwd]):
        s, f, _ = max(fr, key=lambda q: q[2]); want.append((s, f, max(titles.text(s, f)[1], titles.bar(s, f))))
    old = json.loads(store.read_text()) if store.exists() else {}; new = {}

    def one(i):
        s, f, a = want[i]
        if a <= 0: return None
        p = src.path(s, f); k = f"{s} {f} {p.stat().st_mtime_ns if p else 0} {titles.push(s, f):.2f}"; new[k] = old.get(k) or _ground(src, s, f); return new[k]
    with ThreadPoolExecutor(3) as ex: g = list(ex.map(one, range(fwd)))
    store.write_text(json.dumps(new))
    lin = lambda v: v ** 2.2 + .05; cost = np.zeros((fwd, 2)); free = np.zeros(fwd, bool)
    for i, q in enumerate(g):
        if q is None: free[i] = True; continue
        a = want[i][2]; cost[i] = -a * min(math.log(lin(q[0]) / lin(.06)), 2.2), -a * min(math.log(lin(.96) / lin(q[1])), 2.2)          # black needs a ground whose dark parts are bright, white one whose bright parts are dark
    best = np.zeros((fwd, 2)); way = np.zeros((fwd, 2), int); best[0] = cost[0]
    for i in range(1, fwd):
        c = 0.0 if free[i] else SWITCH
        for v in (0, 1): stay, go = best[i - 1, v], best[i - 1, 1 - v] + c; way[i, v] = v if stay <= go else 1 - v; best[i, v] = min(stay, go) + cost[i, v]
    ink = np.zeros(fwd); v = int(np.argmin(best[-1]))
    for i in range(fwd - 1, -1, -1): ink[i] = v; v = way[i, v]
    r = np.array([q[2] if q else np.nan for q in g]); ok = ~np.isnan(r); r = np.interp(np.arange(fwd), np.where(ok)[0], r[ok]) if ok.any() else np.zeros(fwd)
    ker = lambda n: np.ones(n) / n; pad = lambda x, n: np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), "edge"), ker(n), "valid"); soft = pad(ink, FRAMES)
    vis = ~free
    for i in range(fwd):                                 # a change while nothing is shown is over before the words come back
        if vis[i]:
            a, b = max(0, i - FRAMES), min(fwd, i + FRAMES + 1); near = slice(a, b)
            if not vis[near].all():
                run = [j for j in range(a, b) if vis[min(i, j): max(i, j) + 1].all()]; soft[i] = ink[run].mean() if len(set(ink[run])) == 1 else soft[i]
    return soft, pad(r, 13)
