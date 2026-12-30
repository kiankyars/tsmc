"""The way back up. Every world of the film once more, deepest first: each stands clear for two or three frames, then shrinks into the middle of the one above it.
Everything is mixed as light, before the film curve, so lamps draw streaks. Then the rise from the roof into the evening, slower and slower, until it drifts into the first frame.

N       length in frames
HEROES  (rewind frame at which a world stands full in the picture, shot, shot frame)
LAND    from this rewind frame on only the way from the roof into the sky is seen
"""
import functools, importlib, math
import numba as nb
import numpy as np

from fab import look
from post.timeline import CUT

LEN = {s: b for s, a, b, _ in CUT}
GRADE = dict(look="AgX - High Contrast", sat=1.06, bloom=.075, bloom_radius=1.0, streak=.03, vignette=.12, grain=0.0, exposure=0.0)


def _at(shot, f, of):
    """A frame number that keeps its place in the shot when the shot gets longer."""
    return int(round(1 + (f - 1) * (LEN[shot] - 1) / (of - 1)))


def _atom():
    try:
        from shots import transistor_light as T
        return int(round(T.ATOM_F + .42 * (T.WHITE - T.ATOM_F)))
    except Exception:
        return LEN["transistor"] - 50


# shot, frame, where in this picture the deeper world lies (0..1, from the left and from the top), frames it runs backwards per film frame, brightness to aim at
WORLDS = [
    ("transistor", _atom(), (.5, .5), 2.0, .34),
    ("transistor", _at("transistor", 104, 266), (.5, .5), 1.2, .30),
    ("transistor", _at("transistor", 32, 266), (.45, .45), 1.0, .30),
    ("wiring", _at("wiring", 150, 168), (.5, .5), 1.0, .30),
    ("wiring", _at("wiring", 98, 168), (.55, .60), 1.0, .27),
    ("wafer", _at("wafer", 76, 132), (.5, .5), 1.0, .28),
    ("wafer", _at("wafer", 38, 132), (.5, .5), 1.0, .28),
    ("optics", _at("optics", 80, 120), (.5, .45), 1.0, .28),
    ("source", _at("source", 227, 240), (.5, .5), 1.0, .27),
    ("source", _at("source", 26, 240), (.5, .47), 1.0, .27),
    ("cleanroom", _at("cleanroom", 128, 276), (.68, .37), 1.5, .36),
    ("cleanroom", _at("cleanroom", 66, 276), (.478, .48), 1.5, .38),
    ("plenum", _at("plenum", 46, 90), (.5, .30), 1.0, .28),
]
STEP = 5.0                                              # film frames from one world to the next
ZOOM = 7.0                                              # each world is this much larger than the one inside it
START = -.62                                            # we come out of the white already close to the first one
REST = .66                                              # how much slower it gets where a world stands clear (0 = even speed)

F1 = LEN["exterior"]
TAIL = 8                                                # frames of the fan deck's shaft that belong to the way up
RISE, DRIFT, LOW = 50, 10, -7                          # frames for the rise, for the turn into the film's first drift, and the earliest frame reached


def _law():
    """World number at every rewind frame (fractional), slowing down at the whole numbers."""
    u = np.linspace(START, len(WORLDS), 4001); dk = STEP / (1 + REST) ** 0 * (1 / (1 - REST * np.cos(2 * math.pi * u))); k = np.concatenate([[0], np.cumsum((dk[1:] + dk[:-1]) / 2 * np.diff(u))])
    k *= (len(WORLDS) - START) * STEP / k[-1]; return u, k + .5          # half a frame later: a world stands complete until the shutter closes, then it shrinks


_U, _K = _law()
LAND = int(math.ceil(_K[-1]))
K_EXT = float(np.interp(len(WORLDS) - 1, _U, _K))       # the roof begins to show around the last world here
N = int(round(K_EXT)) + RISE + DRIFT
HEROES = [(int(round(float(np.interp(i, _U, _K)))), w[0], w[1]) for i, w in enumerate(WORLDS)]


def world(k):
    return float(np.interp(k, _K, _U))


def _smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def rise(k):
    """Place on the way up (exterior frame; beyond F1 frames of the shaft) at rewind frame k. The last value is 0, so that the film's frame 1 follows."""
    j = k - K_EXT; top = F1 + TAIL; q = 1.55
    if j <= RISE:
        return LOW + (top - LOW) * (1 - min(max(j / RISE, 0), 1)) ** (q + 1)
    t = j - RISE; T = N - 1 - K_EXT - RISE               # speeds up from rest to one frame per frame
    d = -LOW; a = 2 * (T - d) if T > d else 1e-3; a = min(max(a, 1.0), T)
    return LOW + (t * t / (2 * a) if t < a else t - a / 2)


# ------------------------------------------------------------------------------------------------ light
@functools.lru_cache(maxsize=1)
def _trim():
    return {}


def light(src, shot, f, size):
    """The finished picture as light, exposure included."""
    from fab import finish
    p, m = src.path(shot, f), finish.light(shot)
    if p is None and not (m and m.only(f)):
        return np.full((size[1], size[0], 3), .05, np.float32)
    g = src.meta[shot].get("grade", {}); g = g(f) if callable(g) else g
    x = look.read_exr(p)["rgb"] if p else None; x = finish.finish(shot, f, x, size if x is None else (x.shape[1], x.shape[0]))
    x = np.nan_to_num(x, nan=0.0, posinf=400.0) * (2.0 ** g.get("exposure", 0.0)) * np.asarray(g.get("wb", (1, 1, 1)), np.float32)
    if x.shape[:2] != (size[1], size[0]):
        from PIL import Image
        x = np.stack([np.asarray(Image.fromarray(x[..., c]).resize(size, Image.BILINEAR)) for c in range(3)], -1)
    return x.astype(np.float32)


def trim(i, src, size):
    """Stops that bring world i to the brightness it should have here: no world may flash up between its neighbours."""
    t = _trim()
    if i not in t:
        s, f, _, _, want = WORLDS[i]; x = light(src, s, f, size); h, w = x.shape[:2]; q = max(1, h // 170); x = x[: h // q * q, : w // q * q].reshape(h // q, q, w // q, q, 3).mean((1, 3)); lo, hi = -2.2, 2.2
        for _ in range(9):
            e = (lo + hi) / 2; m = float(look.grade(x * 2 ** e, GRADE, 0).mean()); lo, hi = (e, hi) if m < want else (lo, e)
        t[i] = (lo + hi) / 2
    return t[i]


def _half(x):
    h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2; return x[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)).astype(np.float32)


@nb.njit(inline="always", fastmath=True)
def _get(im, y, x, c):
    h, w = im.shape[0], im.shape[1]; y = min(max(y, 0.0), h - 1.001); x = min(max(x, 0.0), w - 1.001); iy, ix = int(y), int(x); fy, fx = y - iy, x - ix
    return (im[iy, ix, c] * (1 - fx) + im[iy, ix + 1, c] * fx) * (1 - fy) + (im[iy + 1, ix, c] * (1 - fx) + im[iy + 1, ix + 1, c] * fx) * fy


@nb.njit(nogil=True, fastmath=True, cache=True)                 # one thread: the assembler works on several frames at once, and two parallel routines at a time would crash
def _nest(out, A0, A1, A2, A3, B, S, seed):
    """Average over the open shutter. Rows of S: scale of the inner picture, scale of the outer one, centre x y on the screen, the point of the outer picture lying there, how rounded the inner one is (0..1), how wide its soft border is."""
    H, W, _ = out.shape; T = S.shape[0]
    for y in range(H):
        r = (y * 7919 + seed * 104729) % 2147483647
        for x in range(W):
            r = (r * 48271) % 2147483647; jit = r / 2147483647.0; a0 = a1 = a2 = 0.0; px, py = (x + .5) / W, (y + .5) / H
            for t in range(T):
                q = min(t + jit, T - 1.0); i = min(int(q), T - 2) if T > 1 else 0; w1 = q - i if T > 1 else 0.0; j = i + 1 if T > 1 else 0
                si, so, cx, cy, ax, ay, rd, sf = S[i, 0] * (1 - w1) + S[j, 0] * w1, S[i, 1] * (1 - w1) + S[j, 1] * w1, S[i, 2] * (1 - w1) + S[j, 2] * w1, S[i, 3] * (1 - w1) + S[j, 3] * w1, S[i, 4] * (1 - w1) + S[j, 4] * w1, S[i, 5] * (1 - w1) + S[j, 5] * w1, S[i, 6] * (1 - w1) + S[j, 6] * w1, S[i, 7] * (1 - w1) + S[j, 7] * w1
                ux, uy = .5 + (px - cx) / si, .5 + (py - cy) / si; dx, dy = abs(2 * ux - 1), abs(2 * uy - 1); m = 0.0
                if dx < 1 and dy < 1:
                    e = max(dx, dy); d = e * (1 - rd) + math.sqrt(dx * dx + dy * dy) * rd; d = min(max((1 - d) / max(sf, 1e-3), 0.0), 1.0); m = d * d * (3 - 2 * d)
                if m > 0:
                    L = 0 if si > .75 else 1 if si > .37 else 2 if si > .18 else 3
                    for c in range(3):
                        if L == 0: v = _get(A0, uy * A0.shape[0] - .5, ux * A0.shape[1] - .5, c)
                        elif L == 1: v = _get(A1, uy * A1.shape[0] - .5, ux * A1.shape[1] - .5, c)
                        elif L == 2: v = _get(A2, uy * A2.shape[0] - .5, ux * A2.shape[1] - .5, c)
                        else: v = _get(A3, uy * A3.shape[0] - .5, ux * A3.shape[1] - .5, c)
                        if c == 0: a0 += v * m
                        elif c == 1: a1 += v * m
                        else: a2 += v * m
                if m < 1:
                    vx, vy = ax + (px - cx) / so, ay + (py - cy) / so
                    a0 += _get(B, vy * B.shape[0] - .5, vx * B.shape[1] - .5, 0) * (1 - m); a1 += _get(B, vy * B.shape[0] - .5, vx * B.shape[1] - .5, 1) * (1 - m); a2 += _get(B, vy * B.shape[0] - .5, vx * B.shape[1] - .5, 2) * (1 - m)
            out[y, x, 0] = a0 / T; out[y, x, 1] = a1 / T; out[y, x, 2] = a2 / T


SHUTTER = .5


def _way(u):
    """The numbers for _nest at world number u."""
    i = min(max(int(math.floor(u)), 0), len(WORLDS) - 1); q = u - i
    a = WORLDS[i + 1][2] if i + 1 < len(WORLDS) else (.5, .5); z = ZOOM if i + 1 < len(WORLDS) else 4.0
    k = _smooth(q); cx, cy = .5 + (a[0] - .5) * k, .5 + (a[1] - .5) * k
    return i, [z ** -q, z ** (1 - q), cx, cy, a[0], a[1], _smooth((q + .05) / .22), (.004 + .62 * _smooth((q + .05) / .22)) * 8 ** _smooth((q - .6) / .4)]          # round and soft before anybody sees a rectangle; dissolved, not cut off, when it has become small


@functools.lru_cache(maxsize=1)
def _path():
    from shots import exterior_plan as P
    return P.Move(), float(P.ROOF)


@functools.lru_cache(maxsize=512)
def _eye(f):
    """Position, axes (right, up, forward) and lens / film width of the exterior's camera at frame f, which need not be whole."""
    s = _path()[0](f); fw = s["fw"] / np.linalg.norm(s["fw"]); rt = np.cross(fw, s["up"]); rt = rt / np.linalg.norm(rt); return np.asarray(s["loc"], np.float64), np.stack([rt, np.cross(rt, fw), fw]), float(s["lens"]) / 36.0


@nb.njit(nogil=True, fastmath=True, cache=True)
def _between(acc, im, op, Rp, kp, oq, Rq, kq, h, wt, fine):
    """Adds what the camera would see from a place between two frames, taken from the nearest frame: everything lies on a plane at height h, or infinitely far away."""
    H, W, _ = acc.shape; hh, ww = im.shape[0], im.shape[1]
    for y in range(H):
        v = (.5 - (y + .5) / H) * H / W / kp
        for x in range(W):
            u = ((x + .5) / W - .5) / kp; dx, dy, dz = u * Rp[0, 0] + v * Rp[1, 0] + Rp[2, 0], u * Rp[0, 1] + v * Rp[1, 1] + Rp[2, 1], u * Rp[0, 2] + v * Rp[1, 2] + Rp[2, 2]
            t = min((h - op[2]) / dz, 30000.0) if dz < -1e-4 else 30000.0; X, Y, Z = op[0] + t * dx - oq[0], op[1] + t * dy - oq[1], op[2] + t * dz - oq[2]
            a, b, c = X * Rq[0, 0] + Y * Rq[0, 1] + Z * Rq[0, 2], X * Rq[1, 0] + Y * Rq[1, 1] + Z * Rq[1, 2], max(X * Rq[2, 0] + Y * Rq[2, 1] + Z * Rq[2, 2], 1e-6)
            sx = min(max((a / c * kq + .5) * ww - .5, 0.0), ww - 1.001); sy = min(max((.5 - b / c * kq * W / H) * hh - .5, 0.0), hh - 1.001); ix, iy = int(sx), int(sy); fx, fy = sx - ix, sy - iy
            if fine and 0 < ix < ww - 2 and 0 < iy < hh - 2:          # slow: sharp interpolation, or the picture would breathe between sharp and soft
                x0, x1, x2, x3 = -.5 * fx + fx * fx - .5 * fx ** 3, 1 - 2.5 * fx * fx + 1.5 * fx ** 3, .5 * fx + 2 * fx * fx - 1.5 * fx ** 3, -.5 * fx * fx + .5 * fx ** 3
                y0, y1, y2, y3 = -.5 * fy + fy * fy - .5 * fy ** 3, 1 - 2.5 * fy * fy + 1.5 * fy ** 3, .5 * fy + 2 * fy * fy - 1.5 * fy ** 3, -.5 * fy * fy + .5 * fy ** 3
                for q in range(3):
                    s = 0.0; lo = min(im[iy, ix, q], im[iy, ix + 1, q], im[iy + 1, ix, q], im[iy + 1, ix + 1, q]); hi = max(im[iy, ix, q], im[iy, ix + 1, q], im[iy + 1, ix, q], im[iy + 1, ix + 1, q])
                    for n, yy in ((-1, y0), (0, y1), (1, y2), (2, y3)): s += yy * (x0 * im[iy + n, ix - 1, q] + x1 * im[iy + n, ix, q] + x2 * im[iy + n, ix + 1, q] + x3 * im[iy + n, ix + 2, q])
                    acc[y, x, q] += wt * min(max(s, lo), hi)
            else:
                for q in range(3):
                    acc[y, x, q] += wt * ((im[iy, ix, q] * (1 - fx) + im[iy, ix + 1, q] * fx) * (1 - fy) + (im[iy + 1, ix, q] * (1 - fx) + im[iy + 1, ix + 1, q] * fx) * fy)


def _reach(a, b, w):
    """How far the picture moves between two places on the way, in pixels at the edge."""
    (oa, Ra, ka), (ob, Rb, kb), h, d = _eye(a), _eye(b), _path()[1], 0.0
    for u in (-.5, -.2, .2, .5):
        for v in (-.2, .05, .2):
            r = u / ka * Ra[0] + v / ka * Ra[1] + Ra[2]; t = min((h - oa[2]) / r[2], 3e4) if r[2] < -1e-4 else 3e4; X = Rb @ (oa + t * r - ob)
            if X[2] > 1e-3: d = max(d, math.hypot(X[0] / X[2] * kb - u, X[1] / X[2] * kb - v) * w)
    return d


def _sky(src, k, size):
    """The way up as light. The camera stands between two frames most of the time, so every moment of the open shutter gets its own picture: streaks, not a stack of copies."""
    a, b = rise(k), rise(min(k + SHUTTER, N - 1)); w, h = size
    if abs(a - round(a)) < 1e-3 and a - 1e-3 <= b < a + .75: return light(src, *_place(a), size)
    if max(a, b) > F1:                                       # the few frames inside the shaft
        n = max(1, min(8, int(round(abs(a - b))) + 1)); return (sum(light(src, *_place(a + (b - a) * t / max(n - 1, 1)), size) for t in range(n)) / n).astype(np.float32)
    n = 1 if abs(a - b) < .75 else int(min(max(math.ceil(_reach(a, b, w) / 3.0), 2), 40)); acc = np.zeros((h, w, 3), np.float32); have = {}
    for t in range(n):
        p = a + (b - a) * (t + .5) / n if n > 1 or b < a else a; q = int(round(p))      # the middle of the open shutter also for the single picture, or the camera hitches where the streaks end
        if q not in have: have = {q: light(src, "exterior", q, size)}
        _between(acc, have[q], *_eye(p), *_eye(float(q)), _path()[1], 1.0 / n, n == 1)
    return acc


def _place(p):
    p = int(round(p)); return ("exterior", p) if p <= F1 else ("plenum", p - F1 + 2)


def _mix(src, k, size):
    """Rewind frame k as light, before the film curve, while worlds are passing."""
    w, h = size; i, _ = _way(world(k)); u = world(k)
    s, f, _, back, _ = WORLDS[i]; inner = light(src, s, int(min(max(round(f - (u - i) * STEP * back), 1), LEN[s])), size) * 2 ** trim(i, src, size)
    if i + 1 < len(WORLDS):
        s, f, _, back, _ = WORLDS[i + 1]; outer = light(src, s, int(min(max(round(f - (u - i - 1) * STEP * back), 1), LEN[s])), size) * 2 ** trim(i + 1, src, size)
    else:
        outer = _sky(src, k, size)
    R = np.array([_way(min(max(world(k + t), -.999 if i == 0 else i), i + .999))[1] for t in np.linspace(0, SHUTTER, 9)], np.float64)
    a, b = R[0], R[-1]; reach = max(abs(math.log(b[0] / a[0])), abs(math.log(b[1] / a[1]))) * w / 2; T = int(min(max(math.ceil(reach / 2.2), 6), 128))
    x = np.linspace(0, 8, T + 1); S = np.stack([np.interp(x, np.arange(9), R[:, c]) for c in range(8)], 1); L1 = _half(inner); L2 = _half(L1); L3 = _half(L2); out = np.empty((h, w, 3), np.float32)
    _nest(out, inner, L1, L2, L3, outer, S, k + 1); return out


FLAT, WIDE = 1.0, 5.0                                   # how much of the change in brightness of large areas the eye gets used to, and over how many frames


@functools.lru_cache(maxsize=None)
def _small(src, k, shape):
    """Rewind frame k very small, and its brightness over large areas."""
    from scipy.ndimage import gaussian_filter
    w = 240; x = _mix(src, k, (w, round(w * shape))); l = x @ np.array([.2126, .7152, .0722], np.float32); l = np.minimum(l, np.quantile(l, .985) + 1e-4)
    return x, gaussian_filter(l, w * .022, mode="nearest") + .03 * float(l.mean()) + 1e-5


def _calm(src, k, size):
    """The eye gets used to light and dark, place by place: worlds fly past five times a second, and large areas must not flash with them. -> gain for every pixel of the small picture"""
    shape = size[1] / size[0]; a = b = 0
    for n in range(max(0, k - 7), min(int(K_EXT) - 1, k + 7) + 1):
        q = math.exp(-((n - k) / WIDE) ** 2 / 2); l = np.log(_small(src, n, shape)[1]); a = a + q * (l - l.mean()); b += q
    l = np.log(_small(src, k, shape)[1]); return np.exp(np.clip((a / b - (l - l.mean())) * FLAT * (1 - _smooth(world(k) - (len(WORLDS) - 1.6))), -1.6, 1.6)).astype(np.float32)


def _spread(g, size):
    w, h = size; hh, ww = g.shape; yy = np.clip((np.arange(h) + .5) * hh / h - .5, 0, hh - 1.001); xx = np.clip((np.arange(w) + .5) * ww / w - .5, 0, ww - 1.001); iy, ix = yy.astype(int), xx.astype(int)
    fy, fx = (yy - iy).astype(np.float32)[:, None], (xx - ix).astype(np.float32)[None]
    return ((g[iy][:, ix] * (1 - fx) + g[iy][:, ix + 1] * fx) * (1 - fy) + (g[iy + 1][:, ix] * (1 - fx) + g[iy + 1][:, ix + 1] * fx) * fy)[..., None]


def _aim(k):
    """Brightness the frame should have: from one world's own to the next, and at the end the evening's."""
    u = world(k); return .91 * float(np.interp(u, range(len(WORLDS)), [w[4] for w in WORLDS]))        # .91, 1.0 and 5.0: measured, 1.5 flashes in the worst second; brighter or less even it is more than 3


_EVEN = {}


def even(src, k, size):
    """Stops that keep the light even while worlds fly past, measured on a small picture."""
    if k not in _EVEN:
        x = _small(src, k, size[1] / size[0])[0] * _calm(src, k, size)[..., None]; lo, hi = -6.0, 2.0; want = _aim(k)
        for _ in range(12):
            e = (lo + hi) / 2; m = float(look.grade(x * 2 ** e, GRADE, 0).mean()); lo, hi = (e, hi) if m < want else (lo, e)
        _EVEN[k] = (lo + hi) / 2
    return _EVEN[k]


def picture(src, k, size):
    """Rewind frame k (0 .. N-1), graded."""
    if k >= LAND:
        p = rise(k); g = src.meta["exterior"].get("grade", {}); g = g(int(round(p))) if callable(g) else g
        return look.grade(_sky(src, k, size), {**g, "exposure": 0.0, "wb": (1, 1, 1), "grain": 0.0}, 0)
    out = _mix(src, k, size) * _spread(_calm(src, k, size), size); u = world(k); last = _smooth(u - (len(WORLDS) - 1))   # the evening keeps its own light
    push = 7.0 * max(0.0, 1 - k / 7.0) ** 1.5                                         # out of the white, like an eye getting used to it
    return look.grade(out, {**GRADE, "exposure": push + even(src, k, size) * (1 - last), "vignette": GRADE["vignette"] * (1 - min(1.0, push / 3))}, 0)
