"""The soundtrack, synthesised from scratch and locked to the picture.

  .venv/bin/python -m post.sound [--out work/sound.wav] [--only sky,loft]

One note, D, runs through the whole film, and one chord never stops: a root and its fifth that sink for ever and never get lower (a Shepard tone). From the sky
to the core of the atom it falls five octaves and rests on the note of every place it passes; on the way back it waits on D. Among other sounds it is broad, like
a choir far away, alone it is narrow, like a singing bowl. That is thread().
  sky      D       the wind finds D4 A4 E5, the building hums D              open
  loft     D       fans with seven blades at 1258 rpm: D3
  clean    G       G D A E in the air, every motor tuned to it; yellow light adds B flat and F      away from home
  source   A       time slows down: a line in fifths falls from A7 to A1, the last five notes are single flashes; one droplet      the question
  pulse    B flat  instead of the D that was promised, and voices            first peak
  wafer    G       a bow for the first stroke, then one bar of glass per stroke, G minor
  wiring   A       one chord, A7 with B flat, a note per metal level up to C sharp       the question again
  device   A       rows of atoms going past the lens, counted: 400 a second at first, then single ones; when they turn into light they ring as glass
  crystal  D       D major in whole-number overtones, more with every wave of electrons and every shell of the last atom, up to the white    the answer, and the loudest moment
Then the only silence of the film, and the way home: every world once more, backwards, and the open air. Levels are written in LUFS, measured on each sound alone; ride() leads the whole along one curve, arc().
The film is a ring: whatever runs over its end goes on at its beginning.
"""
import argparse, ast, glob, os, re, sys, wave
from pathlib import Path
import numpy as np
from scipy.fft import irfft, rfft
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from post.timeline import CUT, FPS                                            # noqa: E402

SR = 48000
GOAL, CEILING = -16.0, -1.9                                                   # loudness of the finished film in LUFS, highest true peak in dB
LEN = {s: b for s, a, b, _ in CUT}                                            # last frame of each shot
START, FWD = {}, 0                                                            # FWD: frames of the fall
for _s, _a, _b, _m in CUT:
    START[_s] = FWD - _a; FWD += _b - _a + 1 - _m


def way_back():
    """From post/rewind.py: its length, the worlds that go by, the frame from which only the sky is left; and for every rewind frame the world number and the place on the way up (frame of the exterior)."""
    try:
        from post import rewind as R
        n = int(R.N); k = range(n + 1)
        return n, [(float(h[0]), h[1], float(h[2])) for h in R.HEROES], float(R.LAND), np.array([R.world(v) for v in k], float), np.array([R.rise(min(v, n - 1)) for v in k], float)
    except Exception as e:
        print(f"[sound] default cues for rewind: {e!r}")
        w = (("transistor", .81), ("transistor", .39), ("transistor", .12), ("wiring", .89), ("wiring", .58), ("wafer", .57), ("wafer", .28), ("optics", .66), ("source", .945), ("source", .1), ("cleanroom", .46), ("cleanroom", .24), ("plenum", .5))
        n, land = 130, 69; h = [(3 + 5.08 * i, s, 1 + u * (LEN[s] - 1)) for i, (s, u) in enumerate(w)]; k = np.arange(n + 1.); j = np.clip((k - 63.6) / 52, 0, 1)
        return n, h, float(land), np.interp(k, [a for a, _, _ in h] + [land], range(len(w) + 1)), np.where(j < 1, -10 + (LEN["exterior"] + 18) * (1 - j) ** 2.55, np.interp(k, (115.6, 120, n - 1), (-10, -8.6, 0)))


BACK, HEROES, LAND, WORLD, UP = way_back(); UP[-1] = 1                        # the last frame of the rewind is followed by frame 1
N = int(round((FWD + BACK) / FPS * SR))
END, TOT = FWD / FPS, N / SR                                                  # end of the fall, end of the film


def at(shot, frame):
    """Film time in seconds of a frame inside a shot (number or array)."""
    return (START[shot] + np.asarray(frame, float)) / FPS if np.ndim(frame) else (START[shot] + float(frame)) / FPS


# ------------------------------------------------------------------ what the picture does
OLD = dict(exterior=240, plenum=90, cleanroom=270, source=240, optics=156, wafer=132, wiring=168, transistor=280)            # the lengths these frames were written for
CUES = dict(                                                                  # only used where a shot plan cannot be read. Tables are (frames, values); events are (frame, ...)
    exterior=dict(                                                            # speed m/s and height over the roof m; the fall begins; the lens goes through the rim of the hatch
        sky=((-36, 50.5, 61.5, 79, 89.5, 101, 112.5, 173, 202, 211.5, 216.5, 223.5, 227.5, 232, 240), (16, 18, 49, 124, 157, 182, 190, 130, 127, 131, 110, 47, 23, 11, 11), (245, 242, 241, 235, 228, 217, 204, 128, 86, 57, 34, 11, 6, 3, 0)), tip=51, rim=237),
    plenum=dict(                                                              # where the lens is, m (height over the ceiling last); lower end of the shaft; steel that goes by; the fan wheel; its filter
        loft=((1, 7, 11, 18, 21, 24.2, 27.5, 31.8, 39.5, 49.8, 62.5, 67.2, 75.5, 90), (-1.15, -1.14, -1.09, -0.87, -0.73, -0.57, -0.44, -0.32, -0.17, -0.05, 0, 0, 0, 0), (-21.6, -21.58, -20.95, -17.35, -15.69, -14.11, -12.76, -11.29, -9, -6.01, -2.28, -1.13, -0.13, 0.11), (17.95, 15, 12.6, 7.18, 5.1, 3.41, 2.44, 1.95, 1.77, 1.77, 2.1, 2.01, 1.35, 0.22)), deck=8, beams=(9.5, 16.1, 18.8, 20.8), wheel=88.6, filter=90),
    cleanroom=dict(                                                           # vehicles that pass (frame, side -1..1, metres, relative m/s); m/s of the one we follow and of its hoist; yellow light; pod lands; port lamps; through the window of the machine
        vehicles=((8, -0.64, 1.09, 7.6), (10, 0.89, 0.79, 6.4), (16, 0.81, 1.6, 6.4), (38, 1, 1.3, 7.1), (64, -0.31, 2.31, 9.2), (92, 0.63, 1.45, 11.5), (94, -0.35, 2.58, 11.5), (110, -0.39, 2.65, 10.4), (112, 0.56, 1.31, 9.9), (147, -0.52, 2.65, 5.9)),
        carrier=((0, 98, 103, 132, 137, 270), (5.2, 5.14, 4.64, 0.43, 0, 0)), hoist=((0, 134, 138, 147, 159, 191, 195, 205, 214, 270), (0, 0, 0.26, 1.16, 1.24, 1.22, 1.03, 0.2, 0, 0)), amber=115.9, hoist1=213, lamps=215, skin=247.4),
    source=dict(                                                              # droplets counted by the clock; five that burn one by one; one hangs still; first hit; main pulse; its light reaches the lens
        clock=((56, 58.9, 61.4, 64.1, 67.1, 70.3, 73.9, 78.1, 83), (-21.49, -15.84, -11.93, -8.51, -5.7, -3.6, -1.97, -0.79, 0)), pulses=(83, 92, 102, 114, 128), hero=142, prepulse=184, mainpulse=218, front=229.2),
    optics=dict(                                                              # rows of facets that have gone by, and how near they are (0..1); mirrors when they stand largest in the picture (frame, side, share of it); what goes by close (frame, side, millimetres)
        facets=((1, 11.5, 20, 25, 28.5, 39, 44.5, 46.5, 59.5, 63.5, 69.5, 76), (0.3, 7, 17.9, 21.3, 30.2, 68.8, 85.7, 88.3, 93.4, 97.3, 107.5, 122.6), (0.67, 0.6, 0.5, 0.42, 0.41, 0.48, 0.54, 0.59, 0.95, 0.98, 0.52, 0)), mirrors=((1, 0, 0.66), (70, 0.11, 0.11), (87, -0.12, 0.14), (87, 0.01, 0.23), (88, -0.15, 0.15), (88.5, -0.26, 0.16), (124.5, -0.08, 0.23), (129, -0.31, 0.09), (133.5, 0.64, 0.28)), passes=((91.5, 0.06, 433), (93, 0.7, 78), (136.5, -0.12, 396), (139, -0.27, 77), (140, -0.21, 513), (141.5, 0.16, 83), (145, -0.1, 266))),
    wafer=dict(open=1, sweeps=(8.4, 15.6, 22.8, 30, 37.2, 44.4), lit=4.9),                 # the first stroke is under way from here; light on; frames it stays on
    wiring=dict(                                                              # metal levels M15 to M1; between the last lines; signals (frame, side, strength)
        levels=(31.4, 42.4, 82.3, 87.2, 92, 97, 102, 107.3, 112.9, 119, 124.7, 129.7, 135.3, 141, 147), slip=157, nets=((44.5, -0.22, 0.8), (60, -0.07, 1), (71.6, 0.25, 0.9), (82.7, -0.12, 0.9), (91.2, 0.33, 0.8), (101.9, 0.25, 0.8), (111.8, 0.13, 0.7), (121.9, 0.02, 0.6))),
    transistor=dict(                                                          # first warm light on the sheets; rows of atoms that have gone by; from here to there they turn into light; into the crystal; waves of electrons (frame, side, strength); the last atom; its cold shell opens into gold; nothing but light
        sheets=7, rows=((1, 7, 13, 19, 24, 29, 34, 39, 45, 95, 114, 140, 280), (0, 96, 180.4, 253.2, 304.6, 346.1, 376.2, 395.7, 408.8, 466, 477.8, 482.3, 482.3)),
        glow=(94, 124), enter=126.8, waves=((104, 0, 1), (139, 0.7, 1), (157, -0.8, 1), (194, 0, 1), (219.5, 0, 1), (248, 0, 1)), atom=172, opens=229, white=271),
)
METAL = (3.946, 2.466, 1.376, 1.237, 1.1005, .9655, .8315, .6925, .55725, .4315, .33525, .26, .186, .1205, .068)              # middle of the metal levels M15 to M1 above the silicon, um


def stretch(shot, name, v):
    """A cue written for an older length of its shot, moved to where it belongs now."""
    g = lambda f: 1 + (np.asarray(f, float) - 1) * (LEN[shot] - 1) / (OLD[shot] - 1)
    if name in ("lit", "open", "sheets"): return v
    if np.isscalar(v): return float(g(v))
    if name in ("sky", "loft", "carrier", "hoist", "clock", "facets", "rows"): return (tuple(g(v[0])), *v[1:])
    return [(float(g(e[0])), *e[1:]) if isinstance(e, tuple) else float(g(e)) for e in v]


def picture():
    """The cues as the shot plans have them now. A plan that cannot be read keeps its defaults."""
    text = lambda name: (ROOT / f"shots/{name}.py").read_text()

    def exterior():
        from shots import exterior_plan as P
        e = LEN["exterior"]; f = np.arange(-36, e + .1, .5); mv = P.Move(); x = np.array([mv(k)["loc"] for k in f]); v = np.linalg.norm(np.gradient(x, f, axis=0), axis=1) * FPS
        rim = np.nonzero((x[:, 2] < getattr(P, "RIM", P.ROOF + .5)) & (f > e / 2))[0]
        return dict(sky=(f, v, np.maximum(x[:, 2] - P.ROOF, .4)), tip=float(f[(f > 1) & (v > 1.15 * np.interp(1, f, v))][0]), rim=float(f[rim[0]]) if len(rim) else e - 1.)

    def plenum():
        from shots import plenum_move as P
        f = np.arange(1, LEN["plenum"] + .1, .25); x = np.array([P.cam(k)["loc"] for k in f]); z = x[:, 2]; hit = lambda h: float(np.interp(-h, -z, f))
        return dict(loft=(f, *x.T), deck=hit(getattr(P, "Z_DECK", 14.5)), beams=[hit(h) for h in (P.Z_TOPCH, P.Z_BOT, P.Z_WALK, P.Z_SEC)], wheel=hit(getattr(P, "Z_WHEEL", .24)), filter=hit(P.Z_FILTER))

    def cleanroom():
        from shots import cleanroom_plan as P
        f = np.arange(0, LEN["cleanroom"] + 1); d = lambda fn: np.array([fn(k + .5) - fn(k - .5) for k in f]) * FPS; v, w = d(P.hero_y), d(P.hero_drop)
        cam = [P.camera(k) for k in f]; x = np.array([c["loc"] for c in cam]); right = np.array([P.basis(c)[0] for c in cam])
        c = dict(carrier=(f, np.where(v < .03, 0, v)), hoist=(f, np.where(w < .03, 0, w)), amber=float(np.interp(P.Y_LITHO, x[:, 1], f)),
                 hoist1=P.LOWER_F[1], lamps=P.LED_F, skin=float(np.interp(P.SEAM_X, x[200:, 0], f[200:])))
        cache = sorted(glob.glob(str(ROOT / "work/assets/cleanroom/traffic_*.npz")), key=os.path.getmtime)
        if not cache:
            return c
        z = np.load(cache[-1]); pos, hero = z["pos"][:len(x), :, :3], int(z["hero"]); out = []
        for j in set(range(pos.shape[1])) - {hero}:
            e = pos[:, j] - [0, 0, .45] - x[:len(pos)]; r = np.linalg.norm(e, axis=1); rel = np.linalg.norm(np.gradient(e, axis=0), axis=1) * FPS; m = r[1:-1]
            for k in np.nonzero((m < 2.8) & (m <= r[:-2]) & (m < r[2:]) & (rel[1:-1] > 2))[0] + 1:                           # the moment it is closest
                out.append((int(k), float(e[k] @ right[k] / r[k]), float(r[k]), float(rel[k])))
        return c | (dict(vehicles=sorted(out)) if out else {})

    def source():
        from shots import source_time as P
        f = np.arange(56, P.PULSE[0] + .01, .05); g = np.arange(P.F_MAIN + 1, LEN["source"], .25); r = np.array([P.shell_radius(k) / P.dist(k) for k in g])
        return dict(pulses=P.PULSE, prepulse=P.F_PRE, mainpulse=P.F_MAIN, hero=P.PULSE[-1] + 14, clock=(f, np.array([P.phase(k) for k in f])), front=float(g[np.argmax(r > 1)]) if (r > 1).any() else LEN["source"] - 5.)

    def optics():
        from shots import optics_plan as P
        path = P.camera_path(); f = np.arange(1, LEN["optics"] + 1, .5); x = np.array([path(k)[0] for k in f]); M = np.array([path(k)[1].as_matrix() for k in f]); right, look, seen, near = M[:, :, 0], -M[:, :, 2], [], []
        for k in ("FF", "PF", "RET", "M1", "M2", "M3", "M4", "M5", "M6"):
            b = P.basis(P.normal(k) if k != "RET" else (0, 0, -1.)); q = (x - P.P[k]) @ b; h = np.array([*P.HALF[k], 0]); d = P.P[k] - x; far = np.linalg.norm(d, axis=1); d = d / far[:, None]
            size = max(P.HALF[k]) / np.maximum(far, max(P.HALF[k])) * np.clip(((d * look).sum(1) - .8) / .12, 0, 1); i = int(size.argmax())                                         # when it stands largest in the picture
            if size[i] > .08: seen.append((float(f[i]), float(np.clip(2 * d[i] @ right[i], -1, 1)), float(size[i])))
            e = (np.clip(q, -h, h) - q) @ b.T; r = np.linalg.norm(e, axis=1); i = int(r.argmin())
            if r[i] < 550 and 1 < i < len(f) - 3 and np.ptp(r[max(0, i - 24):i + 24]) > 60: near.append((float(f[i]), float(e[i] @ right[i] / r[i]), float(r[i])))                   # when it goes by, if it comes close
            if k == "FF":                                                     # its rows run through the picture as long as we fly over the dish and look at it
                on = np.clip(1.3 - r / 400, 0, 1) * (q[:, 2] > 0) * np.clip(4 * (e * look).sum(1) / r, 0, 1); a = int(np.argmax(on > 0)); z = np.nonzero(on[a:] == 0)[0]; z = a + int(z[0]) if len(z) else len(f) - 1
                facets = (f[a:z + 1], np.cumsum(np.abs(np.gradient(q[a:z + 1, 0]))) / P.FAC_PITCH, on[a:z + 1])
        return dict(mirrors=sorted(seen), passes=sorted(near), facets=facets)

    def wafer():
        from shots import wafer_time as P
        return dict(open=1. if hasattr(P, "SLOW") else float(P.T_START), sweeps=[P.T_START + k * P.PERIOD for k in range(P.SWEEPS)], lit=P.T_EXPO)

    def wiring():
        s = text("wiring"); K = ast.literal_eval("{" + re.search(r"^KEYS = \{[^\n]*\n(.*?)\}\n", s, re.M | re.S).group(1) + "}"); k = sorted(K)
        path = CubicSpline(k, [[*K[i][:2], np.log(K[i][2]), *K[i][3:]] for i in k], bc_type="natural"); f = np.arange(1, LEN["wiring"], .05); z = np.exp(path(f)[:, 2])
        nets = ast.literal_eval("[" + re.search(r"^CUES = \[(.*?)\]\n", s, re.M | re.S).group(1) + "]"); hit = lambda h: float(np.interp(-h, -z, f))

        def side(a, n, x, y):                                                 # where in the picture the net at x, y on level n glows: -1 left .. 1 right
            c = path(a + 9); p, w = np.radians(c[3:5]); d = np.array([x - c[0], y - c[1], METAL[min(15 - n, 14)] - np.exp(c[2])]); ahead = d @ (np.cos(p) * np.cos(w), np.cos(p) * np.sin(w), -np.sin(p))
            return float(np.clip((d[0] * np.sin(w) - d[1] * np.cos(w)) / max(ahead, .05) * c[6] / 18, -1, 1))

        return dict(levels=[hit(h) for h in METAL], slip=hit(.021), nets=[(a + 4.5, side(a, n, x, y), w) for a, n, x, y, w in nets])      # half lit 4.5 frames after it starts to glow

    def transistor():
        from shots import transistor_light as m
        f = np.arange(1., LEN["transistor"] + 1); x = np.array([m.xcam(k) for k in f]); side = getattr(m, "SIDE", {}); side = side if isinstance(side, dict) else {}
        waves = [(float(w[0]), float(np.clip(side.get(w[0], (0,))[0] / .5, -1, 1)), 1.) for w in m.WAVES]
        more = {}
        if hasattr(m, "shells") and hasattr(m, "dist"):                       # after the waves the lens falls through the shells of the last atom: each is one more
            g = np.arange(waves[-1][0] + 8, m.WHITE - 4, .5); s = np.array([float(m.shells(np.log(m.dist(k)))) for k in g]); top = [i for i in range(1, len(g) - 1) if s[i] > s[i - 1] and s[i] >= s[i + 1]]; waves += [(float(g[i]), 0., 1.) for i in top]
            through = [float(g[i]) for i in range(top[0], len(g)) if s[i] < .25 * s[top[0]]] if top else []
            if through: more["opens"] = through[0]                            # the cold shell lies behind us and the gold inside it opens
        return more | dict(glow=(float(getattr(m, "FIRST", m.T_IN - 26)), float(getattr(m, "SOLID", m.T_IN + 4))), enter=float(m.T_IN), white=float(m.WHITE), atom=float(m.ATOM_F), waves=waves, rows=(f, (x - x[0]) / getattr(m, "AP", .384)))

    c = {k: stretch(s, k, v) for s, d in CUES.items() for k, v in d.items()}
    for read in (exterior, plenum, cleanroom, source, optics, wafer, wiring, transistor):
        try:
            c.update(read())
        except Exception as e:
            print(f"[sound] default cues for {read.__name__}: {e!r}")
    return c


def rows(v, *rest):
    """Cue lists may also be plain frames; what is missing is filled in."""
    return [tuple(np.atleast_1d(x).tolist()) + rest[np.size(x) - 1:] for x in v]


# ------------------------------------------------------------------ tools
BANDS = [(30, 70), (70, 150), (150, 320), (320, 680), (680, 1400), (1400, 2900), (2900, 6000), (6000, 11000), (11000, 17000)]


def db(x):
    return 10 ** (np.asarray(x) / 20)


def hz(note):
    n = {"C": 0, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}
    return 440.0 * 2 ** ((n[note[:-1]] + 12 * (int(note[-1]) + 1) - 69) / 12)


def env(t, *pts):
    """Smooth curve through (time, value) pairs, at the times t."""
    a, v = np.array(pts, float).T
    x = np.interp(t, a, np.arange(len(a))); i = np.clip(x.astype(int), 0, len(v) - 2); f = x - i; f = f * f * (3 - 2 * f)
    return v[i] * (1 - f) + v[i + 1] * f


def fall(t, a=1.0, b=0.0):
    """Goes down like something that dies away: 1 at t = b, a = seconds to 37 %."""
    return np.exp(-np.maximum(0, t - b) / a)


def ramp(t, a, b):
    """0 before a, 1 after b, or the other way round when b < a."""
    return np.clip((t - a) / (b - a), 0, 1)


def by(y, e):
    """Sound times envelope, for one ear or two."""
    return y * (e if y.ndim == 1 else e[:, None])


def edge(n, a=.004, b=.02):
    """Fades the first a and the last b seconds, so nothing clicks."""
    i = np.arange(n) / SR
    return np.minimum(1, i / a) * np.minimum(1, (n - 1) / SR / b - i / b).clip(0)


def span(a, b):
    """Film times of all samples between a and b."""
    return a + np.arange(int(round((b - a) * SR))) / SR


def bp(x, lo, hi, order=2):
    """Band pass; one side may stay open."""
    if lo and hi:
        s = butter(order, [lo, min(hi, SR * .49)], "band", fs=SR, output="sos")
    else:
        s = butter(order, lo or hi, "high" if lo else "low", fs=SR, output="sos")
    return sosfilt(s, x, axis=0).astype(np.float32)


def stereo(x, p=0.0):
    """One ear to two, or two ears shifted; p = -1 left .. 1 right (number or curve)."""
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return ((x[:, None] if x.ndim == 1 else x) * np.stack([np.cos(a), np.sin(a)], -1) * 2 ** .5).astype(np.float32)


def hiss(n, seed, shared=0.0):
    """White noise for two ears; `shared` = correlation between them."""
    r = np.random.default_rng(seed); y = r.standard_normal((n, 2), np.float32)
    return y if not shared else np.sqrt(1 - shared) * y + np.sqrt(shared) * r.standard_normal((n, 1), np.float32)


def rough(n, seed, lo, hi, order=1):
    """The same for one ear, in a band."""
    return bp(hiss(n, seed)[:, 0], lo, hi, order)


def slow(n, lo, hi, seed):
    """Random curve with energy between lo and hi Hz, unit variance."""
    k = 240; m = n // k + 8; x = np.random.default_rng(seed).standard_normal(m + 800)
    y = sosfilt(butter(2, [lo, hi], "band", fs=SR / k, output="sos"), x); y /= y[200:].std()
    return np.interp(np.arange(n) / k, np.arange(m), y[800:])


def ear(y):
    """What the ear makes of it (K weighting, BS.1770, 48 kHz)."""
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], stereo(y), axis=0)
    return lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y, axis=0)


def loud(y):
    """Loudness of the loudest 0.4 s in LUFS."""
    w = int(.4 * SR); c = np.cumsum(np.r_[0, (ear(y) ** 2).sum(1), np.zeros(max(0, w - len(y)))]); return -.691 + 10 * np.log10((c[w:] - c[:-w]).max() / w + 1e-20)


def meter(y, w=.4, wrap="nearest"):
    """Loudness curve in LUFS, one value per sample, over w seconds around it."""
    return -.691 + 10 * np.log10(np.maximum(uniform_filter1d((ear(y) ** 2).sum(1), int(w * SR), mode=wrap), 1e-12))


def integrated(y):
    """Loudness of a whole film in LUFS, quiet parts left out as the standard says."""
    h = int(.1 * SR); c = np.cumsum(np.r_[0, (ear(y) ** 2).sum(1)])[::h]; p = (c[4:] - c[:-4]) / (4 * h); f = lambda p: -.691 + 10 * np.log10(p.mean()); p = p[p > 10 ** -6.9309]
    return f(p[p > 10 ** ((f(p) - 10 + .691) / 10)])


def even(y):
    """Brought to 0 LUFS."""
    return y * db(-loud(y))


def steady(y, lufs, w=1.0):
    """The same sound led along a loudness curve: its own slow swells are taken out, the quick ones stay."""
    return by(y, db(np.clip(lufs - meter(y, w), -90, 90)))


# ------------------------------------------------------------------ sound sources
def air(n, gains, seed, shared=.1):
    """Noise in nine bands, each with its own gain or gain curve. Below 320 Hz both ears hear much the same."""
    y = np.zeros((n, 2), np.float32)
    for k, ((lo, hi), g) in enumerate(zip(BANDS, gains)):
        if np.any(g):
            x = bp(hiss(n, seed + k, .6 if hi < 400 else shared), lo, hi); y += (x / x.std() * (g[:, None] if np.ndim(g) else g)).astype(np.float32)
    return y


def whistle(f, width, seed, n=None, shared=.4):
    """A note made of air: noise in a band `width` Hz wide around f (numbers or curves). Narrow it sounds like many voices, wide like breath."""
    n = n or len(f); top = float(np.max(width)); k = max(8, int(SR / max(200, 12 * top))); i = (np.arange(n) if np.ndim(width) == 0 else np.cumsum(width / top)) / k; m = int(i[-1]) + 4; q = int(3 * SR / k / top) + 50; j = np.arange(m)
    z = sosfilt(butter(2, min(top / 2, .45 * SR / k), "low", fs=SR / k, output="sos"), np.stack([hiss(m + q, seed + c, shared) for c in (0, 1)], 2), axis=0)[q:]; z /= z.std()
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, n)) / SR; a, b = np.cos(ph), np.sin(ph)
    return np.stack([np.interp(i, j, z[:, c, 0]) * a - np.interp(i, j, z[:, c, 1]) * b for c in (0, 1)], 1).astype(np.float32)


def gale(rise, gust, bend, seed, rumble=1.2, leaves=.06):
    """Wind: wide bands of noise that slide up when a gust comes and down when it goes (bands that stand still are surf), over a rumble that buffets. `rise` = how far the speed has moved everything up, `gust` around 1, curves."""
    n = len(gust); low = bp(hiss(n, seed, .4), 28, 140, 1); y = low / low.std() * np.stack([rumble * np.clip(1 + .5 * slow(n, 1, 10, seed + 50 + c), .1, 3) * gust ** 1.5 for c in (0, 1)], 1)
    for k in range(4):
        f = 200 * 1.45 ** k * rise; y += .84 ** k * by(whistle(f * gust ** bend * np.exp(.05 * slow(n, .4, 3, seed + 10 + k)), .75 * 200 * 1.45 ** (.4 * k) * rise, seed + 20 + k, n, .25), gust ** 1.9 * (1 + .35 * slow(n, .5, 6, seed + 30 + k)).clip(0))
    high = bp(hiss(n, seed + 5, .1), 2500, 9000, 1); return (y + by(high / high.std(), leaves * gust ** 2.5)).astype(np.float32)


STRING, BAR = ((1, 1), (2, .5), (3, .25), (4, .12)), ((1, 1), (4, .25), (10, .05))                                           # overtones and levels of a bowed string, of a bowed metal bar


def glow(f, dur, seed, width=5, overtones=STRING):
    """Something bowed, without a player: a note and its overtones, each a narrow band of air, so it breathes."""
    return sum(a * whistle(f * h, width * h ** .5, seed + int(h), round(dur * SR)) for h, a in overtones)


def body(x, modes, dry=0.0):
    """Fixed resonances of a thing, (Hz, Q, gain), lit up by whatever drives them."""
    y = x * dry
    for f, q, a in modes:
        w = 2 * np.pi * f / SR; r = np.exp(-w / 2 / q)
        y = y + lfilter([(1 - r) * np.sqrt(1 - 2 * r * np.cos(2 * w) + r * r) * a], [1, -2 * r * np.cos(w), r * r], x, axis=0)
    return y


WIRE = ((1, 1, .9), (2.0, .7, .8), (3.01, .5, .6), (4.17, .4, .5), (5.43, .3, .35), (6.79, .2, .25), (9.6, .12, .15))         # overtones of a thick stiff wire
PIN = ((1, 1.2, .06), (3.26, 1, .035), (6.5, .9, .025), (11.9, .6, .014), (19.4, .4, .010), (31, .25, .006), (54.7, .15, .003))
HOUSING = ((340, 9, 1), (910, 10, .9), (2300, 12, .6), (4700, 12, .35))
VESSEL = ((236, 14, 1.0), (527, 18, 1.0), (1210, 24, .9), (2130, 28, .8), (3470, 30, .6), (5200, 30, .4))                 # a steel drum: no two in a simple ratio, or it growls like a throat


def struck(f, modes, dur, hit=0.0, seed=0):
    """Something solid that is struck: modes (ratio, level, decay s), each a close pair so that it lives; `hit` is the noise of the contact."""
    t = span(0, dur); r = np.random.default_rng(seed); y = np.zeros(len(t))
    for q, a, d in modes:
        for s in (-1, 1):
            y += a * .5 * np.sin(2 * np.pi * f * q * (1 + s * r.uniform(.0003, .0011)) * t + r.uniform(0, .5)) * fall(t, d)
    if hit:
        y += hit * bp(r.standard_normal(len(t)), 900, 9000) * 3 * fall(t, .004)
    return (y * edge(len(t), .0008, .05)).astype(np.float32)


def thump(dur, f, drop, tau, decay, drive=2.2):
    """A blow with weight: a low note that starts `drop` Hz higher, bent enough to be heard on small speakers."""
    t = span(0, dur)
    return np.tanh(drive * np.sin(2 * np.pi * np.cumsum(f + drop * fall(t, tau)) / SR) * fall(t, decay))


THROAT = ((700, 90, 1), (1150, 100, .6), (2800, 130, .25), (3500, 160, .16), (4950, 250, .05))                                # resonances of an open "ah": Hz, width, level


def choir(notes, dur, seed, per=5, vibrato=.5, breath=.03):
    """Singers, `per` to every note (Hz or a curve of Hz, level): each slides into the note, finds a vibrato of her own and never quite holds still."""
    t = span(0, dur); n = len(t); r = np.random.default_rng(seed); out = np.zeros((n, 2), np.float32)
    for j, (f0, a) in enumerate(notes):
        y = np.zeros((n, 2), np.float32); m = float(np.mean(f0))
        for v in range(per):
            k = seed + 40 * j + v; on = r.uniform(0, .35); wave_ = 2 * np.pi * np.cumsum(r.uniform(4.8, 6.2) * (1 + .06 * slow(n, .2, 2, k))) / SR
            semi = vibrato * r.uniform(.5, 1.2) * ramp(t, on + .4, on + 1.2) * np.sin(wave_ + r.uniform(0, 6)) + .06 * slow(n, .5, 9, k + 400) + r.normal(0, .06) - fall(t, .07, on)
            d = f0 * 2 ** (semi / 12) / SR; x = (np.cumsum(d) + r.random()) % 1; u = x / d; w = (1 - x) / d
            saw = 2 * x - 1 - np.where(u < 1, 2 * u - u * u - 1, 0) + np.where(w < 1, 2 * w - w * w - 1, 0)                  # without the steps that would alias
            y += stereo(saw * ramp(t, on, on + .5) ** 1.5 * (1 + .18 * slow(n, .3, 5, k + 800)), r.uniform(-.9, .9))
        y += breath * 8 * y.std() * hiss(n, seed + j)
        out += (a * body(y, [(max(c, 1.02 * m) if i == 0 else c, c / w, g) for i, (c, w, g) in enumerate(THROAT)], .01)).astype(np.float32)
    return out


def fly(s, x, y, z=0.0, near=1.0):
    """A source going past the head, metres: x right, y ahead, z up. Each ear hears it late by its own distance, so direction and Doppler come
    by themselves; the ear turned away gets it duller."""
    n = len(s); i = np.arange(n); s = np.asarray(s, np.float32); dull = bp(s, None, 1300, 1); out = []; r0 = np.sqrt(x * x + y * y + z * z).min()
    for e in (-.09, .09):
        r = np.sqrt((x - e) ** 2 + y * y + z * z); k = i - (r - r0) / 343 * SR; lit = np.clip(.5 + .75 * (x - e) * np.sign(e) / r, 0, 1)
        out.append((np.interp(k, i, s, 0, 0) * lit + np.interp(k, i, dull, 0, 0) * (1 - lit) * .8) * near / np.maximum(r, .25))
    return np.stack(out, 1).astype(np.float32)


def comb(x, delay, back):
    """Echo that feeds itself, its delay (s, curve) always longer than 1.4 ms: a gap between walls. Worked out in blocks shorter than the delay."""
    b = 64; D = np.maximum(delay * SR, b + 4); y = np.concatenate([np.zeros((int(D.max()) + 8, 2)), x]); o = len(y) - len(x)
    for i in range(0, len(x), b):
        j = np.arange(i, min(i + b, len(x))); p = o + j - D[j]; k = p.astype(int); f = (p - k)[:, None]
        y[o + j] += back * ((y[k - 1] + 2 * y[k] + y[k + 1]) * (1 - f) + (y[k] + 2 * y[k + 1] + y[k + 2]) * f) / 4
    return y[o:].astype(np.float32)


def drive(v, per, seed, roll=1.0):
    """An electric drive: a tone that follows the speed v (m/s, curve), `per` Hz for each m/s, never quite even, and the hiss of its wheels, all through the housing."""
    n = len(v); ph = 2 * np.pi * np.cumsum(v * per * (1 + .006 * slow(n, .8, 14, seed))) / SR; r = rough(n, seed, 220, 4500)
    s = sum(a * np.sin(k * ph) for k, a in ((1, 1), (2, .5), (3, .25), (6, .08))) * (1 + .25 * slow(n, 2, 20, seed + 1))
    return (body(s + roll * r / r.std() * np.sqrt(v / 4), HOUSING, .35) * ramp(v, 0, 1.2)).astype(np.float32)


def crickets(n, seed, units=26):
    """Field crickets in the evening, a few near and many far: short trains of soft, almost pure pulses, no two in step."""
    r = np.random.default_rng(seed); t = np.arange(n) / SR; y = np.zeros((n, 2), np.float32)
    for u in range(units):
        rate, per, k = r.uniform(26, 34), r.uniform(.38, .75), r.integers(3, 6); x = (t / per + r.random() + .04 * slow(n, .1, .8, seed + u)) % 1 * per * rate
        y += stereo(min(1.6, r.lognormal(-.6, .7)) * (x < k) * np.sin(np.pi * (x % 1)) ** 2 * np.clip(.5 + x / 3, 0, 1) * np.sin(2 * np.pi * r.normal(4500, 330) * t + .6 * np.sin(2 * np.pi * rate * t)), r.uniform(-.95, .95))
    return bp(y, 2500, 7500, 1)


def traffic(n, seed, every=2.9):
    """A boulevard far below: one car after another, tyres that get brighter as they come and an engine under them, from side to side."""
    r = np.random.default_rng(seed); t = np.arange(n) / SR; y = np.zeros((n, 2), np.float32)
    for k, c in enumerate(np.arange(-1, n / SR + 1, every)):
        c += r.uniform(-.4, .4) * every; w = r.uniform(.4, .95); i = np.abs(t - c) < 6 * w; q = t[i] - c
        if len(q) > SR // 10:
            near = 1 / (1 + (q / w) ** 2) ** 1.2; d = 1 - .035 * q / np.hypot(q, w); f = r.uniform(580, 900); e = bp(np.exp(3 * (np.cos(2 * np.pi * np.cumsum(r.uniform(38, 75) * d) / SR) - 1)), 60, 700, 1); p = (-1) ** k * np.tanh(q / w)
            y[i] += by(whistle(f * d * (.75 + .5 * near), 1.4 * f, seed + 9 * k, len(q), .85) + .4 * stereo(e / e.std()), r.lognormal(0, .4) * near * np.cos(q / (12 * w) * np.pi)) * np.stack([1 - .6 * p, 1 + .6 * p], 1)
    bed = air(n, (.3, .8, 1, .8, .5, .2, .05), seed + 900, .4); return y / y.std() + .16 * bed / bed.std()


def fans(t, f, units, spread, seed):
    """A field of fans that never quite agree: blade tone f with its overtones, every unit a little off, each somewhere else."""
    n = len(t); r = np.random.default_rng(seed); y = np.zeros((n, 2), np.float32)
    for u in range(units):
        ph = 2 * np.pi * f * (1 + r.normal(0, spread)) * (t - t[0]) + 1.2 * slow(n, .3, 4, seed + u)
        y += stereo(sum(a * np.sin(k * ph + r.uniform(0, 6)) for k, a in ((1, 1), (2, .45), (3, .25), (4, .14), (6, .07))) / r.uniform(1.5, 6), r.uniform(-.9, .9))
    return y / y.std()


def vent(n, f, seed, tone=.3, mid=760, slope=5.0):
    """A bank of fans at work: air pushed through sheet metal, and in it the note of the blades, blurred because no two run alike."""
    y = air(n, [db(-slope * abs(np.log2(np.sqrt(lo * hi) / mid))) for lo, hi in BANDS], seed, .3); y /= y.std(); y += tone * sum(k ** -.8 * whistle(f * k, 6 * k ** .7, seed + 40 + k, n, .4) for k in (1, 2, 3, 4, 6))
    return y + 1.2 * body(y, ((340, 5, 1), (910, 6, .9), (2300, 8, .6)))


def counted(turn, seed, decay, modes, spread=.8, dry=.25, hi=9000):
    """A small dry tick for every whole number the curve `turn` passes. One by one they are single things, twenty a second a purr, hundreds a note. No two are alike."""
    i = np.floor(turn).astype(int); i -= i[0]; age = (turn % 1) / np.maximum(np.gradient(turn) * SR, 1e-3); r = np.random.default_rng(seed); m = i[-1] + 2
    y = rough(len(turn), seed, 600, hi) * r.lognormal(0, .5, m)[i] * np.exp(-age / decay) * np.minimum(1, age / .0004); return body(stereo(y, r.uniform(-spread, spread, m)[i]), modes, dry)


def strand(fall, centre, width, seed, breadth=2.4, fifth=.55):
    """A chord of root and fifth in every octave, `fall` semitones away from D. Voices leave at the bottom and come back at the top while nobody hears them, so it sinks and never gets lower.
    `centre` = octaves above D1 where it is loudest, `width` = how many octaves around it sound; `breadth` of a voice in Hz (number or curve): narrow it is a singing bowl, wide a choir far away; wider still it is wind."""
    y = np.zeros((len(fall), 2), np.float32)
    for j, (shift, a) in enumerate(((0, 1.0), (7, fifth))):
        for k in range(6):
            x = ((fall + shift) / 12 + k) % 6; f = hz("D1") * 2 ** x
            y += (a * whistle(f, breadth * 2 ** (k % 3 / 3), seed + 20 * j + k) * (np.exp(-.5 * ((x - centre) / width) ** 2) * np.sin(np.pi * x / 6).clip(0) ** .7)[:, None]).astype(np.float32)
    return y


def pulse(size, seed):
    """A droplet turns to light. The larger, the deeper and longer: from a tick to a heartbeat."""
    t = span(0, .3 + .9 * size); a = np.minimum(1, t / (.005 * size ** .5)); a = a * a * (3 - 2 * a); f = np.clip(55 / size, 55, 4000)
    s = np.tanh(1.7 * np.sin(2 * np.pi * (f * t + f * .025 * size * (1 - fall(t, .035 * size)))) * fall(t, .11 * size ** .8))
    puff = bp(hiss(len(t), seed, .4), 70, 1100 / size ** .7, 1)
    return by((s * a)[:, None] + by(puff / puff.std(), 1.1 * a * fall(t, .05 * size ** .8)), edge(len(t), .0005, .15)).astype(np.float32)


# ------------------------------------------------------------------ the mix
ROOMS = dict(                                                                 # seconds to -60 dB, share of that at the top, highest Hz; first echoes (s, side, level)
    deck=dict(rt=1.9, dark=.35, bright=7000, seed=11, taps=((.017, -.6, .25), (.031, .7, .2), (.052, -.3, .15))),             # loft between roof and ceiling
    aisle=dict(rt=2.0, dark=.4, bright=9000, seed=21, build=.02, taps=[(.0233 * k, (-1) ** k * .8, .5 * .66 ** k) for k in range(1, 8)]),    # tool fronts 8 m apart
    vessel=dict(rt=1.6, dark=.25, bright=3500, seed=31),                      # steel drum
    hall=dict(rt=7.5, dark=.3, bright=9000, seed=41, build=.06, pre=.02),     # what the main pulse opens
    scanner=dict(rt=.6, dark=.4, bright=7000, seed=51),
    crystal=dict(rt=8.5, dark=.5, bright=12000, seed=61, build=.09))


def space(rt, dark, bright, seed, build=.012, pre=0.0, taps=()):
    """Impulse response of a room: noise that dies faster the higher it is, bass alike in both ears. As loud as what goes in."""
    t = span(0, rt * 1.05); n = len(t); y = np.zeros((n, 2))
    for k, (lo, hi) in enumerate(BANDS):
        if k and lo < bright:
            hi = min(hi, bright); x = by(bp(hiss(n, seed + k, 1 if hi < 200 else .2), lo, hi), np.minimum(1, t / build) ** .7 * np.exp(-6.9 * t / (rt * dark ** (k / 7))))
            y += x * np.sqrt((hi - lo) / (SR / 2) / (x ** 2).sum(0).mean()) * (.6 if hi < 200 else .96 ** k)
    y = np.concatenate([np.zeros((int(pre * SR), 2)), y])
    for d, p, g in taps:
        y[int(d * SR)] += stereo(np.array([g]), p)[0]
    return y.astype(np.float32)


class Ring:
    """Dry sound and one send per room. What runs over the end of the film goes on at its beginning."""
    def __init__(self, dry=None):
        self.bus = {k: np.zeros((N, 2), np.float32) for k in ROOMS} if dry is None else {}; self.bus["dry"] = np.zeros((N, 2), np.float32) if dry is None else dry

    def put(self, y, t, lufs=None, dry=1.0, **rooms):
        """Add a sound at film time t so that its loudest 0.4 s lie at `lufs` (None: as loud as it is); room=share sends that share of it to a room."""
        y = stereo(y) if lufs is None else even(stereo(y)) * db(lufs); i = int(round(t * SR)) % N; k = min(len(y), N - i)
        for b, g in {"dry": dry, **rooms}.items():
            if b in self.bus:
                self.bus[b][i:i + k] += (y[:k] * g).astype(np.float32); self.bus[b][:len(y) - k] += (y[k:] * g).astype(np.float32)

    def mix(self, doors):
        """Everything together. `doors` = (opens, begins to shut, seconds it takes) for every room in film time: we leave a room with its echo, softly but soon."""
        out = self.bus["dry"]; t = np.arange(N) / SR
        for k, room in ROOMS.items():
            x = self.bus[k]
            if x.any():
                ir = space(**room); a, b, c = doors[k]; e = ramp(t, a, a + .01) * np.cos(np.pi / 2 * ramp(t, b, b + c)) ** 2
                out += by(np.stack([irfft(rfft(x[:, c]) * rfft(ir[:, c], N), N) for c in (0, 1)], 1), e.astype(np.float32))
        return out


def limiter(x, ceiling, look=.004, release=.09):
    """Turns down 4 ms before a peak (measured between the samples too), so strokes stay sharp and nothing is bent."""
    pk = np.maximum(*(np.abs(resample_poly(x[:, c].astype(np.float32), 4, 1)).reshape(-1, 4).max(1) for c in (0, 1))); need = np.minimum(1, ceiling / np.maximum(pk, 1e-9)); k = int(look * SR)
    g = -maximum_filter1d(-need, 2 * k + 1, mode="wrap"); a = np.exp(-1 / (release * SR)); g = np.minimum(g, 1 - lfilter([1 - a], [1, -a], 1 - g))
    return x * uniform_filter1d(g, k, mode="wrap")[:, None]


def ride(x, curve, walls, reach=7.0, hand=.55):
    """The hand on the fader: leads the finished mix along the loudness curve, slowly (`hand` s), at most `reach` dB up or down. It lets go at the walls (the main pulse, the white, the way back), so that a blow keeps its force;
    over the end of the film it goes on into the beginning."""
    k = SR // 100; p = (ear(x) ** 2).sum(1); p = p[:len(p) // k * k].reshape(-1, k).mean(1); n = len(p); t = (np.arange(n) + .5) / 100; want = np.interp(t, *np.array(curve, float).T); gain = np.zeros(n); walls = [int(w * 100) for w in sorted(walls)]
    soft = lambda v, m, s: gaussian_filter1d(v * m, s * 100, mode="nearest") / np.maximum(gaussian_filter1d(m * 1.0, s * 100, mode="nearest"), 1e-6)
    for a, b in zip(walls, [*walls[1:], walls[0] + n]):
        i = np.arange(a, b) % n; now = -.691 + 10 * np.log10(soft(p[i], np.ones(len(i)), .16) + 1e-9); gain[i] = soft(np.clip(want[i] - now, -reach, reach), now > -58, hand)
    return by(x, db(np.interp((np.arange(len(x)) + .5) / SR, np.r_[t[0] - .01, t, t[-1] + .01], np.r_[gain[-1], gain, gain[0]])))


# ------------------------------------------------------------------ the thread
def answer(q):
    """When D major arrives: with the first wave of electrons inside the crystal."""
    c = lambda f: at("transistor", f); return min([c(w[0]) for w in rows(q["waves"], 0, 1) if c(w[0]) > c(q["enter"]) + .25] or [c(q["enter"]) + .6])


def path(q):
    """The long fall in semitones from D, as a function of film time. It rests on the note of every place, leaning a little, and goes down in between: five octaves from the sky to the atom."""
    out, amber, skin, main = at("plenum", q["filter"]), at("cleanroom", q["amber"]), at("cleanroom", q["skin"]), at("source", q["mainpulse"]); s = at("wafer", np.array(q["sweeps"], float)); lv = at("wiring", np.array(q["levels"], float))
    p = [(0, 0), (at("exterior", q["tip"]), -.15), (at("exterior", q["rim"]), -12), (out, -12.15), (out + 1, -19), (amber - .6, -19.2), (amber + 2, -28), (skin - .9, -28.1), (skin + .35, -29), (main - .01, -29.15), (main, -40),
         (s[0] - 1.8, -40.15), (s[0], -43), (s[-1] + q["lit"] / FPS, -43.2), (lv[0], -53), (at("wiring", q["slip"]), -53.1), (answer(q) - 1.3, -53.25), (answer(q), -60), (END + 1, -60.01)]
    t, v = np.array(p).T; f = PchipInterpolator(np.maximum.accumulate(t) + 1e-4 * np.arange(len(t)), v); return lambda t: f(np.clip(t, 0, END))


def gone(q):
    """When the copper has gone and only blue light is left: the small pause before the transistor, never quite silent."""
    return min(at("wiring", q["slip"]) + .42, at("transistor", 1))


def still(q):
    """When the solid atoms stand still around us, just before the first wave of electrons: from here on it only grows."""
    return min(at("transistor", q["enter"]), min(at("transistor", w[0]) for w in rows(q["waves"], 0, 1))) - .15


def hush(q):
    """When the light source holds its breath before the main pulse."""
    return min(at("source", q["prepulse"]) + .82, at("source", q["mainpulse"]) - .35)


def thread(put, q):
    """The fall itself: a chord that sinks through the whole film without end, soft where a place speaks, in front where it does not. It is one piece from the white to the white: on the way back up it waits on D, and only its weight climbs."""
    t = span(-BACK / FPS, END); fallen = path(q)(t); c = lambda s, f: at(s, f); s, lv = c("wafer", np.array(q["sweeps"], float)), c("wiring", np.array(q["levels"], float))
    tip, rim, out, amber, skin = c("exterior", q["tip"]), c("exterior", q["rim"]), c("plenum", q["filter"]), c("cleanroom", q["amber"]), c("cleanroom", q["skin"]); beat, hero, pre, main, front = (c("source", f) for f in (q["pulses"][0], q["hero"], q["prepulse"], q["mainpulse"], q["front"]))
    slip, enter, white, home, low, lit1, blue = c("wiring", q["slip"]), c("transistor", q["enter"]), c("transistor", q["white"]), answer(q), hush(q), c("transistor", q["sheets"]), gone(q); quiet = still(q); lit = s[-1] + q["lit"] / FPS; up = (LAND - BACK) / FPS
    centre = env(t, (t[0], 1.9), (up, 3.7), (0, 3.4), (tip, 3.4), (rim, 2.5), (out, 2.5), (out + 1, 3.3), (amber, 3.6), (skin, 3.3), (main, 2.8), (s[0], 2.9), (lv[0], 2.4), (slip, 2.1), (slip + .5, 1.7), (enter, 2.0), (home, 2.3), (white, 3.4))
    level = env(t, (t[0], -48), (t[0] + .3, -29), (t[0] + 1.5, -25), (up, -23), (up + 1.1, -30), (0, -34), (tip, -32), (tip + 2.2, -24.5), (rim - .5, -22.5), (rim + .5, -26), (out, -28), (out + 1, -28.5), (amber, -30), (skin - 1, -30), (skin + .5, -28), (beat, -30), (hero, -33), (pre, -34), (low, -42), (main - .05, -43),
                (main + .3, -26), (front, -23), (front + 2, -26), (s[0], -27), (lit, -25), (lit + 1.2, -22), (lv[0] - .2, -22), (lv[0] + .5, -25), (blue - .3, -24), (blue, -37), (lit1, -37), (lit1 + .7, -29), (quiet - .8, -25), (quiet, -30), (home + .1, -25), (white - 1.5, -21), (white, -18))
    wide = env(t, (t[0], 26), (up, 34), (-.3, 34), (tip, 30), (amber, 14), (amber + 1.5, 24), (skin, 24), (skin + 1.5, 7), (beat, 4), (hero, 3), (main - .05, 3), (main, 8), (s[0], 7), (lit, 22), (lv[0] - .3, 22), (lv[0] + .5, 8), (slip, 6), (lit1, 3), (home, 3), (white, 6))              # among other sounds a choir far away, alone a singing bowl
    put(steady(strand(fallen, centre, 1.15, 600, wide), level) * (ramp(t, white + .02, white + .008) * ramp(t, t[0], t[0] + .03))[:, None], t[0], None, crystal=.25, hall=.2)


# ------------------------------------------------------------------ the places
def sky(put, q):
    """The evening: wind, a campus far below, the fall, the building coming nearer. One piece from the end of the rewind to the hatch in the roof, so the loop has no seam."""
    rim = at("exterior", q["rim"]); tip = at("exterior", q["tip"]); t = span((FWD + HEROES[-1][0] - 2) / FPS - TOT, rim + .3); n = len(t); i = np.arange(n); f, v, h = q["sky"]
    frame = np.where(t < 0, np.interp((t + TOT) * FPS - FWD, np.arange(BACK + 1), UP), t * FPS - START["exterior"]); rest = (FWD + np.argmin(UP)) / FPS - TOT                   # rest: here the way back up comes to a stand
    v = np.interp(frame, f, v) * np.abs(np.gradient(frame)) * SR / FPS; v = uniform_filter1d(np.minimum(v, 250), int(.3 * SR), mode="nearest").clip(7); h = np.interp(frame, f, h)
    # wind: loudness and pitch ride on the speed (16 m/s -31.5 LUFS, 250 m/s -14); gusts slide it up and down, but not over the joint of the loop; one breath in before the fall
    u = v / 16.5; fast = np.clip(v / 249, 0, 1); gust = np.clip(1 + (.32 - .14 * fast) * slow(n, .1, 1.64, 300) * (1 - .9 * np.exp(-(t / .5) ** 2)), .25, 2.2); ends = ramp(t, t[0], t[0] + .5) * ramp(t, rim + .3, rim - .04) ** 1.5 * (.72 + .28 * ramp(t, rest - .8, rest + .8)); on = ends * (1 - .45 * np.exp(-((t - tip - .12) / .30) ** 2))
    wind = by(steady(gale(u.clip(1) ** .36, gust, 1.1 - .6 * fast, 300, .4 + .8 * fast ** .5, .12 + .18 * fast), -32 + 16.5 * np.clip(np.log(u) / 2.7, 0, 1) ** 1.7, 2.5), on); put(wind, t[0])
    # a loose edge flutters close to the ear, faster the faster we fall
    ph = np.cumsum(3 * u ** .6 * np.exp(.5 * slow(n, .7, 9, 5))) / SR; x = ph % 1; a = np.random.default_rng(6).uniform(.2, 1, int(ph.max()) + 2)[ph.astype(int)]
    put(by(bp(hiss(n, 7, .5), 300, 2200), a * np.exp(-x / .25) * np.minimum(1, x / .2) ** 2 * np.clip(u / 5 - .2, 0, 1) ** .7 * on), t[0], -36)
    # the wind finds edges to sing on; the notes climb with the speed and dissolve
    for k, (note, p) in enumerate((("D4", -.5), ("A4", .45), ("E5", .1))):
        e = env(t, (rest - .9, 0), (rest + .1 + .2 * k, 1), (-.05, .35), (.35 + .22 * k, .35), (1.0 + .22 * k, 1), (max(tip, 1.8), .3), (tip + 1.4, .55), (tip + 3.4, 0))
        put(by(stereo(whistle(hz(note) * u.clip(1) ** .45, 16 + 6 * k, 60 + k), p), e * ends * (1 + .3 * slow(n, 2, 9, 70 + k))), t[0], -32 - 2 * k)
    # the campus far below: a boulevard, one car after another, and crickets in the rice fields; the wind of the fall covers them
    below = np.clip(1.25 - v / 70, 0, 1) ** 1.5 * ends; put(by(traffic(n, 130), below), t[0], -22.5); put(by(crickets(n, 140), below ** 2), t[0], -45)
    # and it goes on falling: four resonances slide down for ever, each fading in high up and out far below
    s = np.zeros((n, 2), np.float32)
    for k in range(4):
        x = (k / 4 + (t - tip) * .105) % 1; s += by(whistle(2600 * 2 ** (-4 * x), 300, 90 + k, None, .2), np.sin(np.pi * x) ** 2)
    put(by(s, env(t, (tip + .6, 0), (tip + 2.4, 1), (rim - 2.4, 1), (rim - .8, 0))), t[0], -21)
    # the building: exhaust fans on D, the rush of ducts under us, and the wind thrown back by the roof
    near = 6 / (h + 6)
    put(by(vent(n, hz("D3"), 80, .5, 420), near ** 1.1 * ends), t[0], -21)
    ribs = 1 + np.where(t < 0, 0, np.clip(1.2 * near, 0, .6)) * np.sin(2 * np.pi * np.cumsum(v / 10.5) / SR); put(by(air(n, [0, .4, 1, 1, .8, .5, .32, .2], 120), near * ribs * ends), t[0], -17)
    k = slice(n - int(1.0 * SR), n); echo = np.stack([np.interp(i[k] - 2 * h[k] / 343 * SR, i, wind[:, c]) for c in (0, 1)], 1); put(by(echo, near[k] * ramp(t[k], t[k][0], t[k][0] + .3) * ends[k]), t[k][0], -20)


def loft(put, q):
    """Through the open hatch and its shaft, over a field of fans that never quite agree, up to one of them, through its wheel and its filter."""
    rim, deck, out = at("exterior", q["rim"]), at("plenum", q["deck"]), at("plenum", q["filter"]); f, X, Y, Z = map(np.asarray, q["loft"]); on_ = lambda t: t * FPS - START["plenum"]
    # the rim goes by on all sides at once: a whip in each ear and a push of air, as when a train enters a tunnel
    w = span(-.2, .2)
    for s in (-1, 1):
        put(fly(rough(len(w), 101 + s, 240, 7000) * np.exp(-(w / .05) ** 2), np.full(len(w), s * .5), -11 * w, .1), rim - .2, -22, deck=.12)
    u = span(0, .9); put((thump(.9, hz("D2"), 60, .035, .12, 1.8) + .8 * rough(len(u), 3, 120, 800, 2) * fall(u, .07)) * edge(len(u), .01, .3), rim - .02, -22, deck=.12)
    # the shaft: air in a narrow box, which has a note, and the rungs of its ladder close to one ear
    w = span(rim - .06, deck + .3); e = ramp(w, rim - .06, rim + .06) * ramp(w, deck + .3, deck - .05); k = np.linspace(0, len(w) - 1, 400).astype(int)
    put(by(comb(by(air(len(w), [.6, 1, 1, 1, .8, .55, .35, .2, .1], 105, .3), e), np.full(len(w), 1 / hz("D3")), .3), ramp(w, deck + .3, deck + .1)), w[0], -27, deck=.2)
    z = np.interp(on_(w), f, Z) + 11.5 / FPS * np.clip(f[0] - on_(w), 0, None); put(by(counted(-z / .30, 107, .02, ((310, 5, 1), (620, 7, .8), (1480, 9, .3)), .15, .15, 3000), e), w[0], -29, deck=.2)
    # the deck: every fan a voice with its own speed and its own place, louder as we pass over it
    t = span(rim + .1, out + .03); n = len(t); m = n // 8 + 2; g = on_(t[0] + np.arange(m) * 8 / SR); x, y, z = (np.interp(g, f, v) for v in (X, Y, Z)); s = np.arange(m) * 8 / SR; r = np.random.default_rng(110); tone = np.zeros((m, 2)); X1, Y1 = X[-1], Y[-1]
    for i in range(-5, 6):
        for j in range(-17, 5):
            if r.random() < .6 or i == j == 0:
                dx, dy = X1 + 1.2 * i - x, Y1 + 1.2 * j - y; d = np.sqrt(dx ** 2 + dy ** 2 + (z - .45) ** 2 + .3); ph = 2 * np.pi * hz("D3") * (1 + r.normal(0, .012)) * s + r.uniform(0, 6.28)
                tone += stereo(sum(a * np.sin(h * ph + r.uniform(0, 6.28)) for h, a in ((1, 1), (2, .5), (3, .3), (4, .2), (6, .1))) / (d ** 2 + .6) ** .6, dx / d)
    tone = resample_poly(tone, 8, 1, axis=0)[:n]; tone = tone / tone.std(); x, y, z = (np.interp(on_(t), f, v) for v in (X, Y, Z)); d = np.sqrt((x - X1) ** 2 + (y - Y1) ** 2 + (z - .24) ** 2)
    on = ramp(t, rim + .1, deck + .25) * ramp(t, out + .03, out - .01); lines = 1 + .10 * np.cos(2 * np.pi * (y - Y1) / 1.2) * ramp(d, 1.5, 3)
    put(by(by(.6 * tone + .8 * vent(n, hz("D3"), 120, .3, 1000, 4), lines), on * (.6 + .7 / (d + .9))), t[0], -19.5, deck=.35)
    w = span(-.35, .35)
    for k, b in enumerate(q["beams"]):                                        # steel goes by close: the faster, the shorter; on alternating sides
        speed = np.clip(abs(float(np.interp(b + 1, f, Z) - np.interp(b - 1, f, Z))) * FPS / 2, 2, 30)
        if at("plenum", b) > rim: put(fly(rough(len(w), 130 + k, 250, 5000) * np.exp(-(w * speed / 1.1) ** 2), np.full(len(w), (-1) ** k * .9), -speed * w, .3), at("plenum", b) - .35, -23, deck=.2)
    # the wheel: seven blades chop the air 147 times a second, deeper the closer we are, and the chopping runs round the head
    turn = hz("D3") * (t - t[0]); deep = np.clip(np.exp(-d / .5), 0, .97); s = rough(n, 140, 90, 9000); s = s / s.std() * (1 - deep + deep * 2.6 * np.exp(-((turn % 1 - .5) / .13) ** 2))
    s = s + .35 * deep * np.tanh(1.5 * sum(a * np.sin(2 * np.pi * k * turn) for k, a in ((1, 1), (2, .7), (3, .5), (4, .35), (5, .25), (6, .18))))
    s = s * on * .5 / np.sqrt(d ** 2 + .25); s = np.tanh(s / (2.2 * s[-SR // 3:].std())); put(stereo(s, .35 * deep * np.sin(2 * np.pi * turn / 7)), t[0], -20, deck=.1)


def aisle(put, q):
    """Out of the filter into white light: a rush that opens into calm. Vehicles on rails overhead, one of them ours: it brakes, lowers its pod, the pod lands on three pins. Behind a window something hums."""
    c = lambda f: at("cleanroom", f); t0, t1, amber = at("plenum", q["filter"]), c(q["skin"]), c(q["amber"]); t = span(t0, t1 + .1); n = len(t); frame = t * FPS - START["cleanroom"]
    w = span(-.12, 1.4); put(by(air(len(w), [0, 0, .25, .5, .7, .9, 1, .9, .6], 150, .2), np.where(w < 0, np.exp(w / .05), fall(w, .16))), t0 - .12, -19, aisle=.3)                                # the light bursts
    for k, note in enumerate(("G4", "D5", "A5", "E6")):
        put(by(stereo(whistle(hz(note), 6, 160 + k, len(w)), (-1) ** k * .5), np.where(w < 0, np.exp(w / .05), fall(w, .5))), t0 - .12, -26 - k, aisle=.6)
    on = ramp(t, t0, t0 + .05) * ramp(t, t1 + .1, t1 - .12); warm = env(t, (amber - .08, 1), (amber + .12, .3)); calm = env(t, (t0, 1.5), (t0 + 1.2, 1), (t1 - 1, .8)) * on
    x = vent(n, hz("G2"), 200, .12, 900, 3.5); put(by(by(x, warm) + by(bp(x, None, 1500, 1), 1 - warm), calm), t0, -28, aisle=.25)
    white = lambda k: env(t, (t0 + .1, 0), (t0 + 1.1 + .25 * k, 1), (t0 + 3.6, .4), (max(amber - .1, t0 + 3.7), .4), (amber + 1.2, .15), (t1, .05)); yellow = env(t, (amber - .05, 0), (amber + .9, 1), (t1 - 1.2, .5), (t1, .2))
    for k, (note, p, level) in enumerate((("G3", -.3, -30.5), ("D4", .4, -30.5), ("A4", -.5, -32), ("E5", .6, -32), ("Bb3", .5, -33.5), ("F4", -.6, -33.5))):      # fifths; the yellow light brings in the minor third
        put(by(stereo(whistle(hz(note), 5, 210 + k, n), p), (white(k) if k < 4 else yellow) * on), t0, level, aisle=.6)
    f, v = q["carrier"]; own = np.interp(frame, f, v); w = span(-1.0, 1.0)
    for k, (fc, side, m, rel) in enumerate(rows(q["vehicles"], .7, 1.4, 9.0)):                                               # they pass at arm's length, each with its own speed and pitch
        speed = np.clip(abs(rel - np.interp(fc, f, v)), 2.6, 5.6); chord = np.array([hz(x) for x in (("G3", "D4", "E4", "A4") if c(fc) < amber else ("G3", "Bb3", "D4", "F4"))]); note = chord[np.argmin(np.abs(np.log(chord / (82 * speed))))]
        s = drive(np.full(len(w), speed), note / speed, 220 + k, 4.0); level = s[SR - 2400:SR + 2400].std()
        for d, joint in ((-.036, 698), (.036, 988)):                           # wheels over a rail joint
            y = struck(joint, ((1, 1, .010), (2.3, .4, .006)), .08, .3, k); s[SR + int(d * SR):][:len(y)] += 1.2 * level * y
        s = fly(s * np.cos(w * np.pi / 2), np.full(len(w), side * m), -.45 * rel * w, m * np.sqrt(max(0, 1 - side ** 2))); put(s, c(fc) - 1.0, -22 - 16 * np.log10(m / 1.15) + 8 * np.log10(rel / 10), aisle=.35)
    braking = np.clip(-np.gradient(uniform_filter1d(own, 2400)) * SR / 4.5, 0, 1); put(drive(own, 169, 260, 1.6) * (.4 + braking) * on, t0, -28.5, aisle=.3)          # A when it cruises
    stop = c(f[np.nonzero(np.asarray(v) > .05)[0][-1]]); put(struck(hz("Bb2"), ((1, 1, .05), (2.4, .6, .04), (5.3, .3, .02), (9.1, .2, .01)), .4, .3, 7), stop, -26, aisle=.4)
    f, v = q["hoist"]; v = np.interp(frame, f, v); belt = rough(n, 270, 700, 3600); belt = belt / belt.std() * (1 + .25 * np.sin(2 * np.pi * np.cumsum(v * 4.8) / SR)) * np.clip(v / 2.3, 0, 1)
    put((drive(v, hz("D4") / max(np.max(v), 1e-3), 271, .9) + .35 * belt) * on, t0, -30, aisle=.35)          # D at full speed
    hit = np.zeros(int(1.3 * SR))                                             # one pin, two pins, three pins; then two latches
    for k, (d, a) in enumerate(((0, .6), (.006, .8), (.016, 1), (.115, .28), (.15, .28))):
        y = struck(hz("G2"), PIN, 1.0, .5, 280 + k) if k < 3 else struck(3100, ((1, 1, .012), (2.16, .7, .007)), .2, .8, 281 + k); hit[int(d * SR):][:len(y)] += a * y
    put(hit, c(q["hoist1"]), -23.5, aisle=.4); w = span(0, .9); put(by(bp(hiss(len(w), 288, .4), 2600, 9000, 1), env(w, (0, 0), (.012, 1), (.2, .55), (.34, .5), (.36, .1), (.9, 0))), c(q["hoist1"]) + .46, -36, aisle=.4)                       # the clamp: a short breath of air
    w = span(0, 3); put(by(stereo(glow(hz("D5"), 3, 290, 2.5, BAR), .35), env(w, (0, 0), (.09, 1), (.6, .5), (3, 0))), c(q["lamps"]), -31, aisle=.6)
    # the window: what works behind it is heard through the glass at first, only its low notes; then the glass is gone
    a = max(c(q["lamps"]) + .3, t1 - 1.7); w = span(a, t1 + .5); beat = 1 + .45 * np.sin(2 * np.pi * 7.5 * (w - a)); y = sum(g * np.sin(2 * np.pi * hz("A1") * h * w + .5 * slow(len(w), .3, 5, 295 + h) + h) for h, g in ((1, .55), (2, .9), (3, .7), (4, .65), (6, .5), (8, .4), (12, .2), (16, .1))) * beat
    y = stereo(y) + .35 * by(vent(len(w), hz("A2"), 297, .5, 300), beat); clear = ramp(w, t1 - .16, t1 + .1) ** 2; put(by(by(bp(y, None, 330), 1 - .5 * clear) + by(y, clear), env(w, (a, 0), (t1 - .1, .75), (t1 + .08, 1), (t1 + .5, 0))), a, -25, vessel=.35)


DISC = ((0, 13.5), (3, 16.0), (6, 24.3), (9, 38.4), (12, 58.5), (15, 86.0), (18, 113.0), (21, 135.7), (34, 190.0))           # frames after the first hit, radius of the tin in um


def chamber(put, q):
    """Inside the light source, everything on A. Time slows down: a whine comes out of the inaudible, the walls answer it note by note, single droplets, then one that hangs still."""
    c = lambda f: at("source", f); t0, pre, hero, main, low = at("cleanroom", q["skin"]), c(q["prepulse"]), c(q["hero"]), c(q["mainpulse"]), hush(q)
    beats = c(np.array(q["pulses"], float)); f, count = map(np.asarray, q["clock"]); first, last = f[0], q["pulses"][-1]
    u = span(0, .9); put((thump(.9, 55, 70, .04, .12, 1) + .6 * rough(len(u), 300, 90, 900, 2) * fall(u, .06)) * edge(len(u), .012, .3), t0 - .02, -27, vessel=.5)                        # through the glass
    # pumps and streaming hydrogen; they sink with the clock and hold their breath at every beat
    t = span(t0 - .9, main); n = len(t); frame = t * FPS - START["source"]; time = 2 ** -(3 * env(frame, (8, 0), (last, 1)))
    on = env(t, (t[0], 0), (t0 + .1, 1), (beats[-1] - 1, .8), (hero, .30), (pre, .22), (low, .05), (main - .03, .035), (main, 0))
    for b in beats:
        on = on * (1 - .8 * fall(t, .16, b) * ramp(t, b - .06, b - .01))
    put(by(sum(a * whistle(hz(m) * time, w, 310 + k) for k, (m, w, a) in enumerate((("A4", 1.5, 1), ("E5", 2.5, .35), ("A3", 1.2, 1), ("A5", 3, .2)))), on * env(t, (hero, 1), (low, .3))), t[0], -30, vessel=.5)
    x = vent(n, hz("A2"), 320, .2, 900, 4); u = np.clip(time, .125, 1) ** .7; put(by(by(x, u) + by(bp(x, None, 500, 1), 1 - u), on), t[0], -28, vessel=.4)
    # 50,000 droplets a second: a whine that falls out of the inaudible until it breaks up into single hits, all counted by one clock
    w = span(t0, c(first + 10)); frame = w * FPS - START["source"]; rate = (count[1] - count[0]) / (f[1] - f[0])
    turn = np.where(frame < first, count[0] - rate * 8 / np.log(2) * (2 ** ((first - frame) / 8) - 1), np.interp(frame, f, count)); turn = turn + np.cumsum(np.gradient(turn) * .08 * slow(len(w), 4, 70, 326))
    fast = np.gradient(turn) * SR; age = (turn % 1) / fast.clip(1); i = np.floor(turn).astype(int); i -= i[0]; size = np.random.default_rng(327).lognormal(0, .05, i[-1] + 2)[i]                   # every droplet a dry little spark in a steel drum;
    s = body(by(bp(hiss(len(w), 325, .3), 1500, 9000, 1), np.exp(-age / .003) * np.minimum(1, age / .0001) * size), VESSEL, .4); hum = np.exp(np.interp(np.log(fast.clip(1)), np.log((40, 300, 3000)), (8, 3, .7)) * (np.cos(2 * np.pi * turn) - 1)); hum = bp(hum, 60, 3500, 1)          # as long as they are many they make a note
    s = bp(by(s / s.std(), 1 - .85 * ramp(fast, 150, 900)) + (.7 * hum / hum.std() * ramp(fast, 120, 450) * np.interp(np.log(fast.clip(1)), np.log((300, 3000)), (1, .5)))[:, None], None, 4500, 1)
    put(by(s, env(frame, (frame[0], 0), (first - 34, .5), (first - 12, 1), (first + 1, .5), (first + 9, 0))), w[0], -29, vessel=.4)
    slower = np.maximum.accumulate(fast[::-1])[::-1]                          # the steel drum around us sings whenever the falling rate meets one of its notes: a line in fifths that the single flashes take up below
    for k, (note, level) in enumerate((("A7", -39), ("E7", -37), ("A6", -31), ("E6", -28.5), ("A5", -27), ("E5", -29), ("A4", -27.5), ("E4", -27))):
        if slower[-1] < hz(note) < slower[0]:
            v = span(-.12, 2); put(by(stereo(glow(hz(note), 2.12, 340 + 5 * k, 1.5, ((1, 1), (2.76, .2), (5.4, .08))), .6 * (-1) ** k), np.where(v < 0, np.exp(v / .035), fall(v, .14 + .07 * k)) * edge(len(v), .03, .3)), float(np.interp(-hz(note), -slower, w)) - .12, level, vessel=.6)
    for k in range(int(np.ceil(count[0])), int(round(count[-1]))):
        fk = float(np.interp(k, count, f)); rate = max(.5, float(np.interp(fk + .5, f, count) - np.interp(fk - .5, f, count)) * FPS)
        if c(fk) < beats[0] - .05:
            put(pulse((3 / rate) ** .55 * .7, 330 + k % 60), c(fk), -25 - 11.5 * np.log10(1 + .4 * rate) + 20 * np.log10(np.clip((12 / rate) ** 1.5, .03, 1)), vessel=.4)       # they get weight as time slows down
    for k, b in enumerate(beats):                                             # single flashes, each a little bigger, deeper and louder than the last, all of them small: A3 E3 A2 E2 A1
        u = k / max(1, len(beats) - 1); put(pulse(.16 * 6 ** u, 390 + k), b, -31 + 10 * u, vessel=.7); w = span(0, 1.4)
        put(by(stereo(glow((880, 659.3, 440, 329.6, 220)[min(k, 4)], 1.4, 395 + 7 * k, 5), .3 * (-1) ** k), env(w, (0, 0), (.05, 1), (1.4, 0)) * fall(w, .3)), b, -32 + 7 * u, vessel=.7)
    # one droplet hangs in the dark and rings, turning slowly around us; the first hit flattens it: its notes fall as the disc grows and turn into breath
    w = span(hero - .3, low); n = len(w); fd, rad = np.array(DISC).T; bend = np.exp(np.interp((w - pre) * FPS * 1.6, fd, np.log(rad / 13.5))) ** -1.5
    y = np.zeros(n); z = .5 * by(whistle(1400 * bend ** .8, 900, 415), fall(w, .25, pre))
    for k, (h, a) in enumerate(((1, 1), (1.936, .5), (3, .28), (4.183, .15), (5.477, .08))):                                  # how a drop swings (Rayleigh), each mode a close pair
        ph = 2 * np.pi * np.cumsum(880 * h * (1 + .0008 * slow(n, .3, 3, 420 + k))) / SR
        y += a * (np.sin(ph) + np.sin(1.002 * ph + k)) * fall(w, 2 / h ** 1.2, hero); z += a * by(whistle(880 * h * bend, 400, 410 + k), fall(w, .3 / h ** .5, pre))
    put(stereo(y * env(w, (hero - .06, 0), (hero, 1), (pre - .02, .8), (pre, 0)), .6 * np.sin(2.2 * (w - hero))), w[0], -30, vessel=.7)
    put(by(z, ramp(w, pre, pre + .002) * env(w, (low - .3, 1), (low, 0)) * bend ** -.2), w[0], -28, vessel=.25)
    x = span(0, .03); put(by(hiss(len(x), 410, .8), fall(x, .0006) * edge(len(x), .0002, .01)), pre, -35); u = span(0, .5); put(thump(.5, hz("A1"), 60, .02, .09, 1.5) * edge(len(u), .002, .2), pre, -30, vessel=.4)


def light(put, q):
    """The main pulse. Where the ear waits for D it gets B flat, and seven notes come in as voices; the highest sighs from E to D. They swell until everything is white. Then the machine around the mirrors: a glass tone for each, magnets, a table that beats."""
    main, o = at("source", q["mainpulse"]), lambda f: at("optics", f); d = at("source", q["front"]) - main; full = o(2) - main; t = span(0, 5); n = len(t)
    low = np.sin(2 * np.pi * np.cumsum(hz("Bb1") + 130 * fall(t, .045)) / SR + .4) * (.8 * fall(t, .55) + .3 * fall(t, 1.9)); low = np.tanh(2 * low * (1 + 1.6 * fall(t, .12)))
    fire = air(n, [0, *(a * fall(t, s) for a, s in ((.4, 1.1), (.9, .9), (1.1, .7), (1.2, .5), (1.1, .36), (.9, .25), (.6, .17), (.4, .11)))], 420, .25)                 # heat dies from the top down
    y = 1.3 * low[:, None] + .75 * by(fire, np.minimum(1, t / .001)) + 1.6 * by(bp(hiss(n, 440, .3), 1200, 16000, 1), fall(t, .004)); put(by(np.tanh(.6 * y), edge(n, .0003, 1)), main, -14, hall=.25)
    # the voices swell while the light runs towards the lens, and once more as it takes the whole picture
    t = span(0, 8); e = env(t, (0, 0), (.16, .10), (d, .85), (full, 1), (full + .5, .62), (full + 1.6, .36), (full + 3.4, .15), (full + 6.4, 0)); sigh = np.exp(env(t, (full + .2, np.log(hz("E5"))), (full + .75, np.log(hz("D5")))))
    notes = [(hz(k), a) for k, a in (("Bb1", .5), ("F2", .3), ("Bb2", .9), ("F3", .85), ("D4", .85), ("A4", .75))] + [(sigh, .75)]; put(by(choir(notes, 8, 450), e), main + .05, -16.5, dry=.75, hall=.6)
    put(by(sum(a * whistle(hz(k), 9, 470 + i, len(t)) for i, (k, a) in enumerate((("A5", 1), ("E6", .8), ("A6", .6), ("D7", .4)))), e ** 1.7), main + .05, -23.5, hall=.6)
    w = span(-.5, .7); put(by(air(len(w), [0, 0, .2, .4, .6, .8, .9, .8, .5], 476, .15), np.where(w < 0, np.exp(w / .14), fall(w, .18))), main + full - .5, -21.5, hall=.3)                             # white
    # light runs over the facets: a flicker as fast as the rows go by
    f, row, seen = map(np.asarray, q["facets"]); w = span(o(f[0]) - .1, o(f[-1]) + .1); frame = w * FPS - START["optics"]; turn = np.interp(frame, f, row)
    s = by(bp(hiss(len(w), 480, .1), 1500, 10000, 1), np.exp(2.2 * (np.cos(2 * np.pi * turn) - 1))); put(by(stereo(s, .5 * np.sin(turn * .23)), np.interp(frame, f, seen, 0, 0) * edge(len(w), .1, .1)), w[0], -27, hall=.4)
    for k, (f, side, mm) in enumerate(rows(q["passes"], .5, 200.0)):          # glass and steel go by close
        w = span(-.5, .5); m = .35 + mm / 700; s = body(rough(len(w), 490 + k, 200, 7000), ((420 / m ** .5, 2.5, 2),), .6) * np.exp(-(w / .16) ** 2)
        put(fly(s, np.full(len(w), side * m), -5 * w, m * .4), o(f) - .5, -26 - 8 * np.log10(m / .4), hall=.25)
    late = -9.0
    for k, (f, side, size) in enumerate(rows(q["mirrors"], .5, .3)):          # every mirror has its own glass tone; two that show together sound one after the other
        late = max(o(f), late + .16); w = span(0, 3.6); s = glow(hz(("G3", "D4", "Bb3", "F4", "A4", "C5", "G4", "D5", "F5")[k % 9]), 3.6, 500 + 5 * k, 2.5, BAR)
        put(by(stereo(s, side * .7), env(w, (0, 0), (.45, 1), (1.2, .7), (3.6, 0)) * fall(w, 2.5)), late - .25, -29.5, hall=.6)
    # the machine: magnets that carry the stages hum on B flat, and far below the table of the wafer beats time already, nearer with every stroke
    s = at("wafer", np.array(q["sweeps"], float)); step = s[1] - s[0]; t = span(o(6), s[0] + .4); n = len(t); hum = sum(a * np.sin(2 * np.pi * hz("Bb1") * h * t + .35 * slow(n, .3, 6, 485 + h) + h) for h, a in ((2, 1), (4, .8), (5, .35), (6, .5), (8, .3), (12, .16)))
    put(by(stereo(hum * (1 + .18 * slow(n, 3, 14, 484))), env(t, (t[0], 0), (o(24), .7), (s[0] - 1, 1), (s[0] + .4, 0))), t[0], -31, scanner=.4)
    k = int((s[0] - o(.35 * LEN["optics"])) / step)
    for j in range(k, 0, -1):
        x = thump(.5, hz("Bb1"), 50, .02, .06, 2) + .3 * struck(196, ((1, 1, .03), (2.7, .6, .018)), .5, .2, j) + .25 * rough(int(.5 * SR), 505 + j % 7, 300, 2400) * np.exp(-((span(0, .5) - .14) / .07) ** 2); near = 1 - j / k
        put(stereo(bp(x, None, 500 + 5000 * near ** 2) * edge(len(x), .004, .2), .35 * (-1) ** j), s[0] - j * step - .004, -33 + 8 * near, scanner=.5, hall=.15)
    # the arc of light: one thin bright tone from the last mirror down to the wafer
    a, b = o(LEN["optics"] - 26), s[0] + 2 * step; w = span(a, b); y = whistle(hz("D6"), 7, 508, len(w)) + .5 * whistle(hz("G6"), 10, 509, len(w)) + .35 * whistle(hz("D5"), 5, 510, len(w)); put(by(y, env(w, (a, 0), (o(LEN["optics"] - 2), 1), (s[0], .7), (b, 0))), a, -27, hall=.5)


GLASS = ((1, 1, 1.4), (2.76, .35, .7), (5.4, .15, .35), (8.93, .08, .2))                                                    # a bar of glass under a soft mallet


def stage(put, q):
    """The wafer under the slit: strokes of a table that weighs as much as a car, G minor note by note. Then the fall onto one chip: wind again, and the colours of the rainbow as glasses that climb while the thread goes down."""
    c = lambda f: at("wafer", f); s, on = np.array(q["sweeps"], float), q["lit"] / FPS
    slow_ = int(s[0] - q["open"] > 3)
    if slow_:                                                                 # the first stroke is under way when we come in, in slow motion, and gathers speed to its end: a bow that swells
        a, b = c(q["open"]), c(s[0]) + on; w = span(a - .3, b + 1.0); u = np.clip((w - a) / (b - a), 0, 1); put(stereo(rough(len(w), 520, 300, 3600) * (.13 + .87 * u ** 5) ** .7 * env(w, (w[0], 0), (a, .5), (b - .05, 1), (b + .04, 0)), np.clip(1.7 * u - .85, -.7, .7)), w[0], -27, scanner=.35)
        put(by(.6 * glow(hz("G2"), len(w) / SR, 530, 2, ((1, 1), (2, .4))) + .8 * glow(hz("G3"), len(w) / SR, 534, 2, STRING), env(w, (w[0], 0), (a + .1, .3), (b - .02, 1), (b + .12, .45), (b + 1.0, 0))), w[0], -23.5, hall=.5)
    for k, f in list(enumerate(s))[slow_:]:
        way = (-1) ** k; w = span(-.1, .32); x = rough(len(w), 520 + k, 300, 3600) * np.exp(-((w - on / 2) / (on * .55)) ** 2) * edge(len(w), .02, .03)                                  # the wafer slides through the light
        put(stereo(x, way * np.clip(w / on * 1.7 - .85, -.85, .85)), c(f) - .1, -27, scanner=.35)
        x = thump(.6, hz("G1"), 60, .02, .08, 2.4) + .35 * struck(196, ((1, 1, .03), (2.7, .6, .018), (6.1, .3, .008)), .6, .3, k); put(stereo(x * edge(len(x), .004, .2), .3 * way), c(f) - .004, -22, scanner=.4)      # thrown round in the dark between, it catches the next stroke
        w = span(0, 3.2); lo, hi = (("G2", "G3"), ("D3", "D4"), ("Bb3", "Bb4"), ("F4", "F5"), ("A4", "A5"), ("C5", "C6"))[k % 6]; x = by(.15 * whistle(hz(hi), hz(hi) * .35, 538 + 9 * k, len(w)) + .5 * glow(hz(lo), 3.2, 530 + 9 * k, 2, ((1, 1), (2, .4))), env(w, (0, 0), (on, 1), (3.2, 0)) * fall(w, 1.6))
        put(stereo(x + 1.6 * stereo(struck(hz(hi), GLASS, 3.2, .15, 534 + 9 * k)), .4 * way), c(f), -23.5, hall=.5)
    a, b = c(s[-1] + q["lit"]), at("wiring", q["levels"][0]); w = span(a - .2, b + .1); u = np.clip((w - a) / (b - a), 0, 1)
    for k, note in enumerate("G4 A4 Bb4 C5 D5 E5 F5 G5 A5".split()):          # the colours of the rainbow, one glass after the other, while the thread goes down
        x = span(0, 2.2); put(by(stereo(glow(hz(note), 2.2, 550 + 9 * k, 2.5, ((1, 1), (4, .15), (10, .03))), .7 * np.sin(2.2 * k)), env(x, (0, 0), (.16, 1), (2.2, 0)) * fall(x, .8)), a + (b - a) * (k + .4) / 10, -31 + 2.5 * np.sin(np.pi * k / 8), hall=.5)
    e = env(w, (a - .2, 0), (a + (b - a) * .5, .3), (b - .12, 1), (b + .1, .2)); x = gale(1 + 1.4 * u, 1 + .08 * slow(len(w), .4, 3, 555), .8, 556, .5, .2)                      # wind again: we fall
    put(by(x, e * edge(len(w), .1, .1)), w[0], -22, hall=.15)


def copper(put, q):
    """Falling through fifteen levels of copper. Each is struck once, every one shorter and higher, all notes of one chord that wants to go home; the walls close in around a rising tone. It stops on the leading note, and the narrow slot swallows it within six frames."""
    c = lambda f: at("wiring", f); lv = c(np.array(q["levels"], float)); slip, end = c(q["slip"]), gone(q); t = span(lv[0] - 3.4, end); cut = lambda t: np.cos(np.pi / 2 * ramp(t, end - .30, end - .02)) ** 2
    f = np.exp(env(t, (t[0], np.log(70)), (lv[0], np.log(140)), (lv[2], np.log(hz("A3"))), (lv[-1], np.log(hz("A4"))), (slip, np.log(hz("A4"))), (end + .1, np.log(hz("A4")))))
    e = env(t, (t[0], 0), (lv[0] - .9, 0), (lv[0], .7), (lv[1] + .4, .4), (lv[2] - .3, .6), (lv[-1], 1), (slip, 1.25), (end + .1, 1.25)) * cut(t)
    put(comb(by(bp(hiss(len(t), 560, .2), 200, 2600, 1), e), 1 / f, .3), t[0], -31, hall=.12)
    w = span(lv[0] - 1.5, lv[2] - .4); e = env(w, (w[0], 0), (lv[0] - .03, 1), (lv[0] + .18, .35), (lv[1] - .02, .75), (lv[1] + .5, .12), (w[-1], 0))
    put(by(gale(1.6 + e, np.ones(len(w)), 1, 570, .7, .2), e ** 1.4), w[0], -20, hall=.15)
    scale = "A3 E3 C#3 E3 G3 Bb3 C#4 E4 G4 Bb4 C#5 E5 G5 Bb5 C#6".split()                       # over the A of the thread: A seven with the flat ninth, it wants to go to D
    for k, b in enumerate(lv):
        s = k / (len(lv) - 1); side = .75 * np.sin(1.9 * k + .6); level = -18 - k if k < 2 else np.interp(b, (lv[2], lv[-1]), (-24, -20)); note = hz(scale[min(k, len(scale) - 1)])
        dur = 3.4 if k < 2 else 2.2 - 1.1 * s; w = span(0, dur); bow = glow(note / 2, dur, 800 + 5 * k)[:, 0] * env(w, (0, 0), (.14, 1), (dur, 0)); y = even(struck(note / (2 if k < 2 else 4), WIRE, dur, .3, 580 + k)) + (.4 + .8 * s) * even(bow)
        put(stereo(y * cut(b + w), side), b, level, scanner=.25, hall=.4)     # struck, and bowed more and more
        if k < 2:                                                             # the two thick ones are gates
            w = span(0, 1.2); y = thump(1.2, hz("A1") * (1 - .25 * k), 60, .03, .22, 2.4) + .8 * rough(len(w), 640 + k, 120, 2500) * fall(w, .05); put(y * edge(len(w), .001, .3), b, -21.5 - k, hall=.25)
        else:
            w = span(-.12, .12); y = rough(len(w), 650 + k, 600, 6000) * np.exp(-(w / .035) ** 2); put(fly(y, np.full(len(w), .5 * np.sign(side)), -6 * w, .2), b - .12, level - 7, scanner=.2)
    for k, (f, side, a) in enumerate(rows(q["nets"], .3, .8)):                # signals: warm breaths that brush past one ear
        w = span(-.3, .8); lo, hi = (("D4", "A4"), ("A3", "D4"), ("F4", "D5"), ("A4", "E5"))[k % 4]
        y = body(rough(len(w), 670 + k, 100, 2500), ((hz(lo), 8, 4), (hz(hi), 8, 2)), .5) * np.where(w < 0, np.exp(-(w / .11) ** 2), fall(w, .2)) * edge(len(w), .01, .1)
        put(fly(y, np.sign(side) * (.15 + abs(side)) + 1.2 * side * w, -2 * w, .1), c(f) - .3, -28 + 20 * np.log10(a), hall=.3)


CROTALE = ((1, 1, .9), (2.0, .3, .7), (2.997, .2, .45), (5.4, .10, .2), (8.9, .05, .1))                                      # a small thick disc of metal, tuned


def device(put, q):
    """One transistor, very near and very dry. Blue light and hardly a sound for seven frames; one small clear bell as the light touches the sheets; then a deep A, and the rows of atoms that go past the lens, counted: a metallic purr that
    slows down until every atom is a single thing, and ends where they turn into light."""
    c = lambda f: at("transistor", f); a, quiet, home, b = gone(q), still(q), answer(q), c(q["sheets"]); t = span(a - .3, home + .05); n = len(t)
    deep = sum(g * np.sin(2 * np.pi * hz("A1") * h * t + .5 * slow(n, .1, 1.2, 680 + h) + h) * (1 + .22 * slow(n, .3, 3, 690 + h)) for h, g in ((1, .8), (2, .8), (3, .62), (4, .6), (5, .3), (6, .42), (8, .25), (12, .1))); deep = deep + .35 * np.tanh(1.6 * np.sin(2 * np.pi * hz("A1") * t))
    put(steady(stereo(deep) + .25 * whistle(hz("A2"), 9, 698, n) * deep.std(), env(t, (a - .3, -60), (a, -39), (b, -39), (b + .12, -32), (b + .6, -28), (quiet - .8, -24.5), (quiet, -31), (home - .4, -31), (home + .05, -60)), .3), t[0], None, crystal=.06)
    w = span(a - .45, b + 1.2); y = sum(g * whistle(hz(k), 6, 684 + i, len(w)) for i, (k, g) in enumerate((("A3", .5), ("E4", .8), ("A4", 1), ("E5", .8), ("B5", .4)))); put(by(y, env(w, (a - .45, 0), (a - .05, 1), (b, .8), (b + 1.2, 0))), w[0], -34, crystal=.3)       # the blue light
    y = struck(hz("A5"), CROTALE, 2.6, .10, 681); e = struck(hz("E6"), CROTALE, 2.5, .08, 682); y[int(.004 * SR):][:len(e)] += .35 * e[:len(y) - int(.004 * SR)]; put(stereo(y, -.15), b, -24.5, crystal=.35)
    f, row = map(np.asarray, q["rows"]); w = span(a, home + .3); turn = np.interp(w * FPS - START["transistor"], f, row, row[0] - 1) + 1e-6 * np.arange(len(w)); rate = gaussian_filter1d(np.gradient(turn) * SR, 400).clip(.5)
    modes = ((hz("A5"), 14, .8), (hz("A6"), 18, 1), (hz("E7"), 20, .5), (5100, 16, .2), (9300, 14, .16)); tick = counted(turn, 686, .009, modes, .85)
    put(steady(tick, np.interp(np.log(rate), np.log((2.5, 6, 30, 120, 400)), (-34, -30, -30, -42, -60)) + 20 * np.log10(np.maximum(ramp(w, b - .05, b + .45) * ramp(w, c(q["glow"][1]), c(q["glow"][0])), 1e-4)), .5), w[0], None, crystal=.15)


def crystal(put, q):
    """A breath that sorts itself into whole-number overtones, as the atoms stand in rows. With the first wave inside, D major arrives: a fourth falls to the third, the first F sharp of the film. From there it only grows: each wave of
    electrons a deeper blow, each layer higher and brighter, the last atom's electrons one by one and then as rain, until everything is white and stops."""
    c = lambda f: at("transistor", f); start, enter, white, third = c(12), c(q["enter"]), c(q["white"]), answer(q); D = 220 / 3; waves = rows(q["waves"], 0.0, 1.0); atom = c(q["atom"]); gold = np.clip(c(q["opens"]), atom + .4, white - .6); cut = lambda t: ramp(t, white + .012, white + .002)
    t = span(start, white + .03); n = len(t); calm = env(t, (start, .3), (start + 1.6, .7), (enter - .5, 1), (third, 1.1), (atom, 1.7), (white - .8, 3), (white, 4.2)) * cut(t)
    series = {4: .7, 6: .8, 8: 1, 9: .5, 12: .7, 16: .6, 18: .35, 24: .35, 32: .22, 36: .14, 5: .7, 10: .7, 15: .35, 20: .35, 30: .14, 40: .1, 48: .1, 64: .07, 80: .05}
    for j, (h, a) in enumerate(series.items()):
        y = np.zeros((n, 2), np.float32); late = third + (white - third) * np.clip((np.log2(h) - 3) / 3.6, 0, 1) * .85          # the higher, the later: the light opens from below
        held = env(t, (third - .15, 0), (third + .5, 1)) if h % 5 == 0 else 1; held = held * (.45 + .55 * env(t, (late - .01, 0), (late + .9, 1)) if h >= 12 else 1)
        for k, (wide, a0, a1) in enumerate(((34, start, enter - 2.2), (13, enter - 2.95, enter - .9), (5, enter - 1.65, enter - .2), (1.2, enter - .8, white + 9))):                      # Hz wide, from, until
            e = ramp(t, a0 - .35, a0 + .7) if k else ramp(t, a0, a0 + 1.6); e = e * ramp(t, a1 + .7, a1 - .35) * held; e = e * e * (3 - 2 * e)
            if e.max() > .01:
                y += a * by(whistle(D * h, wide, 700 + 20 * j + k, n, .25), e)
        put(by(y, calm), start, -31 + 20 * np.log10(a), dry=.55, crystal=.6)
    e = env(t, (start, 0), (start + 1.4, .02), (enter, .025), (atom, .05), (white, .07)) + ramp(t, white - 1.7, white) ** 3; put(air(n, [a * e * cut(t) for a in (0, 0, .25, .4, .55, .6, .6, .55, .45)], 760, .05), start, -16, crystal=.25)
    # the voices, three times, each time higher; overtone 0 is the one that falls, 16/3 to 5
    for j, (notes, a, rise, level) in enumerate((((( 2, .4), (3, .7), (4, .8), (0, .9), (6, .7), (9, .5)), third - .45, .9, -21), (((4, .7), (6, .8), (8, 1), (9, .4), (10, .9), (12, .6)), atom - .3, 1.2, -19), (((4, .8), (8, 1), (10, .9), (12, .8), (16, .7), (20, .4)), gold - .12, .45, -14.5))):
        w = span(a, white + .03); falls = np.exp(env(w, (third - .1, np.log(16 / 3)), (third + .3, np.log(5)))); s = choir([(D * (h or falls), k) for h, k in notes], len(w) / SR, 770 + 100 * j)
        put(by(s, env(w, (a, 0), (a + rise, 1 if j < 2 else .6), (white, 1.25 if j < 2 else 1.4)) * cut(w) * (1 - .5 * ramp(w, gold - .9, gold - .5) * ramp(w, gold + .1, gold - .05) if j == 1 else 1)), a, level, dry=.7, crystal=.6)
    # before the last voices the white ball of the inner shell: cold, high, without a third; then it opens and the gold is there
    w = span(gold - 1.1, gold + .5); e = env(w, (gold - 1.1, 0), (gold - .35, .8), (gold - .04, 1), (gold + .1, .12), (gold + .5, 0)); y = sum(a * whistle(D * h, 2.5, 795 + h, len(w), .1) for h, a in ((18, 1), (24, .8), (27, .6), (36, .4), (54, .15)))
    put(by(y, e), w[0], -21, dry=.6, crystal=.7)
    w = span(0, white - third); s = sum(a * np.sin(2 * np.pi * D * h * w + .3 * slow(len(w), .2, 2, 780 + k)) * (1 + .2 * slow(len(w), .5, 4, 783 + k)) for k, (h, a) in enumerate(((1, 1), (2, .8), (3, .4), (4, .25), (.5, .2))))
    put(s * env(w, (0, 0), (.35, .5), (w[-1] * .6, .8), (w[-1], 1.6)) * edge(len(w), .05, .012), third, -22)                    # the ground
    # every row of atoms we pass rings as a soft glass, now that they are light
    f, row = map(np.asarray, q["rows"]); a = float(np.interp(q["glow"][0], f, row))
    for k in range(int(np.ceil(a)), int(np.interp(q["atom"], f, row))):
        b = c(float(np.interp(k, row, f))); h = ((8, 12, 9, 16, 18, 12) if b < third else (8, 15, 12, 10, 18, 20, 9, 16))[5 * k % (6 if b < third else 8)]; put(stereo(struck(D * h, GLASS, 1.6, .1, 880 + k), .8 * np.sin(2.4 * k)), b, -37 + 5 * min(1, (k - a) / 6), dry=.8, crystal=.6)
    # waves of electrons: a breath runs past, the overtones it touches light up behind it, and under it a soft blow, each deeper than the last
    for k, (f, side, a) in enumerate(waves):
        first = c(waves[0][0]); u = np.clip((c(f) - first) / max(white - first, .1), 0, 1); w = span(-.7, 1.1); r = np.random.default_rng(800 + k); inside = c(f) > third - .2
        e = np.exp(-(w / np.where(w < 0, .34, .22)) ** 2); y = 1.6 * by(stereo(whistle(800 + (1000 + 900 * u) * e, 1000 + 1400 * e, 820 + k), .8 * side * np.exp(-np.maximum(w, 0) / .3)), e)           # it overtakes us on its side and flies on ahead
        for h in r.permutation((4, 6, 8, 9, 12, 16, 18, 24) + ((5, 10, 15, 20) if inside else ()))[:6]:
            d = r.uniform(-.12, .25); s = stereo(glow(D * h, 1.8, 830 + 20 * k + h, 4, ((1, 1),)), side + .7 * (r.random() - .5)); y += h ** -.3 * by(s, np.where(w < d, np.exp(-((w - d) / .22) ** 2), fall(w, .35, d)))
        put(by(y, edge(len(w), .06, .25) * cut(c(f) + w)), c(f) - .7, -31 + 8 * u - 5 * (a < 1), crystal=.6)
        w = span(0, 1.5); g = D * (1 + .9 * fall(w, .035)); ph = 2 * np.pi * np.cumsum(g) / SR; y = np.tanh(1.5 * np.sin(ph) * fall(w, .32)) + .55 * np.sin(2 * ph) * fall(w, .26) + .35 * np.sin(3 * ph) * fall(w, .2) + .2 * np.sin(4 * ph) * fall(w, .16)
        y = y / y.std() + .7 * (lambda x: x / x.std())(rough(len(w), 850 + k, 90, 700, 2) * fall(w, .10)); put(y * edge(len(w), .012, .5) * cut(c(f) + w), c(f), -25.5 + 7.5 * u - 6 * (a < 1), dry=.85, crystal=.35)
    # the last atom: one clear bell, then its electrons ring one by one, faster and higher, until they are a rain of light
    w = span(0, 3); y = struck(D * 16, CROTALE, 3, .06, 791) + .7 * struck(D * 20, CROTALE, 3, .05, 792) + .8 * struck(D * 8, CROTALE, 3, .05, 793) + .5 * struck(D * 24, CROTALE, 3, .04, 794); put(stereo(y * cut(atom + w), .1), atom, -21, crystal=.6)
    w = span(0, white + .03 - atom); y = np.zeros((len(w) + SR, 2)); r = np.random.default_rng(905); pitch = D * np.array((16, 20, 24, 30, 32, 40, 48, 60, 64, 80, 96))
    for u in np.sort(r.random(1500)) ** .5:
        f = pitch[int(np.clip(r.normal(1.5 + 6 * u, 2), 0, 10))]; k = span(0, r.uniform(.12, .5)); i = int(u * (len(w) - 1))
        y[i:i + len(k)] += stereo(np.sin(2 * np.pi * f * k + r.uniform(0, 6.28)) * fall(k, len(k) / SR / 5) * edge(len(k), .0015, .02), r.uniform(-1, 1) * min(1, .25 + u)) * r.lognormal(-.5, .8) * (.35 + u) * (f / 2000) ** -.4
    put(by(y[:len(w)], cut(atom + w)), atom, -22, dry=.6, crystal=.5)


def scrap(q, shot, f):
    """For a world and one of its frames: when the sound begins (film time) that everybody will know again, and the note it stands on (semitones above C)."""
    near = lambda s, frames: at(s, min([*frames] or [f], key=lambda v: abs(v - f)))
    if shot == "transistor":
        return at(shot, q["atom"]) if f > q["atom"] else near(shot, [w[0] for w in rows(q["waves"], 0, 1)]) if f > q["enter"] - 50 else at(shot, q["sheets"]), 2
    if shot == "source":
        x, y = q["clock"]; line = x[0] - 8 * np.log2(hz("A5") * (x[1] - x[0]) / max(1e-6, y[1] - y[0]) / FPS)          # where the falling line of the walls (see chamber) has come down to A5: backwards it rises
        return (at(shot, q["mainpulse"]), 10) if f > q["prepulse"] else (at(shot, float(np.clip(line, 1, LEN[shot]))), 9)
    if shot == "cleanroom":
        return (at(shot, q["hoist1"]), 7) if f > .4 * LEN[shot] else (at("plenum", q["filter"]), 2)
    if shot in ("exterior", "plenum"):
        return at("exterior", q["rim"]), 2
    return near(shot, dict(wiring=q["levels"][2:], wafer=q["sweeps"], optics=[m[0] for m in rows(q["mirrors"], 0, 0)]).get(shot, [f])) - (.04 if shot in ("wafer", "optics") else 0), dict(wiring=9, wafer=7, optics=10).get(shot, 2)


def home(put, x, q):
    """The way back up. Every world goes by once more with one short scrap of its own sound, backwards: it swells while the world comes to stand in the picture and snaps shut in the moment it falls away, and with every second one a gust goes by.
    The higher we are, the faster the scraps are played, each just so much that it stands on D or A, and the brighter the gusts. Under them the thread waits on D, and at the end the wind of the evening opens."""
    m = len(HEROES); std = lambda v: v / (v.std() + 1e-9)
    for i, (k, shot, f) in enumerate(HEROES):
        (t0, note), u = scrap(q, shot, f), i / max(1, m - 1); up = 2 ** (max((k for k in range(12) if (note + k) % 12 in (2, 9) and k < 1.6 + 8.2 * u), default=0) / 12); lift = 4 * np.sin(np.pi * min(1, .2 + .65 * u)); start = END + (k + 1) / FPS - .42; w = span(-.42, .25); n = len(w); j = (t0 + .004 - up * w) * SR; a = np.floor(j).astype(int); b = (j - a)[:, None]
        y = std(bp(x[a % N] * (1 - b) + x[(a + 1) % N] * b, 130, 4000, 1)); side = (-1) ** i * np.tanh(-w / .08); put(by(stereo(y, .5 * side), edge(n, .08, .05) * np.where(w < 0, np.exp(w / .18), fall(w, .05))), start, -17.5 + lift)
        if (m - 1 - i) % 2 == 0:
            e = gaussian_filter1d(np.where(w < 0, np.exp(w / .13), np.exp(-w / .035)), .008 * SR); c = 700 * (1 + .8 * u) * (1 + 1.2 * e / e.max()); put(by(stereo(whistle(c, 1.7 * c, 860 + i, None, .3), .8 * side), e * edge(n, .05, .05)), start, -20.5 + lift)
    top = (HEROES[-1][0] + 6) / FPS; t = span(0, top + .9); u = np.clip(t / top, 0, 1); world = 1 + .25 * np.cos(2 * np.pi * np.interp(t * FPS, np.arange(BACK + 1), WORLD))
    put(by(gale(1 + 2.2 * u, world, .7, 880, .6, .15), env(t, (0, 0), (.12, .2), (top * .75, .45), (top - .1, 1), (top + .9, 0))), END, -22)




def arc(q):
    """The loudness of the whole film: (film time, LUFS). It is led by the picture's own landmarks. Two summits, and the second one, the white, is the higher."""
    e, p, c, s, o, w, i, x = (lambda f, k=k: at(k, f) for k in ("exterior", "plenum", "cleanroom", "source", "optics", "wafer", "wiring", "transistor")); f, v, _ = map(np.asarray, q["sky"]); tip, rim = e(q["tip"]), e(q["rim"]); fast = e(f[np.argmax(v)]); out, skin, pod = p(q["filter"]), c(q["skin"]), c(q["hoist1"])
    main, full, first, last, calm = s(q["mainpulse"]), o(2), s(q["pulses"][0]), s(q["pulses"][-1]), hush(q); sw, lit = np.array(q["sweeps"], float), q["lit"]; lv = i(np.array(q["levels"], float)); blue, bell, quiet, white = gone(q), x(q["sheets"]), still(q), x(q["white"]); back = lambda k: END + k / FPS; top = HEROES[-1][0]
    a = [(0, -26.5), (tip - .5, -27), (tip + .15, -30), (tip + 1.2, -20.5), (fast, -14.5), (rim - 1, -17.5), (rim, -16.5), (rim + .35, -18), (out - 1.6, -18), (out - .1, -16), (out + .7, -18.5), (out + 2, -22), (c(q["amber"]), -21), (c(q["amber"]) + 1.5, -24), (pod - .3, -25), (pod + .15, -20), (pod + .8, -24.5),
         (skin - .1, -21), (skin + 1, -21.5), (first - .8, -19), (first - .1, -22.5), (last, -19), (s(q["hero"]), -25), (s(q["prepulse"]) - .1, -26), (s(q["prepulse"]) + .1, -23), (calm - .1, -34), (calm + .15, -43), (main - .02, -43), (main, -11.5), (main + .35, -12), (full - .1, -12.2), (full + .5, -14.5),
         (full + 1.6, -17.5), (o(.75 * LEN["optics"]), -18), (w(sw[0]) - .3, -17.5), (w(sw[1]), -15.5), (w(sw[-1] + lit), -14.3), (w(sw[-1] + lit) + 1.2, -18.5), (lv[0] - 1.1, -18), (lv[0], -14.2), (lv[1], -14), (lv[1] + 1, -17.5), (lv[2], -17), (lv[-1], -13.5), (blue - .32, -13.7), (blue, -34), (bell - .02, -35), (bell, -25.5), (bell + .5, -27), (bell + 1.5, -26),
         (quiet - 1.2, -21.5), (quiet - .5, -21.5), *[(quiet + s * (white - .05 - quiet), -26.5 + 17.9 * s ** 1.5) for s in np.linspace(0, 1, 9)], (white, -8.6), (back(0), -20), (back(2), -20), (back(.55 * top), -17.5), (back(.9 * top), -16.3), (back(top + 8), -16.8), (back((top + 2 * BACK) / 3), -21), (back(np.argmin(UP)), -27), (TOT, -26.5)]
    t, v = np.array(a).T; return np.stack([np.maximum.accumulate(t) + 1e-5 * np.arange(len(t)), v], 1)


def listing(q):
    """What sounds when, and why: film frame (first = 1), film time, sound, purpose."""
    e = lambda s, names, what, why: [(at(s, f), what if np.isscalar(names) else f"{what} {i + 1}", why) for i, f in enumerate(np.atleast_1d(np.array(names, float)))]
    c = [(0, "evening air, tyres far below, exhaust fans on D", "home: the note the film comes back to"), *e("exterior", q["tip"], "the wind holds its breath, then grows", "the fall begins"), *e("exterior", q["rim"], "rim of the hatch: a whip in both ears, a push of air", "from outside to inside"),
         *e("plenum", q["deck"], "field of fans, each with its own speed and place", "thousands of them"), *e("plenum", q["beams"], "steel goes by", "speed"), *e("plenum", q["wheel"], "seven blades around the head", "through the fan"), *e("plenum", q["filter"], "rush that opens into calm, fifths on G", "white light"),
         *e("cleanroom", [v[0] for v in rows(q["vehicles"], 0, 0, 0)], "vehicle", "passes at arm's length"), *e("cleanroom", q["amber"], "B flat and F join, the chord sinks", "yellow light"), *e("cleanroom", q["hoist1"], "pod on three pins, two latches", "weight"), *e("cleanroom", q["lamps"], "port lamps, muffled throb behind the glass", "something works in there"),
         *e("cleanroom", q["skin"], "through the glass: thump, the room is gone", "into the machine"), *e("source", q["clock"][0][0], "single droplets, after a line of falling fifths A7 to E4", "time slows down"), *e("source", q["pulses"], "small flash, A3 E3 A2 E2 A1", "each bigger than the last"), *e("source", q["hero"], "one droplet rings", "time stands still"), *e("source", q["prepulse"], "click, the droplet's notes fall", "it is flattened"),
         *e("source", q["mainpulse"], "main pulse, B flat instead of D, voices", "first summit"), *e("source", q["front"], "voices swell to the white", "the light reaches us"), *e("optics", [m[0] for m in rows(q["mirrors"], 0, 0)], "glass tone of mirror", "one note each"), *e("optics", [m[0] for m in rows(q["passes"], 0, 0)], "glass and steel go by", "speed"), *(e("wafer", q["open"], "first stroke of light, a bow that swells", "in slow motion") + e("wafer", q["sweeps"][1:], "bar of glass, stroke", "G minor, note by note") if q["sweeps"][0] - q["open"] > 3 else e("wafer", q["sweeps"], "bar of glass, stroke", "G minor, note by note")),
         *e("transistor", q["glow"][0], "the metal purr ends, every row of atoms rings as glass", "atoms turn into light"), *e("wiring", q["levels"], "copper level", "one note each, up to the leading note"), *e("wiring", [n[0] for n in rows(q["nets"], 0, 0)], "signal, a warm breath", "current"), *e("wiring", q["slip"], "copper is swallowed by a deep A", "between the last lines"), *e("transistor", q["sheets"], "one small clear bell, A5 over E6", "first light on the sheets"),
         *e("transistor", [w[0] for w in rows(q["waves"], 0, 1)], "a breath, a deep soft blow, overtones light up", "electrons, then the shells of the atom, each stronger"), (answer(q), "D major", "the answer"), *e("transistor", q["opens"], "a cold chord without a third breaks open, all voices", "the white shell opens into gold"), *e("transistor", q["atom"], "bell, then a rain of electrons", "one atom"), *e("transistor", q["white"], "silence", "the only one in the film"),
         *[(END + k / FPS, f"backwards: {s} {f:.0f}", "way back up") for k, s, f in HEROES], (END + LAND / FPS, "open air", "we rise"), (END + np.argmin(UP) / FPS, "wind lies down", "joins frame 1")]
    return "\n".join(f"{t * FPS + 1:7.1f} {t:7.2f} s  {a:66s} {b}" for t, a, b in sorted(c, key=lambda v: v[0]))


PLACES = dict(thread=thread, sky=sky, loft=loft, aisle=aisle, chamber=chamber, light=light, stage=stage, copper=copper, device=device, crystal=crystal)
FADERS = dict(thread=0.0, sky=0.0, loft=1.5, aisle=0.0, chamber=1.0, light=1.5, stage=1.5, copper=1.0, device=-1.0, crystal=0.0, home=-6.0)                 # dB: the balance between the places


def build(cues=None, only=()):
    q = {**picture(), **(cues or {})}; ring, chord = Ring(), Ring()
    desk = lambda name: lambda y, t, lufs=None, dry=1.0, **rooms: (chord if name == "thread" else ring).put(y if lufs is not None else y * db(FADERS[name]), t, None if lufs is None else lufs + FADERS[name], dry, **rooms)
    for name, place in PLACES.items():
        if not only or name in only:
            place(desk(name), q)
    rim, out, skin, main, white = at("exterior", q["rim"]), at("plenum", q["filter"]), at("cleanroom", q["skin"]), at("source", q["mainpulse"]), at("transistor", q["white"])
    blue = gone(q); doors = dict(deck=(rim - .2, out + .1, .5), aisle=(out - .3, skin - .1, .4), vessel=(skin - 2, hush(q) - .15, .5), hall=(main, blue - .36, .34), scanner=(main, blue - .36, .34), crystal=(blue - .5, white + .002, .01))
    x = ring.mix(doors); ring = Ring(x + chord.mix(doors))
    if not only or "home" in only:
        home(desk("home"), x, q)
    x = ring.bus["dry"]; t = np.arange(N) / SR; x *= (1 - ramp(t, white + .002, white + .014) * ramp(t, END + .03, END - .005))[:, None].astype(np.float32)         # the white: the only silence
    x = np.concatenate([x[-SR:], x, x[:SR]]).astype(np.float64); x = sosfilt(butter(4, 28, "high", fs=SR, output="sos"), x, axis=0)                                 # nothing under 28 Hz
    wide = env(np.arange(len(x)) / SR - 1, (at("transistor", q["atom"]), 1), (white - .3, 1.5), (white, 1.5), (END, 1))                                                    # the arrival in the white is the widest moment of the film
    mid, side = x @ (.5, .5), sosfiltfilt(butter(1, 120, "high", fs=SR, output="sos"), x @ (.5, -.5)) * wide; x = np.stack([mid + side, mid - side], 1)[SR:-SR]          # the low end alike in both ears
    if only:
        return limiter(x, db(CEILING)).astype(np.float32)
    x = ride(x, arc(q), [main, white + .006, END])
    for _ in range(2):                                                        # the limiter takes a little away, so twice
        x = limiter(x * db(np.clip(GOAL - integrated(x), -4, 4)), db(CEILING))
    return x.astype(np.float32)


def save(path, x):
    """16 bit with triangular dither, written beside the old file first."""
    r = np.random.default_rng(9); y = np.clip(np.round(x * 32767 + r.random(x.shape) - r.random(x.shape)), -32768, 32767).astype("<i2"); tmp = f"{path}.part"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes())
    os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "work/sound.wav")); ap.add_argument("--only", default="", help="places to hear alone: " + ", ".join([*PLACES, "home"])); ap.add_argument("--cues", action="store_true", help="print what sounds when, make nothing"); a = ap.parse_args()
    try:
        from post.cues import CUES as given
    except ImportError:
        given = {}
    if a.cues:
        print(listing({**picture(), **given})); sys.exit()
    x = build(given, tuple(a.only.split(",")) if a.only else ()); save(a.out, x); print(a.out, f"{len(x) / SR:.2f} s, {integrated(x):.1f} LUFS")
