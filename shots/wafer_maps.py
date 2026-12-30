"""Shot 6: everything that ends up in an image. Chip maps in nested texel sizes, packed in two atlases, and two colour tables.

Levels k = 0..2 (57.15, 19.05, 6.35 um per texel) hold a whole field and repeat over the wafer.
Levels k = 3.. (2.117 um and down, always a third) hold only the ground the camera flies over.
"""
import hashlib, inspect, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work/assets/wafer"
TAU0, RATIO, FIELD_LEVELS = 57.15, 3.0, 3
BLEND_LO, BLEND_HI = 1.2, 2.2                                   # a level is pure below 1.2 texels per pixel footprint, gone above 2.2


def tau(k):
    return TAU0 / RATIO ** k


# ------------------------------------------------------------------ colour tables
_lam = np.arange(380.0, 781.0, 2.0)


def _g(x, m, s1, s2):
    return np.exp(-.5 * ((x - m) * np.where(x < m, s1, s2)) ** 2)


# Wyman, Sloan and Shirley 2013: fit of the CIE 1931 observer
_XYZ = np.stack([.362 * _g(_lam, 442.0, .0624, .0374) + 1.056 * _g(_lam, 599.8, .0264, .0323) - .065 * _g(_lam, 501.1, .0490, .0382),
                 .821 * _g(_lam, 568.8, .0213, .0247) + .286 * _g(_lam, 530.9, .0613, .0322),
                 1.217 * _g(_lam, 437.0, .0845, .0278) + .681 * _g(_lam, 459.0, .0385, .0725)])
_M = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]])


def _planck(T):
    l = _lam * 1e-9
    b = 1 / l ** 5 / (np.exp(1.438777e-2 / (l * T)) - 1)
    return b / b.max()


ILL = _planck(6200.0)
_rgbw = (_M @ _XYZ) * ILL                                       # (3, lambda)
_white = _rgbw.sum(1)                                           # so that all wavelengths together give 1, 1, 1


def _gamut(c):
    """Real spectral light is outside the display gamut: lift the negative parts toward grey, keep the luminance."""
    y = np.maximum(c @ np.array([.2126, .7152, .0722]), 0)[..., None]
    lo = c.min(-1, keepdims=True)
    k = np.where(lo < 0, y / np.maximum(y - lo, 1e-9), 1.0)
    return np.maximum(y + (c - y) * k, 0)


BAND_Q, BAND_W, BAND_QMAX, BAND_DLO, BAND_DHI = 2048, 48, 6.0, .012, 1.2
CROSS = .16


def band_table():
    """Light of all orders for q = d |s| (um) and lamp width dq = d ds (um): rows are log dq, columns q. White lamp = 1."""
    q = (np.arange(BAND_Q) + .5) / BAND_Q * BAND_QMAX
    dq = BAND_DLO * (BAND_DHI / BAND_DLO) ** ((np.arange(BAND_W) + .5) / BAND_W)
    lam = np.arange(380, 760, 1.0)
    S = np.stack([np.interp(lam, _lam, _rgbw[i]) for i in range(3)], 1); S /= S.sum(0)
    C = np.concatenate([np.zeros((1, 3)), np.cumsum(S, 0)])     # cumulative over wavelength
    cum = lambda l: np.stack([np.interp(l, np.r_[380, lam + 1], C[:, i]) for i in range(3)], -1)
    out = np.zeros((BAND_W, BAND_Q, 3))
    for j, w in enumerate(dq):
        for m in range(1, 16):
            wm = 1.0 / m ** 1.5
            soft = 0
            for t, a in ((-.32, .25), (0, .5), (.32, .25)):     # rounded band edges
                c = q + t * w
                soft = soft + a * (cum((c + w / 2) / m * 1000) - cum((c - w / 2) / m * 1000))
            out[j] += wm * soft
    out = _gamut(out)
    y = out @ np.array([.2126, .7152, .0722])                   # a camera's colour channels overlap: no pure spectral primaries
    return (out + CROSS * (y[..., None] - out)).astype(np.float32)


FILM_N, FILM_MAX = 1024, 900.0


def film_table():
    """Colour of polished silicon under a clear film (index 1.46 rising to the blue), thickness 0..900 nm, straight view."""
    sl = [380, 390, 400, 410, 420, 430, 440, 450, 460, 470, 480, 490, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 740, 780]
    sn = [6.55, 5.98, 5.57, 5.30, 5.09, 4.93, 4.79, 4.68, 4.58, 4.49, 4.42, 4.35, 4.30, 4.19, 4.11, 4.05, 3.99, 3.94, 3.90, 3.86, 3.83, 3.80, 3.77, 3.73, 3.69]
    sk = [.89, .47, .39, .27, .21, .16, .13, .11, .09, .08, .07, .06, .055, .045, .037, .031, .027, .024, .021, .018, .016, .014, .012, .009, .007]
    ns = np.interp(_lam, sl, sn) - 1j * np.interp(_lam, sl, sk)
    um = _lam / 1000
    n1 = 1.60 + .0085 / um ** 2                                 # a silicon oxynitride: more colour than plain oxide
    d = (np.arange(FILM_N) + .5) / FILM_N * FILM_MAX
    r01, r12 = (1 - n1) / (1 + n1), (n1 - ns) / (n1 + ns)
    b = 2 * np.pi * n1 * d[:, None] / _lam
    r = (r01 + r12 * np.exp(-2j * b)) / (1 + r01 * r12 * np.exp(-2j * b))
    R = np.abs(r) ** 2
    return _gamut(R @ (_rgbw / _white[:, None]).T).astype(np.float32)[None]


# ------------------------------------------------------------------ which ground each level must hold
def ground_boxes(cam, frames, n_levels, px=2560, aspect=1080 / 2560, sensor=36.0):
    """-> {level: (x0, x1, y0, y1)} in um relative to the landing point."""
    box = {}
    for f in frames:
        s = cam(f)
        rt = np.cross(s["fwd"], s["up"])
        u, v = np.meshgrid(np.linspace(-.515, .515, 41), np.linspace(-.515, .515, 21) * aspect)
        d = s["fwd"] + (u[..., None] * rt + v[..., None] * s["up"]) * sensor / s["lens"]
        ok = d[..., 2] < -1e-3
        t = np.where(ok, -s["loc"][2] / np.where(ok, d[..., 2], -1), np.nan)
        P = s["loc"][:2] + t[..., None] * d[..., :2]
        foot = t * np.linalg.norm(d, axis=-1) * sensor / s["lens"] / px * 1000
        for k in range(FIELD_LEVELS, n_levels):
            m = ok & (foot < BLEND_HI * 1.06 * tau(k))
            if m.any():
                p = P[m] * 1000
                b = (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
                box[k] = b if k not in box else (min(b[0], box[k][0]), max(b[1], box[k][1]), min(b[2], box[k][2]), max(b[3], box[k][3]))
    # round outward to a coarse grid, so small changes of the camera do not repaint anything
    for k, b in box.items():
        g = 96 * tau(k)
        box[k] = (math.floor(b[0] / g) * g, math.ceil(b[1] / g) * g, math.floor(b[2] / g) * g, math.ceil(b[3] / g) * g)
    return box


# ------------------------------------------------------------------ painting and packing
def _enc(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def _save(path, a):
    """a: (h, w, 4) uint8, bottom row first."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    tmp = path.with_name(f".{os.getpid()}_{path.name}")          # several renderers may paint at once: whole files only
    Image.fromarray(a[::-1]).save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, path)


def _pack(c):
    A = np.concatenate([_enc(c.rgb), np.ones((c.h, c.w, 1), np.float32)], -1)
    B = np.concatenate([np.clip(c.pit, 0, 1), np.clip(c.eff, 0, 1)], -1)
    q = lambda x: (x * 255 + .5).astype(np.uint8)
    return q(A), q(B)


def _shelf(sizes, width, pad=4):
    """Place rectangles left to right on shelves. -> positions, height"""
    pos, x, y, h = [], 0, 0, 0
    for w_, h_ in sizes:
        if x + w_ > width:
            x, y, h = 0, y + h + pad, 0
        pos.append((x, y)); x += w_ + pad; h = max(h, h_)
    return pos, y + h


def build_maps(cam, frames=(1, 132), n_levels=8, quality=1.0, log=print):
    """Paint (or reuse) the atlases. -> dict with file names and, per level, the affine map from um to atlas texels."""
    from shots import wafer_chip as chip, wafer_paint as paint, wafer_top as top
    OUT.mkdir(parents=True, exist_ok=True)
    boxes = ground_boxes(cam, np.arange(frames[0], frames[1] + .01, 1.0), n_levels)
    src = "".join(inspect.getsource(m) for m in (chip, paint)) + inspect.getsource(_pack) + inspect.getsource(_shelf) + inspect.getsource(build_maps)
    src += json.dumps([[int(round(v / tau(k))) for v in b] for k, b in sorted(boxes.items())]) + str((n_levels, quality, chip.LX, chip.LY)) + top.key() + "".join(inspect.getsource(q) for q in (top.paint_straps, top.shade, top.bus, top.dummy, top.tones)) + str((top.TALL, top.LIGHT, top.PAD_R, top.EDGE, top.LIT, top.DIM))
    key = hashlib.sha1(src.encode()).hexdigest()[:10]
    meta = OUT / f"maps_{key}.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        if all((OUT / v).exists() for v in m["files"].values()):
            return m
    log(f"[wafer] painting maps {key}")
    G = 3                                                       # guard texels around each tile
    tiles, lev = {"F": [], "P": []}, []
    for k in range(n_levels):
        t = tau(k)
        if k < FIELD_LEVELS:
            w, h = int(round(chip.W / t)), int(round(chip.H / t))
            tx, ty = chip.W / w, chip.H / h                     # whole number of texels per field
            fine = max(1, FIELD_LEVELS - 1 - k)
            c = chip.paint(paint.Canvas(0, 0, chip.W / w, w, int(math.ceil(chip.H / (chip.W / w))) + 1))
            for nm in ("rgb", "pit", "eff"):
                a = getattr(c, nm)[:h]
                setattr(c, nm, np.pad(a, ((G, G), (G, G), (0, 0)), mode="wrap"))
            c.h, c.w = h + 2 * G, w + 2 * G
            x0, y0 = -G * tx, -G * ty
            kind, tx_ = "F", (tx, ty)
        else:
            if k not in boxes:
                continue
            b = boxes[k]
            i0, i1 = int(math.floor(b[0] / t)) - 4, int(math.ceil(b[1] / t)) + 4
            j0, j1 = int(math.floor(b[2] / t)) - 4, int(math.ceil(b[3] / t)) + 4
            x0, y0 = i0 * t, j0 * t                             # relative to the landing point
            c = chip.paint(paint.Canvas(chip.LX + x0, chip.LY + y0, t, i1 - i0, j1 - j0))
            kind, tx_ = "P", (t, t)
        A, B = _pack(c)
        tiles[kind].append((k, A, B))
        lev.append(dict(k=k, kind=kind, x0=x0, y0=y0, tx=tx_[0], ty=tx_[1], w=A.shape[1], h=A.shape[0]))
        log(f"[wafer]   level {k}: {t:.4f} um, {A.shape[1]} x {A.shape[0]}")
        del c
    files, size = {}, {}
    for kind, tl in tiles.items():
        width = max(12000 if kind == "P" else 0, max(a.shape[1] for _, a, _ in tl))
        order = sorted(range(len(tl)), key=lambda i: -tl[i][1].shape[0])
        pos, hh = _shelf([(tl[i][1].shape[1], tl[i][1].shape[0]) for i in order], width)
        width = max(p[0] + tl[i][1].shape[1] for p, i in zip(pos, order))
        for which, nm in ((1, "rgb"), (2, "grat")):
            at = np.zeros((hh, width, 4), np.uint8)
            for p, i in zip(pos, order):
                a = tl[i][which]; at[p[1]:p[1] + a.shape[0], p[0]:p[0] + a.shape[1]] = a
            fn = f"{kind}_{nm}_{key}.png"; _save(OUT / fn, at); files[f"{kind}_{nm}"] = fn
        size[kind] = (width, hh)
        for p, i in zip(pos, order):
            l = next(q for q in lev if q["k"] == tl[i][0]); l["ox"], l["oy"] = p
        log(f"[wafer]   atlas {kind}: {width} x {hh}")
    m = dict(files=files, size=size, levels=lev, n=n_levels)
    tmp = meta.with_name(f".{os.getpid()}_{meta.name}")
    tmp.write_text(json.dumps(m)); os.replace(tmp, meta)
    keep = {q.stem[5:] for q in sorted(OUT.glob("maps_*.json"), key=lambda q: -q.stat().st_mtime)[:3]}
    for old in OUT.glob("*_*.*"):                               # a few newest sets stay: another render may still read them
        if any(old.name.startswith(p) for p in ("F_", "P_", "maps_")) and not any(k in old.name for k in keep):
            old.unlink()
    return m


if __name__ == "__main__":
    from shots.wafer_time import Camera
    b = ground_boxes(Camera(), np.arange(1, 133.0), 9)
    tot = 0
    for k, v in sorted(b.items()):
        w, h = (v[1] - v[0]) / tau(k), (v[3] - v[2]) / tau(k); tot += w * h
        print(k, round(tau(k), 4), "um  box", [round(q, 1) for q in v], "texels", int(w), int(h))
    print("path texels (M)", tot / 1e6)
