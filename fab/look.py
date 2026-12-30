"""From linear render to finished picture: glare, tone mapping, colour, vignette, grain."""
import functools
from pathlib import Path
import numpy as np

import numba as nb
import OpenEXR
import scipy.fft as sfft

DEFAULT = dict(exposure=0.0, wb=(1.0, 1.0, 1.0), look="AgX - Medium High Contrast", sat=1.0, bloom=0.045, bloom_radius=1.0, streak=0.0,
               vignette=0.12, grain=0.010, lift=(0.0, 0.0, 0.0), gain=(1.0, 1.0, 1.0), ca=0.0, sharpen=0.0)


# ------------------------------------------------------------------- EXR in/out
def read_exr(path):
    """-> dict(rgb=(h,w,3) float32, depth=(h,w)|None, vec=(h,w,4)|None)"""
    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = {k: v.pixels for p in f.parts for k, v in p.channels.items()}
    def pick(*suffixes):
        for s in suffixes:
            for k in ch:
                if k == s or k.endswith("." + s):
                    return ch[k]
        return None
    out = {}
    if "R" in ch:
        out["rgb"] = np.stack([ch["R"], ch["G"], ch["B"]], -1).astype(np.float32)
    else:
        out["rgb"] = np.stack([pick(f"Combined.{c}") for c in "RGB"], -1).astype(np.float32)
    z = pick("Depth.Z", "Depth.V", "Z")
    out["depth"] = None if z is None else z.astype(np.float32)
    v = [pick(f"Vector.{c}") for c in "XYZW"]
    out["vec"] = None if v[0] is None else np.stack(v, -1).astype(np.float32)
    return out


def write_exr(path, rgb, level=None):
    """level: None = exact; 15 = a third of the size, on average a tenth of an 8-bit step off after grading (for finished frames)."""
    a = np.ascontiguousarray(rgb.astype(np.float16))
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION if level is None else OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage}
    if level is not None:
        hdr["dwaCompressionLevel"] = float(level)
    with OpenEXR.File(hdr, {"RGB": a}) as f:
        f.write(str(path))


# ------------------------------------------------------------------------ glare
@functools.lru_cache(maxsize=8)
def _psf(h, w, radius, streak):
    """Camera glare: a sum of falloffs (halo) plus faint aperture streaks, normalised, as an FFT."""
    H, W = sfft.next_fast_len(h + h // 2, real=True), sfft.next_fast_len(w + w // 4, real=True)
    y = np.minimum(np.arange(H), H - np.arange(H))[:, None].astype(np.float32)
    x = np.minimum(np.arange(W), W - np.arange(W))[None].astype(np.float32)
    s = h / 1080 * radius
    r2 = x * x + y * y
    k = np.zeros((H, W), np.float32)
    for sig, a in ((3, 0.36), (10, 0.26), (34, 0.2), (110, 0.12), (300, 0.06)):
        g = np.exp(-r2 / (2 * (sig * s) ** 2)); k += a * g / g.sum()
    if streak > 0:
        yy = (np.arange(H) - H * (np.arange(H) > H // 2)).astype(np.float32)[:, None]
        xx = (np.arange(W) - W * (np.arange(W) > W // 2)).astype(np.float32)[None]
        st = np.zeros_like(k)
        for a in np.radians([12, 72, 132]):                       # 6-point star from a 6-blade iris
            u, v = xx * np.cos(a) + yy * np.sin(a), -xx * np.sin(a) + yy * np.cos(a)
            st += np.exp(-np.abs(u) / (46 * s)) * np.exp(-v * v / (2 * (0.8 * s) ** 2))
        k = (1 - streak) * k + streak * st / st.sum()
    return H, W, sfft.rfft2(k, workers=4)


def glare(rgb, amount, radius=1.0, streak=0.0, clip=400.0):
    if amount <= 0:
        return rgb
    h, w, _ = rgb.shape
    H, W, K = _psf(h, w, radius, streak)
    src = np.minimum(rgb, clip)
    pad = np.pad(src, ((0, H - h), (0, W - w), (0, 0)), mode="constant")
    g = sfft.irfft2(sfft.rfft2(pad, axes=(0, 1), workers=4) * K[..., None], s=(H, W), axes=(0, 1), workers=4)[:h, :w]
    return rgb * (1 - amount) + g.astype(np.float32) * amount


# ----------------------------------------------------------------- tone mapping
@functools.lru_cache(maxsize=8)
def _ocio(look):
    import bpy, PyOpenColorIO as ocio
    root = next(p for p in Path(bpy.__file__).resolve().parents if p.name == "site-packages")
    cfg = ocio.Config.CreateFromFile(str(next(root.glob("bpy/*/datafiles/colormanagement/config.ocio"))))
    vt = ocio.DisplayViewTransform(src="Linear Rec.709", display="sRGB", view="AgX")
    lv = ocio.LegacyViewingPipeline()
    lv.setDisplayViewTransform(vt)
    if look and look != "None":
        lv.setLooksOverrideEnabled(True); lv.setLooksOverride(look)
    return lv.getProcessor(cfg).getDefaultCPUProcessor()


def tonemap(rgb, look):
    a = np.ascontiguousarray(np.maximum(rgb, 0).astype(np.float32))
    _ocio(look).applyRGB(a)
    return np.clip(a, 0, 1)


@nb.njit(nogil=True, fastmath=True, cache=True)
def _finish(img, sat, vig, grain, noise, lift, gain):
    h, w, _ = img.shape
    out = np.empty_like(img)
    for y in range(h):
        v = (y + 0.5) / h * 2 - 1
        for x in range(w):
            u = (x + 0.5) / w * 2 - 1
            f = 1 - vig * min(1.0, (u * u * 0.8 + v * v * 0.35)) ** 1.5
            r, g, b = img[y, x, 0], img[y, x, 1], img[y, x, 2]
            l = 0.2126 * r + 0.7152 * g + 0.0722 * b
            n = noise[y, x] * grain * (0.35 + 1.3 * np.sqrt(max(l, 0.0)) * (1 - l) + 0.25 * (1 - l))
            for c, q in enumerate((r, g, b)):
                q = l + (q - l) * sat
                q = lift[c] + q * (gain[c] - lift[c])
                q = q * f + n
                out[y, x, c] = 0.0 if q < 0 else (1.0 if q > 1 else q)
    return out


def _grain(h, w, seed):
    """Fine film grain: slightly soft, no fixed pattern."""
    from scipy.ndimage import gaussian_filter
    n = np.random.default_rng(seed).standard_normal((h, w)).astype(np.float32)
    n = 0.55 * n + 0.45 * gaussian_filter(n, 0.9 * h / 1080 + 0.15, truncate=2) * 2.6
    return n / n.std()


def grade(rgb, g=None, frame=0):
    """Linear Rec.709 float -> display-ready float 0..1."""
    p = {**DEFAULT, **(g or {})}
    x = rgb * (2.0 ** p["exposure"]) * np.asarray(p["wb"], np.float32)
    x = glare(np.nan_to_num(x, nan=0.0, posinf=400.0), p["bloom"], p["bloom_radius"], p["streak"])
    if p["ca"] > 0:
        x = _ca(x, p["ca"])
    x = tonemap(x, p["look"])
    if p["sharpen"] > 0:
        from scipy.ndimage import gaussian_filter
        x = x + p["sharpen"] * (x - gaussian_filter(x, (0.9, 0.9, 0)))
    h, w, _ = x.shape
    return _finish(x.astype(np.float32), p["sat"], p["vignette"], p["grain"], _grain(h, w, 7919 * (frame + 1000)) if p["grain"] else np.zeros((h, w), np.float32),
                   np.asarray(p["lift"], np.float32), np.asarray(p["gain"], np.float32))


def _ca(x, amt):
    """Lateral chromatic aberration: red and blue scaled very slightly apart. amt in pixels at the frame edge."""
    from scipy.ndimage import map_coordinates
    h, w, _ = x.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = x.copy()
    for c, s in ((0, 1), (2, -1)):
        k = 1 + s * amt / (w / 2)
        out[..., c] = map_coordinates(x[..., c], [(yy - h / 2) * k + h / 2, (xx - w / 2) * k + w / 2], order=1, mode="nearest")
    return out


def save_png(path, img, bits=8):
    from PIL import Image
    if bits == 8:
        d = np.random.default_rng(1).random(img.shape, np.float32) - 0.5
        Image.fromarray(np.clip(img * 255 + 0.5 + d * 0.5, 0, 255).astype(np.uint8)).save(path, compress_level=3)
    else:
        raise ValueError("use write_exr for deeper files")
