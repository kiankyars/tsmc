"""Scale bar in the style of an electron micrograph, driven by the real width of the view, plus one quiet line of text."""
import functools, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
UNITS = ((1e3, "km"), (1.0, "m"), (1e-2, "cm"), (1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm"))


def nice(width_m, px_w, lo=150, hi=380):
    """Largest 1-2-5 length that fits. -> (length in m, bar length in px)"""
    e = math.floor(math.log10(width_m * hi / px_w))
    for m in (5, 2, 1):
        v = m * 10.0 ** e
        if v / width_m * px_w <= hi:
            return v, v / width_m * px_w
    v = 10.0 ** e
    return v, v / width_m * px_w


def label(v):
    if 0.1 <= v < 1:                                              # 10, 20, 50 cm read better than 0.1 m
        return f"{v * 100:.0f} cm"
    if v < 9e-11:                                                 # inside an atom: picometres
        return f"{v * 1e12:.0f} pm" if v > .9e-12 else f"{v * 1e12:.1f} pm"
    if v < 9e-10:
        return f"{v * 1e9:.1f} nm"
    for u, n in UNITS:
        if n == "cm":
            continue
        if v >= u * 0.999:
            return f"{v / u:.0f} {n}"
    return f"{v * 1e9:.1f} nm"


@functools.lru_cache(maxsize=256)
def _text(s, size, face):
    f = ImageFont.truetype(FONT, size * 4, index=face)
    b = f.getbbox(s, anchor="ls")
    im = Image.new("L", (b[2] + 16, size * 4 * 2), 0)
    ImageDraw.Draw(im).text((4, size * 6), s, font=f, fill=255, anchor="ls")
    a = np.asarray(im, np.float32) / 255
    h, w = a.shape[0] // 4 * 4, a.shape[1] // 4 * 4
    return a[:h, :w].reshape(h // 4, 4, w // 4, 4).mean((1, 3))     # baseline sits at 0.75 of the height


def _face(weight):
    want = {"medium": "Medium", "light": "Light", "regular": "Regular"}[weight]
    for i in range(14):
        try:
            if ImageFont.truetype(FONT, 20, index=i).getname()[1] == want:
                return i
        except OSError:
            break
    return 0


FACE = {k: _face(k) for k in ("regular", "medium", "light")}


def _stamp(mask, a, x, base, k=1.0):
    """Paste text (or any mask) with sub-pixel x, baseline at `base`."""
    h, w = a.shape
    y0 = int(round(base - h * 0.75)); xi = int(math.floor(x)); fx = x - xi
    s = np.pad(a, ((0, 0), (0, 1))) * (1 - fx) + np.pad(a, ((0, 0), (1, 0))) * fx
    H, W = mask.shape
    x1, y1 = min(W, xi + w + 1), min(H, y0 + h)
    if xi >= 0 and y0 >= 0 and x1 > xi and y1 > y0:
        mask[y0:y1, xi:x1] = np.maximum(mask[y0:y1, xi:x1], s[: y1 - y0, : x1 - xi] * k)


def _rect(mask, x0, x1, y0, y1, k=1.0):
    """Anti-aliased rectangle."""
    H, W = mask.shape
    cov = lambda a, b, n: np.clip(np.minimum(np.arange(n) + 1, b) - np.maximum(np.arange(n), a), 0, 1)
    mask[:] = np.maximum(mask, (cov(y0, y1, H)[:, None] * cov(x0, x1, W)[None]).astype(np.float32) * k)


LENGTH = [None]                                         # the length shown last: it stays as long as it fits, so that the unit never swings back and forth


def overlay(h, w, width_m, text, bar_alpha=1.0, text_alpha=1.0, tens=False):
    """-> (h_strip, w) alpha masks for bar and text in the bottom strip of the frame, and its top row. Call it frame after frame, in order."""
    s = h / 1080
    top = int(h - 230 * s)
    bar, txt = np.zeros((h - top, w), np.float32), np.zeros((h - top, w), np.float32)
    x0, y = 76 * s, 122 * s
    if width_m and bar_alpha > 0:
        v, L = nice(width_m, w, 190 * s, 480 * s); old = LENGTH[0]; low = 165 * s
        if tens:                                        # a fast fall: the bar only changes by tens and grows from short to long in between, a calm stroke instead of a flicker of numbers
            v = 10.0 ** math.floor(math.log10(width_m * 480 * s / w) + 1e-6); L = v / width_m * w; low = 47 * s
        if old and low <= old / width_m * w <= 500 * s: v, L = old, old / width_m * w
        LENGTH[0] = v
        t = max(1.0, 2.6 * s)
        _rect(bar, x0, x0 + L, y, y + t)
        for x in (x0, x0 + L - t):
            _rect(bar, x, x + t, y - 9 * s, y + t + 9 * s)
        _stamp(bar, _text(label(v), int(round(30 * s)), FACE["medium"]), x0 + L + 22 * s, y + 12 * s)
    if text and text_alpha > 0:
        _stamp(txt, _text(text, int(round(32 * s)), FACE["medium"]), x0 - 1 * s, y + 58 * s)
    return bar * bar_alpha, txt * text_alpha, top


def busy(l):
    """How restless and bright the ground under the words is, 0..1."""
    return float(np.clip((l.std() - .05) / .13 + (l.mean() - .30) / .5, 0, 1))


def paint(img, mask, top, ink, rough=0.0):
    """ink: near white (1) or near black (0), see post/ink.py; in between only for the few frames in which it changes. A soft shade nobody notices keeps it readable."""
    from scipy.ndimage import gaussian_filter
    if mask.max() <= 0:
        return img
    s = img.shape[0] / 1080; r = img[top:]
    near, wide = np.clip(gaussian_filter(mask, 5 * s) * 2.2, 0, 1), np.clip(gaussian_filter(mask, 26 * s) * 3.2, 0, 1)
    k = (1 - (1 - (.40 + .22 * rough) * near) * (1 - (.24 + .30 * rough) * wide))[..., None]; dark, light = max(0.0, 2 * ink - 1), max(0.0, 1 - 2 * ink)
    ground = gaussian_filter(r.mean(-1), 7 * s) if light else None
    r = r * (1 - k * dark); r = r + (1 - r) * k * .75 * light
    if light:                                           # black letters over something black (the skirting of a machine): the paler the glow close to them, the darker the ground right behind
        g = np.clip((.36 - ground) / .22, 0, 1); g = g * g * (3 - 2 * g); c = (r * wide[..., None]).sum((0, 1)); c = .80 * (.35 + .65 * c / max(float(c.max()), 1e-6)); r = r + np.maximum(c - r, 0) * (.88 * light * g * np.clip(gaussian_filter(mask, 6 * s) * 3.2, 0, 1))[..., None]
    a = mask[..., None]
    img[top:] = r * (1 - a) + (.06 + .90 * ink) * a
    return img
