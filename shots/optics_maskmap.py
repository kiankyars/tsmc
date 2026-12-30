"""Bakes the reticle's pattern once: the same die the next shot prints, mirrored and four times larger.

Result in work/assets/optics: reticle_a.png (R mirror reflectance, G reflectance under the slit, B sheen strength) and
reticle_b.png (R, G pitch codes of the x and y gratings, B share of the x grating). 20 texels per mm, 152 mm square.
"""
import glob, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ni

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work/assets/optics"
PPM, SIZE = 20, 152
N = PPM * SIZE
FX, FY = 132, 104                                               # printed field: scan direction x, slit direction y (mm)


def field():
    """Die maps from the wafer shot, bump pads removed. -> (h=slit, w=scan, 4) floats 0..1"""
    g = np.asarray(Image.open(sorted(glob.glob(str(ROOT / "work/assets/wafer/F_grat*.png")))[0]))
    g = g[g.shape[0] - 5203:, :4100].astype(np.float32) / 255
    out = g.copy()
    disc = np.hypot(*np.mgrid[-7:8, -7:8]) <= 7.2
    for c in (2, 3):                                            # pads are round holes in the strength channels
        a = g[..., c]; cl = ni.grey_closing(a, footprint=disc); hole = ni.binary_opening((cl - a) > .10, structure=np.hypot(*np.mgrid[-3:4, -3:4]) <= 3.3)
        hole = ni.binary_dilation(hole, iterations=3); out[..., c] = np.where(hole, cl, a)
    return np.rot90(out[:, ::-1], 1)                            # mirrored, long side along x


def main():
    f = field(); h, w = FY * PPM, FX * PPM
    im = lambda a, r: np.asarray(Image.fromarray(a).resize((w, h), r))
    ex, ey = im(f[..., 2].copy(), Image.BOX), im(f[..., 3].copy(), Image.BOX)
    px, py = im(f[..., 0].copy(), Image.NEAREST), im(f[..., 1].copy(), Image.NEAREST)
    rng = np.random.default_rng(4)
    e = np.maximum(ex, ey); mem = np.clip((ex - .30) / .35, 0, 1)
    cloud = ni.gaussian_filter(rng.normal(0, 1, (h // 8, w // 8)), 3); cloud = np.asarray(Image.fromarray((cloud / cloud.std()).astype(np.float32)).resize((w, h), Image.BICUBIC))
    vis = .30 - .10 * mem + .16 * (e - .3) + .010 * cloud           # to the eye: a dark mirror, blocks a shade apart
    euv = np.clip(.62 - .36 * mem + .55 * (.35 - e) + .03 * cloud, .06, 1)
    fine = e - ni.gaussian_filter(e, 6); vis = np.clip(vis + .20 * fine, .10, .5); euv = np.clip(euv + .55 * fine, .04, 1)
    A = np.zeros((N, N, 3), np.float32); B = np.zeros((N, N, 3), np.float32)
    A[..., 0], A[..., 1], A[..., 2] = .27, .05, 0                   # absorber everywhere outside
    B[...] = (.35, .35, .5)
    x0, y0 = (N - w) // 2, (N - h) // 2
    b = 3 * PPM; A[y0 - b:y0 + h + b, x0 - b:x0 + w + b] = (.045, .0, 0)    # the black border, etched to the glass
    A[y0:y0 + h, x0:x0 + w] = np.stack([vis, euv, np.clip(.25 + 1.1 * e, 0, 1)], -1)
    B[y0:y0 + h, x0:x0 + w] = np.stack([px, py, ex / np.maximum(ex + ey, 1e-3)], -1)
    # marks, barcode, lettering
    m = Image.new("L", (N, N), 0); d = ImageDraw.Draw(m); mm = lambda *v: [q * PPM for q in v]
    def cross(x, y, r, t):
        d.rectangle(mm(x - r, y - t, x + r, y + t), fill=255); d.rectangle(mm(x - t, y - r, x + t, y + r), fill=255)
    for sx in (5.2, SIZE - 5.2):
        for sy in (5.2, SIZE - 5.2):
            cross(sx, sy, 2.6, .16); d.rectangle(mm(sx - 3.6, sy - 3.6, sx + 3.6, sy + 3.6), outline=255, width=3)
    for sx in (SIZE / 2, 32, SIZE - 32):
        for sy in (15.5, SIZE - 15.5):
            for i in range(12):
                d.rectangle(mm(sx - 4.4 + i * .8, sy - 1.8, sx - 4.0 + i * .8, sy + 1.8), fill=210)
            cross(sx + 8.6, sy, 1.7, .12)
    for sy in (28, 60, 92, 124):                                    # fiducials beside the field
        for sx in (3.4, SIZE - 3.4):
            for i in range(6):
                d.rectangle(mm(sx - 1.6, sy - 2.4 + i * .8, sx + 1.6, sy - 2.0 + i * .8), fill=210)
    x = 44.0
    for i in range(46):                                             # barcode
        wd = (.18, .30, .52)[rng.integers(3)]; d.rectangle(mm(x, 5.0, x + wd, 10.0), fill=230); x += wd + (.20, .34)[rng.integers(2)]
    ft = ImageFont.truetype("/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", int(3.4 * PPM))
    t = Image.new("L", (N, N), 0); ImageDraw.Draw(t).text((x * PPM + 40, 5.6 * PPM), "RD-0417  L02  4X", font=ft, fill=235)
    ImageDraw.Draw(t).text((44 * PPM, (SIZE - 10.6) * PPM), "S/N  7F3 0932", font=ft, fill=235)
    k = np.maximum(np.asarray(m, np.float32), np.asarray(t.transpose(Image.FLIP_TOP_BOTTOM).transpose(Image.FLIP_TOP_BOTTOM), np.float32)) / 255
    A[..., 0] = A[..., 0] * (1 - k) + .56 * k; A[..., 1] = np.maximum(A[..., 1], k)
    A = ni.gaussian_filter(A, (.45, .45, 0))
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8)).save(OUT / "reticle_a.png"); Image.fromarray((np.clip(B, 0, 1) * 255 + .5).astype(np.uint8)).save(OUT / "reticle_b.png")


if __name__ == "__main__":
    main()
