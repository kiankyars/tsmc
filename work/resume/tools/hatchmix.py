"""Exterior 199-220: the calm frames (14 to 48 samples) everywhere, the picture with 144 samples only softly around the hatch.
The denoiser turned lamplight on the roof into white worms at 144 samples. hatchmix.py OUTDIR"""
import sys; sys.path.insert(0, "/Users/kian/Developer/tsmc")
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from fab import look
R = Path("/Users/kian/Developer/tsmc/work/resume/before_24dec"); A, B, out = R / "installed/exterior", R / "v3_hatch", Path(sys.argv[1])
kf = [199, 203, 213, 220]; box = np.array([[1100, 1380, 450, 590], [1080, 1400, 440, 600], [1060, 1440, 425, 640], [900, 1600, 300, 760]], float)
lf = [199, 205, 210, 213, 217]; lid = np.array([[1262, 480, 1290, 470], [1263, 481, 1293, 470], [1250, 490, 1291, 476], [1238, 489, 1293, 469], [1212, 477, 1290, 445]], float)      # upper corners of the lid
yy, xx = np.mgrid[0:1080, 0:2560].astype(np.float32)
for f in range(199, 221):
    n = f"{f:05d}.exr"; a, b = (look.read_exr(d / n)["rgb"].astype(np.float32) for d in (A, B)); x0, x1, y0, y1 = (np.interp(f, kf, box[:, k]) for k in range(4)); m = nd.gaussian_filter(((xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)).astype(np.float32), 14)
    lx, ly, rx, ry = (np.interp(f, lf, lid[:, k]) for k in range(4)); up = (ly + (ry - ly) / (rx - lx) * (xx - lx)) - yy
    gone = np.clip((up - 1) / 4, 0, 1) * np.clip((xx - (lx - 12)) / 10, 0, 1) * np.clip(((rx + 45) - xx) / 20, 0, 1) * (1 - np.clip((f - 213) / 4, 0, 1)); m = (m * (1 - gone))[..., None]
    y = (a * (1 - m) + b * m).astype(np.float32); assert np.isfinite(y).all(); look.write_exr(out / n, y, 15)
