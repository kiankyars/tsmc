"""Top metal seen straight down, for the end of shot 6.

  WIRING_MODE=albedo .venv/bin/python -m fab.cli still wiring --frames 1 --scale 1.6 --spp 32 --tag plate_albedo --mblur off
  WIRING_MODE=height .venv/bin/python -m fab.cli still wiring --frames 1 --scale 1.6 --spp 8  --tag plate_height --mblur off
  .venv/bin/python -m shots.wiring_plate
Writes work/assets/wiring/top_metal.png (16 bit, linear colour), top_metal_height.png (16 bit) and top_metal.json.
"""
import json, struct, zlib
from pathlib import Path
import numpy as np
from fab.look import read_exr

ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "work/preview/wiring", ROOT / "work/assets/wiring"


def png16(path, a):
    """16-bit PNG, grey (h,w) or colour (h,w,3), values 0..1."""
    a = np.clip(np.asarray(a, np.float64) * 65535 + .5, 0, 65535).astype(">u2")
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1).view(np.uint8).reshape(h, -1)], 1).tobytes()
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2 if a.ndim == 3 else 0, 0, 0, 0))
                           + ch(b"IDAT", zlib.compress(raw, 5)) + ch(b"IEND", b""))


def main():
    from shots.wiring_lib import LV, Z_TOP
    from shots import wiring as shot
    rgb = read_exr(SRC / "_exr_plate_albedo/00001.exr")["rgb"]; z = read_exr(SRC / "_exr_plate_height/00001.exr")["rgb"][..., 0]
    h, w = z.shape; lo = 1.0
    DST.mkdir(parents=True, exist_ok=True)
    png16(DST / "top_metal.png", rgb); png16(DST / "top_metal_height.png", np.clip((z - lo) / (Z_TOP - lo), 0, 1))
    json.dump(dict(width_um=60.0, height_um=60.0 * h / w, pixels=[w, h], um_per_pixel=60.0 / w, colour="linear Rec.709 albedo, 16 bit (load as Non-Color)",
                   height_map="top_metal_height.png", height_um_at_0=lo - Z_TOP, height_um_at_1=0.0, height_zero="top surface of the top metal",
                   metallic=1.0, roughness=[.09, .24],
                   levels_um_below_top={f"M{n}": round(Z_TOP - LV[n].z1, 3) for n in (15, 14, 13, 12)},
                   orientation="image up = +x of shot 7 (the direction the flight tilts toward), image right = -y; wide straps run left-right",
                   camera="wiring frame 1 looks straight down on the image centre, view width 60 um",
                   view_width_um_at_top_metal={f: round(float((shot._z(f) - Z_TOP) * 36 / shot._lens(f)), 2) for f in range(1, 13)},
                   opening_light="in shot 7 the copper reflects a long soft light: for a reflected direction d in image axes (right, up, toward lens) take u = (-.85 right + .53 up) / toward; bright where |u - .11| < .125 (soft edge), colour (1, .80, .52) x 2.9; plus a dim wide window of x 1.1 around the key direction below",
                   key_light_dir_wiring=[.50, .36, .79], key_light_dir_image_right_up_out=[-.36, .50, .79]), open(DST / "top_metal.json", "w"), indent=1)
    print("wrote", DST / "top_metal.png", rgb.shape, "albedo mean", rgb.mean((0, 1)))


if __name__ == "__main__":
    main()
