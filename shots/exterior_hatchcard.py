"""Exterior, helper: the next shot's ceiling field as the falling lens sees it, without the shaft round it. One picture, laid under our own shaft by exterior_hatch.field().

  .venv/bin/python -m fab.cli still exterior_hatchcard --frames 1 --scale .75 --spp 64 --tag card
  .venv/bin/python -m shots.exterior_hatchcard            packs that picture into work/assets/exterior/ringfield_v1.npz
"""
from pathlib import Path
import numpy as np

AT, LENS = 1.5, 48.0                                   # frame of the next shot it is seen from, and the lens: 12.8 x 5.4 m of field
ROOT = Path(__file__).resolve().parent.parent
META = dict(name="exterior_hatchcard", frames=(1, 2), spp=64, mblur=False, grade=lambda f: _grade())


def _grade():
    from . import plenum
    return plenum.grade(AT)


def corners():
    """The four corners of the picture on the plane of the fan lids, in that shot's own metres."""
    from . import plenum_move as mv
    c = mv.cam(AT); z = mv.Z_TOP; d = c["loc"][2] - z; w = 18 / LENS * d; h = w * 1080 / 2560; x, y = c["loc"][:2]
    return np.array([(x - w, y - h, z), (x + w, y - h, z), (x + w, y + h, z), (x - w, y + h, z)])


def build():
    import bpy
    from fab.core import bake_camera, look_quat
    from . import plenum as pl, plenum_move as mv
    pl.build()
    for o in list(bpy.data.objects):
        if o.name.split(".")[0] in ("shaft", "shaft_bolts", "roof"): bpy.data.objects.remove(o)
    c = mv.cam(AT); p = np.array(c["loc"])
    bake_camera(lambda f: dict(loc=p, quat=look_quat(p, p + [0, 0, -1.0], np.array([0, 1.0, 0])), lens=LENS, subject=17.0), 1, 2, unit_m=1.0, clip=(.01, 400))
    print("[card] camera", bpy.context.scene.camera.name)


if __name__ == "__main__":
    import sys
    from fab import look
    e = sorted((ROOT / "work/preview/exterior_hatchcard/_exr_card").glob("*.exr"))[0]
    x = look.read_exr(e)["rgb"]; out = ROOT / "work/assets/exterior/ringfield_v1.npz"; tmp = out.with_name("ringfield_tmp.npz")
    np.savez_compressed(tmp, rgb=np.clip(np.nan_to_num(x), 0, 400).astype(np.float16), corners=corners()); tmp.replace(out); print("saved", out, x.shape, "mean", x.mean(), "max", x.max())
