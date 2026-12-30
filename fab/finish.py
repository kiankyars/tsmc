"""Pictures that are drawn without the renderer (shots/SHOT_light.py) and mixed into its frames before grading, or stand in for them."""
import importlib
from pathlib import Path


def light(shot):
    """The module that draws a shot, or part of it, or None. It has only(f), apply(f, rgb, size, crop) and width_nm(f)."""
    return importlib.import_module(f"shots.{shot}_light") if (Path(__file__).resolve().parent.parent / "shots" / f"{shot}_light.py").exists() else None


def rendered(shot, frames):
    """Those of the frames that need the renderer."""
    m = light(shot); return [f for f in frames if not (m and m.only(f))]


def finish(shot, f, rgb, size, crop=None):
    """rgb: linear picture from the renderer, None if there is none."""
    m = light(shot); return m.apply(f, rgb, size, crop) if m else rgb
