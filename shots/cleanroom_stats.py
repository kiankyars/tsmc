"""Debug aid, only used with CR_STATS=1: prints what Cycles itself reports as scene and peak memory."""
import re
import bpy

_top = {}


def _mb(s):
    m = re.match(r"([\d.,]+)\s*([KMG])", s); return float(m[1].replace(",", "")) * {"K": 1 / 1024, "M": 1, "G": 1024}[m[2]] if m else 0.0


def _stats(s, *_):
    for k, v in re.findall(r"(Mem|Peak):\s*([\d.,]+\s*[KMG])", s):
        _top[k] = max(_top.get(k, 0), _mb(v))
    for k in ("Updating", "Denois", "Sample", "Loading", "Building"):
        if k in s:
            _top[k] = max(_top.get(k, 0), max([_mb(v) for _, v in re.findall(r"(Mem|Peak):\s*([\d.,]+\s*[KMG])", s)] or [0]))


def _done(*_):
    print("[stats] MB", {k: round(v) for k, v in _top.items()}, flush=True)


def on():
    bpy.app.handlers.render_stats.append(_stats); bpy.app.handlers.render_post.append(_done)
    try:
        import _cycles; _cycles.enable_print_stats()                                      # what every mesh and picture weighs, after the first frame
    except Exception as e:
        print(f"[stats] no list of meshes: {e!r}")
