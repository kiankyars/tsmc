"""Processor work for the shot 'source' before a render: the glowing gas of the frames asked for (see source_nova). Called by fab.cli.

  .venv/bin/python -m shots.source_prepare all [WIDTH]      everything in advance, e.g. 2560 wide for the final render
"""
import math, re, sys
from . import source_nova as N, source_nova_card as C, source_time as T


def prepare(mode, frames=None, step=6, scale=None):
    C.READY = {}
    if mode == "aux": return                             # motion vectors do not see the gas
    scale = scale or {"still": .375, "motion": .25}.get(mode, 1.0); w = next(v for v in (640, 960, 1280, 1920, 2560) if v >= min(2560, 2560 * scale))
    if frames in (None, "all"): fr = range(T.F0, T.F1 + 1, step if mode == "motion" else 1)
    else:
        fr = []
        for part in frames.split(","):
            a, b, s = re.fullmatch(r"\s*(-?\d+)(?:-(-?\d+))?(?::(\d+))?\s*", part).groups(); fr += range(int(a), int(b if b is not None else a) + 1, int(s or 1))
    C.READY = C.pictures([f for f in fr if N.shots(float(f))], w)


if __name__ == "__main__":
    prepare("raw", None if sys.argv[1] == "all" else sys.argv[1], scale=float(sys.argv[2]) / 2560 if len(sys.argv) > 2 else 1.0)
