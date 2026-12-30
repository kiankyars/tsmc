"""What the edit adds to the shots: one quiet line of text, the scale bar, and the bursts of light at the joins.

Frames count inside a shot: 1, 2, ... from its first frame, -1, -2, ... from its last."""
import importlib
import numpy as np

from post.timeline import CUT

LEN = {s: b for s, a, b, _ in CUT}


def _read(module, name, default):
    try:
        return int(round(float(getattr(importlib.import_module(module), name))))
    except Exception:
        return default


ATOM = _read("shots.transistor_light", "ATOM_F", LEN["transistor"] - 82)
WHITE = _read("shots.transistor_light", "WHITE", LEN["transistor"] - 9)
MAIN = _read("shots.source_time", "F_MAIN", 218)

TEXT = {
    "exterior": [(26, 150, "A chip fab")],
    "cleanroom": [(24, 110, "The cleanroom"), (146, -50, "One box of 25 wafers")],
    "source": [(14, 92, "Light from exploding tin, 50,000 times a second"), (148, MAIN - 4, "One droplet of molten tin")],
    "optics": [(14, -14, "Mirrors carry the pattern to the wafer")],
    "wafer": [(22, 56, "One wafer"), (66, 106, "One chip")],
    "wiring": [(14, -46, "Copper wiring, 16 levels deep")],
    "transistor": [(10, 56, "One transistor"), (66, 122, "Inside the silicon crystal"), (ATOM + 6, WHITE - 32, "One atom")],
}
# first and last frame of the bar; None = it goes on across the join. It never runs backwards: it rests in the fan deck and inside the machine
BAR = {"exterior": (22, 209), "cleanroom": (18, 238), "source": (12, MAIN - 2), "wafer": (24, None), "wiring": (None, -9), "transistor": (12, WHITE - 32)}          # both leave together, before the ground behind them turns white
# extra stops of exposure: the light burns out and the next place comes back like an eye getting used to it, dark shapes first, lamps last
PUSH = {
    "plenum": [(-7, 0), (-4, 1.2), (-1, 3.4)],
    "cleanroom": [(1, 5.5), (3, 4.0), (7, 1.6), (13, 0)],
    "source": [(-7, 0), (-1, 4.5)],
    "optics": [(1, 5.5), (3, 3.9), (7, 1.7), (13, 0)],
    "wiring": [(-6, 0), (-1, 1.4)],
    "transistor": [(1, 1.4), (9, 0)],
}
FADE = 10


def tens(shot, f):
    """The fall from the chip into the wiring is so fast that nobody could read 1-2-5 steps: there the scale bar goes by tens."""
    return (shot == "wafer" and f >= 90) or (shot == "wiring" and f <= 110)          # and then 100 nm simply grows until 50 fits: never upwards on the way down


def _abs(shot, f):
    return f if f > 0 else LEN[shot] + 1 + f


def push(shot, f):
    k = PUSH.get(shot)
    return float(np.interp(f, [_abs(shot, a) for a, _ in k], [v for _, v in k])) if k else 0.0


def text(shot, f):
    """-> the line of text at this frame and how clear it is."""
    for a, b, s in TEXT.get(shot, ()):
        a, b = _abs(shot, a), _abs(shot, b)
        if a <= f <= b:
            return s, float(np.clip(min((f - a) / FADE, (b - f) / FADE), 0, 1))
    return "", 0.0


def bar(shot, f):
    if shot not in BAR:
        return 0.0
    a, b = BAR[shot]; k = 1.0
    if a is not None: k = min(k, (f - _abs(shot, a)) / FADE)
    if b is not None: k = min(k, (_abs(shot, b) - f) / FADE)
    return float(np.clip(k, 0, 1))
