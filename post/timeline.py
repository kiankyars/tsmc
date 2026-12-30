"""The edit. Each entry: shot, first frame, last frame, frames of overlap with the next shot."""
FPS = 24
CUT = [
    ("exterior", 1, 240, 2),
    ("plenum", 1, 90, 3),
    ("cleanroom", 1, 270, 3),
    ("source", 1, 240, 4),
    ("optics", 1, 156, 3),
    ("wafer", 1, 132, 8),
    ("wiring", 1, 168, 3),
    ("transistor", 1, 280, 0),
]
REWIND = 84           # first version; the way back up is now post/rewind.py
PREROLL = 12          # frames of the opening shot that lie before the film's first frame; the way back up (post/rewind.py) comes to rest on them, so the loop has no jump
HOLD = 36            # used only while there is no pre-roll
CLEAN = {}            # shot -> (neighbours combined on each side, frames steadied on each side); default (2, 1). (0, 0) = every frame on its own, no motion vectors
# no longer used: titles, scale bar and the bursts of light at the joins are in post/titles.py. Nothing to change here when a shot gets longer, except its own line in CUT
CAPTIONS = {
    "exterior": [(30, 170, "A chip fab at blue hour")],
    "plenum": [(12, 78, "Fan deck")],
    "cleanroom": [(40, 200, "Cleanroom")],
    "source": [(30, 130, "EUV light source"), (145, 232, "One droplet of molten tin")],
    "optics": [(14, 142, "Mirrors, reticle, light")],
    "wafer": [(12, 112, "300 mm wafer")],
    "wiring": [(16, 152, "Copper wiring")],
    "transistor": [(12, 92, "One transistor"), (128, 184, "Inside the silicon crystal"), (200, 244, "One atom")],
}
