"""Where the light at the end of the channel stands in the picture. Written by the director, used by BOTH cameras (shots/transistor.py and shots/transistor_light.py), so that solid atoms and drawn light
turn exactly alike. Standing in the middle, the light turns the crystal into a kaleidoscope; at two thirds of the width the same picture has depth and a way to go."""
import math

U, V = .30, .14                                          # from frame B on: right of the middle and a little above it (-1 left .. 1 right, -1 bottom .. 1 top)
A, B = 62, 84                                            # the camera's own way of looking goes over into this one between these frames


def weight(t):
    x = min(max((t - A) / (B - A), 0.0), 1.0); return x * x * x * (x * (x * 6 - 15) + 10)


def turned(t, lens, yaw=0.0, pitch=0.0):
    """-> yaw and pitch of the view in radians. yaw > 0 looks to the left of the channel's direction (+x), pitch < 0 looks below it: the light then stands on the right and above the middle.
    lens in mm (film 36 mm wide), yaw and pitch: what the shot's own camera would do without this."""
    w = weight(t); return yaw * (1 - w) + math.atan(U * 18 / lens) * w, pitch * (1 - w) - math.atan(V * 18 / lens * 1080 / 2560) * w


def forward(yaw, pitch):
    return (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
