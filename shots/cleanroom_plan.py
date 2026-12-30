"""Shot 3 plan: where things are, how the hero vehicle, its hoist and the camera move. Numbers only, no scene objects.

Unit 1 m. +X right, +Y along the aisle, floor at z = 0. Yaw is degrees to the right of +Y, pitch is degrees up.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

F0, F1, FPS = 1, 270, 24
CUT = 17                                    # frames taken out of the ride: the vehicle simulation runs on its own clock, this far ahead of the film

# ------------------------------------------------------------------------------------------------ building
XF = 4.00                                   # tool fronts stand at +-XF
CELL = 1.20                                 # ceiling grid
Z_CEIL, Z_BAY = 7.20, 5.20                  # ceiling of the aisle, ceiling of the bays
X_SOFFIT = 4.80                             # the high ceiling ends here
Z_LOW, Z_UP = 4.80, 6.20                    # rail undersides
LANES = dict(L1=(-3.76, -1, Z_LOW), L2=(-1.30, 1, Z_LOW), L3=(1.30, -1, Z_LOW), L4=(3.76, 1, Z_LOW),
             U1=(-0.70, -1, Z_UP), U2=(0.70, 1, Z_UP))
R_CURVE = 0.50
BAY_PITCH, BAY_OPEN = 14.4, 3.6
BAYS_R = [-10.8, 3.6, 18.0, 47.0] + [47.0 + BAY_PITCH * k for k in range(1, 15)]     # y where each opening starts
BAYS_L = [-18.0, -3.6, 10.8, 25.2] + [25.2 + BAY_PITCH * k for k in range(1, 16)]
BAY_RAIL = 1.4                              # a bay loop has its two rails this far either side of the middle of the opening
Y_LITHO = 21.8                              # white light before, yellow light after
Y_END = 262.0

# ------------------------------------------------------------------------------------------------ hero vehicle
V_CRUISE = 5.2                              # m/s
STOP_F = 152.0 - CUT                        # when it stands over the load port, and where
STOP_Y = 32.10 - 29.0 * V_CRUISE / FPS
HERO_X, HERO_LANE = 3.76, "L4"
LP_PITCH = 0.505
LIFT = 3.04                                 # hoist stroke: hanging FOUP base to 0.900 m
LOWER_F = (153.0 - CUT, 230.0 - CUT)        # first and last frame of the lowering
LED_F = 232.0 - CUT

# ------------------------------------------------------------------------------------------------ the tools beside it
TRACK_W = 3.42                              # the hero lands on the port of the track that is nearest to the scanner
TRACK_TOP = STOP_Y + 0.70                   # far end of the track
SCN_Y0, SCN_L = TRACK_TOP + 0.04, 12.4      # near end and length of the scanner
SCN_BAY = (SCN_Y0 - 0.45, SCN_Y0 + SCN_L + 0.45)      # over the scanner the ceiling is as high as in the aisle: room for the bridge crane
WIN_W, WIN_H, WIN_Z = 0.94, 0.46, 1.42      # clear glass of the service window in its skin
SEAM_X, SEAM_Y = XF + 0.072, SCN_Y0 + 0.68  # middle of that glass: here the lens goes through the skin

# ------------------------------------------------------------------------------------------------ the light source behind that window
VES_K = 2.2e-3                              # metres per millimetre of the next shot: its vessel stands here, a little larger than life
VES_YAW = 68.0                              # its axis comes in at an angle, as in the real machine: the open end faces the port where the carrier lands
_c, _s = math.cos(math.radians(VES_YAW)), math.sin(math.radians(VES_YAW))
AXIS, SIDE = np.array([_s, _c, 0.0]), np.array([_c, -_s, 0.0])      # into the vessel, and to the right of that
WINDOW = np.array([SEAM_X, SEAM_Y, WIN_Z])
PORT = WINDOW + 0.42 * AXIS                 # middle of the flange around the open end
STAR = PORT + (0.03 + 1006.0 * VES_K) * AXIS      # where the light burns
# lens of the next shot in its frames 0 to 4, millimetres from the light (source_time.cam): aside, up, away. Our last three frames are its first three.
NEXT = ((-0.638, 6.229, 987.777), (-0.699, 7.186, 984.974), (-0.790, 8.578, 982.013), (-0.900, 10.358, 978.892), (-1.016, 12.455, 975.611))


def handover(k):
    """Our place when the next shot is at its frame k (0..4)."""
    x, y, z = NEXT[k]
    return STAR + VES_K * (x * SIDE - z * AXIS + y * np.array([0.0, 0.0, 1.0]))


_f = np.arange(-1500, 420, 0.25)


def _hero():
    v0, a = V_CRUISE / FPS, 3.5 / FPS ** 2
    v = gaussian_filter1d(v0 * np.clip((STOP_F - _f) * a / v0, 0, 1), 2.2 / 0.25)      # cruise, brake at 3.5 m/s2, soft ends
    v[_f >= STOP_F + 7] = 0.0                                                         # and then it really stands still
    y = np.cumsum(v) * 0.25
    return y + STOP_Y - y[-1], v


_HY, _HV = _hero()


def hero_y(f):
    return np.interp(f, _f, _HY)


def _hoist():
    a, b = LOWER_F
    v = np.interp(_f, [a, a + 11, b - 20, b - 8, b - 1.5, b], [0, 1, 1, 0.11, 0.07, 0])      # about 1.1 m/s, then a creep over the last centimetres
    v = gaussian_filter1d(v, 2.0 / 0.25)
    v[_f >= b + 1] = 0.0
    s = np.cumsum(v)
    return s / s[-1] * LIFT


_HD = _hoist()


def hero_drop(f):
    """How far the FOUP hangs below its travel position."""
    return np.interp(f, _f, _HD)


# ------------------------------------------------------------------------------------------------ camera
def smooth(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def _spl(keys, d0=None, d1=None):
    k = np.array(sorted(keys), float)
    v = np.array([keys[i] for i in sorted(keys)], float)
    bc = ((2, 0.0) if d0 is None else (1, d0), (2, 0.0) if d1 is None else (1, d1))
    return CubicSpline(k, v, bc_type=bc)


def _calm(fix, f0, f1):
    """Least-jerk curve through fixed points: frames f0..f1, fix = {frame: value}. -> function of the frame."""
    n = f1 - f0 + 1
    A = np.diff(np.eye(n), 3, axis=0); A2 = np.diff(np.eye(n), 2, axis=0)
    H = A.T @ A + .002 * A2.T @ A2 + 1e-10 * np.eye(n)
    k = sorted(fix); C = np.zeros((len(k), n)); C[np.arange(len(k)), [q - f0 for q in k]] = 1
    K = np.block([[H, C.T], [C, np.zeros((len(k), len(k)))]])
    s = CubicSpline(np.arange(f0, f1 + 1), np.linalg.solve(K, np.r_[np.zeros(n), [fix[q] for q in k]])[:n])
    return lambda f: float(s(min(max(f, f0), f1)))


Y_IN = 4.4                                  # the ceiling cell we drop out of
_yh = hero_y
E1 = F1 + 1
# the fall out of the ceiling and the first metres along the aisle
_FY = _spl({-3: Y_IN, 5: Y_IN, 10: Y_IN + .04, 16: Y_IN + .17, 26: Y_IN + .68, 36: Y_IN + 1.42, 46: Y_IN + 2.33, 56: Y_IN + 3.42, 68: Y_IN + 5.22, 80: Y_IN + 7.92, 92: Y_IN + 11.2}, 0)
Z_IN, V_IN, V_OUT, BRAKE, SOFT = 8.75, .485, .034, 32.0, 3.55      # we shoot out of the housing of a filter unit: height at frame 1 and metres per frame, braked over 32 frames


def _fall(f):
    s = min(max((f - 1.0) / BRAKE, 0.0), 1.0); q = SOFT + 1
    return Z_IN - V_OUT * (f - 1) - (V_IN - V_OUT) * (BRAKE / q * (1 - (1 - s) ** q) + min(f - 1.0, 0.0))


_FZ = _spl({**{f: _fall(f) for f in range(-3, 32)}, 44: 4.07, 56: 3.70, 68: 3.52, 85: 3.54}, None, 0)
# from here on one calm line: up beside the vehicle, down with its carrier, past the port to the service window, through it and up to the light of the next shot
J0 = 54
_END = {F1 - 3 + k: handover(k) for k in range(5)}
_end = lambda c: {f: float(p[c]) for f, p in _END.items()}
_CX = _calm({**{f: 0.0 for f in range(J0, 58)}, 83: 0.17, 101: 0.33, 118: 0.55, 135: 0.86, 155: 1.22, 175: 1.60, 195: 1.95, 216: 2.36, **_end(0)}, J0, E1)
_CY = _calm({**{f: float(_FY(f)) for f in range(J0, 60)}, 84: float(_yh(84)) - 4.75, 101: float(_yh(101)) - 3.80, 118: float(_yh(118)) - 2.78, 135: STOP_Y - 1.92, 155: STOP_Y - 1.42, 175: STOP_Y - 1.00, 195: STOP_Y - .52, 216: STOP_Y + .12, **_end(1)}, J0, E1)
_CZ = _calm({**{f: float(_FZ(f)) for f in range(J0, 64)}, 75: 3.43, 91: 3.36, 118: 3.35, 135: 3.34, 148: 3.22, 163: 2.83, 178: 2.36, 193: 1.94, 216: 1.52, **_end(2)}, J0, E1)
_YAW = _calm({**{f: 0.0 for f in range(J0 - 6, J0 - 1)}, 101: 26.0, 135: 42.0, 173: 55.5, 195: 62.0, 216: 66.5, 230: 67.6}, J0 - 6, 230)
_LENS = _spl({-1: 18, 12: 18, 30: 20.5, 50: 24, 70: 24, 98: 27, 118: 29, 138: 30, 173: 30, 195: 28.5, 216: 26, 246: 24, F1 + 4: 24}, 0, 0)
_V = _spl({67: 0.30, 87: 0.32, 109: 0.33, 135: 0.27, 153: 0.20, 173: 0.10, 193: -0.05, 216: -0.30, 247: -0.30})     # height of the hero in the frame, -1..1
_ROLL = _spl({-1: 0, 52: 0, 68: 0.4, 87: 1.1, 111: 0.4, 135: 0.0, 183: 0.0, 223: 0.0, F1 + 4: 0}, 0, 0)


def _aim(loc, target, lens, v):
    """Pitch that puts a point at height v in the frame."""
    d = np.asarray(target) - loc
    return math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))) - math.degrees(math.atan(v * 7.594 / lens))


def hero_target(f):
    w = float(smooth(f, STOP_F - 10, STOP_F + 14))
    return np.array([HERO_X, float(hero_y(f)), (1 - w) * 4.36 + w * (Z_LOW - 0.69 - float(hero_drop(f)))])


_q = np.arange(-60, 360, 0.25)
_TILT = np.cumsum(gaussian_filter1d(((_q >= 11.5) & (_q < 44.5)).astype(float), 4.6 / 0.25)) * 0.25 / 33.0      # 0..1, an even swing with soft ends


def camera(f):
    f = float(f)
    loc = np.array([0.0, _FY(f), _FZ(f)]) if f < J0 + 4 else np.array([_CX(f), _CY(f), _CZ(f)])
    lens = float(_LENS(f))
    yaw, pit = _YAW(f) if f > J0 - 5 else 0.0, -90.0 + 89.4 * float(np.interp(f, _q, _TILT))
    w = float(smooth(f, 49, 101))
    if w > 0:
        pit += (_aim(loc, hero_target(f), lens, float(_V(f))) - pit) * w
    w = float(smooth(f, LOWER_F[1] - 8, LOWER_F[1] + 30))           # then the light behind the window draws us in
    if w > 0:
        d = STAR - loc
        yaw, pit = yaw + (math.degrees(math.atan2(d[0], d[1])) - yaw) * w, pit + (_aim(loc, STAR, lens, 0.0) - pit) * w
    return dict(loc=loc, yaw=yaw, pitch=pit, roll=float(_ROLL(f)), lens=lens)


def basis(c):
    y, p, r = math.radians(c["yaw"]), math.radians(c["pitch"]), math.radians(c["roll"])
    fw = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
    up = np.array([-math.sin(y) * math.sin(p), -math.cos(y) * math.sin(p), math.cos(p)])
    rt = np.cross(fw, up)
    up2 = up * math.cos(r) + rt * math.sin(r)
    return np.cross(fw, up2), up2, fw


def project(p, c, w=2560, h=1080):
    """World points to pixels, and depth along the view axis."""
    rt, up, fw = basis(c)
    q = np.asarray(p, float).reshape(-1, 3) - c["loc"]
    z = q @ fw
    k = c["lens"] / 36.0 * w
    zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([w / 2 + q @ rt / zz * k, h / 2 - q @ up / zz * k, z], 1)
