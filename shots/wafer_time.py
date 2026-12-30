"""Shot 6, clockwork: the scanner's stage, the growing layers and the camera. Plain numbers only, unit 1 mm.

The world is fixed to the wafer, with the landing point (where the shot ends) at the origin, because the last frames need
nanometre precision there. The machine (optics, lamps, housing, slit) therefore moves over the wafer: M(f) is the point of
the wafer that sits under the optical axis. That is the same picture as a stage moving under a fixed machine.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

F0, F1 = 1, 132
FX, FY = 26.0, 33.0                                             # exposure field = one big die, mm
LAND = (13.896, 2.726)                                          # landing point inside its field, mm: open logic of one core
FIELD0 = (-LAND[0], -LAND[1])                                   # lower left corner of the target field, world
CENTRE = (FIELD0[0] - 0.5 * FX, FIELD0[1] + FY)                 # wafer centre: middle of a column, on a row boundary
R_WAFER, R_EDGE = 150.0, 148.2                                  # wafer radius, end of the printed area


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


# ------------------------------------------------------------- the stage
SWEEPS = 6
T_EXPO, T_TURN = 4.9, 2.3                                       # frames under light, frames to turn round and step
T_START = 8.4                                                   # first light
OVER = 2.4                                                      # travel beyond the field edge before the light is off, mm
PERIOD = T_EXPO + T_TURN
SPEED = (FY + 2 * OVER) / T_EXPO                                # mm per frame
_cols = [FIELD0[0] + FX * (0.5 + k - (SWEEPS - 1)) for k in range(SWEEPS)]        # x of each swept field's middle
_ymid = FIELD0[1] + FY / 2
SLOW = 0.885                                                    # the shot opens inside the first sweep, in slow motion (mm per frame); it runs up to full speed until that sweep ends
# the strip of light in our first picture, for the shot before: middle of the picture, all in shares of the picture's width
ARC = dict(chord=.36, sagitta=.037, thick=.0235)


def _stage():
    dt = 0.02
    t = np.arange(-20, F1 + 20, dt)
    vx, vy = np.zeros_like(t), np.zeros_like(t)
    bump = lambda u: np.where((u > 0) & (u < 1), 30 * u**2 * (1 - u)**2, 0.0)        # C1 bump with unit area
    t0 = T_START
    for k in range(SWEEPS):
        d = 1 if k % 2 == 0 else -1
        a, b = t0 + k * PERIOD, t0 + k * PERIOD + T_EXPO
        vy = np.where((t >= a) & (t <= b), d * SPEED, vy)
        if k < SWEEPS - 1:
            u = (t - b) / T_TURN
            vy = np.where((u > 0) & (u < 1), d * SPEED * (1 - 2 * smooth(u)), vy)
            vx += bump(u) * FX / T_TURN
        else:
            tail = (b, d)                                       # last sweep: brake and drift back over the target die
        if k == 0:
            u = np.clip((t - F0) / (b - F0), 0, 1)
            vy = np.where(t <= b, d * (SLOW + (SPEED - SLOW) * u ** 5), vy)
    x = _cols[0] + np.cumsum(vx) * dt
    y = np.cumsum(vy) * dt
    i0 = int(round((T_START + T_EXPO + 20) / dt))
    y = y - y[i0] + _ymid + SPEED * T_EXPO / 2
    b, d = tail
    ib = int(round((b + 20) / dt)); T = 24.0
    u = np.clip((t - b) / T, 0, 1); y0, v0 = y[ib], d * SPEED * T            # quintic: speed v0 -> 0, position y0 -> 0
    h1 = u - 6 * u**3 + 8 * u**4 - 3 * u**5; h0 = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
    y = np.where(t > b, y0 * h0 + v0 * h1, y)
    vy = np.gradient(y, dt)
    return t, x, y, vx, vy


_t, _sx, _sy, _svx, _svy = _stage()


def machine(f):
    """(x, y) of the optical axis on the wafer at frame f."""
    return float(np.interp(f, _t, _sx)), float(np.interp(f, _t, _sy))


def machine_v(f):
    return float(np.interp(f, _t, _svx)), float(np.interp(f, _t, _svy))


def sweep(f):
    """Index of the current (or last) sweep and progress 0..1 through it."""
    u = (f - T_START) / PERIOD
    k = int(np.clip(math.floor(u), 0, SWEEPS - 1))
    return k, float((f - T_START - k * PERIOD) / T_EXPO)


def field_of(k):
    """Rectangle x0, x1, y0, y1 of the field printed by sweep k."""
    x = _cols[k]
    return x - FX / 2, x + FX / 2, FIELD0[1], FIELD0[1] + FY


# ------------------------------------------------------------- the layers
def layer(f):
    """Number of layers grown so far, 0..SWEEPS, rising softly with each sweep."""
    n = 0.0
    for k in range(SWEEPS):
        a = T_START + k * PERIOD
        n += float(smooth(f, a, a + PERIOD * 0.98))
    return n


# ------------------------------------------------------------- the camera
def _join():
    """First of our frames that is dissolved with the wiring shot, from the edit list."""
    try:
        from post.timeline import CUT
        mix = next(c[3] for c in CUT if c[0] == "wafer")
    except Exception:
        mix = 8
    return F1 - int(mix) + 1


JOIN = _join()
SENSOR = 36.0
OPENING = (2.0, 24.0)                                           # frames over which the lens draws back from the strip of light into the wide view
LENS1 = 38.0


def _wiring():
    """The next shot's camera in our frame, for its frames 1.., so both falls are one: f -> loc (mm), fwd, up, lens."""
    try:
        import bpy                                              # noqa: F401  (wiring needs it)
        from shots import wafer_next
        w = wafer_next.wiring()
        zt = w.Z_TOP
        o = np.array(w.cam(1.0)["loc"], float)
        turn = lambda v: np.array([-v[1], v[0], v[2]])          # their screen right is -y, screen up is +x
        def at(k):
            c = w.cam(1.0 + k)
            m = np.array(c["quat"].to_matrix())
            p = np.array(c["loc"], float)
            return dict(loc=turn(p - [o[0], o[1], zt]) * 1e-3, fwd=turn(-m[:, 2]), up=turn(m[:, 1]), lens=float(c["lens"]))
        if not (0.02 < at(0)["loc"][2] < 0.12):
            raise ValueError("unexpected scale")
        return at
    except Exception as e:
        print("[wafer] using the stand-in for the wiring camera:", e)
        return lambda k: dict(loc=np.array([0, 0, 0.0467 * math.exp(-0.118 * k)]), fwd=np.array([0, 0, -1.0]), up=np.array([0, 1.0, 0]), lens=28.0)


class Camera:
    def __init__(self):
        w = _wiring()
        j = JOIN
        self.wire = w
        R = {-3: 420, 1: 424, 10: 446, 21: 494, 31: 500, 41: 444, 51: 318, 60: 170, 68: 82, 76: 36, 84: 17.0, 92: 8.0, 99: 3.50, 105: 1.27, 111: .405, 116: .166, 121: .0772}
        for k in (0, 2, 4, 7):
            R[j + k] = w(k)["loc"][2]
        self.R = CubicSpline(list(R), np.log(list(R.values())), bc_type="natural")
        th = {-3: 3, 1: 4, 10: 19, 21: 42, 31: 51, 41: 54, 51: 55, 60: 54, 68: 50, 76: 43, 84: 33, 92: 20, 99: 9, 105: 3.4, 111: 1.0, 116: .2, j: 0, j + 8: 0}
        self.th = PchipC2(th)
        ps = {-3: 0, 1: 0, 10: -4, 21: -12, 31: -17, 41: -19, 51: -18, 60: -14.5, 68: -10.5, 76: -7, 84: -4.2, 92: -2.0, 99: -.8, 105: -.2, 112: 0, j: 0, j + 8: 0}
        self.ps = PchipC2(ps)
        # what the lens looks at on the wafer, in units of the distance: zero at the end
        m = (-130.896, -39.698)                                # where the machine stood at frame 1 before the shot got its present opening
        cx, cy = CENTRE
        g = {-3: (m[0], m[1] - 4), 1: (m[0] + 4, m[1]), 10: (m[0] + 34, m[1] + 6), 21: (cx - 12, cy + 2), 31: (cx + 3, cy - 3), 41: (cx + 11, cy - 10), 51: (-8, 13), 60: (-2.6, 8.6),
             68: (-.6, 4.4), 76: (0, 1.0), 84: (0, -1.15), 92: (0, -1.25), 99: (0, -.38), 105: (0, -.06), 112: (0, 0), j: (0, 0), j + 8: (0, 0)}
        kf = np.array(list(g), float)
        gv = np.array(list(g.values()), float)
        rr = np.exp(self.R(kf))
        self.g = CubicSpline(kf, gv / rr[:, None], bc_type="natural")
        ln = {-3: 30, 1: 30, 11: 33, 22: 40, 33: 45, 54: 46, 68: 43, 82: 38, 96: 32.5, j - 10: 28.8, j - 4: w(0)["lens"], j: w(0)["lens"], j + 8: w(8)["lens"]}
        self.ln = PchipC2(ln)

    def __call__(self, f):
        """-> dict(loc, fwd, up, dist, lens, ground)"""
        R = float(np.exp(self.R(f)))
        g = self.g(f) * R
        th, ps, ln = max(0.0, self.th(f)), self.ps(f), self.ln(f)
        if f < OPENING[1]:                                      # hold the strip of light in the middle, then draw back and swing into the path
            s = float(smooth(f, *OPENING))
            m = machine(f)
            g = np.array([m[0], m[1] - .135]) * (1 - s) + g * s
            R = math.exp(math.log(FX / ARC["chord"] * LENS1 / SENSOR) * (1 - s) + math.log(R) * s)
            th, ps, ln = 1.0 * (1 - s) + th * s, ps * s, LENS1 * (1 - s) + ln * s
        th, ps = math.radians(th), math.radians(ps)
        if f >= JOIN:                                           # from here on we ride on the next shot's camera
            c = self.wire(f - JOIN)
            return dict(loc=c["loc"], fwd=c["fwd"], up=c["up"], dist=float(-c["loc"][2] / c["fwd"][2]), lens=c["lens"], ground=c["loc"][:2])
        fwd = np.array([math.sin(th) * math.sin(ps), math.sin(th) * math.cos(ps), -math.cos(th)])
        up = np.array([math.cos(th) * math.sin(ps), math.cos(th) * math.cos(ps), math.sin(th)])
        loc = np.array([g[0], g[1], 0.0]) - R * fwd
        return dict(loc=loc, fwd=fwd, up=up, dist=R, lens=ln, ground=g)


class PchipC2:
    """Monotone keys, then smoothed so speed and acceleration stay continuous."""
    def __init__(self, keys, soft=2.4):
        ks = sorted(keys)
        p = PchipInterpolator(ks, [keys[k] for k in ks])
        t = np.arange(ks[0], ks[-1] + .05, .1)
        v = p(t)
        n = int(soft * 3 / .1)
        w = np.exp(-.5 * (np.arange(-n, n + 1) * .1 / soft) ** 2); w /= w.sum()
        self.t, self.v = t, np.convolve(np.pad(v, n, mode="edge"), w, "valid")
        self.cs = CubicSpline(t[::5], self.v[::5])

    def __call__(self, f):
        return float(self.cs(np.clip(f, self.t[0], self.t[-1])))


if __name__ == "__main__":
    c = Camera()
    print("JOIN", JOIN, "CENTRE", CENTRE)
    prev = None
    for f in range(0, 133, 4):
        s = c(f); w = s["dist"] * SENSOR / s["lens"]
        print(f"{f:4d} R {s['dist']:9.4f} width {w:9.4f} mm  tilt {c.th(f):5.1f} yaw {c.ps(f):6.1f} lens {s['lens']:.1f} ground {np.round(s['ground'], 3)} loc {np.round(s['loc'], 3)} M {np.round(machine(f), 1)} layer {layer(f):.2f}")
