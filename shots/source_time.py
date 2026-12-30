"""Shot 'source': everything that is a function of the frame. No bpy in here, so it can be plotted and checked quickly.

Units: mm, microseconds. z = optical axis from the bowl (-z) to the intermediate focus (+z), x = flight direction of the tin.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

F0, F1 = 1, 240
PITCH, RD = 1.5, 0.0135                     # droplet spacing and radius
HERO = 5                                    # index of the droplet that becomes the hero
PULSE = (83.0, 92.0, 102.0, 114.0, 128.0)   # frames where droplets 0..4 are burnt
F_PRE, F_MAIN = 184.0, 218.0                # pre-pulse, main pulse
T_MAIN = 2.4                                # us between them
V_X, V_Z = 0.080, 0.165                     # mm/us: flight speed, kick down-beam

# ellipsoid collector
A, B = 826.0, 548.0
C = math.sqrt(A * A - B * B)
Z_IF = 2 * C                                # intermediate focus
R_RIM, R_HOLE = 330.0, 54.0


def ell_z(r):
    return C - A * np.sqrt(1 - (np.asarray(r, float) / B) ** 2)


Z_RIM = float(ell_z(R_RIM))


def cone(z):
    """Radius of the light cone from the bowl rim to the intermediate focus."""
    return R_RIM * (Z_IF - np.asarray(z, float)) / (Z_IF - Z_RIM)


def _cs(keys, natural=True):
    k = sorted(keys)
    v = np.array([np.atleast_1d(np.asarray(keys[q], float)) for q in k])
    c = CubicSpline(k, v, bc_type="natural" if natural else "clamped")
    return (lambda f: float(c(f)[0])) if v.shape[1] == 1 else (lambda f: c(f))


def _pc(keys):
    k = sorted(keys)
    c = PchipInterpolator(k, [keys[q] for q in k])
    return lambda f: float(c(np.clip(f, k[0], k[-1])))


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


# ------------------------------------------------------------------ camera
# decades per frame: a push that starts almost still, falls through four powers of ten, drops onto the next droplet once the last flash has died, and is thrown back by the blast
_V = {-4: .0009, 1: .0012, 12: .0021, 25: .0044, 40: .0082, 55: .0150, 68: .0225, 80: .0288, 92: .0316, 110: .0322, 124: .0325, 134: .0405, 144: .0420, 152: .0336,
      160: .0184, 168: .0074, 176: .0016, 181: .0}
_vf = PchipInterpolator(sorted(_V), [_V[k] for k in sorted(_V)])
_vi = _vf.antiderivative()
D_MIN, F_MIN, D_START, F_DROP = 0.122, 181.0, 985.0, 140.0
_vk = math.log10(D_START / D_MIN) / (_vi(F_MIN) - _vi(1.0))       # scale the push so it starts and ends where we want
_X = {144: .0680, 148: .0600, 152: .0320, 157: .0115, 163: .0050, 170: .0020, 176: .0010, 181: .0}                                  # from F_DROP on: the same way in all, most of it at once, then almost rest
_x0, _xv = float(_vk * (_vi(F_MIN) - _vi(F_DROP))), float(_vk * _vf(F_DROP))


def _drop():
    i = lambda q: PchipInterpolator([F_DROP, *_X], [_xv] + [_X[k] * q for k in _X]).antiderivative()
    way = lambda q: float(i(q)(F_MIN) - i(q)(F_DROP)); a, b = .3, 2.0
    for _ in range(60):
        m = (a + b) / 2; a, b = (m, b) if way(m) < _x0 else (a, m)
    return i(a)


_xi = _drop()
# the recoil: speed in decades per frame, first with the growing sheet, then with the blast. From 232 on the lens stands, only the star grows
_W = {181: 0.0, 185: .0055, 188: .0292, 191: .0601, 194: .0692, 197: .0619, 201: .0392, 205: .0214, 209: .0137, 213: .0102, 216: .0140, 218: .034, 219.5: .060, 221: .070, 223: .060, 226: .040, 228: .022, 230: .008, 232: 0.0, 234: -.004,
      240: -.010, 245: -.010}
_wi = PchipInterpolator(sorted(_W), [_W[k] for k in sorted(_W)]).antiderivative()


def dist(f):
    f = float(np.clip(f, -4, 245))
    if f <= F_DROP:
        return float(D_MIN * 10 ** (-_vk * (_vi(f) - _vi(F_MIN))))
    if f <= F_MIN:
        return float(D_MIN * 10 ** (_xi(F_MIN) - _xi(f)))
    return float(D_MIN * 10 ** (_wi(f) - _wi(F_MIN)))


_theta = _cs({-4: .30, 1: .42, 8: 1.35, 18: 3.0, 32: 5.6, 46: 9.4, 60: 16.5, 75: 27, 92: 38, 115: 48, 142: 57, 166: 62, 182: 62.5, 192: 61, 204: 56, 212: 52.5, 217: 52, 220: 55, 223: 59.5, 227: 62.5, 234: 63.5, 240: 63.5, 246: 63.5})
_phi = _cs({-4: 97, 12: 92, 30: 84, 60: 66, 85: 48, 110: 33, 140: 21, 172: 14, 200: 14, 240: 24, 246: 26})
_lens = _pc({-4: 24, 30: 24, 80: 28, 130: 38, 160: 40, 205: 38, 216: 37, 219: 30, 222: 25, 226: 24, 246: 24})         # wide open in the blast: its light shows where we are
_apert = _pc({-4: .0009, 50: .0010, 90: .0030, 112: .0028, 130: .0018, 147: .0018, 153: .0045, 165: .0120, 185: .0120, 193: .0080, 200: .0035, 216: .0032, 219: .0026, 222: .0018, 240: .0016})


def disc_time(f):
    """Physical time in us after the pre-pulse. Time itself speeds up again after the hit."""
    x = max(0.0, (f - F_PRE) / (F_MAIN - F_PRE))
    return T_MAIN * x ** 2.1


def disc_pos(f):
    t = disc_time(min(f, F_MAIN + 3))
    return np.array([V_X * t, 0.0, V_Z * t])


def cam(f):
    d, th, ph = dist(f), math.radians(_theta(f)), math.radians(_phi(f))
    c = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    hx = hero_x(f) if f > 138 else 0.0
    tgt = disc_pos(f) * float(smooth(f, F_PRE, F_PRE + 16)) + np.array([hx * float(smooth(f, 139, 163)), 0.0, 0.0])       # when the last light dies the lens turns to the next droplet
    loc = tgt + d * c
    ra, lens = d * _apert(f), _lens(f)                              # aperture radius: a normal lens in the wide, a macro lens later
    q = float(smooth(f, 139, 147)); far = float((loc - (hx, 0.0, 0.0)) @ c) if hx else d                # focus stays on the glowing gas until it has faded, then it is pulled to the droplet
    front = RD * 0.55 * q * float(1 - smooth(f, F_PRE, F_PRE + 6))                                       # and there to the picture inside the mirror ball
    x, y = np.array([c[2], 0.0, -c[0]]) / math.hypot(c[0], c[2]), None                                   # picture axes with y up
    y = np.cross(c, x); slope = math.atan2(y[0], x[0])                                                   # angle of the droplet line in the picture
    roll = slope * float(smooth(f, 48, 94) * (1 - smooth(f, 120, 174)))                                  # while the line is the subject it lies level
    return dict(loc=loc, look=tgt, up=(0, 1, 0), roll=roll, lens=lens, focus=max(d + q * (far - d) - front, 1e-4), fstop=lens * 1e-3 / (2 * ra), subject=d + q * (far - d))


def towards(f, right, up):
    """Direction of a light whose glint sits on a mirror ball right / up of its middle (in ball radii) as seen at frame f."""
    c = cam(f); v = c["loc"] - c["look"]; v = v / np.linalg.norm(v); x = np.cross((0.0, 1.0, 0.0), v); x /= np.linalg.norm(x); y = np.cross(v, x)
    n = right * x + up * y + math.sqrt(1 - right * right - up * up) * v
    return tuple(float(q) for q in 2 * (n @ v) * n - v)


# ------------------------------------------------------------------ droplets
_SP = PchipInterpolator([-10, 56, 64, 72, 78, PULSE[0]], np.log([2.0, 2.0, 1.1, .45, .22, 1 / 8.6]))       # droplets per frame before we can count them
_g = np.linspace(-10, PULSE[0], 4001)
_sp = np.exp(_SP(_g)); _cum = np.concatenate([[0], np.cumsum((_sp[1:] + _sp[:-1]) / 2 * np.diff(_g))]); _cum -= _cum[-1]
_HANG, F_REST = PULSE[-1] + 8.0, 176.0
_ph = CubicSpline([*PULSE, _HANG], [*map(float, range(len(PULSE))), len(PULSE) - 1 + .47], bc_type=((1, 1 / 8.6), "not-a-knot"))


def phase(f):
    """How many droplets have crossed the axis (droplet j sits at x = PITCH * (phase - j))."""
    f = float(f)
    if f <= PULSE[0]:
        return float(np.interp(f, _g, _cum)) if f >= -10 else float(_cum[0] + (f + 10) * 2)
    if f <= _HANG:
        return float(_ph(f))
    rest, v = HERO - float(_ph(_HANG)), float(_ph(_HANG, 1))          # glide in and hang
    x = (min(f, F_REST) - _HANG) / (F_REST - _HANG)
    n = v * (F_REST - _HANG) / rest
    return HERO - rest * (1 - x) ** n


def hero_x(f):
    return PITCH * (phase(min(f, F_PRE)) - HERO)


# ------------------------------------------------------------------ light
def _pulse(tau, rise, decay):
    return float(np.where(tau < -rise, 0.0, np.where(tau < 0, 0.5 + 0.5 * np.cos(np.pi * tau / rise), np.exp(-np.maximum(tau, 0) / decay))))


def steady(f):
    """The source in full run, thousands of shots melted into one star. It thins out while time slows down."""
    return 1.0 - float(smooth(f, 66, 92))


AMP = (.16, .34, .50, .70, .95)             # light of the single shots: each a little stronger, the first hardly there


def pulse(f, k):
    w = float(smooth(f, PULSE[0] - 9, PULSE[0] - 1)) if k == 0 else 1.0
    return AMP[k] * _pulse(f - PULSE[k], 2.0 + .25 * k, 1.6 + .40 * k) * w


def star(f):
    """Brightness of the source, 1 = steady running."""
    return steady(f) + sum(pulse(f, k) for k in range(len(PULSE)))


# exposure of the finished picture in stops. Glow is given as it should look after exposure, so the two can be tuned apart.
expo = _pc({1: -.95, 60: -.95, 80: -1.1, 100: -1.2, 125: -.6, 145: 1.2, 160: 2.0, 186: 2.0, 212: 1.8, 217: 1.2, 220: -.6, 224: -1.2, 240: -1.2})

def half(f):
    """Half the width of the picture at the distance of the plasma, in mm."""
    return dist(f) * 18.0 / _lens(f)


# the main pulse, in half widths of the picture: the front tears outwards, brakes, leaves the picture after nine frames and then runs over the lens
_front = _pc({F_MAIN - 1: math.log(.05), F_MAIN: math.log(.10), 219: math.log(.19), 220: math.log(.34), 221: math.log(.48), 222: math.log(.605), 223: math.log(.715), 224: math.log(.81), 225: math.log(.90), 226: math.log(.99),
              227: math.log(1.09), 228: math.log(1.20), 229: math.log(1.31), 230: math.log(1.42), 231: math.log(1.55), 232: math.log(1.71), 233: math.log(1.92), 234: math.log(2.20), 235: math.log(2.6), 236: math.log(3.15), 238: math.log(4.7), 241: math.log(8.5)})
_star_w = _pc({F_MAIN - 1: .03, F_MAIN: .05, 219: .10, 220: .155, 221: .17, 223: .155, 226: .135, 229: .135, 230: .148, 231: .168, 232: .195, 233: .23, 234: .275, 235: .335, 236: .41, 237: .51, 238: .64, 239: .81, 240: 1.04, 241: 1.3})       # radius of the white: at the end it covers everything
machine = _pc({F_MAIN - .5: 1.0, F_MAIN + 1.5: .85, 223: .80, 227: .60, 231: .34, 235: .18, 241: .14})       # exposed for the great flash, a camera loses what stands behind it in black


strike = _pc({F_MAIN: .10, 219: .28, 220: .40, 222: .38, 225: .34, 230: .30, 235: .22, 241: .22})              # light of the main pulse on the machine


def calm(f):
    """How strongly the bowl mirrors the star's glow. In full only in the first frames, where the picture still lies behind the star (the shot before this one ends
    on it); later it would wander over the bowl like a ghost in a lens. Then sheen() takes over."""
    return 1.0 - float(smooth(f, 2, 13))


def sheen(f):
    """Violet light on the bowl, centred on the star: as bright as the mirrored glow at first, then it sinks while the eye gets used to the star."""
    return float(smooth(f, 2, 13)) * (1.0 - .84 * float(smooth(f, 9, 41)) - .13 * float(smooth(f, 44, 72))) * steady(f)


ANSWER = (.40, .55, .72, .88, 1.0)
_boom = _pc({F_MAIN - .5: 0, F_MAIN: .15, 219: .52, 220: .72, 222: .70, 225: .50, 229: .28, 233: .12, 237: .03, 241: 0})


def answer(f):
    """How the place answers to the single shots, 0 to 1: bowl, droplets. Up with the shot, then it dies away before the next one."""
    return sum(a * _pulse(f - k, 1.5, 3.0) for a, k in zip(ANSWER, PULSE)) * (1.0 - float(smooth(f, 134, 143)))


def bowl(f):
    """Glow of the great mirror behind the plasma: (brightness after exposure, how clearly it shows the fins of the vessel). Below a tenth of white for the
    single shots, so they never count as flashes; the main pulse lights it up hard."""
    return (.17 * answer(f), .11) if f < F_MAIN - .5 else (_boom(f), .28)


def shell_radius(f):
    """Hydrogen shell of the main pulse in mm. Physically t^0.4; on screen time runs faster and faster, so the front catches the lens at 230."""
    return math.exp(_front(f)) * half(f)


# single shots: soft balls of lit hydrogen. Final size of each as a share of the picture (diameter / width), how long it lives, brightness after exposure
SIZE, LIFE, GLOW = (.032, .055, .095, .140, .185), (9.0, 10.0, 12.0, 14.0, 12.5), (.22, .30, .36, .42, .48)


def ball(f, k):
    """(radius mm, strength, core radius mm, core strength) of shot k. Fast at first, then slower; gone before the next one."""
    tau = f - PULSE[k]
    if tau < -1.5 or tau > LIFE[k]: return None
    age = tau + 1.5; R = SIZE[k] * half(f) * (1 - math.exp(-(age / 3.0) ** .8)) * (1 + .012 * age)
    s = GLOW[k] * (1 - math.exp(-age / 1.1)) * float(1 - smooth(tau, .15 * LIFE[k], LIFE[k])) * (1 - steady(f))
    c = (1 - math.exp(-age / .5)) * math.exp(-max(tau, 0.0) / (1.5 + .22 * k)) * float(1 - smooth(tau, .3 * LIFE[k], .8 * LIFE[k])) * (1 - steady(f))
    return R, s, SIZE[k] * half(f) * (.30 - .06 * float(smooth(tau, 0, 8))), c


def _cool(f, k):
    """Tint of the centre of shot k: white, then violet as it dies."""
    q = float(smooth(f - PULSE[k], .5, 6.0)) * (1 - steady(f))
    return tuple(1 + q * (c - 1) for c in (.62, .40, 1.0))


def rim(f):
    """Strength of the thin cool light on the edge of the tin, after exposure. It comes with the droplet and goes while the sheet opens."""
    return .60 * float(smooth(f, 138, 152) * (1 - smooth(f, 187, 201)))


def spot(f):
    """The one small glint on the droplet."""
    return 9.0 * float(smooth(f, 140, 150) * (1 - smooth(f, 187, 197)))


def deep(f):
    """Violet dusk in the far end of the vessel, as the tin mirrors it."""
    return float(smooth(f, 136, 148) * (.11 - .06 * smooth(f, 188, 202)) * (1 - smooth(f, 216, 219)))


def wall(f):
    """Dim wall of the vessel in the side of the droplet that looks away from the bowl. Gone once the sheet has opened."""
    return .135 * float(smooth(f, 138, 152) * (1 - smooth(f, 187, 199)))


_aft = _pc({112: 0, 124: .08, 140: .30, 165: .22, 183: .21, 188: .24, 196: .36, 206: .42, 217: .44, 218: .34, 220: 0, 241: 0})


_blz = _pc({218: .004, 219: 0, 241: 0})                       # in the main pulse the bowl stays black: its pictures of the cone would hang in the gas as grey patches


def blaze(f):
    """Light on the cone around the intermediate focus, as it should look after exposure. Gone before the single shots begin: enlarged by the bowl it would hang around them like a lens flare."""
    if f >= F_MAIN: return _blz(f)
    return .30 * steady(f) * (1 - float(smooth(f, 56, 80))) + float(smooth(f, 139, 147)) * (.003 + .010 * max(0.0, 1 - abs(f - 187) / 8))


def dark(f):
    """Black behind the droplet, for the lens only: the edge of the bowl, 400 mm away and out of focus, would be a grey bar. The main pulse lights the vessel up again."""
    return float(smooth(f, 138, 147)) * float(np.interp(f, [F_MAIN - .5, F_MAIN + 1.5], [1.0, 0.0]))


def afterglow(f):
    """Light of the excited hydrogen around the focus: left over from the last shot, stirred up again by the pre-pulse."""
    return _aft(f)


_halo = _pc({math.log(d): math.log(v) for d, v in ((5, .05), (20, .61), (30, 1.32), (50, 3.5), (66, 5.7), (80, 7.6), (95, 9.2), (155, 13), (224, 15), (370, 18), (480, 20), (620, 22), (1000, 22))})      # by distance: the closer, the thinner


AFTER = 3.0


def dusk(f, e):
    """What is left of the violet gas, far behind the droplet and out of focus: lifts its dark side off the black. Fades to black towards the edges of the picture."""
    c = cam(f); z = c["loc"] - c["look"]; z = z / np.linalg.norm(z); x = np.cross((0.0, 1.0, 0.0), z); x /= np.linalg.norm(x); y = np.cross(z, x)
    q = c["look"] - 4.2 * z + float(np.interp(f, [140, 180, 217], [.75, .50, .35])) * x + .22 * y
    return (3.6, .085 * e, tuple(float(v) for v in q))


HALO = [(.045, .34, (.62, .56, 1.0)), (.085, .17, (.55, .42, 1.0)), (.15, .075, (.60, .33, 1.0)), (.25, .030, (.74, .31, .95)), (.40, .0100, (.78, .26, .86)), (.60, .0030, (.62, .20, .90))]      # one smooth fall-off, no steps and no spokes


def star_radius(f):
    """Radius of the white in mm."""
    return _star_w(f) * half(f)


def sun(f):
    """The star of the main pulse: (radius of the core mm, brightness, radius of its glow mm, brightness, centre). White, and from 230 on it only grows."""
    c = disc_pos(F_MAIN); H, grow = half(f), float(smooth(f, 229, 240))
    return (_star_w(f) * H / .42, float(np.interp(f, [218, 219, 220, 240], [60, 160, 420, 420])), H * (.75 + 1.1 * grow + .35 * float(smooth(f, 218, 222))),
            float(np.interp(f, [218, 219, 220, 223, 228, 234, 240], [.4, 1.3, 1.9, 1.5, 1.0, 1.0, 1.5])), (float(c[0]), 0.0, float(c[2]) - float(np.interp(f, [218, 219, 221], [.055, .03, 0]))))


def clouds(f):
    """All glowing gas: name -> (radius mm, brightness after exposure, centre)."""
    D = dist(f); o = {}
    c0 = (0.0, 0.0, 0.0)
    st = steady(f)
    if f < F_MAIN:
        lateness = float(1 - smooth(f, 140, 172))
        # steady running: one star in a wide glow that thins out as the lens comes close
        o["core"] = (float(np.interp(math.log(D), [math.log(20), math.log(300)], [1.6, 3.2])), 5200 * min(1.0, (D / 300) ** 1.3) * st, c0, (1.0, 1.0, 1.0))
        o["halo"] = (26.0, math.exp(_halo(math.log(D))) * st * (1 + 2.4 * float(1 - smooth(f, 2, 15))), c0)         # in the first frames as at the end of the shot before, then small enough to leave the opening behind the star dark
        for i in (0, 1): o[f"shell{i}"] = (1.0, 0.0, c0); o[f"ball{i}"] = (1.0, 0.0, c0)
        o["aura"] = (1.0, 0.0, c0)
        for k in range(5):
            q = ball(f, k)
            if q is None: continue
            R, g, w, c = q
            o[f"ball{k % 2}"] = (R / .86, g, (.10 * R, .07 * R, -.16 * R))                                                      # it leans towards the bowl, where the laser came from
            if c * w > st * .02 * half(f): o["core"] = (w / .33, 46.0 * c, c0, _cool(f, k))
        e = float(smooth(f, 116, 146)) * (1 - .45 * float(smooth(f, 150, 216)))
        o["ember"] = (15.0, .115 * e, (-4.0, 1.5, -8.0))
        n = float(smooth(f, 139, 152)); o["haze"] = (15.0, .045 * e * (1 - n), (-4.0, 1.5, -8.0)); o["dusk"] = dusk(f, e * n)       # what the lens sees of it: around the last flash as wide haze, later as a glow behind the droplet
        if f > 126:                                                 # the last cloud dies slowly in the droplet's mirror: violet light on its dark side
            a = float(smooth(f, 129, 137)) * math.exp(-max(f - 134, 0) / 8.0) * float(1 - smooth(f, 150, 166))
            if a > 1e-3: o["aura"] = (max(o["aura"][0], .95), o["aura"][1] + AFTER * a, c0)
        tp = f - F_PRE
        fl = 0.0 if tp < 0 else min(1.0, .55 + .45 * tp) * math.exp(-max(tp - 1, 0) / 1.35) * float(1 - smooth(tp, 2.5, 6))
        q = float(smooth(tp, 1.5, 7.5))                             # white, then violet as it cools
        o["spark"] = (.050 + .06 * (1 - math.exp(-max(tp, 0) / 6)), 40 * fl, (0.0, 0.0, -.0150), (1 - .44 * q, 1 - .69 * q, 1.0))
        if f > F_MAIN - 5:                                          # already in place, still dark: nothing jumps while the shutter is open at the hit
            for q, v in clouds(F_MAIN).items():
                if q in ("core", "halo", "shell0"): o[q] = (v[0], 0.0, v[2])
    else:
        Rs, c = shell_radius(f), sun(f)[4]
        o["core"], o["halo"] = (1.0, 0.0, c), (1.0, 0.0, c)                                                                      # the star of the main pulse is part of the computed gas picture (source_nova)
        o["shell0"] = (Rs / .72, float(np.interp(f, [218, 220, 222, 230, 235, 240], [0, .4, .62, .50, .8, 1.2])), c)
        o["shell1"] = (1.0, 0.0, c0); o["ball0"], o["ball1"] = (1.0, 0.0, c0), (1.0, 0.0, c0)
        o["ember"], o["haze"], o["spark"], o["aura"], o["dusk"] = (15.0, 0.0, c0), (15.0, 0.0, c0), (.2, 0.0, c0), (1.0, 0.0, c0), (3.6, 0.0, c0)
    # lens glare around a star that is far smaller than a pixel's worth of dynamic range; sits half-way so nothing cuts it
    g = float(smooth(math.log10(D), 1.55, 2.25)) * st
    l = cam(f)["loc"]
    o["glare"] = (.42 * D * .40, 7.33 * g, tuple(float(v) for v in l * .60))
    o["veil"] = (.42 * D * .44, .673 * g * (1.0 - float(smooth(f, 3, 15))), tuple(float(v) for v in l * .56))         # not in the same place: of two spheres that coincide only one is seen
    return o


_glint = _pc({math.log(d): math.log(v) for d, v in ((1.0, 30), (3, 40), (9, 60), (22, 90), (48, 90), (95, 150), (155, 300), (1000, 300))})


def fat(f, px=2.6):
    """How much a droplet is enlarged so that it covers two or three pixels. Its brightness goes down by the square, so far droplets are dim but steady."""
    c = cam(f)
    return max(1.0, px * c["subject"] * 36 / (2560 * c["lens"] * 2 * RD))


def glint(f):
    """Picture of the plasma on a droplet 1.5 mm away: (brightness after exposure, radius of the white core in mm)."""
    k = max([-1] + [k for k in range(5) if f >= PULSE[k] - 2])
    w = .20 if k < 0 else (.17, .14, .10, .06, .034)[k]
    s = star(f) if f < F_MAIN else .2
    return math.exp(_glint(math.log(dist(f)))) * s / fat(f) ** 2, (w if f < F_MAIN else .4 * _star_w(f) * half(f))


def burst(f):
    """Frames since the main pulse (0 before)."""
    return max(0.0, f - F_MAIN)


if __name__ == "__main__":
    for f in list(range(1, 241, 6)) + [240]:
        c = cam(f); l = c["loc"]
        lat = math.hypot(l[0], l[1]); room = cone(l[2]) + 16 - lat
        w = c["subject"] * 36 / c["lens"]
        print(f"f{f:3d} D {c['subject']:9.4f}  view {w:9.4f}  z {l[2]:8.2f} lat {lat:7.2f} room {room:7.1f}  th {_theta(f):5.1f} ph {_phi(f):5.1f} fstop {c['fstop']:7.3f}"
              f"  phase {phase(f):8.3f} hx {hero_x(f):8.4f} hx/w {hero_x(f)/w:7.3f} star {star(f):.3f}  t {disc_time(f):.3f}")
