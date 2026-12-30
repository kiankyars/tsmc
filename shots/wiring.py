"""Shot 7: wiring. A fall from the top metal of a finished chip down to the lowest wires. Unit: 1 um."""
import math, os
import numpy as np
import bpy
from mathutils import Matrix
from fab.core import *
from fab.geo import instances, Build
from shots import wiring_lib as wl
from shots.wiring_lib import LV, Z_TOP, Segs
from shots import wiring_mats as wm

F0, F1 = 1, 168
OX, OY = 2.435, 3.353                                           # the upper floors are planned around the landing point, the deep ones around the last wires: this is the way between them
NEAR = (-7.5, 5.5, -11.0, 5.0)                                  # M13..M10 are individually routed here, tiled beyond
X15 = -2.35 + OX                                                # centre of the strap we pass under
SEED = int(os.environ.get("WIRING_SEED", "58"))                 # routing of the thin levels
MODE = os.environ.get("WIRING_MODE", "")                        # "albedo" / "height": flat orthographic plate for shot 6

# ---------------------------------------------------------------------- camera
KEYS = {  # frame: x, y, z, pitch below horizontal, yaw, roll, lens, focus
    -6: (-2.615, 3.353, 95, 90, 0, 0, 28, 90),
    1: (-2.615, 3.353, 51, 90, 0, 0, 28, 46.7),
    16: (-2.57, 3.353, 10.2, 80, -8, 0, 27, 6.4),
    24: (-2.36, 3.35, 5.75, 61, -20, 0, 26, 2.9),
    31: (-2, 3.34, 4.02, 47, -32, 1, 25, 2),
    38: (-1.56, 3.29, 2.9, 35.5, -45.5, 2, 24, 1.35),
    46: (-1.12, 3.08, 2.22, 24.5, -60, 1, 24, 1.1),
    54: (-0.82, 2.66, 1.88, 17, -71, -2, 24, 1.05),
    64: (-0.63, 1.97, 1.72, 15, -77, -4, 24, 0.95),
    73: (-0.565, 1.37, 1.585, 18.5, -77, -4, 24, 0.66),
    81: (-0.525, 0.92, 1.41, 23.5, -73, -3, 24, 0.5),
    92: (-0.455, 0.52, 1.1, 29.5, -62, -4, 24, 0.46),
    104: (-0.345, 0.25, 0.78, 32.5, -46, -3, 24, 0.4),
    116: (-0.215, 0.085, 0.49, 33.5, -29, 0, 24, 0.28),
    127: (-0.11, 0.018, 0.3, 33, -15, 2, 24, 0.19),
    137: (-0.055, 0.003, 0.165, 30, -7, 2, 24, 0.125),
    147: (-.012, 0, .068, 20.5, -2, 0, 24, .085),
    152: (.0105, 0, .0385, 13.8, -.6, 0, 24.7, .078),
    156: (.0275, 0, .0235, 8.8, 0, 0, 26.4, .072),
    160: (.0428, 0, .0146, 4.6, 0, 0, 29.6, .068),
    163: (.0546, 0, .0090, 1.7, 0, 0, 32.3, .064),
    166: (.0660, 0, .0055, .1, 0, 0, 34, .062),
    168: (.0732, 0, .0048, 0, 0, 0, 34.05, .060),
    172: (.0860, 0, .0044, 0, 0, 0, 34.1, .060)}
_x, _y, _pitch, _yaw, _roll, _lens = (spline({f: k[i] for f, k in KEYS.items()}) for i in (0, 1, 3, 4, 5, 6))
_z, _focus = logspline({f: k[2] for f, k in KEYS.items()}), logspline({f: k[7] for f, k in KEYS.items()})
# where the picture is sharp (the subject), and how shallow it is: aperture radius / focus distance
_sharp = logspline({-6: 90, 1: 46.7, 7: 22.2, 13: 10.6, 19: 5.52, 25: 3.43, 31: 2.48, 37: 1.95, 43: 1.65, 49: 1.49, 55: 1.39, 61: 1.32, 67: 1.24, 73: 1.11, 79: .964, 85: .826,
                    91: .704, 97: .6, 103: .51, 109: .432, 115: .365, 121: .307, 127: .257, 133: .215, 139: .174, 145: .139, 151: .112, 156: .0977, 160: .0917, 163: .0871, 166: .0794, 167: .0765, 168: .0739, 172: .065})
_blur = spline({-6: .0008, 1: .0008, 27: .0016, 58: .0020, 100: .0024, 133: .0024, 152: .0026, 160: .0013, 172: .0012})


def cam(f):
    p, y, r = math.radians(_pitch(f)), math.radians(_yaw(f)), math.radians(_roll(f))
    fw = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    up = np.array([math.sin(p) * math.cos(y), math.sin(p) * math.sin(y), math.cos(p)])
    rt = np.cross(fw, up)
    rt, up = rt * math.cos(r) + up * math.sin(r), up * math.cos(r) - rt * math.sin(r)
    q = Matrix((rt, up, -fw)).transposed().to_quaternion()
    d, lens = _sharp(f), _lens(f)
    return dict(loc=(_x(f), _y(f), _z(f)), quat=q, lens=lens, focus=d, fstop=lens * 1e-3 / (2 * _blur(f) * d), subject=d)


def haze_density(f):
    return .19 / min(1.0, max(.04, _focus(f))) ** .75 * (1 - .38 * float(smooth(f, 20, 28) * (1 - smooth(f, 40, 52))))      # clear air over the first pit, else it is a blue patch


def env(f):
    """0: reflections see the real world. 1: far reflections see the virtual sky, see wiring_mats.haze_group."""
    return float(smooth(f, 22, 40) * (1 - .75 * smooth(f, 152, 160)))


def sun_height(f):
    """Height of the virtual sun in degrees: low over the end of the hall, higher as we look down."""
    p = min(47.0, max(20.0, _pitch(f) + 5.0))
    return p + (47.0 - p) * float(smooth(f, 90, 118))            # a glide: set from one frame to the next, the shine on the near bars went out like a lamp


def swell(f):
    """The blue air at the end of the last street: it thickens as we come near; shot 8 begins in it."""
    return float(smooth(f, 146, 167))


LIGHT = (.50, 0.0, .0050)                                       # where the bright point in it lies: at the end of the street, at the height at which we leave


SHEETS = (.1680, 0.0, .0050)                                    # where shot 8 has the cut face of its transistor, seen from frame 166 (its frame 1)


def toward_light(i):
    def g(f):
        v = np.array(LIGHT) - np.array([_x(f), _y(f), _z(f)]); return float((v / np.linalg.norm(v))[i])
    return g


def sun_strength(f):
    return 2.2 * (.60 + .20 * float(smooth(f, 118, 140))) * (1 - .94 * float(smooth(f, 151, 160)))


def cool(f):
    """Warm copper light turns to white on the way down to the finest levels."""
    return float(smooth(f, 100, 152))


def horizon(f):
    """Blue light lying low over the end of the avenues: in the hall, and along the finest wires before we sink between them."""
    return .8 * float(smooth(f, 40, 56) * (1 - smooth(f, 72, 90))) + float(smooth(f, 126, 147) * (1 - .6 * smooth(f, 150, 160)))


def grade(f):
    ev = -.75 + 1.75 * float(smooth(f, 10, 29)) + .25 * float(smooth(f, 58, 76)) + float((.50 * smooth(f, 24, 40) + .15 * smooth(f, 112, 126)) * (1 - smooth(f, 134, 150)))
    k = float(smooth(f, 30, 50) * (1 - smooth(f, 100, 150)))    # amber rather than salmon where the wires glow
    return dict(exposure=ev, wb=(1.0, 1 + .015 * k, 1 - .04 * k), bloom=.05, vignette=.14, grain=.010, look="AgX - Medium High Contrast", sat=1.24 - .19 * float(smooth(f, 14, 40)))


META = dict(name="wiring", frames=(F0, F1), spp=20, mblur=True, grade=grade)


# ---------------------------------------------------------------------- layout
def flight(step=.1):
    """Where the lens has been, as points."""
    return np.array([[_x(f), _y(f), _z(f)] for f in np.arange(F0, F1 + .01, step)])


def uv(box, lv):
    """World box (x0,x1,y0,y1) -> level box (u0,u1,v0,v1)."""
    x0, x1, y0, y1 = box
    return (y0, y1, x0, x1) if lv.along_x else (x0, x1, y0, y1)


COL = [(j, .341 + 13 * j * .147) for j in range(-4, 4)]          # the plugs stand in rows on broad straps of M13: (number, x)


def layout(rng):
    """-> segs {level: Segs}, vias {level: (x, y, net)} (via n sits on top of level n)."""
    S, V = {}, {n: [] for n in range(16)}
    # --- M15: broad straps along y, power and ground alternating; some give way to pairs of narrower lines or to fill squares
    P15 = LV[15].pitch
    top = []
    def strap(x, a_, b_, w=1.0, net=0, kind=1):
        top.append((x, a_ + OY, b_ + OY, w, net, kind))
    def squares(x, a_, b_):
        for y in np.arange(a_, b_ - 1.2, 1.9):
            strap(x, y, y + 1.3, .64, -1, 2)
    for i in range(-10, 11):
        x = X15 + i * P15
        if i in (-1, 0) or (abs(i) > 3 and rng.random() < .55):
            strap(x, -48, 48, net=i % 2)
        elif i == 1:                                            # upper right in frame 1
            strap(x, 3.4, 48, net=1)
            for q in (-.62, .62):
                strap(x + q, -48, 2.5 - .7 * (q > 0), .43, -1, 0)
        elif i == -2:                                           # lower part
            strap(x, -5.6, 48, net=0); squares(x, -48 + .35, -6.2)
        elif i == 2:
            strap(x, -48, 13.2, net=0); strap(x, 14.3, 48, net=0)
        elif i == -3:
            for q in (-.62, .62):
                strap(x + q, 7.6 + .8 * (q < 0), 48, .43, -1, 0)
            strap(x, -48, 6.7, net=1)
        else:
            c = rng.uniform(-20, 20)
            strap(x, -48, c, net=i % 2)
            if rng.random() < .5:
                squares(x, c + .7, 48)
            else:
                for q in (-.62, .62):
                    strap(x + q, c + .8, 48, .43, -1, 0)
    a = np.array(top)
    S[15] = Segs(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(int), a[:, 5].astype(int))
    # --- M14: bars along x, nearly all of them power, by turns of either kind. Next to the flight two bars end and open the hall
    lv = LV[14]
    s = []
    own = {0: [(-27, 31)], -1: [(-29, -4.45), (1.55, 30)], -2: [(-26, -5.2), (1.1, 33)], 1: [(-28, -.35), (.15, 30)], -3: [(-30, 28)], 2: [(-27, 31)], -4: [(-27, 32)], -5: [(-29, 30)], -6: [(-30, 29)], -7: [(-28, 31)]}
    signal = lambda k: k in (-2, -7, -12, 5, 11) or (abs(k) > 14 and k % 5 == 2)
    for k in range(-56, 56):
        yk = OY + (k + .5) * lv.pitch
        power = not signal(k)
        if k in own:
            s += [(yk, a_ + OX, b_ + OX, 1.06 if power else 1.0, k % 2, 1 if power else 0) for a_, b_ in own[k]]
            continue
        v = -26 - rng.uniform(0, 6)
        while v < 30:
            L = rng.uniform(14, 44) if power else rng.lognormal(math.log(9), .6)
            s.append((yk, v + OX, v + L + OX, 1.0 if not power else 1.06, k % 2, 1 if power else 0))
            v += L + rng.uniform(.35, .7)
    a = np.array(s)
    S[14] = Segs(a[:, 0], a[:, 1], a[:, 2], a[:, 3], np.where(a[:, 5] > 0, a[:, 4], -1).astype(int), a[:, 5].astype(int))
    # --- V14: three plugs where a strap crosses a bar of its own kind
    for i in range(-10, 11):
        uu = X15 + i * P15
        for j in np.where((S[14].kind == 1) & (S[14].net == i % 2) & (S[14].v0 + .8 < uu) & (S[14].v1 - .8 > uu))[0]:
            for dx in (-.55, 0, .55):
                V[14].append((uu + dx, S[14].u[j], 0))
    q = np.array(V[14]); V[14] = list(q[wl.covered(S[15], LV[15], q[:, 0], q[:, 1]) & wl.covered(S[14], LV[14], q[:, 0], q[:, 1])])
    # --- V13: plugs in rows, on straps that run the whole length of the hall; now and then one for a signal, on a pad of its own
    P = flight()
    hall = P[(P[:, 2] > LV[13].z1 - .1) & (P[:, 2] < LV[14].z0 + .1)]
    free = lambda x, y, r: np.min(np.hypot(hall[:, 0] - x, hall[:, 1] - y)) > r
    towers = []
    for j, x in COL:
        for i in np.where((S[14].kind == 1) & (S[14].net == j % 2) & (S[14].v0 + .3 < x) & (S[14].v1 - .3 > x))[0]:
            y = S[14].u[i]
            if NEAR[2] + .5 < y < NEAR[3] - .5 and free(x, y, .55) and (abs(y) < 5 or rng.random() < .92):
                towers.append((x, y, j % 2))
    towers = np.array(towers)
    sig = [(x + OX, OY - 1.5 * .82) for x in (1.4, -5.6)]
    for i in np.where((S[14].kind == 0) & (np.abs(S[14].u - OY + 1.5 * .82) > .01))[0]:
        for x in np.arange(-6.4, 5, 1.911) + .147 * 3 + .147 * rng.integers(-1, 2):
            if S[14].v0[i] + .4 < x < S[14].v1[i] - .4 and NEAR[2] + .5 < S[14].u[i] < NEAR[3] - .5 and rng.random() < .5:
                sig.append((x, S[14].u[i]))
    sig = [(round(x / .147) * .147, y) for x, y in sig if min(abs(x - c) for _, c in COL) > .55]
    V[13] = [(x, y, 0) for x, y, _ in towers] + [(x, y, -1) for x, y in sig]
    # --- M13 .. M0
    ext = {13: NEAR, 12: NEAR, 11: NEAR, 10: NEAR, 9: (-4.6, 4.6, -5, 4), 8: (-4.6, 4.6, -5, 4),
           7: (-3.4, 3.8, -4, 3), 6: (-3.4, 3.8, -4, 3), 5: (-2.6, 2.8, -2.8, 2.2), 4: (-2.4, 2.8, -2.8, 2), 3: (-1.7, 2.4, -1.9, 1.5), 2: (-1.7, 2.4, -1.9, 1.5),
           1: (-1.4, 2.4, -1.5, 1.3), 0: (-1.4, 2.6, -1.5, 1.3)}
    hole = {13: .10, 12: .12, 11: .20, 10: .24, 9: .24, 8: .24, 7: .22, 6: .20, 5: .13, 4: .115, 3: .060, 2: .045, 1: .028}
    net = 1000
    for n in range(13, -1, -1):
        rng = np.random.default_rng([SEED, n])                  # each level rolls its own dice: a change here leaves the others alone
        lv = LV[n]
        X0, X1, Y0, Y1 = ext[n]
        box = uv((X0, X1, Y0, Y1), lv)
        W = lv.wt
        if n >= 6:
            s = wl.bus_level(lv, box, rng, long=.62 if n == 13 else .48, mean=2.8 if n >= 10 else 2.0, lmin=1.0 if n >= 10 else .7, empty=.10 if n == 13 else .30, u_origin=wl.path_track(lv, P, hole[n]))
        elif n >= 4:
            s = wl.bus_level(lv, box, rng, long=.48, mean=1.3, lmin=.45, empty=.28, u_origin=wl.path_track(lv, P, hole[n]))
        elif n == 3:
            s = wl.fill_level(lv, box, rng, cell=9, dense=1.1, long_mean=34, p_empty=.22, gap=(.7, .9), wvar=.10, lmax=2.4)
        elif n == 2:
            s = wl.fill_level(lv, box, rng, cell=9, dense=1.1, long_mean=28, p_empty=.20, gap=(.7, .9), lmax=2.2)
        elif n == 1:
            s = wl.fill_level(lv, box, rng, cell=9, dense=1.1, long_mean=9, p_empty=.22, gap=(.7, 1.0), wvar=.06)
        else:
            s = m0(lv, box, rng)
        keep = []
        near = np.zeros((0, 3))
        if 4 <= n <= 12:                                        # ladders of stacked vias, straps exactly above each other
            near = towers[(towers[:, 0] > X0) & (towers[:, 0] < X1) & (towers[:, 1] > Y0) & (towers[:, 1] < Y1)]
            sp = .14 if n >= 6 else .087
            hw = .30 if n >= 6 else .24
            for x, y, _ in near:
                keep.append(uv((x - hw, x + hw, y - hw, y + hw), lv))
        if n == 13:
            keep += [(x - .30, x + .30, -99, 99) for _, x in COL] + [uv((x - .28, x + .28, y - .28, y + .28), lv) for x, y in sig]
        s = wl.cut(s, keep, W)
        if n == 13:                                             # the open canyon we fly along
            s = wl.cut(s, [(-.545, -.525, -7.5, 2.2)], W)
        if n in hole:
            far = 1.5 if n >= 10 else 1.1 if n >= 6 else .6 if n >= 4 else .20 if n > 1 else 0
            s = wl.clear_path(s, lv, P, hole[n], rng, (.5 * far, 1.5 * far))
        s = wl.clear_sight(s, lv, sight(n), rng=np.random.default_rng([SEED, n, 9]), away=6.0 if n <= 5 else 2.5)
        if n == 13:
            for j, x in COL:                                    # broad straps, cut once in a while
                e = np.sort(rng.uniform(Y0, Y1, 1)) if abs(x) > 2 else []
                e = np.concatenate([[Y0 - .2], e, [Y1 + .2]])
                for a_, b_ in zip(e[:-1], e[1:]):
                    s = Segs.join([s, Segs.make(x, a_ + .02, b_ - .02, .44 / W, net=j % 2, kind=1)])
            g = np.array(sig)
            s = Segs.join([s, Segs.make(g[:, 0], g[:, 1] - .26, g[:, 1] + .26, .42 / W, net=-1, kind=0)])
        if len(near):
            tu, tv = (near[:, 1], near[:, 0]) if lv.along_x else (near[:, 0], near[:, 1])
            for q in (-1, 0, 1):
                s = Segs.join([s, Segs.make(tu + q * sp, tv - hw + .01, tv + hw - .01, 1.0, net=near[:, 2], kind=1)])
        s = guide_wires(n, s, lv)
        if n == 1:                                              # the plugs at the end of the flight carry a wire each
            for x, y in PILLARS:
                i = np.where(np.abs(s.u - x) < .01)[0]; i = i[np.argmin(np.maximum(np.maximum(s.v0[i] - y, y - s.v1[i]), 0))]
                s.v0[i], s.v1[i] = min(s.v0[i], y - .026), max(s.v1[i], y + .026)
        if n < 13:                                              # vias from the level above
            up = S[n + 1]
            x, y, i, j = wl.connect(up, s, LV[n + 1], lv, rng, want=(1, 3) if n >= 4 else (1, 4), tries=16)
            V[n] += list(zip(x, y, up.net[i]))
            if n >= 4:
                near = near[np.abs(near[:, 0]) < 40]
                spu = .14 if n + 1 >= 6 else .087
                for a_ in (-1, 0, 1):
                    for b_ in (-1, 0, 1):
                        if (a_ + b_) % 2:
                            continue
                        dx, dy = (a_ * sp, b_ * spu) if not lv.along_x else (a_ * spu, b_ * sp)
                        V[n] += [(x_ + dx, y_ + dy, 0) for x_, y_, _ in near]
                q = wl.mesh_vias(up, s, LV[n + 1], lv)
                if len(q):
                    if len(near):
                        q = q[np.min(np.maximum(np.abs(q[:, None, 0] - near[None, :, 0]), np.abs(q[:, None, 1] - near[None, :, 1])), 1) > .33]
                    q = q[np.random.default_rng([SEED, n, 5]).random(len(q)) < .8]
                    V[n] += [(x_, y_, 0) for x_, y_, _ in q]
        net = wl.number_nets(s, net)
        S[n] = s
    V[0] += [(x, y, 0) for x, y in PILLARS]
    guide_vias(V)
    return S, {n: np.array(v, float).reshape(-1, 3) for n, v in V.items()}


# One signal leads us from M13 to the lowest wires: always a little ahead, along a wire, down a via, across, down again.
# level: (track, from, to, frame at which its light drops to the level below)
WAY = {13: (-.0773, -2.655, 7.662, 60.0), 12: (.0076, -3.022, 2.493, 64.2), 11: (-.4515, -2.996, .13, 71.6), 10: (-.6377, -2.493, 2.116, 78.6), 9: (.0752, -2.485, 1.464, 82.7),
       8: (-.3828, -1.798, 1.773, 86.0), 7: (-.1004, -2.126, -.29, 91.2), 6: (-.647, -1.395, 1.418, 96.2), 5: (.1237, -1.759, .692, 101.9), 4: (-.4196, -.86, 1.257, 106.4),
       3: (.2732, -1.267, .586, 111.8), 2: (-.2609, -.478, 1.134, 116.1), 1: (.3826, -.898, .507, 121.9), 0: (-.13, .242, 1.34, 168.0)}
ENTRY = 3.9                                                     # y at which it first shows, coming out from under a bar
SIG = 500                                                       # its number: + level for the wires, + 20 + level for the via under each of them


def way():
    """-> level: where on the wire the light comes in and where it drops to the next level, the frame at which it comes in, the frames it takes per um."""
    out = {}; t, gr = 60.0 - 9.3 * (ENTRY - WAY[12][0]), 9.3
    for n in range(13, -1, -1):
        a = WAY[n + 1][0] if n < 13 else ENTRY; b = WAY[n - 1][0] if n else 1.2
        gr = (WAY[n][3] - t) / abs(b - a) if n else 26.0        # along the last wire it takes its time
        out[n] = (a, b, t, gr); t = WAY[n][3] + gr * (LV[n].z0 - LV[n - 1].z1 if n else 0)
    return out


def sight(n):
    """Lines of sight that must stay open above the signal: from the lens to the stretch of wire it is running along."""
    out = []
    for l_, (v0, v1, t, _) in way().items():
        if l_ >= n:
            continue
        lv = LV[l_]; u = WAY[l_][0]; W = _sharp(t + 3) * 36 / _lens(t + 3); s = 1 if v1 > v0 else -1
        if l_ == 13:
            v0, t = 2.4, 40.0
        if l_ == 0:
            v0, v1, t = .0, .6, 130.0
        v = np.linspace(v0 - s * .05 * W, v1 + s * .15 * W, 60)
        for f in np.arange(t - 1, min(WAY[l_][3], t + 14) + 3.5, 1.0):
            c = np.array([_x(f), _y(f), _z(f)])
            for q in (-.45, .45):
                X = np.c_[v, np.full(len(v), u + q * lv.wt), np.full(len(v), lv.z1)] if lv.along_x else np.c_[np.full(len(v), u + q * lv.wt), v, np.full(len(v), lv.z1)]
                out.append(np.c_[np.broadcast_to(c, X.shape), X])
    if n <= 3:                                                  # and the street we are going to land in
        X = np.stack(np.meshgrid(np.linspace(.0, .10, 21), np.linspace(-.032, .032, 7), [.020]), -1).reshape(-1, 3)
        out += [np.c_[np.broadcast_to([_x(f), _y(f), _z(f)], X.shape), X] for f in np.arange(130, 149, 1.0)]
    return np.concatenate(out) if out else np.zeros((0, 6))


def guide_wires(n, s, lv):
    u, a, b, _ = WAY[n]
    s = wl.cut(s, [(u - lv.pitch * .5, u + lv.pitch * .5, a - .6 * lv.wt, b + .6 * lv.wt)], lv.wt)
    return Segs.join([s, Segs.make(u, a, b, 1.0, net=SIG + n, kind=0)])


def guide_vias(V):
    for n in range(13, 0, -1):
        x, y = (WAY[n - 1][0], WAY[n][0]) if LV[n].along_x else (WAY[n][0], WAY[n - 1][0]); r = .8 * LV[n - 1].wt
        V[n - 1] = [q for q in V[n - 1] if abs(q[0] - x) > r or abs(q[1] - y) > r] + [(x, y, SIG + 20 + n)]


LOWGLOW = [.45, .55, .65, .75, .9] + [1.0] * 11                 # per level: the finest wires glow less
# the signal on its way down, for the soundtrack: 4.5 frames before its light drops onto a level, that level, the spot (x, y), its strength
CUES = [(40.0, 13, -.0773, 1.67, .8), (55.5, 12, -.0773, .0076, 1), (67.1, 10, -.4515, -.6377, .95), (78.2, 8, .0752, -.3828, .9), (86.7, 6, -.1004, -.647, .8),
        (97.4, 4, .1237, -.4196, .75), (107.3, 2, .2732, -.2609, .7), (117.4, 0, .3826, -.13, .6)]


def cues(S, t0, amp, dur=None, gr=None, v0=None, v1=None):
    """Dim every net that would pass close to the lens or around the signal: light belongs in the far distance. Then send the signal on its way."""
    ff = np.arange(F0, F1 + 1, 2); P = np.array([[_x(f), _y(f), _z(f)] for f in ff]); r = np.array([_focus(f) for f in ff])
    near = np.full(len(t0), 9.0)
    for n in range(14):
        lv, s = LV[n], S[n]
        for q in np.linspace(0, 1, 9):
            v = s.v0 + (s.v1 - s.v0) * q
            X = np.c_[v, s.u, 0 * v + lv.z0 + lv.t / 2] if lv.along_x else np.c_[s.u, v, 0 * v + lv.z0 + lv.t / 2]
            i = np.where(np.hypot(X[:, 0] + .6, X[:, 1] - .8) < 6)[0]
            d = np.min(np.linalg.norm(X[i][:, None] - P[None], axis=2) / r[None], 1)
            np.minimum.at(near, np.maximum(s.net[i], 0), d)
    amp *= smooth(near, 2.2, 3.6) * (1 - smooth(t0, 96, 112))
    for n, (a_, b_, t_, g_) in way().items():
        for j in (SIG + n, SIG + 20 + n):
            t0[j], amp[j] = t_, float(np.interp(t_, [c[0] + 4.5 for c in CUES], [c[4] for c in CUES]))
            if dur is not None:
                dur[j], gr[j], v0[j], v1[j] = (1.0 if n else 2.2), g_, a_, b_


ROW, ROW0 = .130, -.0535                                        # height of a cell row and where row 0 begins: this puts a signal track on y = 0, the one left free for the flight
PILLARS = [(.144, -.0535), (.192, -.084), (.240, .0765)]            # plugs that frame the view down the last avenue
SLOT = (-.052, .105, .42, .80)                                  # x: the free track opens; its two neighbours end and leave a hall open to the transistors; they go on; the free track closes


def m0(lv, box, rng):
    """Row after row: a rail 26 nm wide, then four thin signals 23 nm apart (rail to first signal 30.5 nm, middle to middle)."""
    u0, u1, v0, v1 = box
    U, A, B, W, K = [], [], [], [], []
    def put(u, a, b, w=.86, k=0):
        if b - a > .02:
            U.append(u); A.append(a); B.append(b); W.append(w); K.append(k)
    for r in range(int(math.floor(u0 / ROW)) - 1, int(math.ceil(u1 / ROW)) + 2):
        c = ROW0 + r * ROW
        for k in range(4):
            u = c + .0305 + k * .023
            lane = r == 0 and k < 3                             # our street: the free track (k = 1) and the walls left and right of it
            v = round(v0 / .048) * .048 - .048 * rng.integers(0, 6) + .0165    # cuts sit on the gate grid
            while v < v1:
                L = .048 * rng.integers(5, 26) - .015
                if not lane:
                    put(u, v, v + L)
                elif k == 1:
                    put(u, v, min(v + L, SLOT[0])); put(u, max(v, SLOT[3]), v + L)
                else:
                    put(u, v, min(v + L, SLOT[0] - .18)); put(u, max(v, SLOT[2] + .45), v + L)
                v += L + .015 + (.048 if rng.random() < .1 else 0)
            if lane and k != 1:
                put(u, SLOT[0] - .165, SLOT[1], 1.16); put(u, SLOT[2], SLOT[2] + .435, 1.16)
        put(c, v0 - .2, v1 + .2, .026 / lv.wt, 1)
    s = Segs.make(np.array(U), np.array(A), np.array(B), np.array(W), net=-1, kind=np.array(K))
    s.net[s.kind == 1] = 0
    return s


# ----------------------------------------------------------------------- scene
# the crystals of the two uppermost copper levels (shot 6 shows the same ones in its last frames)
TOP = {15: dict(grain=1.7, wave=.0006, wave_scale=16.0), 14: dict(grain=.85, wave=.0005, wave_scale=26.0)}
TOP_ALL = dict(tilt=.030, tone=.05, twin=.30, thin=True, rough=(.07, .15), warp=.22, side_rough=.52, liner=(.40, .355, .325))


def build():
    rng = np.random.default_rng(20)
    sc = bpy.context.scene
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces = 4, 1, 3, 0      # further reflections only add noise
    sc.cycles.sample_clamp_indirect = 3.0
    for f, v in ((F0, .22), (150, .22), (160, .11)):            # the fall is fast; half a frame would smear the subject. At the end the walls pass a hand's breadth away
        sc.render.motion_blur_shutter = v; sc.render.keyframe_insert("motion_blur_shutter", frame=f)
    wm.MODE = MODE
    S_ = lambda a_, b_: (lambda f: float(smooth(f, a_, b_)))    # everything slow in the light, as curves over the frames
    ang = lambda fn, g: (lambda f: fn(math.radians(g(f))))
    clk = wm.clock((F0, F1), Density=haze_density, Focus=_focus, Env=env, Cool=cool, Horizon=horizon,
                   Sun=sun_strength, SunC=ang(math.cos, sun_height), SunS=ang(math.sin, sun_height), SkyC=ang(math.cos, _yaw), SkyS=ang(math.sin, _yaw),
                   Key=lambda f: 1.1 + .8 * S_(18, 34)(f), Open=lambda f: 2.9 * (1 - S_(18, 34)(f)),                      # the long softbox of the opening
                   Studio=lambda f: 1 - .80 * S_(156, 162)(f), Bolt=lambda f: .20 * S_(148, 154)(f) * (1 - S_(156, 161)(f)),   # white light leaves the last street
                   Low=lambda f: .12 + .88 * S_(46, 88)(f), Deep=lambda f: math.exp(-max(_z(f), 0) / .34),                # blue from the depths
                   Swell=swell, SwellW=lambda f: 1.8 + 4.6 * S_(151, 167)(f), Point=lambda f: .6 + 4.4 * S_(152, 166)(f), Sheets=S_(163, 167),
                   LdX=toward_light(0), LdY=toward_light(1), LdZ=toward_light(2))
    haze = wm.haze_group(clk, Z_TOP + .02, high=(.004, .008, .015, 1), far=(.013, .037, .088, 1), low=(.006, .022, .060, 1), lowfar=(.030, .115, .300, 1), glow_h=.34)
    S, V = layout(rng)

    # --- metals: copper above. From M5 down first the walls and rims wear a pale cobalt skin around the copper, then it covers the tops as well
    cu, co = np.array([.925, .520, .385]), np.array([.70, .62, .55])
    PALE = {5: (0, .35, .5), 4: (.10, .75, .9), 3: (.42, 1, 1), 2: (.80, 1, 1), 1: (1, 1, 1), 0: (1, 1, 1)}      # how much of it lies on the top, the walls and the rim
    skin_of = lambda n, i, a_, b_: tuple(np.array(a_) * (1 - PALE.get(n, (0, 0, 0))[i]) + np.array(b_) * PALE.get(n, (0, 0, 0))[i])
    M = {}
    for n, lv in enumerate(LV):
        base, side, rim = skin_of(n, 0, cu, co), skin_of(n, 1, cu, co), skin_of(n, 2, (.40, .355, .325), (.62, .56, .50))
        if n in TOP:
            M[n] = wm.metal(f"M{n}", haze, clk, base=base, z0=lv.z0, h=lv.t, **TOP[n], **TOP_ALL)
            continue
        M[n] = wm.metal(f"M{n}", haze, clk, {0: .015, 1: .021}.get(n, max(.024, lv.wt * 1.5)), base=base, tilt=.036 if n >= 5 else .030, tone=.06, twin=.20, shift=(.61, .37, .13) if n == 0 else (0, 0, 0),
                        rough=(.16, .25) if n == 13 else (.10, .20), side_rough=.20 if n == 0 else .30, wave=lv.wt * (.018 if n == 0 else .024), wave_scale=1.1 / lv.wt, micro=lv.wt * .09, warp=.28, liner=rim, side=side if n <= 5 else None, along=(1.0, 0.0, 0.0) if lv.along_x else (0.0, 1.0, 0.0), z0=lv.z0, h=lv.t, bolts=.048 if n == 0 else 0.0, fine=4.8 / lv.wt if 1 <= n <= 5 else 0.0,
                        **(dict(ember=((1.0, .30, .055, 1), (1.0, .36, .075, 1))) if n <= 4 else {}))      # further down the light stays gold: red would turn violet in the blue air

    # nets switch on once each, scattered over the shot; power never does
    nn = int(max(s.net.max() for s in S.values())) + 2
    t0 = rng.uniform(-70, F1 + 10, nn); amp = (rng.random(nn) < .05) * rng.uniform(.12, .30, nn); dur = rng.uniform(4, 9, nn); gr, v0, v1 = np.zeros(nn), np.zeros(nn), np.zeros(nn)
    amp[:1000] = 0
    tone = rng.uniform(-1, 1, nn)
    cues(S, t0, amp, dur, gr, v0, v1)

    # --- thick metal, unique meshes
    for n in (15, 14):
        lv, s = LV[n], S[n]
        mg = wl.Merge()
        for i in range(len(s)):
            L = s.v1[i] - s.v0[i]; mid = (s.v0[i] + s.v1[i]) / 2
            xs = np.arange(-50, 50, 2.0)                        # ruled edges; rows of points closer than that only spoil the normals
            geo = wl.wire_geo(L, lv.wt * s.w[i], lv.wb * s.w[i], lv.t, rc=.28 if n == 15 else .15, xs=xs, narc=6,
                              ler=0.0, rng=rng, liner=.016 if n == 15 else .010, dish=.010 if n == 15 else .006, horn=.003 if n == 15 else .002)
            p = (mid, s.u[i], lv.z0) if lv.along_x else (s.u[i], mid, lv.z0)
            mg.add(geo, p, turn=not lv.along_x)
        mg.object(f"M{n}", M[n])

    # --- thin metal, instanced from a library of lengths
    for n in range(13, -1, -1):
        lv, s = LV[n], S[n]
        L = s.v1 - s.v0
        # library: ordinary widths, plus one set for wide pieces (pads, rails)
        wide = s.w > 1.4
        src, idx = [], np.zeros(len(s), int); sx = np.ones(len(s))
        ler = max(.00045, .012 * lv.wt)
        for grp, wf in ((~wide, 1.0), (wide, float(np.median(s.w[wide])) if wide.any() else 1.0)):
            if not grp.any():
                continue
            w = lv.wt * wf
            lo, hi = L[grp].min(), L[grp].max()
            lib = np.array([lo]) if hi / lo < 1.06 else np.geomspace(lo, hi, max(2, int(math.log(hi / lo) / math.log(1.22)) + 1))
            base = len(src)
            for l_ in lib:
                for v in range(2):
                    g = wl.wire_geo(l_, w, lv.wb * wf, lv.t, rc=None if wf == 1 else lv.wt * .5, ds=max(.004, lv.wt * (.2 if l_ < 2.5 else .34)), narc=7, ler=ler, liner=lv.wt * {5: .045, 4: .065, 3: .080}[n] if 3 <= n <= 5 else None, corr=max(.022, lv.wt * .5), rng=rng)
                    src.append(wl.obj(f"M{n}_{len(src):03d}", wl.raw_mesh(f"M{n}_{len(src):03d}", *g[:2], M[n], {"liner": g[2]})))
            q = np.abs(np.log(L[grp])[:, None] - np.log(lib)[None]).argmin(1)
            idx[grp] = base + 2 * q + rng.integers(0, 2, grp.sum()); sx[grp] = L[grp] / lib[q]
        mid = (s.v0 + s.v1) / 2
        pos = np.c_[mid, s.u, np.full(len(s), lv.z0)] if lv.along_x else np.c_[s.u, mid, np.full(len(s), lv.z0)]
        rot = np.zeros((len(s), 3)); rot[:, 2] = (0 if lv.along_x else math.pi / 2) + math.pi * rng.integers(0, 2, len(s))
        wy = np.where(wide, 1.0, s.w)
        instances(f"L{n}", src, pos, rot, np.c_[sx, wy, np.ones(len(s))], idx, attrs=dict(t0=t0[s.net], amp=amp[s.net] * LOWGLOW[n], dur=dur[s.net], gr=gr[s.net], v0=v0[s.net], v1=v1[s.net], tone=tone[s.net]))

    # --- vias: part of the line above
    for n, v in V.items():
        if len(v) == 0:
            continue
        lo, up = LV[n], LV[n + 1]
        h = up.z0 - lo.z1
        src = []
        for k in range(3):
            if n >= 13:
                g = wl.via_geo(h + .01, .17 if n == 13 else .19, along=.30, across=up.wb * (.47 if n == 13 else .2), over=.006, segs=56, rings=14, flare=1.18, wob=.004, rng=rng, s0=.72, lid=True)
            else:
                r0 = min(lo.wt * .43, up.wt * .36)
                g = wl.via_geo(h + .002, r0, along=r0 * 2.3, across=up.wb * .48, over=.001, segs=22, rings=8, flare=1.3, wob=r0 * .05, rng=rng)
            src.append(wl.obj(f"V{n}_{k}", wl.raw_mesh(f"V{n}_{k}", *g[:2], M[n + 1], {"liner": g[2]})))
        rot = np.zeros((len(v), 3)); rot[:, 2] = (0 if up.along_x else math.pi / 2) + math.pi * rng.integers(0, 2, len(v))
        nt = v[:, 2].astype(int); g_ = nt >= 0; nt = np.where(g_, nt, 0)
        instances(f"V{n}", src, np.c_[v[:, 0], v[:, 1], np.full(len(v), lo.z1)], rot, None, rng.integers(0, 3, len(v)),
                  attrs=dict(t0=t0[nt], amp=amp[nt] * g_ * LOWGLOW[n], dur=dur[nt], gr=gr[nt], v0=v0[nt], v1=v1[nt], tone=tone[nt]))

    far_field(M, haze, rng)
    device(haze, clk, rng)
    lights(clk)
    if MODE:
        plate_camera()
    else:
        bake_camera(cam, F0, F1, unit_m=1e-6, clip=(.0004, 400))
    n_i = sum(len(s) for s in S.values()), sum(len(v) for v in V.values())
    print(f"[wiring] {n_i[0]} wires, {n_i[1]} vias", flush=True)


def far_field(M, haze, rng):
    """Beyond the routed area: one periodic tile of the two uppermost thin levels, repeated, over a dark floor."""
    P = 60 * LV[13].pitch
    X0, X1, Y0, Y1 = NEAR
    pts, sy = [], []
    for i in range(-3, 4):                                      # above and below the routed block (in y)
        for j in range(4):
            for y0 in (Y1 + .02 + j * P, Y0 - .02 - (j + 1) * P):
                pts.append(((X0 + X1) / 2 + (i - .5) * P, y0, 0)); sy.append(1.0)
    for i in range(3):                                          # left and right of it (in x)
        for y0 in (Y0, (Y0 + Y1) / 2):
            for x0 in (X1 + .02 + i * P, X0 - .02 - (i + 1) * P):
                pts.append((x0, y0, 0)); sy.append((Y1 - Y0) / 2 / P)
    scale = np.c_[np.ones(len(sy)), sy, np.ones(len(sy))]
    for n, tr in ((13, 60), (12, 65)):
        lv = LV[n]; mg = wl.Merge(); first = {}
        l2 = wl.Level(n, lv.z0, lv.t, lv.wt, lv.wb, P / tr, lv.gap)
        s = wl.bus_level(l2, (.01, P - .01, 0, P), rng, long=.72, mean=2.6, lmin=1.0, empty=.12, gap=(.6, 1.2), breaks=.6)
        for u, v0, v1 in zip(s.u, np.maximum(s.v0, .02), np.minimum(s.v1, P - .02)):
            if v1 > v0 + 2 * lv.wt:
                mid = (v0 + v1) / 2
                mg.add(wl.brick_geo(v1 - v0, lv.wt, lv.wb, lv.t), (mid, u, lv.z0) if lv.along_x else (u, mid, lv.z0), turn=not lv.along_x)
        instances(f"F{n}", mg.object(f"far{n}", M[n]), pts, None, scale)
    b, z, e = Build(), LV[11].z1, 60
    under = wm.woven("under", haze)
    for x0, x1, y0, y1 in ((-e, X0, -e, e), (X1, e, -e, e), (X0, X1, -e, Y0), (X0, X1, Y1, e)):
        b.quads([[[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]], under)
    b.object("under")


def device(haze, clk, rng):
    """Under everything: gate bars on an unbroken 48 nm rhythm, contact bars between them, channels shining up through the slits."""
    gate = wm.gates("gate", haze)
    tung = wm.plain("tungsten", haze, (.537, .536, .519), .36)
    glow = wm.transistors("channels", haze, clk, gain=2.2, row=ROW, row0=ROW0)
    x = np.arange(-30, 50) * .048
    b = Build()
    b.boxes(np.c_[x + .024, 0 * x, 0 * x - .066], [[.017, 2.8, .076]], gate, chamfer=.003)
    xs, ys, ls = [], [], []
    for r in range(-11, 11):
        for q0, q1 in ((.07, .43), (.57, .93)):
            for xx in x:
                if rng.random() < .93 or r == 0:
                    a_, b_ = ROW0 + (r + q0) * ROW, ROW0 + (r + q1) * ROW
                    if r == 0:                                  # the middle of our street stays free: between the two halves of a cell there is nothing to contact
                        a_, b_ = (a_, -.0105) if q0 < .5 else (.0105, b_)
                    xs.append(xx); ys.append((a_ + b_) / 2); ls.append(b_ - a_)
    b.boxes(np.c_[xs, ys, np.full(len(xs), -.036)], np.c_[np.full(len(xs), .018), ls, np.full(len(xs), .050)], tung, chamfer=.003)
    b.quads([[[-1.45, -1.4, -.092], [2.4, -1.4, -.092], [2.4, 1.4, -.092], [-1.45, 1.4, -.092]]], glow)
    b.object("device")
    x, y, z = SHEETS                                            # in the last frames the first transistor shows: thin blue outlines of three stacked sheets, just where shot 8 has them
    b = Build(); b.quads([[[x, y + .070, z - .030], [x, y - .050, z - .030], [x, y - .050, z + .030], [x, y + .070, z + .030]]], wm.outlines("sheets", clk, y, z)); wm.lens_only(b.object("sheets"))
    floor = wm.plain("floor", haze, (.02, .025, .035), .6, 0.0)
    b = Build(); b.quads([[[-60, -60, -.16], [60, -60, -.16], [60, 60, -.16], [-60, 60, -.16]]], floor); b.object("floor")


def lights(clk):
    sc = bpy.context.scene
    wm.sky(sc.world, (.50, .36, .79), (1.0, .80, .52), 1.0, (.050, .056, .074, 1), (.010, .030, .085, 1), (.013, .037, .088, 1), (.030, .115, .300, 1), strip=.4, clk=clk)
    # a soft window that falls with us, ahead and above, so polished tops catch it; always the same apparent size
    ld = bpy.data.lights.new("key", "AREA"); ld.shape = "RECTANGLE"
    ob = bpy.data.objects.new("key", ld); sc.collection.objects.link(ob); ob.rotation_mode = "QUATERNION"
    wm.soft_window(ld, (.90, .95, 1.0), edge=.95)
    ob.visible_camera = False
    for f in range(F0 - 1, F1 + 2):
        s = _focus(f) * .9
        c = np.array([_x(f), _y(f), _z(f)])
        yw = math.radians(_yaw(f)); R = lambda v: np.array([v[0] * math.cos(yw) - v[1] * math.sin(yw), v[0] * math.sin(yw) + v[1] * math.cos(yw), v[2]])
        p = c + s * R((1.15, .45, .42)); aim = c + s * R((.55, -.05, -.55))
        ob.location = p; ob.rotation_quaternion = look_quat(p, aim)
        ld.size, ld.size_y = 1.2 * s, .85 * s
        ld.energy = 20.0 * ld.size * ld.size_y * float(smooth(f, 17, 33) * (1 - smooth(f, 36, 52)))
        ob.keyframe_insert("location", frame=f); ob.keyframe_insert("rotation_quaternion", frame=f)
        for k in ("size", "size_y", "energy"):
            ld.keyframe_insert(k, frame=f)
    # blue light rising from the depths: sheets of glow under the hall floor's surface and between the level groups
    for nm, z, sx, e in (("up_hall", 1.424, 14, .035),):
        ld = bpy.data.lights.new(nm, "AREA"); ld.shape = "SQUARE"; ld.size = sx; ld.color = (.16, .42, 1.0)
        ob = bpy.data.objects.new(nm, ld); sc.collection.objects.link(ob); ob.location = (-.5, -2.0, z); ob.rotation_euler = (math.pi, 0, 0)
        ob.visible_camera = False; ob.visible_glossy = True
        ld.energy = e * sx * sx


def plate_camera():
    cd = bpy.data.cameras.new("Plate"); ob = bpy.data.objects.new("Plate", cd); sc = bpy.context.scene
    sc.collection.objects.link(ob); sc.camera = ob
    cd.type = "ORTHO"; cd.ortho_scale = 60.0; cd.clip_start, cd.clip_end = .1, 200
    p = cam(1); ob.location = p["loc"]; ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = p["quat"]
