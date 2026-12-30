"""Shot 6: the wafer's surface. Straight reflection with film colour, plus the light its gratings send to the lens.

A line grating of pitch d sends wavelength w of order m from the lamp to the lens when d (Lx + Vx) = m w and Ly + Vy = 0,
with L and V the unit vectors to lamp and lens. The lamps are long thin tubes, so for every point of the wafer the second
condition picks one spot on the tube and the first gives the wavelength. That is solved in closed form here: no noise, and
the colours move with lens, lamp and stage exactly as they should.
"""
import math, os
import numpy as np
import bpy
from fab.mats import as_image
from shots import wafer_time as T, wafer_maps as M, wafer_chip as C, wafer_top as TOP
from shots.wafer_nodes import Tree, S
from shots.wafer_paint import P_LO, P_SPAN


def _load(path, data):
    im = bpy.data.images.load(str(path), check_existing=True)
    im.colorspace_settings.name = "Non-Color" if data else "sRGB"
    im.alpha_mode = "CHANNEL_PACKED"
    return im


def _table(name, a):
    a = np.asarray(a, np.float32)
    if a.shape[-1] == 3:
        a = np.concatenate([a, np.ones((*a.shape[:2], 1), np.float32)], -1)
    im = bpy.data.images.new(name, a.shape[1], a.shape[0], alpha=True, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"; im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(np.ascontiguousarray(a).ravel()); im.update(); im.pack()
    return im


class Lamp:
    """A straight tube of light in the machine's frame. axis 'y': runs along y at (at, z) from a to b; axis 'x' likewise.
    `tube`, `glare`: diameter and radiance of the glass itself; `width`, `power`: the glow around it that feeds the gratings; `soft`: how gently it ends."""
    def __init__(s, axis, at, z, a, b, width, color, power=1.0, tube=8.0, glare=50.0, fade=None, soft=26.0):
        s.axis, s.at, s.z, s.a, s.b, s.width, s.color, s.power = axis, at, z, a, b, width, np.asarray(color, float), power
        s.tube, s.glare, s.fade, s.soft = tube, glare, fade or (lambda f: 1.0), soft


LEVELS = 6                                                      # finer than 0.235 um per texel is real metal, see wafer_top
OPEN = (108.0, 112.0)                                           # frames over which the painted chip gives way to it


def wafer_material(cam, lamps, slit_on, name="wafer"):
    fr = (T.F0, T.F1)
    maps = M.build_maps(cam, fr, n_levels=LEVELS)
    mat, t = Tree.material(name)
    geo = t.N.new("ShaderNodeNewGeometry"); cd = t.N.new("ShaderNodeCameraData")
    P = S(t, geo.outputs["Position"]); V = S(t, geo.outputs["Incoming"])
    px, py, _ = t.xyz(P)
    vx, vy, vz = t.xyz(V)

    # ---------------------------------------------------------------- which map level
    ang = t.value("um per mm and pixel", lambda f: T.SENSOR / cam(f)["lens"] / 2560 * 1000, fr)
    foot = S(t, cd.outputs["View Distance"]) * ang                  # width of one picture point on the wafer, um
    rnd = t.node("ShaderNodeTexWhiteNoise", props=dict(noise_dimensions="3D"), Vector=P)
    lg = lambda q: math.log(q) / math.log(M.RATIO)
    v = t.log(M.TAU0 / foot, M.RATIO) + lg(M.BLEND_HI)
    fl = t.floor(v)
    n = fl - 1.0 + ((v - fl) > rnd * (lg(M.BLEND_HI) - lg(M.BLEND_LO)))
    top = maps["n"] - 1
    n = t.max(0.0, t.min(float(top), n))
    K = np.zeros((2, maps["n"], 4), np.float32)
    for l in maps["levels"]:
        K[0, l["k"]] = (1 / l["tx"], l["ox"] - l["x0"] / l["tx"], 1 / l["ty"], l["oy"] - l["y0"] / l["ty"])
        K[1, l["k"]] = (l["x0"] + 3 * l["tx"], l["x0"] + (l["w"] - 3) * l["tx"], l["y0"] + 3 * l["ty"], l["y0"] + (l["h"] - 3) * l["ty"])
    kim = _table("wafer_levels", K)
    def const(row, nn):
        c, a = t.image(kim, (nn + .5) / maps["n"], (row + .5) / 2, "Closest")
        x, y, z = t.xyz(c)
        return x, y, z, a
    X, Y = px * 1000.0, py * 1000.0
    bx0, bx1, by0, by1 = const(1, n)
    inside = (X > bx0) * (X < bx1) * (Y > by0) * (Y < by1)
    path = (n > 2.5) * inside
    n = t.mix(path, t.min(n, 2.0), n)
    sx, ox, sy, oy = const(0, n)
    gx, gy = (px - T.FIELD0[0]) / T.FX, (py - T.FIELD0[1]) / T.FY
    fx, fy = t.fract(gx), t.fract(gy)
    die, own = t.vec(t.floor(gx) + .5, t.floor(gy) + .5), (abs(gx - .5) < .5) * (abs(gy - .5) < .5)      # `own`: the one we fall into
    dw, _, _ = t.xyz(t.node("ShaderNodeTexWhiteNoise", out=1, props=dict(noise_dimensions="2D"), Vector=die)); _, dh, _ = t.xyz(t.node("ShaderNodeTexWhiteNoise", out=1, props=dict(noise_dimensions="2D"), Vector=die))
    X, Y = t.mix(path, fx * C.W, X), t.mix(path, fy * C.H, Y)
    U, W = X * sx + ox, Y * sy + oy
    (Fw, Fh), (Pw, Ph) = maps["size"]["F"], maps["size"]["P"]
    f = maps["files"]
    cF, _ = t.image(_load(M.OUT / f["F_rgb"], False), U / Fw, W / Fh)
    cP, _ = t.image(_load(M.OUT / f["P_rgb"], False), U / Pw, W / Ph)
    chip = t.mixc(path, cF, cP)
    gF, aF = t.image(_load(M.OUT / f["F_grat"], True), U / Fw, W / Fh, "Closest")
    gP, aP = t.image(_load(M.OUT / f["P_grat"], True), U / Pw, W / Ph, "Closest")
    pcx, pcy, ex = t.xyz(t.mixc(path, gF, gP)); ey = t.mix(path, aF, aP)

    # ---------------------------------------------------------------- where on the wafer
    dx, dy = px - T.CENTRE[0], py - T.CENTRE[1]
    r = t.sqrt(dx * dx + dy * dy)
    printed = t.ramp(r, T.R_EDGE + .04, T.R_EDGE - .04)

    # ---------------------------------------------------------------- layers: a wave of new film runs out from every exposed field
    age0, in0 = first_pass(t, px, py)
    grown = t.max(layers(t, px, py), t.ramp(age0, .6, 6.5) * in0)       # behind the very first strip of light the pattern comes up at once
    lum = t.vm("DOT_PRODUCT", chip, (.35, .45, .2))
    wob = t.node("ShaderNodeTexNoise", props=dict(noise_dimensions="2D"), Vector=t.vm("SCALE", P, scale=.011), Scale=1.0, Detail=1.0)
    thick = film_nm(t, grown) * (1.0 + .05 * (r / 150.0) ** 2.0 + (wob - .5) * .10)
    late = t.ramp(grown, 2.9, 5.9)                                  # copper takes over from bare films
    relief = t.ramp(grown, .2, 3.4)
    thick = thick + (lum - .33) * 260.0 * relief * (1.0 - late * .5)
    fim = _table("wafer_film", M.film_table())
    film, _ = t.image(fim, thick / M.FILM_MAX, .5)
    film = t.scale(film, 1.25 - .25 * relief + (lum - .33) * 1.2 * relief)
    # the cover glass over the finished copper is never quite even: faint pink and green clouds, gone before the real metal opens
    amp = t.value("cover glass", lambda q: .20 * float(T.smooth(q, 40, 70) * (1 - T.smooth(q, 100, 107.9))), fr)
    c1, c2 = (t.node("ShaderNodeTexNoise", props=dict(noise_dimensions="2D"), Vector=t.vec(px * k + o, py * k - o), Scale=1.0, Detail=2.0) - .5 for k, o in ((1.1, 3.0), (1.9, 11.0)))
    chip = t.mulc(chip, t.vec(1.0 + amp * (c1 + c2 * .3), 1.0 + amp * (c1 * -.7 + c2 * .8), 1.0 + amp * (c1 * -.2 - c2 * 1.2)))
    flat = t.mixc(late, film, chip)
    # the bare margin: films end one after another
    rim = film_rim(t, r, thick, fim)
    flat = t.mixc(printed, rim, flat)

    # ---------------------------------------------------------------- gratings
    mx, my = t.value("machine x", lambda q: T.machine(q)[0], fr), t.value("machine y", lambda q: T.machine(q)[1], fr)
    qx, qy = px - mx, py - my
    odd = t.mix(own, 1.0 + (dw - .5) * .11, 1.0)                    # no two chips print quite alike: the colours break at every chip
    dpx, dpy = t.m("POWER", P_SPAN, pcx) * P_LO * odd, t.m("POWER", P_SPAN, pcy) * P_LO * odd
    band = _table("wafer_bands", M.band_table())
    total = None
    for i, L in enumerate(lamps):
        if L.axis == "y":
            c = tube(t, band, L, qx, qy, vx, vy, dpx); e = ex
        else:
            c = tube(t, band, L, qy, qx, vy, vx, dpy); e = ey
        c = t.scale(c, e * t.value(f"lamp {i}", L.fade, fr))
        total = c if total is None else t.addc(total, c)
    total = t.scale(total, t.mix(own, .84 + dh * .30, 1.0) * 1.32 / (1.0 + .13 * t.vm("DOT_PRODUCT", total, (.3, .5, .2))))      # the brightest bars are held back
    h = t.fract(pcx * 7.3) * 2.0                                    # structures ripen one after another
    gain = t.ramp(grown, h + .4, h + 3.0) * (.35 + .65 * t.ramp(grown, 1.6, 5.8))
    first = t.value("first wave", lambda q: .32 * float(T.smooth(q, 6, 15) * (1 - T.smooth(q, 19, 29))), fr)       # the first exposure already sends a faint rainbow out over the bare films
    gain = t.max(gain, t.ramp(grown, h * .35 + .14, h * .35 + 1.05) * first) * printed
    dawn = t.value("dawn", lambda q: .06 + .94 * float(T.smooth(q, 2.5, 9.5)), fr)              # we begin with nothing but the strip of light
    glow = t.scale(total, gain * dawn)
    # one stop less light on all the others leads the eye to the die we are going to fall into
    lead = t.value("lead the eye", lambda q: .5 * float(T.smooth(q, 38, 60)), fr)
    away = t.max(abs(px - T.FIELD0[0] - T.FX / 2) - T.FX / 2, abs(py - T.FIELD0[1] - T.FY / 2) - T.FY / 2)
    dim = 1.0 - lead * t.ramp(away, -.05, 1.1)
    glow, flat = t.scale(glow, dim), t.scale(flat, dim)
    glow = t.addc(glow, t.scale(rainbow(t, px, py, V), lum * 2.0))

    # ---------------------------------------------------------------- the slit of violet light
    slit = slit_light(t, qx, qy, px, py, slit_on)
    body = .35 + lum * 1.7 * relief + .3 * (1.0 - relief)
    late_glow = trail(t, px, py) * printed * (.10 + 1.5 * lum * relief + .25 * (1.0 - relief))
    near = t.value("close to the strip", lambda q: float(1 - T.smooth(q, 13, 21)), fr)
    body = t.mix(near, body, t.mix(t.ramp(age0, -.5, .8), .62, .22 + 1.15 * lum))       # from close by the pattern comes up in the light itself
    late_glow = late_glow + dawn * latent(t, age0, in0, lum, near)
    glow = t.addc(glow, t.addc(t.scale((.42, .16, 1.0), slit * body), t.scale((.22, .06, 1.0), late_glow)))

    # ---------------------------------------------------------------- surface
    wave = t.node("ShaderNodeTexNoise", props=dict(noise_dimensions="2D"), Vector=t.vm("SCALE", P, scale=.017), Scale=1.0, Detail=1.0, out=1)
    wv = t.vm("SCALE", t.vm("SUBTRACT", wave, (.5, .5, .5)), scale=.0035)
    wx, wy, _ = t.xyz(wv)
    nrm = t.vm("NORMALIZE", t.vec(wx + dx * 2.2e-6, wy + dy * 2.2e-6, 1.0))
    rough = t.mix(late, .02, .045)
    sh = t.add_shader(t.glossy(flat, rough, nrm), t.emission(glow))
    # what the camera sees fades from paint to metal; light on its way back up from the metal passes freely, or the picture dips halfway
    seen = S(t, t.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"])
    hole = t.value("open", lambda q: float(os.environ.get("WAFER_HOLE") or T.smooth(q, *OPEN)), fr)
    hole = t.mix(seen, hole > .001, hole) * (abs(px) < TOP.HX * 1e-3) * (abs(py) < TOP.HY * 1e-3)
    t.out(t.mix_shader(hole, sh, t.node("ShaderNodeBsdfTransparent")))
    mat.cycles.emission_sampling = "NONE"
    return mat


# ------------------------------------------------------------------ pieces
STEPS = (18, 64, 98, 134, 182, 238, 292)                            # film thickness after 0..6 sweeps, nm


def film_nm(t, grown):
    out = None
    for i, (a, b) in enumerate(zip(STEPS, STEPS[1:])):
        d = t.ramp(grown, float(i), float(i + 1), 0.0, float(b - a), smooth=False)
        out = d if out is None else out + d
    return out + STEPS[0]


WAVE_V, WAVE_W = 30.0, 85.0


def layers(t, px, py):
    """Number of layers at this point. Two rings can be under way at once: even and odd sweeps."""
    fr = (T.F0, T.F1)
    def state(f, slot):
        k_now = int(math.floor((f - T.T_START - .5 * T.T_EXPO) / T.PERIOD))
        k = k_now if k_now % 2 == slot else k_now - 1
        k = min(k, T.SWEEPS - 1 if (T.SWEEPS - 1) % 2 == slot else T.SWEEPS - 2)
        if k < 0:
            return T._cols[0], -1e4, 0
        return T._cols[k], WAVE_V * (f - (T.T_START + k * T.PERIOD + .5 * T.T_EXPO)), max(0, k // 2)
    total = None
    yc = T.FIELD0[1] + T.FY / 2
    for slot in (0, 1):
        cx = t.value(f"wave {slot} x", lambda f: state(f, slot)[0], fr)
        R = t.value(f"wave {slot} radius", lambda f: state(f, slot)[1], fr)
        base = t.value(f"wave {slot} before", lambda f: state(f, slot)[2], fr)
        ax, ay = px - cx, py - yc
        d = t.sqrt(ax * ax + ay * ay)
        w = t.ramp(d - R, 0.0, -WAVE_W)
        s = base + w
        total = s if total is None else total + s
    return total


def film_rim(t, r, thick, fim):
    k = (r > 149.35) * .25 + (r > 148.95) * .22 + (r > 148.55) * .2
    c, _ = t.image(fim, thick * (1.0 - k) / M.FILM_MAX, .5)
    return t.scale(c, .55)


def tube(t, band, L, qx, qy, vx, vy, d):
    """Light of a tube along y diffracted by lines along y (swap x and y for the other case)."""
    ddx = L.at - qx
    rho2 = ddx * ddx + L.z * L.z
    rho = t.sqrt(rho2)
    cb = t.sqrt(t.max(1e-5, 1.0 - vy * vy))
    yy = qy - vy * rho / cb                                         # the spot on the tube this point listens to
    win = t.ramp(yy, L.a - L.soft, L.a + L.soft) * t.ramp(yy, L.b + L.soft, L.b - L.soft)
    s = abs(ddx * cb / rho + vx)
    ds = L.width * L.z * cb / rho2
    q = s * d
    row = t.log(d * ds / M.BAND_DLO, M.BAND_DHI / M.BAND_DLO)
    c, _ = t.image(band, q / M.BAND_QMAX, row, "Linear", "EXTEND")
    c = t.mulc(c, tuple(L.color * L.power))
    return t.scale(c, win * (q < M.BAND_QMAX * .995))


def rainbow(t, px, py, V):
    """The fine lines under the glass keep a trace of colour over the bare copper while we come down, and give it up before we land."""
    vx, vy, _ = t.xyz(V)
    a, b = .927, -.375                                          # it lies aslant, like the light on the copper
    c = tube(t, _table("wafer_bands_trace", M.band_table()), GLASS, px * a + py * b, py * a - px * b, vx * a + vy * b, vy * a - vx * b, .60)
    c = t.mixc(.30, c, t.scale((1.0, .95, .95), t.vm("DOT_PRODUCT", c, (.3, .5, .2))))
    return t.scale(c, t.value("trace", lambda f: TRACE * float(T.smooth(f, 97, 103) * (1 - T.smooth(f, 110, 119))), (T.F0, T.F1)))


GLASS = Lamp("y", 1000, 620, -3000, 3000, 420, (1.0, .97, .92), 2.0)        # broad and far off to the side: one wide, pale rainbow across half the picture
TRACE = .20


def first_pass(t, px, py):
    """The first sweep runs up from slow motion: frames since its light crossed this point (negative: still to come), and whether the point lies in its field."""
    fr = (T.F0, T.F1)
    y0, y1 = T.FIELD0[1] - 6.0, T.FIELD0[1] + T.FY + 6.0
    q = np.arange(-20.0, T.T_START + T.T_EXPO + .01, .02)
    when = np.interp(np.linspace(y0, y1, 512), [T.machine(f)[1] for f in q], q).astype(np.float32)
    ax = px - T._cols[0]
    yy = py + SLIT_R - t.sqrt(t.max(1.0, SLIT_R ** 2 - ax * ax)) - 1.2
    c, _ = t.image(_table("wafer_first_pass", np.repeat(when[None, :, None], 3, 2)), ((yy - y0) / (y1 - y0) * 511.0 + .5) / 512.0, .5)
    age = t.value("clock", lambda f: float(f), fr) - t.xyz(c)[0]
    return age, t.ramp(abs(ax), T.FX / 2, T.FX / 2 - .3) * (py > T.FIELD0[1]) * (py < T.FIELD0[1] + T.FY)


def latent(t, age, inside, lum, near):
    """The pattern the first strip of light leaves behind: hot just after it, then a long cool afterglow in which the whole floor plan can be read."""
    a = t.max(age, 0.0)
    return t.ramp(age, .0, .5) * inside * (t.m("EXPONENT", a * -.40) * (.05 + .9 * lum) * .55 + near * t.m("EXPONENT", a * -.085) * (.004 + 1.15 * lum * lum) * .36)


def trail(t, px, py, tau=2.0, level=.26):
    """Where the slit has just passed the pattern keeps a violet glow for a few frames. (The first sweep has its own: latent.)"""
    fr = (T.F0, T.F1)
    total = None
    for slot in (0, 1):
        def st(f, i, slot=slot):
            k = int(math.floor((f - T.T_START) / T.PERIOD))
            k = min(k if k % 2 == slot else k - 1, T.SWEEPS - 1 if (T.SWEEPS - 1) % 2 == slot else T.SWEEPS - 2)
            if k < 1:
                return (T._cols[0], -1e3, 1.0, 0.0)[i]
            a = T.T_START + k * T.PERIOD
            return (T._cols[k], f - a, 1.0 if k % 2 == 0 else -1.0, T.machine(a)[1])[i]
        cx, age, way, y0 = (t.value(f"trail {slot} {n}", lambda f, i=i: st(f, i), fr) for i, n in enumerate(("x", "age", "way", "y")))
        ax = px - cx
        yy = py + SLIT_R - t.sqrt(t.max(1.0, SLIT_R ** 2 - ax * ax)) - 1.2
        a = age - way * (yy - y0) / T.SPEED
        c = t.m("EXPONENT", t.max(a, 0.0) * (-1.0 / tau)) * t.ramp(a, .0, .35) * t.ramp(abs(ax), T.FX / 2, T.FX / 2 - .3) * (py > T.FIELD0[1]) * (py < T.FIELD0[1] + T.FY)
        total = c if total is None else total + c
    return total * level


SLIT_R, SLIT_H = 33.0, 1.7


def slit_light(t, qx, qy, px, py, on):
    """Arc shaped slit, 26 mm wide, softened by its own travel during the exposure of one film frame."""
    fr = (T.F0, T.F1)
    k_on = t.value("slit power", on, fr)
    cx = t.value("field x", lambda f: T.machine(f)[0], fr)
    sm = t.value("slit smear", lambda f: max(.25, .25 * abs(T.machine_v(f)[1])), fr)      # half of the 180 degree shutter travel
    arc = SLIT_R - t.sqrt(t.max(1.0, SLIT_R ** 2 - qx * qx))
    yy = qy + arc - 1.2
    h = SLIT_H / 2
    a = t.max(h, sm); b = t.min(h, sm)                              # box through box: a trapezoid
    prof = t.ramp(abs(yy), a + b + .9, a - b - .5) * (b / sm) + .07 * t.m("EXPONENT", abs(yy) * -.45)
    inx = t.ramp(abs(px - cx), T.FX / 2 + .2, T.FX / 2 - 2.6)
    near = t.value("soft strip", lambda f: float(1 - T.smooth(f, 13, 21)), fr)      # seen from close by it is a light and no paper strip: soft across, and it dies away towards both ends
    soft = t.m("EXPONENT", (yy * yy) * -1.45) + .10 * t.m("EXPONENT", abs(yy) * -.75)
    prof = t.mix(near, prof, soft)
    inx = t.mix(near, inx, t.m("POWER", t.ramp(abs(px - cx), T.FX / 2 + .1, T.FX / 2 - 3.2), .7))
    iny = t.ramp(py, T.FIELD0[1] - 13.0, T.FIELD0[1] - 8.5) * t.ramp(py, T.FIELD0[1] + T.FY + 13.0, T.FIELD0[1] + T.FY + 8.5)      # it stays in sight, dimmed, while the stage turns round and steps on: no blinking
    iny = t.mix(near, iny, (py > T.FIELD0[1]) * (py < T.FIELD0[1] + T.FY))
    return prof * inx * iny * k_on
