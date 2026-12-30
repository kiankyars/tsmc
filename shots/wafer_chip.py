"""Shot 6: the chip. One 26 x 33 mm field holds one big processor: 128 cores in 8 clusters, a cache spine through the middle,
memory interfaces down both long sides, chip-to-chip links along the top, fast serial lanes along the bottom.

`paint(canvas)` lays any window of it at any texel size (see wafer_paint). Coordinates in um inside the field, y up.
The wafer carries its finished top copper: broad straps along x on a 4.3 um pitch over a finer level running along y.
"""
import math
import numpy as np
from shots.wafer_paint import Canvas, h01
from shots import wafer_time as T, wafer_top as TOP

W, H = 26000.0, 33000.0
LX, LY = T.LAND[0] * 1000, T.LAND[1] * 1000                     # landing point
P15, W15, P14, W14 = TOP.P15, TOP.W15, TOP.P14, TOP.W14         # the two top copper levels, shared with the wiring shot
Y15 = LY + TOP.y15()                                            # centre line of one strap
X14 = LX - P14 / 2                                              # centre line of one bar below
LANE = 80.0

CU = np.array((.870, .515, .405))                               # polished copper, straight reflection
BAR = np.array((.360, .212, .165))                              # the level below, seen through glass
DEEP = np.array((.046, .038, .040))                             # glass over the dark lower levels
CREAM = np.array((.86, .66, .52))
ALU = np.array((.80, .775, .665))                              # bump lands: aluminium, cream beside the peach of the copper


def mix(a, b, t):
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


# ------------------------------------------------------------------ the two top levels
def under(c, x0, x1, y0, y1, bar=1.0, deep=1.0, tint=(1, 1, 1), w=W14, a=1.0):
    """What shows between the straps: bars along y on the 0.82 um pitch over dark glass."""
    tint = np.asarray(tint)
    if c.tau < 1.0:
        bar, deep = bar * .50, deep * .7                        # close up the gaps are deep
    c.rect(x0, x1, y0, y1, DEEP * deep * tint, a=a)
    if c.tau > .15:                                             # only their mean: single bars first show as real metal
        c.rect(x0, x1, y0, y1, BAR * bar * tint, a=a * w / P14)
    else:
        c.vlines(x0, x1, y0, y1, P14, w, BAR * bar * tint, a=a, phase=(X14 - w / 2 - x0) % P14)


def straps(c, x0, x1, y0, y1, w=W15, tone=1.0, every=1, a=1.0, skip=0):
    """Power straps along x, always on the chip-wide 4.3 um rhythm. Round the landing point they follow the real plan."""
    hx, hy = TOP.HX, TOP.HY
    if c.tau < 1.0 and every == 1 and x1 > LX - hx and x0 < LX + hx and y1 > LY - hy and y0 < LY + hy and c.hit(LX - hx, LX + hx, LY - hy, LY + hy):
        a0, a1, b0, b1 = max(x0, LX - hx), min(x1, LX + hx), max(y0, LY - hy), min(y1, LY + hy)
        for r in ((x0, a0, y0, y1), (a1, x1, y0, y1), (a0, a1, y0, b0), (a0, a1, b1, y1)):
            if r[1] - r[0] > 1e-6 and r[3] - r[2] > 1e-6:
                _straps(c, *r, w, tone, every, a, skip)
        TOP.paint_straps(c, LX, LY, a0, a1, b0, b1, w, CU * tone, np.array((.075, .060, .055)), a)
        return
    _straps(c, x0, x1, y0, y1, w, tone, every, a, skip)


def _straps(c, x0, x1, y0, y1, w, tone, every, a, skip):
    lin = 0.13                                                  # dark liner on both edges
    def lay(yc, w, p):
        ph = (yc - w / 2 - y0) % p
        c.hlines(x0, x1, y0, y1, p, w, np.array((.075, .060, .055)), a=a, phase=ph)
        c.hlines(x0, x1, y0, y1, p, w - 2 * lin, CU * tone, a=a, phase=(ph + lin) % p)
        if c.tau < 1.0 and w > 1.2:                             # rounded shoulders: one takes the low light, the other turns away from it
            c.hlines(x0, x1, y0, y1, p, TOP.EDGE, CU * tone * TOP.LIT, a=a, phase=(ph + w - lin - TOP.EDGE) % p)
            c.hlines(x0, x1, y0, y1, p, TOP.EDGE, CU * tone * TOP.DIM, a=a, phase=(ph + lin) % p)
    if every > 1 or c.tau > 5.0 or abs(w - W15) > .01:
        return lay(Y15 + skip * P15, w, P15 * every)
    seen = set()
    for k in range(TOP.ROWS):                                   # close enough to tell broad straps from fine ones
        b = TOP.bus(k) or (k, 1)
        if TOP.dummy(k):
            w, px, py = W15, P15, TOP.ROWS * P15; fx, fy = (LX + px / 2 - w / 2 - x0) % px, (Y15 + k * P15 - w / 2 - y0) % py
            c.dots(x0, x1, y0, y1, px, py, w, w, np.array((.075, .060, .055)), a=a, fx=fx, fy=fy)
            c.dots(x0, x1, y0, y1, px, py, w - 2 * lin, w - 2 * lin, CU * tone, a=a, fx=(fx + lin) % px, fy=(fy + lin) % py)
            if c.tau < 1.0:
                c.dots(x0, x1, y0, y1, px, py, w - 2 * lin, TOP.EDGE, CU * tone * TOP.LIT, a=a, fx=(fx + lin) % px, fy=(fy + w - lin - TOP.EDGE) % py)
                c.dots(x0, x1, y0, y1, px, py, w - 2 * lin, TOP.EDGE, CU * tone * TOP.DIM, a=a, fx=(fx + lin) % px, fy=(fy + lin) % py)
        elif b[0] % TOP.ROWS not in seen:
            seen.add(b[0] % TOP.ROWS); lay(Y15 + b[0] * P15, W15 + (b[1] - 1) * P15, TOP.ROWS * P15)


# ------------------------------------------------------------------ building blocks
def logic(c, x0, x1, y0, y1, seed, tint=(1, 1, 1), e=.27, dens=1.0, patch=90.0, w=W15, dx=P14, dy=P15, macros=0.0):
    """Placed and routed logic: rows of cells in flat placement blocks, a few small memories dropped in."""
    if not c.hit(x0, x1, y0, y1):
        return
    under(c, x0, x1, y0, y1, bar=dens, tint=tint)
    c.pitch(x0, x1, y0, y1, dx, dy)
    c.rect(x0, x1, y0, y1, e=(e, e * .5))
    box = (x0, x1, y0, y1)
    n = c.fbm(seed, patch, 4, .62, x0=x0, x1=x1, y0=y0, y1=y1)
    m = c.fbm(seed + 7, patch * 2.6, 2, .6, x0=x0, x1=x1, y0=y0, y1=y1)
    flat = lambda q: np.sign(q) * (np.abs(q) > .35) * (.55 + .45 * (np.abs(q) > .8))
    b1 = c.runs(seed + 51, 170.0, 26 * P15, *box, fn=flat)      # placement blocks: few flat tones and straight borders. Soft noise at every size reads as leather or moss.
    b2 = c.runs(seed + 58, 46.0, 9 * P15, *box, fn=flat)
    slot = c.runs(seed + 65, 15.0, P15, *box, fn=lambda q: .8 * (q < -.90) - 1.0 * (q > .86))      # now and then a gap in the wiring, or a packed one
    g1 = c.runs(seed + 30, 11.0, P15, *box)
    c.scale(*box, np.clip(1 + .04 * n + .05 * m, .45, 1.8), np.clip(1 + .05 * n + .08 * m + .12 * g1 + .20 * b2 + .20 * b1 + .34 * slot, .12, 2.4))
    if macros > 0:                                              # barcode stacks, 28 um wide, 60..140 um tall, on a loose grid
        gx, gy = 96.0, 168.0
        for i in range(int((x1 - x0) / gx)):
            for j in range(int((y1 - y0) / gy)):
                r = h01(i, j, seed * 31 + 5)
                if r > macros:
                    continue
                mw = 26 + 20 * h01(i, j, seed * 31 + 6); mh = 60 + 84 * h01(i, j, seed * 31 + 7)
                xx = x0 + gx * i + (gx - mw) * h01(i, j, seed * 31 + 8); yy = y0 + gy * j + (gy - mh) * h01(i, j, seed * 31 + 9)
                n_ = 1 + int(3 * h01(i, j, seed * 31 + 10))
                for q in range(n_):
                    if xx + mw < x1 - 6 and not (abs(xx + mw / 2 - LX) < TOP.HX * .62 and abs(yy + mh / 2 - LY) < TOP.HY + 40):
                        small_mem(c, xx, xx + mw, yy, yy + mh, seed + i * 7 + j)
                    xx += mw + 3
    straps(c, x0, x1, y0, y1, w)
    q = float(np.interp(math.log(c.tau), (math.log(.24), math.log(2.0)), (.20, .72)))                  # close up the clouds would read as stains
    c.scale(*box, np.clip(.97 + (.03 * n + .05 * m) * q + (.075 * b1 + .055 * b2 + .09 * slot + .04 * g1) * (.4 + .6 * q), .50, 1.30))


def small_mem(c, x0, x1, y0, y1, seed):
    if not c.hit(x0, x1, y0, y1):
        return
    c.rect(x0, x1, y0, y1, (.055, .070, .082), (.75, .5))
    c.pitch(x0, x1, y0, y1, 1.02, 1.02)
    c.hlines(x0 + 1.5, x1 - 1.5, y0 + 1.5, y1 - 1.5, 7.4, 2.2, (.42, .30, .17), (.2, .2))
    xm = x0 + (x1 - x0) * .42
    c.rect(xm, xm + 3.0, y0 + 1.5, y1 - 1.5, (.30, .24, .20), (.1, .1))
    c.frame(x0, x1, y0, y1, 1.2, (.36, .26, .20), (.1, .1))


def drift(c, x0, x1, y0, y1, seed):
    """Line widths are never quite even across a block: its colour and brightness lean from one corner to the other."""
    v = c.view(x0, x1, y0, y1); h, w = v[0].stop - v[0].start, v[1].stop - v[1].start
    if h < 1 or w < 1:
        return
    x = ((c.x0 + c.tau * (np.arange(v[1].start, v[1].stop) + .5)) - x0) / (x1 - x0) - .5; y = ((c.y0 + c.tau * (np.arange(v[0].start, v[0].stop) + .5)) - y0) / (y1 - y0) - .5
    a = float(h01(int(x0), int(y0), seed + 77)) * 2 * math.pi; b = float(h01(int(x0), int(y0), seed + 78)) * 2 * math.pi
    c.pit[v] += ((np.cos(a) * x[None] + np.sin(a) * y[:, None]) * .034)[..., None].astype(np.float32)
    c.eff[v] *= (1 + (np.cos(b) * x[None] + np.sin(b) * y[:, None]) * .42)[..., None].astype(np.float32)


def sram(c, x0, x1, y0, y1, nx, ny, seed, d=1.04, e=.92, tint=(.70, 1.0, 1.10), spine=26.0, w=1.55, mid=True):
    """A memory array: flat identical tiles, seams of two kinds, one decoder spine."""
    if not c.hit(x0, x1, y0, y1):
        return
    c.rect(x0, x1, y0, y1, np.array((.066, .088, .104)) * tint)
    c.rect(x0, x1, y0, y1, np.array((.120, .130, .140)) * tint, a=.5)
    c.pitch(x0, x1, y0, y1, d, d)
    c.rect(x0, x1, y0, y1, e=(e, e * .8))
    halves = [(x0, x1)] if not mid else [(x0, (x0 + x1 - spine) / 2), ((x0 + x1 + spine) / 2, x1)]
    for a, b in halves:
        px, py = (b - a) / nx, (y1 - y0) / ny
        # word line drivers between columns, sense amplifiers between rows, wide and narrow in turn
        c.vlines(a, b, y0, y1, px, 5.0, (.50, .42, .24), (.12, .12), phase=-2.5)
        c.hlines(a, b, y0, y1, 2 * py, 11.0, (.46, .33, .235), (.16, .30), phase=-5.5)
        c.hlines(a, b, y0, y1, 2 * py, 5.0, (.20, .34, .36), (.10, .12), phase=py - 2.5)
        # tile to tile, never quite the same shade
        i = np.arange(nx)[None]; j = np.arange(ny)[:, None]
        r = h01(i, j, seed) - .5
        for jj in range(ny):
            for ii in range(nx):
                c.scale(a + ii * px, a + (ii + 1) * px, y0 + jj * py, y0 + (jj + 1) * py, 1 + .05 * r[jj, ii], 1 + .10 * r[jj, ii])
    if mid:
        m0, m1 = (x0 + x1 - spine) / 2, (x0 + x1 + spine) / 2
        c.rect(m0, m1, y0, y1, (.30, .21, .17), (.22, .18))
        c.hlines(m0 + 3, m1 - 3, y0, y1, 9.0, 4.4, (.44, .32, .22), (.14, .14))
    straps(c, x0, x1, y0, y1, w, every=2)
    drift(c, x0, x1, y0, y1, seed)


def arrays(c, x0, x1, y0, y1, nx, ny, seed, d=P14, e=.66, tint=(1, 1, 1), gap=7.0):
    """Multiplier arrays: a strict grid of datapath tiles."""
    if not c.hit(x0, x1, y0, y1):
        return
    under(c, x0, x1, y0, y1, bar=.55, tint=tint)
    c.pitch(x0, x1, y0, y1, d, P15)
    c.rect(x0, x1, y0, y1, e=(.12, .1))
    px, py = (x1 - x0) / nx, (y1 - y0) / ny
    c.dots(x0, x1, y0, y1, px, py, px - gap, py - gap, BAR * 1.12 * tint, (e, e * .5), fx=gap / 2, fy=gap / 2)
    c.dots(x0, x1, y0, y1, px, py / 4, px - gap - 8, 2.2, DEEP * 2, (.08, .08), fx=gap / 2 + 4, fy=1.5)
    c.dots(x0, x1, y0, y1, px, py, 9.0, py - gap, np.array((.15, .15, .16)), (.35, .3), fx=px * .5, fy=gap / 2)
    for j in range(ny):
        for i in range(nx):
            r = h01(i, j, seed) - .5
            c.scale(x0 + i * px, x0 + (i + 1) * px, y0 + j * py, y0 + (j + 1) * py, 1 + .10 * r, 1 + .22 * r)
    straps(c, x0, x1, y0, y1)
    drift(c, x0, x1, y0, y1, seed)


def bus(c, x0, x1, y0, y1, seed, vertical=True, tint=(1, 1, 1), e=.36):
    """Long parallel wires with repeater rows: brighter, ruled."""
    if not c.hit(x0, x1, y0, y1):
        return
    under(c, x0, x1, y0, y1, bar=1.25, tint=tint, w=.50)
    a, b = (y0, y1) if vertical else (x0, x1); m = max(1, int(round((b - a) / 848.0)))
    for k in range(m):                                          # drawn a little differently from repeater to repeater: the colour breaks there and never runs on as one bar
        u, v = a + (b - a) * k / m, a + (b - a) * (k + 1) / m
        q, r = float(h01(k, seed, 31)), float(h01(k, seed, 32)); box = (x0, x1, u, v) if vertical else (u, v, y0, y1)
        c.pitch(*box, P14 * 2 * (.90 + .20 * q), P15); c.rect(*box, e=(e * (.35 + .65 * r), e * .5 * (.35 + .65 * r)))
    if vertical:
        n = max(2, int((x1 - x0) / 34))
        c.vlines(x0, x1, y0, y1, (x1 - x0) / n, 5.0, DEEP * 1.6, (.06, .06))
        c.hlines(x0, x1, y0, y1, 212.0, 13.0, (.20, .15, .135), (.10, .10), phase=40)
    else:
        n = max(2, int((y1 - y0) / 34))
        c.hlines(x0, x1, y0, y1, (y1 - y0) / n, 5.0, DEEP * 1.6, (.06, .06))
        c.vlines(x0, x1, y0, y1, 212.0, 13.0, (.20, .15, .135), (.10, .10), phase=40)
    straps(c, x0, x1, y0, y1)


def octo(cx, cy, r, r2=None):
    a = np.radians(22.5 + 45 * np.arange(8))
    k = r / math.cos(math.radians(22.5))
    return np.c_[cx + k * np.cos(a), cy + k * np.sin(a)]


def coil(c, cx, cy, r, turns=2, wd=9.0, gap=4.0):
    """Octagonal inductor of an oscillator, in a cleared patch."""
    if not c.hit(cx - r - 20, cx + r + 20, cy - r - 60, cy + r + 20):
        return
    c.poly(octo(cx, cy, r + 14), (.060, .052, .055), (.0, .0))
    for t in range(turns):
        o = r - t * (wd + gap)
        c.poly(octo(cx, cy, o), CU * 1.04, (.0, .0)); c.poly(octo(cx, cy, o - wd), (.070, .060, .062), (.0, .0))
    for s in (-1, 1):                                           # legs to the circuit below
        c.rect(cx + s * 11 - 4.5, cx + s * 11 + 4.5, cy - r - 46, cy - r + wd * .5, CU * 1.02, (0, 0))
    c.rect(cx - 6.5, cx + 6.5, cy - r - 1, cy - r + wd + 1, (.070, .060, .062), (0, 0))


def plate(c, x0, x1, y0, y1, seed, col=CREAM, slot=True):
    """Solid copper plate over capacitors or a supply, slotted as polishing demands."""
    if not c.hit(x0, x1, y0, y1):
        return
    c.rect(x0, x1, y0, y1, np.asarray(col) * .92, (.05, .05))
    if slot:
        c.dots(x0 + 4, x1 - 4, y0 + 4, y1 - 4, 14.0, 24.0, 2.4, 13.0, DEEP * 1.5, (.05, .05), fx=5, fy=5)
    c.frame(x0, x1, y0, y1, 1.6, DEEP * 2, (0, 0))


# ------------------------------------------------------------------ larger pieces
CORE_W, CORE_H = 1290.0, 2900.0


def core(c, X, Y, mx, my, seed):
    """One core, 1.29 x 2.90 mm. mx, my mirror it; v = 0 is the outer edge with the big cache."""
    if not c.hit(X, X + CORE_W, Y, Y + CORE_H):
        return
    def B(u0, u1, v0, v1):
        x0, x1 = (X + CORE_W - u1, X + CORE_W - u0) if mx else (X + u0, X + u1)
        y0, y1 = (Y + CORE_H - v1, Y + CORE_H - v0) if my else (Y + v0, Y + v1)
        return x0, x1, y0, y1
    logic(c, *B(0, CORE_W, 0, CORE_H), seed, tint=(1.0, .98, .96), macros=.20)
    # Packed edge to edge in full-width bands with dark streets between them. A block that stands free, or a band with two kinds of ground, reads as a letter from afar.
    street = lambda *q: c.rect(*q, rgb=DEEP * 1.5, e=(.04, .04))
    street(*B(0, CORE_W, 0, 748)); street(*B(748, CORE_W, 748, 1408)); street(*B(0, CORE_W, 1408, 2732))
    sram(c, *B(14, 640, 14, 372), 5, 3, seed + 1)                                        # second level cache, in unlike pieces
    sram(c, *B(652, 1276, 14, 250), 5, 2, seed + 2, d=1.02)
    sram(c, *B(14, 640, 384, 738), 5, 3, seed + 3, d=1.01, tint=(.78, .98, 1.08))
    sram(c, *B(652, 1010, 262, 738), 3, 4, seed + 4, d=1.05, tint=(.75, .95, 1.12))
    sram(c, *B(1022, 1276, 262, 738), 2, 4, seed + 5, d=.99, tint=(.85, .97, 1.0), spine=14)
    # the open logic on the left is where we land
    sram(c, *B(758, 1080, 758, 1398), 3, 6, seed + 42, d=1.10, tint=(.8, .9, 1.15))
    sram(c, *B(1092, 1276, 758, 1060), 2, 3, seed + 41, d=1.13, tint=(.8, .9, 1.15), mid=False)
    sram(c, *B(1092, 1276, 1072, 1398), 2, 3, seed + 43, d=1.08, tint=(.8, .9, 1.15), mid=False)
    # vector registers and multiplier arrays
    arrays(c, *B(14, 500, 1418, 1800), 7, 7, seed + 10, d=.91, tint=(1.03, 1, .95), e=.8)
    arrays(c, *B(512, 700, 1418, 1800), 3, 9, seed + 20, d=.95, tint=(1.05, .95, .80), e=.8)
    arrays(c, *B(712, 1276, 1418, 1800), 8, 7, seed + 11, d=.89, tint=(1.03, 1, .95), e=.8)
    arrays(c, *B(14, 380, 1812, 2304), 5, 9, seed + 12, d=.77, tint=(1.0, 1, .98), e=.7)
    arrays(c, *B(392, 700, 1812, 2304), 3, 11, seed + 21, d=.74, tint=(.86, .92, 1.0), e=.7)
    arrays(c, *B(712, 960, 1812, 2304), 4, 7, seed + 22, d=.79, tint=(1.05, .95, .80), e=.7)
    arrays(c, *B(972, 1276, 1812, 2304), 4, 11, seed + 13, d=.76, tint=(1.03, 1, .95), e=.7)
    # first level caches near the ring
    sram(c, *B(14, 420, 2316, 2726), 4, 4, seed + 50, d=.99, tint=(.8, .95, 1.1))
    sram(c, *B(432, 700, 2316, 2726), 3, 4, seed + 23, d=.96, tint=(1.0, .98, .96), mid=False)
    sram(c, *B(712, 980, 2316, 2514), 3, 2, seed + 52, d=1.00, mid=False, e=.75)
    sram(c, *B(712, 980, 2526, 2726), 3, 2, seed + 53, d=.98, mid=False, e=.75)
    sram(c, *B(992, 1276, 2316, 2726), 3, 4, seed + 51, d=1.02, tint=(.8, .95, 1.1))
    # router and clock trunk against the ring
    bus(c, *B(20, 1270, 2740, 2860), seed + 60, vertical=False, tint=(1, 1.0, 1.04))
    # the core's own edge: a thin quiet moat
    c.frame(*B(0, CORE_W, 0, CORE_H), 7.0, (.120, .095, .088), (.05, .05))


def cluster(c, X, Y, k):
    """Two rows of eight cores round a shared ring, 10.4 x 6.6 mm."""
    if not c.hit(X, X + 10400, Y, Y + 6600):
        return
    logic(c, X, X + 10400, Y, Y + 6600, 900 + k, e=.22, dens=.85)
    for i in range(8):
        x = X + 26 + i * (CORE_W + 4.0)
        core(c, x, Y + 26, i % 2 == 1, False, 1000 + 97 * (16 * k + i))
        core(c, x, Y + 6600 - 26 - CORE_H, i % 2 == 1, True, 1000 + 97 * (16 * k + 8 + i))
    y0, y1 = Y + 26 + CORE_H + 8, Y + 6600 - 34 - CORE_H         # 732 um of shared logic and cache
    ym = (y0 + y1) / 2
    bus(c, X + 26, X + 10374, ym - 62, ym + 62, 5, vertical=False, tint=(1.05, 1.0, .95), e=.40)
    for i in range(8):
        x = X + 40 + i * 1294.0
        for s, (a, b) in enumerate(((y0 + 14, ym - 76), (ym + 76, y1 - 14))):
            sram(c, x, x + 820, a, b, 7, 2, 3000 + k * 40 + i * 2 + s, d=1.08, tint=(.85, 1.0, .95))
            logic(c, x + 832, x + 1270, a, b, 3400 + k * 40 + i * 2 + s, tint=(.9, .95, 1.0), e=.30, macros=.45)


def spine_v(c, x0, x1, y0, y1):
    """Backbone up the middle: routers between long buses."""
    if not c.hit(x0, x1, y0, y1):
        return
    logic(c, x0, x1, y0, y1, 77, tint=(.96, .98, 1.04), e=.30, macros=.25)
    wd = (x1 - x0)
    bus(c, x0 + .06 * wd, x0 + .30 * wd, y0, y1, 1)
    bus(c, x0 + .70 * wd, x0 + .94 * wd, y0, y1, 2)
    n = int((y1 - y0) / 1450)
    for k in range(n):
        y = y0 + (k + .5) * (y1 - y0) / n
        xm = (x0 + x1) / 2
        arrays(c, xm - 150, xm + 150, y - 180, y + 180, 5, 6, 60 + k, tint=(1.05, 1, .92), e=.55)
        sram(c, xm - 150, xm - 8, y + 200, y + 420, 2, 2, 90 + k, d=1.06, mid=False)
        sram(c, xm + 8, xm + 150, y + 200, y + 420, 2, 2, 91 + k, d=1.06, mid=False)
        sram(c, xm - 150, xm + 150, y - 420, y - 200, 2, 2, 92 + k, d=.97, spine=20)


def spine_h(c, x0, x1, y0, y1):
    """The last level cache: a belt of big banks with a crossbar down its middle."""
    if not c.hit(x0, x1, y0, y1):
        return
    logic(c, x0, x1, y0, y1, 170, tint=(.9, .96, 1.05), e=.26, dens=.85)
    ym = (y0 + y1) / 2
    bus(c, x0, x1, ym - 210, ym + 210, 3, vertical=False, tint=(1.05, 1.0, .94), e=.44)
    n = 14
    p = (x1 - x0) / n
    for i in range(n):
        for s, (a, b) in enumerate(((y0 + 30, ym - 250), (ym + 250, y1 - 30))):
            for q in range(2):
                X0 = x0 + i * p + 24 + q * (p / 2 - 6); X1 = X0 + p / 2 - 30
                sram(c, X0, X1, a, b, 3, 8, 4000 + i * 8 + s * 2 + q, d=1.10, e=1.0, tint=(.78, 1.02, .98), spine=30)


def hbm_phy(c, x0, x1, y0, y1, left, seed):
    """Memory interface on the long side: rungs every 330 um, supply plates, a comb of drivers toward the edge."""
    if not c.hit(x0, x1, y0, y1):
        return
    wd = x1 - x0
    logic(c, x0, x1, y0, y1, seed, tint=(1.15, 1.05, .9), e=.2, dens=1.2, w=2.3)
    X = (lambda a, b: (x0 + a * wd, x0 + b * wd)) if left else (lambda a, b: (x1 - b * wd, x1 - a * wd))
    c.pitch(*X(0, .62), y0, y1, 2.2, P15 * .5)
    n = max(1, int(round((y1 - y0) / 330)))
    p = (y1 - y0) / n
    for k in range(n):
        a = y0 + k * p
        plate(c, *X(.03, .30), a + 8, a + p * .44, seed + k)
        plate(c, *X(.03, .30), a + p * .50, a + p - 10, seed + k, col=CREAM * (.80, .84, .86))
        u0, u1 = X(.32, .60)
        c.rect(u0, u1, a + 6, a + p - 6, (.26, .19, .15), (.62, .35))
        c.hlines(u0 + 3, u1 - 3, a + 6, a + p - 6, 20.6, 7.4, (.66, .47, .33), (.3, .2))
        c.vlines(u0 + 3, u1 - 3, a + 6, a + p - 6, (u1 - u0) / 4, 6.0, DEEP * 2, (.05, .05))
        arrays(c, *X(.64, .80), a + 10, a + p - 10, 3, 6, seed + 50 + k, e=.5, tint=(.9, 1.0, 1.05))
        sram(c, *X(.83, .97), a + 16, a + p * .5 - 6, 2, 2, seed + 90 + k, d=1.06, mid=False)
        logic(c, *X(.83, .97), a + p * .5 + 6, a + p - 16, seed + 130 + k, e=.4)
    c.frame(x0, x1, y0, y1, 9.0, (.13, .10, .09), (.05, .05))


def serdes(c, x0, x1, y0, y1, k):
    """A quad of fast serial lanes: oscillator coils, capacitor plates, terminations, digital back end."""
    if not c.hit(x0, x1, y0, y1):
        return
    seed = 6000 + 60 * k
    h = y1 - y0
    logic(c, x0, x1, y0, y1, seed, tint=(1.05, 1.02, .9), e=.18, dens=.9)
    logic(c, x0 + 8, x1 - 8, y0 + .62 * h, y1 - 8, seed + 1, tint=(.95, .98, 1.02), e=.36, macros=.35)
    p = (x1 - x0) / 4
    for i in range(4):
        a, b = x0 + i * p + 6, x0 + (i + 1) * p - 6
        m = (a + b) / 2
        c.rect(a, b, y0 + 10, y0 + .60 * h, (.135, .118, .105), (.10, .10))
        c.pitch(a, b, y0 + 10, y0 + .60 * h, 2.6, 2.6)
        r = .19 * p
        coil(c, m - .235 * p, y0 + .455 * h, r, 2); coil(c, m + .235 * p, y0 + .455 * h, r * .9, 2)
        plate(c, a + 8, m - 6, y0 + .03 * h, y0 + .15 * h, seed + i); plate(c, m + 6, b - 8, y0 + .03 * h, y0 + .15 * h, seed + i, col=CREAM * (.78, .82, .86))
        plate(c, a + 8, b - 8, y0 + .175 * h, y0 + .215 * h, seed + i, slot=False)
        c.hlines(a + 8, b - 8, y0 + .235 * h, y0 + .30 * h, 11.0, 5.0, (.52, .38, .28), (.4, .4))
        c.vlines(a + 8, b - 8, y0 + .56 * h, y0 + .595 * h, 16.0, 8.0, (.60, .43, .31), (.4, .3))
    c.frame(x0, x1, y0, y1, 7.0, (.12, .095, .088), (.04, .04))


def link(c, x0, x1, y0, y1, k):
    """Chip-to-chip link: a tight honeycomb of small round lands over a dense array."""
    if not c.hit(x0, x1, y0, y1):
        return
    logic(c, x0, x1, y0, y1, 7000 + k, tint=(.95, 1.0, 1.02), e=.3)
    y2 = y0 + .30 * (y1 - y0)
    sram(c, x0 + 14, x0 + .30 * (x1 - x0), y0 + 14, y2 - 10, 4, 2, 7100 + k, d=1.06, mid=False)
    arrays(c, x0 + .33 * (x1 - x0), x1 - 14, y0 + 14, y2 - 10, 14, 4, 7200 + k)
    c.rect(x0 + 10, x1 - 10, y2, y1 - 10, (.20, .15, .125), (.75, .75))
    c.pitch(x0 + 10, x1 - 10, y2, y1 - 10, 1.4, 1.4)
    c.frame(x0, x1, y0, y1, 7.0, (.12, .095, .088), (.04, .04))


def corner(c, x0, x1, y0, y1, k):
    """Clock synthesisers, sensors, fuses, process monitors."""
    if not c.hit(x0, x1, y0, y1):
        return
    logic(c, x0, x1, y0, y1, 8000 + k, tint=(1.05, 1.02, .92), e=.18)
    w, h = x1 - x0, y1 - y0
    for i in range(4):                                          # in one straight row: three of them set freely look back at us like a face
        coil(c, x0 + .17 * w, y0 + (.87 - .185 * i) * h, 58, 2)
    plate(c, x0 + .66 * w, x0 + .95 * w, y0 + .60 * h, y0 + .92 * h, k)
    for i in range(5):
        for j in range(3):
            plate(c, x0 + (.42 + .11 * i) * w, x0 + (.42 + .11 * i) * w + 74, y0 + (.08 + .14 * j) * h, y0 + (.08 + .14 * j) * h + 96, i, col=CREAM * (.9, .9 - .05 * j, .9), slot=j != 1)
    c.hlines(x0 + .05 * w, x0 + .36 * w, y0 + .06 * h, y0 + .17 * h, 12, 6, (.56, .40, .29), (.5, .4))
    c.frame(x0, x1, y0, y1, 7.0, (.12, .095, .088), (.04, .04))


# ------------------------------------------------------------------ lands, ring, lanes
PX, PY = 150.0, TOP.ROWS * P15                                  # bump lands: staggered rows, on the rhythm of the straps
PAD_R = TOP.PAD_R


def _pad_stamp(tau, r, fx, fy):
    """Coverage of an octagon and of one with a dark edge taken off, supersampled at the given sub-texel offset."""
    n = int(math.ceil((r + 1.8) / tau)) + 1
    ss = 4 if tau > .5 else 2
    g = (np.arange(-n * ss, (n + 1) * ss) + .5) / ss * tau
    x, y = np.meshgrid(g - fx * tau, g - fy * tau)
    ax, ay = np.abs(x), np.abs(y)
    d = np.maximum(np.maximum(ax, ay), (ax + ay) / math.sqrt(2))
    f = lambda q: q.reshape(2 * n + 1, ss, 2 * n + 1, ss).mean((1, 3)).astype(np.float32)
    aa = tau / ss
    cov = lambda R: np.clip((R - d) / aa + .5, 0, 1)
    return n, f(cov(r)), f(cov(r - .35))


def _bump_stamp(tau, r, fx, fy):
    """Coverage of a round bump, and the light left on the ground around it."""
    n = int(math.ceil(r * 3.1 / tau)) + 1
    g = np.arange(-n, n + 1) * tau
    x, y = np.meshgrid(g - fx * tau, g - fy * tau)
    return n, np.clip((r - np.hypot(x, y)) / tau + .5, 0, 1).astype(np.float32), TOP.shade(TOP._Plain, x, y, r).astype(np.float32)


def pads(c, x0, x1, y0, y1, px=PX, py=PY, r=PAD_R, ox=None, oy=None, col=ALU, dim=1.0, sig=.14, gone=.03):
    """Staggered bumps. In the coarse maps they are specks; in the fine ones they are round and throw a soft shadow, and the real ones stand on top of them."""
    ox, oy = LX + TOP.PAD0[0] if ox is None else ox, LY + TOP.pad_y() if oy is None else oy
    fine = c.tau < 5.0
    m_ = 2 * r if fine else 6
    j0, j1 = int(math.ceil((max(y0, c.y0 - r - m_) + r + 5 - oy) / py)), int(math.floor((min(y1, c.y1 + r + m_) - r - 5 - oy) / py))
    memo = {}
    for j in range(j0, j1 + 1):
        off = ox + (j % 2) * px / 2
        i0, i1 = int(math.ceil((max(x0, c.x0 - r - m_) + r + 5 - off) / px)), int(math.floor((min(x1, c.x1 + r + m_) - r - 5 - off) / px))
        for i in range(i0, i1 + 1):
            u_ = float(h01(i, j, 71))
            X, Y = off + i * px, oy + j * py
            if missing(i, j, X, Y, u_, gone):
                continue
            u, v = (X - c.x0) / c.tau - .5, (Y - c.y0) / c.tau - .5
            iu, iv = int(math.floor(u + .5)), int(math.floor(v + .5))
            q = 8 if c.tau > .5 else 16
            fx, fy = round((u - iu) * q) / q, round((v - iv) * q) / q
            if (fx, fy) not in memo:
                memo[fx, fy] = (_bump_stamp if fine else _pad_stamp)(c.tau, r, fx, fy)
            n, a, b = memo[fx, fy]
            if fine:
                J0, I0 = max(0, iv - n), max(0, iu - n); J1, I1 = min(c.h, iv + n + 1), min(c.w, iu + n + 1)
                if J1 > J0 and I1 > I0:
                    k = b[J0 - iv + n:J1 - iv + n, I0 - iu + n:I1 - iu + n, None]
                    c.rgb[J0:J1, I0:I1] *= k; c.eff[J0:J1, I0:I1] *= k
                c.stamp(iu - n, iv - n, a, CU * 1.04, (0, 0))
                continue
            glass = (DEEP * (1 - W14 / P14) + BAR * (W14 / P14))
            c.stamp(iu - n, iv - n, a, glass * .3 + CU * .7, (0, 0))
            c.stamp(iu - n, iv - n, b, col * (1 + .05 * (float(h01(i, j, 5)) - .5)) * dim, (0, 0))


def tones(c):
    """Close up no two straps are polished alike."""
    if c.tau > 3.0:
        return
    tab, mid = TOP.tones()
    y = (c.y0 + c.tau * (np.arange(c.h * 4) + .5) / 4 - Y15) / P15
    row = np.floor(y + .5).astype(int)
    of = {k: int(math.floor((TOP.bus(k) or (k, 1))[0] + .75)) for k in range(row.min(), row.max() + 1)}      # rows joined to one strap share its tone
    v = tab[np.clip(np.array([of[k] for k in row]) + mid, 0, len(tab) - 1)].reshape(c.h, 4).mean(1)
    k = float(np.interp(math.log(c.tau), (math.log(.8), math.log(3.0)), (1.0, .35)))
    c.rgb *= (1 + (v - v.mean()) * k)[:, None, None].astype(np.float32)


def missing(i, j, X, Y, u, gone=.03):
    """Places without a pad: a few at random, and by hand round the landing point."""
    if abs(X - LX) < TOP.HX + 160 and abs(Y - LY) < TOP.HY + 160:
        return (i, j) in TOP.GONE
    return u < gone


on_strap = lambda y: Y15 + round((y - Y15) / P15) * P15
PADS = lambda: [(1262, W - 1262, 1480, 31700, {}), (1262, W - 1262, 100, 1440, dict(py=PY * 1.5, dim=.96)),
                (100, 1240, 1560, 31660, dict(px=110, py=22 * P15, r=17, ox=150, oy=on_strap(1620))), (W - 1240, W - 100, 1560, 31660, dict(px=110, py=22 * P15, r=17, ox=W - 1190, oy=on_strap(1620))),
                (100, W - 100, 32110, 32890, dict(px=62, py=13 * P15, r=13, ox=130, oy=on_strap(32140)))]


def pad_sites(X0, X1, Y0, Y1):
    """Pads inside a window round the landing point (um from it), neighbouring fields included. -> x, y, r"""
    out = []
    for fj in range(int(math.floor((LY + Y0) / H)), int(math.floor((LY + Y1) / H)) + 1):
        for fi in range(int(math.floor((LX + X0) / W)), int(math.floor((LX + X1) / W)) + 1):
            for x0, x1, y0, y1, k in PADS():
                px, py, r = k.get("px", PX), k.get("py", PY), k.get("r", PAD_R)
                ox, oy = k.get("ox", LX + TOP.PAD0[0]), k.get("oy", LY + TOP.pad_y())
                a0, a1, b0, b1 = max(x0, LX + X0 - fi * W), min(x1, LX + X1 - fi * W), max(y0, LY + Y0 - fj * H), min(y1, LY + Y1 - fj * H)
                for j in range(int(math.ceil((b0 + r + 5 - oy) / py)), int(math.floor((b1 - r - 5 - oy) / py)) + 1):
                    o = ox + (j % 2) * px / 2
                    for i in range(int(math.ceil((a0 + r + 5 - o) / px)), int(math.floor((a1 - r - 5 - o) / px)) + 1):
                        X, Y = o + i * px, oy + j * py
                        if not missing(i, j, X, Y, float(h01(i, j, 71))):
                            out.append((X + fi * W - LX, Y + fj * H - LY, r))
    return out


def seal_ring(c):
    """Continuous metal wall round the die with 45 degree corners, and a dotted crack stop outside."""
    a = LANE / 2
    def ring(o, w, rgb, e, cut):
        x0, x1, y0, y1 = a + o, W - a - o, a + o, H - a - o
        if not (c.hit(x0 - 1, x0 + w + 1, y0, y1) or c.hit(x1 - w - 1, x1 + 1, y0, y1) or c.hit(x0, x1, y0 - 1, y0 + w + 1) or c.hit(x0, x1, y1 - w - 1, y1 + 1)):
            return
        k = w * (math.sqrt(2) - 1)
        for A, B in (((x0 + cut, y0), (x1 - cut, y0)), ((x1, y0 + cut), (x1, y1 - cut)), ((x1 - cut, y1), (x0 + cut, y1)), ((x0, y1 - cut), (x0, y0 + cut))):
            (ax, ay), (bx, by) = A, B
            if ay == by:
                s = 1 if ay < H / 2 else -1; c.rect(min(ax, bx), max(ax, bx), min(ay, ay + s * w), max(ay, ay + s * w), rgb, e)
            else:
                s = 1 if ax < W / 2 else -1; c.rect(min(ax, ax + s * w), max(ax, ax + s * w), min(ay, by), max(ay, by), rgb, e)
        for sx, X in ((1, x0), (-1, x1)):
            for sy, Y in ((1, y0), (-1, y1)):
                c.poly([(X, Y + sy * cut), (X + sx * cut, Y), (X + sx * (cut + k), Y + sy * w * 0), (X + sx * (cut + k), Y + sy * w), (X + sx * w, Y + sy * (cut + k)), (X, Y + sy * (cut + k))], rgb, e)
    ring(0, 24, (.115, .095, .088), (.05, .05), 78)
    ring(3, 3.0, CU * .9, (.05, .05), 76)
    ring(9, 9.0, CU, (.05, .05), 73)
    ring(20, 2.4, CU * .85, (.05, .05), 68)


def lanes(c):
    """The street between dies: fill squares, rows of probe pads, ruled marks. Drawn as the frame of the field."""
    a = LANE / 2
    for x0, x1, y0, y1 in ((0, a, 0, H), (W - a, W, 0, H), (a, W - a, 0, a), (a, W - a, H - a, H)):
        if not c.hit(x0, x1, y0, y1):
            continue
        c.rect(x0, x1, y0, y1, (.155, .128, .112), (.85, .85))
        up = y1 - y0 > x1 - x0; u0, u1 = (y0, y1) if up else (x0, x1); m = max(1, int((u1 - u0) / 1700))
        for k in range(m):                                      # fill squares change from stretch to stretch, so no lane glows as one long bar
            p, q = u0 + (u1 - u0) * k / m, u0 + (u1 - u0) * (k + 1) / m; d = 1.8 * (.88 + .24 * float(h01(k, int(up), 51))); r = .13 + .34 * float(h01(k, int(up), 52))
            box = (x0, x1, p, q) if up else (p, q, y0, y1)
            c.pitch(*box, d, d); c.rect(*box, e=(r, r))
        c.dots(x0, x1, y0, y1, 1.8, 1.8, 1.15, 1.15, (.60, .40, .32))
    # things live on the lane's centre line, which is the field's edge: each is drawn twice, half here and half there
    def both(f):
        for ox in (0, W):
            for oy in (0, H):
                f(ox, oy)
    def vline(ox, oy):
        y = 700.0
        k = 0
        while y < H - 700:
            r = h01(k, 3, 41)
            if r < .52:                                         # a row of probe pads
                n = 6 + int(14 * h01(k, 4, 41))
                for i in range(n):
                    yy = y + i * 100.0
                    lane_pad(c, ox, yy + oy * 0, 48, 60)
                y += n * 100 + 260
            elif r < .76:
                mark_xy(c, ox, y + 80); y += 420
            elif r < .9:
                for i in range(4):
                    overlay(c, ox, y + i * 70, 26)
                y += 520
            else:
                y += 700
            k += 1
    def hline(ox, oy):
        x = 600.0
        k = 0
        while x < W - 600:
            r = h01(k, 9, 43)
            if r < .5:
                n = 5 + int(12 * h01(k, 10, 43))
                for i in range(n):
                    lane_pad(c, x + i * 100.0, oy, 60, 48)
                x += n * 100 + 240
            elif r < .8:
                mark_xy(c, x + 90, oy, True); x += 460
            else:
                for i in range(4):
                    overlay(c, x + i * 70, oy, 26)
                x += 560
            k += 1
    for ox in (0, W):
        if c.hit(ox - a, ox + a, 0, H):
            vline(ox, 0)
    for oy in (0, H):
        if c.hit(0, W, oy - a, oy + a):
            hline(0, oy)


def lane_pad(c, x, y, w, h):
    if not c.hit(x - w / 2, x + w / 2, y - h / 2, y + h / 2):
        return
    c.rect(x - w / 2 - 3, x + w / 2 + 3, y - h / 2 - 3, y + h / 2 + 3, DEEP * 1.4, (.04, .04))
    c.rect(x - w / 2, x + w / 2, y - h / 2, y + h / 2, CU * 1.02, (.02, .02))


def mark_xy(c, x, y, flat=False):
    """Alignment mark: three blocks of ruled lines, 1.6 and 2.0 um."""
    for i, (d, dx) in enumerate(((1.6, True), (2.0, True), (1.6, False), (2.0, False))):
        w, h = 38, 80
        X, Y = (x + i * 86, y) if flat else (x, y + i * 86)
        if flat:
            w, h = h, w
        if not c.hit(X - w / 2, X + w / 2, Y - h / 2, Y + h / 2):
            continue
        x0, x1, y0, y1 = X - w / 2, X + w / 2, Y - h / 2, Y + h / 2
        c.rect(x0 - 3, x1 + 3, y0 - 3, y1 + 3, DEEP * 1.2, (.02, .02))
        c.rect(x0, x1, y0, y1, DEEP * 1.6, (1.0 if dx else 0, 0 if dx else 1.0)); c.pitch(x0, x1, y0, y1, d, d)
        (c.vlines if dx else c.hlines)(x0, x1, y0, y1, d, d / 2, CU * .95)


def overlay(c, x, y, s):
    if not c.hit(x - s / 2, x + s / 2, y - s / 2, y + s / 2):
        return
    c.rect(x - s / 2 - 2, x + s / 2 + 2, y - s / 2 - 2, y + s / 2 + 2, DEEP * 1.2, (.02, .02))
    for i, (sx, sy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        x0, y0 = x - s / 2 + sx * s / 2, y - s / 2 + sy * s / 2
        v = (i in (0, 3))
        c.rect(x0 + 1, x0 + s / 2 - 1, y0 + 1, y0 + s / 2 - 1, DEEP * 1.7, (1.0 if v else 0, 0 if v else 1.0)); c.pitch(x0, x0 + s / 2, y0, y0 + s / 2, 1.6, 1.6)
        (c.vlines if v else c.hlines)(x0 + 1, x0 + s / 2 - 1, y0 + 1, y0 + s / 2 - 1, 1.6, .8, CU * .95)


# ------------------------------------------------------------------ everything
def paint(c):
    """Fill the canvas. A window that hangs over the field's edge shows the neighbouring field there."""
    x0, y0, x1, y1 = c.x0, c.y0, c.x1, c.y1
    for i in range(int(math.floor(x0 / W)), int(math.ceil(x1 / W))):
        for j in range(int(math.floor(y0 / H)), int(math.ceil(y1 / H))):
            c.x0, c.x1, c.y0, c.y1 = x0 - i * W, x1 - i * W, y0 - j * H, y1 - j * H
            field(c)
    c.x0, c.y0, c.x1, c.y1 = x0, y0, x1, y1
    return c


def field(c):
    c.rect(0, W, 0, H, (.155, .128, .112), (.4, .4)); c.pitch(0, W, 0, H, 1.8, 1.8)
    lanes(c)
    a = LANE / 2
    x0, x1, y0, y1 = a + 24, W - a - 24, a + 24, H - a - 24
    logic(c, x0, x1, y0, y1, 11, e=.20, dens=.85)
    corner(c, 100, 1330, 100, 1440, 0); corner(c, W - 1330, W - 100, 100, 1440, 1)
    n = 8
    for s, xa in enumerate((1370.0, 13470.0)):
        p = (12530.0 - 1370.0) / n
        for i in range(n):
            serdes(c, xa + i * p + 6, xa + (i + 1) * p - 6, 100, 1440, s * n + i)
    corner(c, 12560, 13440, 100, 1440, 2)
    n = 15
    p = (W - 200) / n
    for i in range(n):
        link(c, 100 + i * p + 5, 100 + (i + 1) * p - 5, 31760, 32900, i)
    for s in range(2):
        X0, X1 = (100, 1240) if s == 0 else (W - 1240, W - 100)
        for k in range(4):
            Y0 = 1560 + k * 7540
            hbm_phy(c, X0, X1, Y0, Y0 + 7430, s == 0, 9000 + 200 * (4 * s + k))
        a0, a1 = (1262, 2060) if s == 0 else (W - 2060, W - 1262)
        for k in range(20):                                     # memory controllers and their buffers
            Y0 = 1560 + k * 1508.0
            logic(c, a0, a1, Y0, Y0 + 1490, 9900 + 40 * s + k, tint=(.95, 1.0, 1.02), e=.34, macros=.3)
            for q in range(3):
                sram(c, a0 + 40, a0 + 380, Y0 + 40 + q * 480, Y0 + 460 + q * 480, 3, 4, 9940 + 60 * s + 3 * k + q, d=1.04 if q % 2 else 1.00, tint=(.8, .98, 1.05))
    for col, X in enumerate((2110.0, 13490.0)):
        for r, Y in enumerate((1640.0, 8540.0, 18060.0, 24960.0)):
            cluster(c, X, Y, 2 * r + col)
    spine_h(c, 2110, W - 2110, 15190, 18010)
    spine_v(c, 12545, 13455, 1560, 15180); spine_v(c, 12545, 13455, 18030, 31640)
    tones(c)
    for x0, x1, y0, y1, k in PADS():
        pads(c, x0, x1, y0, y1, **k)
    seal_ring(c)
    return c
