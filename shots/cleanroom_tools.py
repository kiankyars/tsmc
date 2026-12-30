"""Shot 3 process tools. Metres.

Tool frame: the front stands at y = 0 and faces -y, x runs along the width from 0 to w, z = 0 is the raised floor.
Every type returns (Build, info) with info = dict(w, d, h, foups=[(x, y, z)], name). Ports sit at 505 mm pitch, FOUP plane 0.900.
"""
import math
import numpy as np
from . import cleanroom_plan as PL
from .cleanroom_kit import B, LIB, rrect, inset, cell
from .cleanroom_foup import _round

LP, YF = 0.505, -0.245                      # port pitch, FOUP centre in front of the tool when it has just landed


# ------------------------------------------------------------------------------------------------ small parts
def pan(b, x0, x1, z0, z1, mat, y=0.0, t=.020, g=.0025, ch=.003):
    m = LIB[mat] if isinstance(mat, str) else mat
    b.boxes([[(x0 + x1) / 2, y + t / 2, (z0 + z1) / 2]], [[x1 - x0 - 2 * g, t, z1 - z0 - 2 * g]], m, ch)


def frame(b, w, d, h, z0=.10, mat="dark", y=.014):
    """Dark carcass behind the skins, dark plinth set back."""
    b.box(.006, w - .006, y, d - .01, z0, h - .006, LIB[mat], .002)
    b.box(.02, w - .02, .05, d - .04, 0, z0 + .01, LIB["void"], .002)


def sides(b, w, d, h, mat, z0=.10, n=2):
    """Both flanks: seams, a service door, louvres, connectors, conduits, labels. Different on every tool."""
    r = np.random.default_rng(int(w * 1000 + d * 100 + h * 10)); g = np.random.default_rng(int(w * 700 + d * 90 + h * 7)); L = LIB; other = {"white": "white2", "white2": "white", "white3": "lpanel", "beige": "white2", "red": "red"}[mat]
    for k in range(2):
        with (b.at(0, d, 0, r=-90) if k == 0 else b.at(w, 0, 0, r=90)):
            m = max(1, int(round(d / .82))); e = np.linspace(0, d, m + 1); e[1:-1] += r.uniform(-.10, .10, m - 1)
            lo = z0 + r.uniform(.32, .48); hi = h - r.uniform(.42, .62)
            for i, (a, c) in enumerate(zip(e, e[1:])):
                t = r.random(); mm = mat if r.random() < .8 else other
                pan(b, a, c, z0, lo, mat, 0, .012); vent(b, (a + c) / 2, (z0 + lo) / 2, (c - a) * .55, .15) if r.random() < .6 else screws(b, a, c, z0, lo)
                if t < .55:
                    door(b, a, c, lo, hi, mm, 0, 1 if r.random() < .5 else -1, int(r.integers(0, 3)), lo + (hi - lo) * .48, .012)
                else:
                    pan(b, a, c, lo, hi, mm, 0, .012); screws(b, a, c, lo, hi); screws(b, a, c, (lo + hi) / 2 - .03, (lo + hi) / 2 + .03)
                pan(b, a, c, hi, h, mat, 0, .012); screws(b, a, c, hi, h, 0, .016)
                x = (a + c) / 2
                if t < .55:                                          # what every service door carries: a number, a small sign, slots at the bottom, a second seam
                    plate(b, a + .17, hi - .075, .15, -.0004); u = x + g.uniform(-.04, .10)
                    b.lab(("caut_hot", "warn_pinch", "danger_hv", "caut_mag")[g.integers(4)], u, lo + .33, .062, 0)
                    if g.random() < .75:
                        vent(b, x, lo + .13, (c - a) * .46, .11, 0, rows=5)
                    if g.random() < .5 and hi - lo > 1.25:
                        b.lab(("note_own", "note_loto")[g.integers(2)], x + .02, hi - .70, .14, 0)
                else:                                                # lift-off panel: two flush grips and an earth strap
                    for q_ in (a + .13, c - .13):
                        b.box(q_ - .045, q_ + .045, -.0012, .004, hi - .115, hi - .085, L["satin"], .001); b.box(q_ - .038, q_ + .038, -.0016, .002, hi - .109, hi - .091, L["void"], 0)
                    b.tube([[c - .05, -.004, lo - .04], [c - .035, -.016, lo + .01], [c - .05, -.004, lo + .06]], .0035, L["greenp"], 6); b.cyls([[c - .05, -.007, lo - .04], [c - .05, -.007, lo + .06]], [[c - .05, .001, lo - .04], [c - .05, .001, lo + .06]], .008, L["zinc"], 10)
                if r.random() < .5:
                    vent(b, x, (hi + h) / 2, (c - a) * .5, .13)
                q = r.random()
                if q < .30:
                    b.lab(("danger_hv", "caut_chem", "warn_pinch", "caut_hot")[r.integers(4)], x, hi - .16, .10, 0)
                elif q < .5:
                    b.lab(("note_pm", "note_loto", "note_esc")[r.integers(3)], x, hi - .34, .26, 0)
                elif q < .7:                                         # junction box with conduit up over the edge
                    z = r.uniform(lo + .3, hi - .2); z = max(hi + .10, (hi + h) / 2 - .02) if t < .55 else z          # never on a door: nobody could open it
                    b.box(x - .10, x + .10, -.075, 0, z - .08, z + .10, L["lgrey"], .005); b.boxes([[x - .05, -.077, z + .06], [x - .02, -.077, z + .06]], [[.010, .004, .010]], L["led_g"], .0); b.sheet(x + .01, x + .08, z + .045, z + .075, -.0757, L["white3"])
                    for j in range(3):
                        b.tube([[x - .05 + .05 * j, -.035, z + .10], [x - .05 + .05 * j, -.035, h + .06], [x - .05 + .05 * j, .12, h + .06]], .011, L[("lgrey", "hose", "zinc")[j]], 8, fillet=.04)
                    for zz in (z + .4, h - .25) if t >= .55 else ():
                        b.box(x - .08, x + .08, -.030, -.002, zz - .012, zz + .012, L["zinc"], .002)
                elif q < .85:                                        # quick-connect panel
                    z = lo + .22; b.box(x - .16, x + .16, -.004, .002, z - .09, z + .09, L["steel"], .002)
                    for j in range(5):
                        b.cyls([[x - .12 + .06 * j, -.040, z]], [[x - .12 + .06 * j, -.003, z]], .014, L["zinc"], 14); b.cyls([[x - .12 + .06 * j, -.052, z]], [[x - .12 + .06 * j, -.038, z]], .010, L[("bluebtn", "redbtn", "greenp", "amber", "black")[j]], 12)


def rear(b, x0, x1, y0, y1, h, mat="white3", n=3):
    """Cabinet behind the front part, with the same skins on its flanks and its back."""
    b.box(x0 + .013, x1 - .013, y0, y1 - .013, .10, h - .004, LIB["dark"], .002); b.box(x0 + .04, x1 - .04, y0, y1 - .05, 0, .11, LIB["void"], .002)
    with b.at(x0, y0, 0):
        sides(b, x1 - x0, y1 - y0, h, mat); top(b, x1 - x0, y1 - y0, h, mat, n)
    with b.at(x1, y1, 0, r=180):
        e = np.linspace(0, x1 - x0, n + 1)
        for a, c in zip(e, e[1:]):
            door(b, a, c, .10, h - .34, mat, 0, 1, 2, None, .012); pan(b, a, c, h - .34, h, mat, 0, .012); vent(b, (a + c) / 2, h - .17, (c - a) * .5, .13)


def top(b, w, d, h, mat="white2", n=3):
    e = np.linspace(0.0, w, n + 1)
    for a, c in zip(e, e[1:]):
        b.box(a + .002, c - .002, .0, d, h - .018, h, LIB[mat], .003)


def hinge(b, x, z, y=0.0, mat="black"):
    b.box(x - .009, x + .009, y - .012, y + .002, z - .036, z + .036, LIB[mat], .003); b.cyls([[x, y - .013, z - .034]], [[x, y - .013, z + .034]], .0055, LIB[mat], 10)


def latch(b, x, z, y=0.0, kind=0):
    L = LIB
    if kind == 0:                                                   # flush paddle
        b.box(x - .017, x + .017, y - .003, y + .004, z - .052, z + .052, L["black"], .004); b.box(x - .011, x + .011, y - .009, y, z - .012, z + .040, L["foupm"], .003)
    elif kind == 1:                                                 # bar handle
        for s in (-1, 1):
            b.cyls([[x, y - .034, z + s * .085]], [[x, y, z + s * .085]], .006, L["steel"], 10)
        b.cyls([[x, y - .036, z - .11]], [[x, y - .036, z + .11]], .0075, L["steel"], 12)
    else:                                                           # quarter-turn lock
        b.cyls([[x, y - .004, z]], [[x, y + .001, z]], .011, L["zinc"], 16); b.boxes([[x, y - .0045, z]], [[.0025, .002, .013]], L["void"], .0)


def door(b, x0, x1, z0, z1, mat, y=0.0, side=1, kind=0, hz=None, t=.020):
    pan(b, x0, x1, z0, z1, mat, y, t)
    hx = x0 + .012 if side > 0 else x1 - .012
    n = 2 if z1 - z0 < 1.4 else 3
    for z in np.linspace(z0 + .14, z1 - .14, n):
        hinge(b, hx, z, y)
    lx = x1 - .042 if side > 0 else x0 + .042
    latch(b, lx, hz if hz else (z0 + z1) / 2, y, kind)


def vent(b, x, z, w, h, y=0.0, mat="void", rows=None):
    n = rows or max(3, int(h / .016)); zz = z - h / 2 + (np.arange(n) + .5) * h / n
    b.boxes(np.c_[np.full(n, x), np.full(n, y + .0002), zz], [[w, .003, h / n * .48]], LIB[mat], .0008)


def screws(b, x0, x1, z0, z1, y=0.0, m=.022):
    P = [(x0 + m, z0 + m), (x1 - m, z0 + m), (x0 + m, z1 - m), (x1 - m, z1 - m)]
    b.cyls([[x, y - .0015, z] for x, z in P], [[x, y + .002, z] for x, z in P], .0048, LIB["zinc"], 10)


def window(b, x0, x1, z0, z1, y=0.0, mat="smoke", depth=.5, inside=None, light=None, rim="black", wall="lgrey"):
    """Opening with a gasket, a tinted pane and a real, dimly lit room behind it. The skin around it must leave this rectangle free."""
    L = LIB; g = .012
    b.box(x0, x1, y - .002, y + .012, z0, z0 + g, L[rim], .002); b.box(x0, x1, y - .002, y + .012, z1 - g, z1, L[rim], .002)
    b.box(x0, x0 + g, y - .002, y + .012, z0, z1, L[rim], .002); b.box(x1 - g, x1, y - .002, y + .012, z0, z1, L[rim], .002)
    b.quads([[[x0 + g, y + .003, z0 + g], [x1 - g, y + .003, z0 + g], [x1 - g, y + .003, z1 - g], [x0 + g, y + .003, z1 - g]]], L[mat])
    Y = y + depth
    A = [[x0, Y, z0], [x1, Y, z0], [x1, Y, z1], [x0, Y, z1]]
    b.quads([A, [[x0, y, z0], [x1, y, z0], [x1, Y, z0], [x0, Y, z0]], [[x0, Y, z1], [x1, Y, z1], [x1, y, z1], [x0, y, z1]], [[x0, y, z0], [x0, Y, z0], [x0, Y, z1], [x0, y, z1]], [[x1, Y, z0], [x1, y, z0], [x1, y, z1], [x1, Y, z1]]], L[wall])
    if light:
        b.box(x0 + .05, x1 - .05, Y - .06, Y - .03, z1 - .035, z1 - .020, L[light], .002)
    if inside:
        with b.at(x0, y, z0):
            inside(b, x1 - x0, depth, z1 - z0)


def emo(b, x, z, y=0.0):
    L = LIB
    b.box(x - .034, x + .034, y - .040, y, z - .034, z + .034, L["yellow"], .005)
    b.cyls([[x, y - .052, z]], [[x, y - .038, z]], .011, L["redbtn"], 16); b.cyls([[x, y - .064, z]], [[x, y - .050, z]], .0185, L["redbtn"], 28, r1=.0200)
    b.cyls([[x, y - .0675, z]], [[x, y - .064, z]], .014, L["redbtn"], 28, r1=.0185)
    b.lab("emo", x, z + .052, .020, y)


def screen(b, x, z, w, i, y=0.0, bezel=.016, h=None):
    """Flush panel PC."""
    L = LIB; h = h or w * .75
    b.box(x - w / 2 - bezel, x + w / 2 + bezel, y - .010, y + .004, z - h / 2 - bezel, z + h / 2 + bezel * 1.4, L["black"], .004)
    b.sheet(x - w / 2, x + w / 2, z - h / 2, z + h / 2, y - .0104, L["screen"], cell(i))


def monitor(b, x, z, i, y=0.0, reach=.24, w=.38, side=1, keys=True, tilt=8):
    """Monitor on an arm with a keyboard shelf and a barcode reader."""
    L = LIB; h = w * .75; Y = y - reach
    b.box(x + side * .02 - .045, x + side * .02 + .045, y - .012, y, z - .09, z + .09, L["grey"], .003)
    b.tube([[x + side * .02, y - .01, z - .02], [x + side * .10, y - reach * .55, z - .02], [x, Y + .05, z - .02]], .017, L["lgrey"], 12, fillet=.03)
    b.cyls([[x + side * .10, y - reach * .55, z - .055]], [[x + side * .10, y - reach * .55, z + .02]], .024, L["lgrey"], 16)
    a = math.radians(tilt); R = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    with b.at(x, Y, z, R=R):
        b.box(-w / 2 - .018, w / 2 + .018, 0, .032, -h / 2 - .022, h / 2 + .018, L["foupm"], .006); b.box(-.09, .09, .03, .055, -.08, .08, L["black"], .006)
        b.sheet(-w / 2, w / 2, -h / 2, h / 2, -.0006, L["screen"], cell(i)); b.boxes([[w / 2 - .01, -.0008, -h / 2 - .012]], [[.004, .001, .004]], L["led_g"], 0)
    if keys:
        zk = z - h / 2 - .20
        b.tube([[x, Y + .06, z - .06], [x, Y + .06, zk + .02]], .014, L["lgrey"], 10); b.box(x - .24, x + .24, Y - .10, Y + .11, zk, zk + .014, L["lgrey"], .004)
        u = L["uv"]["keys"]; X0, X1, Y_0, Y_1 = x - .21, x + .11, Y - .085, Y + .032
        b.box(X0 - .006, X1 + .006, Y_0 - .006, Y_1 + .006, zk + .014, zk + .028, L["black"], .003)
        b.quads([[[X0, Y_0, zk + .0286], [X1, Y_0, zk + .0286], [X1, Y_1, zk + .0286], [X0, Y_1, zk + .0286]]], L["label"], [[[u[0], u[1]], [u[2], u[1]], [u[2], u[3]], [u[0], u[3]]]])
        b.body(rrect(.055, .095, .024, 5, x + .175, Y - .02), [(zk + .014, 0), (zk + .030, .002), (zk + .038, .010)], L["black"])
        b.box(x + .245, x + .285, Y + .02, Y + .07, zk - .06, zk + .05, L["yellow"], .008); b.tube([[x + .265, Y + .05, zk - .06], [x + .26, Y + .08, zk - .30], [x + .12, y - .02, zk - .34], [x + .10, y, zk - .22]], .004, L["rubber"], 6, fillet=.08)


def tower(b, x, y, z, on=2, segs=4, order="ragbw", pole=.10):
    """Signal tower: one lit segment."""
    L = LIB
    b.cyls([[x, y, z]], [[x, y, z + .012]], .032, L["black"], 20); b.cyls([[x, y, z]], [[x, y, z + pole + .02]], .010, L["alu"], 12)
    q = z + pole
    b.cyls([[x, y, q]], [[x, y, q + .030]], .027, L["black"], 24); q += .031
    for k in range(segs - 1, -1, -1):
        c = order[k]; m = f"tw_{c}on" if (k == on and c in "gab") else f"tw_{c}"
        b.cyls([[x, y, q]], [[x, y, q + .047]], .0265, L[m], 24); b.cyls([[x, y, q + .047]], [[x, y, q + .051]], .0275, L["black"], 24); q += .052
    b.lathe([[.0275, q], [.026, q + .010], [.018, q + .016], [0, q + .017]], L["black"], 24, (x, y, 0))


def port(b, x, n, full, seed=0, mat="white", y=0.0):
    """Load port unit: face plate 472 mm wide, table 493 mm deep, grey metal door, LED row."""
    L = LIB; W = .236; ox, z0, z1 = .204, .905, 1.292
    zt = 1.500
    for a, c, p, q in ((-W, W, .10, z0), (-W, W, z1, zt), (-W, -ox, z0, z1), (ox, W, z0, z1)):
        b.box(x + a + (.0015 if a == -W else 0), x + c - (.0015 if c == W else 0), y - .012, y + .012, p, q, L[mat], .0012)
    for a, c, p, q in ((-ox - .004, ox + .004, z0 - .004, z0 + .004), (-ox - .004, ox + .004, z1 - .004, z1 + .004), (-ox - .004, -ox + .004, z0, z1), (ox - .004, ox + .004, z0, z1)):
        b.box(x + a, x + c, y - .0145, y + .03, p, q, L["foupm"], .001)
    b.box(x - ox, x + ox, y + .018, y + .024, z0, z1, L["satin"], .001)
    b.box(x - .188, x + .188, y + .006, y + .020, z0 + .014, z1 - .014, L["satin"], .006)
    for sx, z in ((-.128, 1.196), (.128, 1.000)):
        b.cyls([[x + sx, y - .001, z]], [[x + sx, y + .008, z]], .024, L["rubber"], 26); b.cyls([[x + sx, y - .010, z]], [[x + sx, y, z]], .0045, L["chrome"], 12)
    for sx in (-.115, .115):
        b.cyls([[x + sx, y - .002, 1.098]], [[x + sx, y + .008, 1.098]], .013, L["zinc"], 18); b.boxes([[x + sx, y - .010, 1.098]], [[.006, .018, .020]], L["chrome"], .001)
    for sx in (-.17, .17):
        for z in (.94, 1.255):
            b.cyls([[x + sx, y + .003, z]], [[x + sx, y + .008, z]], .005, L["zinc"], 8)
    # table with cut corners on a pedestal
    T = [(-.222, -.012), (-.222, -.395), (-.140, -.493), (.140, -.493), (.222, -.395), (.222, -.012)]
    with b.at(x, y, 0):
        b.body(_round(T, .012, 3), [(.742, .006), (.748, 0), (.852, 0), (.862, .004), (.866, .012)], L[mat])
        b.body(_round([(-.198, -.010), (-.198, -.330), (-.130, -.412), (.130, -.412), (.198, -.330), (.198, -.010)], .010, 3), [(.085, 0), (.744, 0)], L[mat], False, False)
        b.box(-.19, .19, -.33, -.01, 0, .09, L["dark"], .002)
        for sx in (-1, 1):                                          # coupling plate in two halves with three pins
            b.box(sx * .100 - .078, sx * .100 + .078, -.380, -.110, .865, .8825, L["white3"], .003)
        b.box(-.045, .045, -.420, -.340, .865, .8800, L["lgrey"], .003)
        for px, py, dz in ((-.115, YF + .080, 0), (.115, YF + .080, 0), (0, YF - .120, -.0022)):          # two pins at the door side, one toward the aisle, as under the carrier
            b.lathe([[.011, .882 + dz], [.011, .888], [.0065, .8995], [.0, .9030]], L["chrome"], 16, (px, py, 0)); b.cyls([[px, py, .8815 + dz]], [[px, py, .8845 + dz]], .016, L["zinc"], 16)
        for px, py in ((-.155, -.135), (.15, -.36), (.045, -.15)):
            b.cyls([[px, py, .882]], [[px, py, .892]], .006, L["black"], 10)
        with b.at(.181, -.444, 0, r=39.9):
            b.box(-.034, .034, -.004, .002, .772, .832, L["foupm"], .002)
            b.cyls([[-.016, -.0065, .797], [.016, -.0065, .797]], [[-.016, -.003, .797], [.016, -.003, .797]], .0105, L["steel"], 24); b.cyls([[-.016, -.0100, .797], [.016, -.0100, .797]], [[-.016, -.006, .797], [.016, -.006, .797]], .0082, L["lgrey"], 24)
            b.boxes([[-.016, -.0045, .819]], [[.010, .001, .0035]], L["led_g"] if full else L["void"], 0); b.boxes([[.016, -.0045, .819]], [[.010, .001, .0035]], L["void"], 0)
        b.lab("caut_mag", -.06, .806, .034, -.493)
        b.lab("warn_pinch", .045, .806, .034, -.493)
    lit = {0, 1} if full else ({4} if (n + seed) % 3 else {4, 2})
    cols = ["led_g", "led_g", "led_b", "led_b", "led_g", "led_a", "led_a", "led_r"]
    for k in range(8):
        X = x - .147 + .042 * k
        b.cyls([[X, y - .0145, 1.398]], [[X, y - .010, 1.398]], .0068, L["black"], 14)
        b.cyls([[X, y - .0170, 1.398]], [[X, y - .014, 1.398]], .0048, L[cols[k]] if k in lit else L["foupm"], 12)
    u = L["uv"]["led_text"]; b.sheet(x - .168, x + .168, 1.415, 1.4287, y - .0128, L["label"], u[:4])
    b.lab(f"lp_{n % 6 + 1}", x - .205, 1.462, .034, y - .012); b.lab(f"code_{(n + seed) % 4}", x + .17, 1.462, .024, y - .012)
    screws(b, x - W, x + W, .11, z0, y - .012); b.box(x - .012, x + .012, y - .016, y - .012, 1.330, 1.342, L["black"], .001)


def optical(b, x, h, y=-.030, post=True):
    """Black data-link box on the rail edge above a port. One of them per tool carries the slim black cane-shaped post down to the roof."""
    L = LIB
    b.box(x - .050, x + .050, y, y + .055, 4.805, 4.955, L["black"], .004); b.boxes([[x + .028, y - .0004, 4.93], [x + .012, y - .0004, 4.93]], [[.006, .002, .006]], L["led_g"], .0)
    b.cyls([[x, y - .001, 4.84]], [[x, y + .002, 4.84]], .012, L["void"], 14)
    if not post:
        return
    b.tube([[x + .02, y + .03, 4.955], [x + .02, y + .03, 5.03], [x + .02, y + .20, 5.03], [x + .02, y + .20, h]], .0130, L["black"], 14, fillet=.05)
    b.boxes([[x + .02, y + .20, h + .004]], [[.07, .07, .008]], L["black"], .001)


def plate(b, x, z, w=.24, y=0.0):
    """Tool ID plate: which text comes from the instance."""
    b.box(x - w / 2 - .004, x + w / 2 + .004, y - .003, y + .001, z - w * .15 - .004, z + w * .15 + .004, LIB["lgrey"], .001)
    b.sheet(x - w / 2, x + w / 2, z - w * .15, z + w * .15, y - .0034, LIB["toolid"])


def ffu(b, x, y, z, w=.62, d=.62, h=.27):
    """Fan filter unit: filter frame below, hood above, clips over the joint, two handles, supply cable."""
    L = LIB; j = z + h * .36
    b.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, z, j - .003, L["white2"], .004); b.box(x - w / 2 + .006, x + w / 2 - .006, y - d / 2 + .006, y + d / 2 - .006, j - .004, j + .004, L["black"], .001)
    b.box(x - w / 2 + .002, x + w / 2 - .002, y - d / 2 + .002, y + d / 2 - .002, j + .003, z + h, L["white3"], .010); b.cyls([[x, y, z + h - .001]], [[x, y, z + h + .012]], .19, L["zinc"], 32)
    f = np.array([-.36, .36]); m = len(f)
    for s in (-1, 1):
        b.boxes(np.c_[x + f * w, np.full(m, y + s * d / 2), np.full(m, j)], [[.030, .008, .050]], L["zinc"], .001); b.boxes(np.c_[np.full(m, x + s * w / 2), y + f * d, np.full(m, j)], [[.008, .030, .050]], L["zinc"], .001)
        if w > .55:
            q = x + s * w * .5; b.tube([[q, y - .06, z + h - .055], [q + s * .030, y - .06, z + h - .055], [q + s * .030, y + .06, z + h - .055], [q, y + .06, z + h - .055]], .005, L["black"], 8, fillet=.012)
    if w > .55:
        b.sheet(x - w / 2 + .05, x - w / 2 + .17, j + .035, j + .085, y - d / 2 + .0014, L["toolid"]); screws(b, x - w / 2 + .01, x + w / 2 - .01, z + .002, j - .004, y - d / 2, .018)
        b.tube([[x + w / 2 - .09, y - d / 2 - .03, z + .10], [x + w / 2 - .09, y - d / 2 - .09, z + .09], [x + w / 2 - .02, y - d / 2 - .11, z + .012], [x + w / 2 + .22, y - d / 2 - .10, z + .012]], .0055, L["rubber"], 8, fillet=.03)
    for r in (.16, .125, .09, .055):
        b.lathe([[r - .003, z + h + .013], [r + .003, z + h + .013], [r + .003, z + h + .016], [r - .003, z + h + .016], [r - .003, z + h + .013]], L["black"], 32, (x, y, 0))
    b.box(x + w / 2 - .16, x + w / 2 - .03, y - d / 2 - .03, y - d / 2 + .001, z + .06, z + .19, L["lgrey"], .003)
    b.cyls([[x, y, z + h + .010]], [[x, y, z + h + .030]], .035, L["black"], 18)


def duct(b, x, y, z0, z1, r, mat="zinc", elbow=None):
    """Round exhaust duct with flanges and a damper."""
    L = LIB
    if elbow:
        b.tube([[x, y, z0], [x, y, z1], [x + elbow[0], y + elbow[1], z1], [x + elbow[0], y + elbow[1], 5.2]], r, L[mat], 28, fillet=r * 1.6)
        b.cyls([[x + elbow[0], y + elbow[1], 5.02]], [[x + elbow[0], y + elbow[1], 5.05]], r + .018, L[mat], 28); collar(b, x + elbow[0], y + elbow[1], 5.2, r)
    else:
        b.cyls([[x, y, z0]], [[x, y, z1]], r, L[mat], 28); collar(b, x, y, z1, r)
    for z in np.arange(z0 + .02, z1 - .1, .62):
        b.cyls([[x, y, z]], [[x, y, z + .022]], r + .016, L[mat], 28)
    b.boxes([[x, y - r - .02, z0 + .30]], [[.06, .05, .05]], L["lgrey"], .003); b.cyls([[x, y - r - .06, z0 + .30]], [[x, y - r - .04, z0 + .30]], .03, L["black"], 16)


def collar(b, x, y, z, r, mat="white2", fat=.045):
    """Where a pipe goes through the ceiling: sleeve, flat ring with a dark joint, four screws."""
    L = LIB; b.cyls([[x, y, z - .085]], [[x, y, z]], r + .010, L[mat], 32); b.cyls([[x, y, z - .012]], [[x, y, z]], r + fat, L[mat], 40); b.cyls([[x, y, z - .0035]], [[x, y, z]], r + fat + .004, L["void"], 40)
    if r > .04:
        a = np.radians(45 + 90 * np.arange(4)); p = np.c_[x + np.cos(a) * (r + fat * .62), y + np.sin(a) * (r + fat * .62)]
        b.cyls(np.c_[p, np.full(4, z - .0155)], np.c_[p, np.full(4, z - .011)], .0065, L["zinc"], 10)


def spiral(b, pts, r, mat="zinc", fillet=.3, step=.62):
    """Rigid round duct of folded sheet: smooth bends, a clamp ring at both ends of every bend and along the straights."""
    from .cleanroom_kit import fillet_path
    P = fillet_path(pts, fillet, 14); b.tube(P, r, LIB[mat], 32)
    d = np.diff(P, axis=0); ln = np.linalg.norm(d, axis=1); d = d / ln[:, None]
    for p, t, l in zip(P[:-1], d, ln):
        if l > .12:                                                  # a straight piece between two bends
            for q in np.r_[.012, np.arange(step, l - .2, step), l - .012]:
                c = p + t * q; b.cyls([c - t * .014], [c + t * .014], r + .010, LIB[mat], 32); b.cyls([c - t * .003], [c + t * .003], r + .013, LIB["zinc"], 32)


def handler(b, x, h, w=.64, y0=.5, y1=1.3, hh=.41, mat="white2"):
    """Air handler on a tool roof: frame posts, two doors with hinges, latches and screws, louvre, gauge, small display, cable glands and a conduit."""
    L = LIB; z0, z1 = h + .035, h + hh; x0, x1 = x - w / 2, x + w / 2; xm = x + .06
    b.box(x0 + .02, x1 - .02, y0 + .02, y1 - .02, h, z0 + .01, L["black"], .002); b.box(x0 + .010, x1 - .010, y0 + .010, y1 - .010, z0, z1 - .012, L["dark"], .001)
    for px, py in ((x0 + .011, y0 + .011), (x1 - .011, y0 + .011), (x0 + .011, y1 - .011), (x1 - .011, y1 - .011)):
        b.box(px - .011, px + .011, py - .011, py + .011, z0, z1 - .012, L["alu"], .002)
    b.box(x0 - .006, x1 + .006, y0 - .006, y1 + .006, z1 - .012, z1, L[mat], .003); b.box(x0, x1, y0, y0 + .02, z0 - .001, z0 + .020, L["alu"], .002)
    for a, c, s in ((x0 + .024, xm - .002, -1), (xm + .002, x1 - .024, 1)):      # doors on the side of the aisle
        b.box(a, c, y0 - .003, y0 + .012, z0 + .024, z1 - .018, L[mat], .003)
        e = a + .012 if s < 0 else c - .012; q = c - .030 if s < 0 else a + .030
        for z in (z0 + .075, z1 - .070):
            b.box(e - .009, e + .009, y0 - .010, y0 - .002, z - .024, z + .024, L["black"], .002)
        b.box(q - .010, q + .010, y0 - .009, y0 - .002, (z0 + z1) / 2 - .032, (z0 + z1) / 2 + .032, L["satin"], .002); b.cyls([[q, y0 - .014, (z0 + z1) / 2]], [[q, y0 - .008, (z0 + z1) / 2]], .006, L["black"], 12)
        screws(b, a, c, z0 + .024, z1 - .018, y0 - .003, .012)
    vent(b, (x0 + .05 + xm - .055) / 2, h + .20, xm - x0 - .135, .19, y0 - .003, rows=9)
    b.box(xm + .055, xm + .155, y0 - .012, y0 - .002, h + .245, h + .325, L["black"], .003); b.sheet(xm + .060, xm + .150, h + .2525, h + .320, y0 - .0124, L["screen"], cell(6))
    b.cyls([[xm + .105, y0 - .016, h + .165]], [[xm + .105, y0 - .002, h + .165]], .030, L["steel"], 28); b.cyls([[xm + .105, y0 - .0165, h + .165]], [[xm + .105, y0 - .0155, h + .165]], .026, L["white3"], 28); b.boxes([[xm + .112, y0 - .0172, h + .171]], [[.018, .001, .0022]], L["redbtn"], 0)
    b.boxes([[xm + .070, y0 - .004, h + .095]], [[.008, .003, .008]], L["led_g"], 0)
    # end face: cover with screws, plate, two cable glands, conduit along the roof
    b.box(x1 - .012, x1 + .003, y0 + .026, y1 - .026, z0 + .010, z1 - .018, L[mat], .003); q = np.array([[y0 + .05, z0 + .03], [y1 - .05, z0 + .03], [y0 + .05, z1 - .04], [y1 - .05, z1 - .04], [(y0 + y1) / 2, z0 + .03], [(y0 + y1) / 2, z1 - .04]])
    b.cyls(np.c_[np.full(6, x1 + .002), q], np.c_[np.full(6, x1 + .0055), q], .0055, L["zinc"], 12)
    b.box(x1 + .002, x1 + .007, y0 + .10, y0 + .24, h + .24, h + .31, L["satin"], .001)
    for k in (0, 1):
        yy = y0 + .42 + .09 * k; b.cyls([[x1 + .003, yy, h + .12]], [[x1 + .035, yy, h + .12]], .016, L["black"], 12)
        b.tube([[x1 + .03, yy, h + .12], [x1 + .10 + .03 * k, yy, h + .12], [x1 + .10 + .03 * k, yy, h + .018], [x1 + .10 + .03 * k, y1 + .5, h + .018]], .009, L[("rubber", "orange")[k]], 10, fillet=.04)


def flex(b, pts, r, mat="zinc", fillet=.15, pitch=.022):
    """Corrugated flexible duct."""
    from .cleanroom_kit import fillet_path
    P = fillet_path(pts, fillet, 10); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(4, int(s[-1] / pitch * 2)); q = np.linspace(0, s[-1], n); Q = np.stack([np.interp(q, s, P[:, k]) for k in range(3)], 1)
    b.tube(Q, r * np.where(np.arange(n) % 2, 1.0, .955), LIB[mat], 24)


def roof(b, w, d, h, seed, y0=.95, big=1, tray=True, zc=5.2):
    """Clutter on a tool top: trays, boxes, fan filters, pipes that rise to the bay ceiling, hoses, flexible ducts, lamps."""
    L = LIB; r = np.random.default_rng(seed); m = L["white2"]
    n = max(2, int(w / .8)); e = np.linspace(.01, w - .01, n + 1)           # lids with seams and lifting knobs
    for a, c in zip(e, e[1:]):
        if d - y0 > .3:
            b.box(a + .004, c - .004, y0 - .1, d - .02, h, h + .006, m, .002); b.cyls([[(a + c) / 2, y0 + .02, h + .005]], [[(a + c) / 2, y0 + .02, h + .03]], .018, L["black"], 14)
    if tray:
        yy = y0 + r.uniform(0, .25)
        for s in (-1, 1):
            b.box(.05, w - .05, yy + s * .13 - .006, yy + s * .13 + .006, h + .10, h + .16, L["zinc"], .002)
        k = int(w / .3); b.boxes(np.c_[.15 + .3 * np.arange(k), np.full(k, yy), np.full(k, h + .108)], [[.02, .26, .012]], L["zinc"], .001)
        for k in range(8):
            v = yy - .11 + .031 * k; rad = r.uniform(.006, .013); x = np.linspace(.05, w - .05, 7)
            b.tube(np.c_[x, v + r.uniform(-.008, .008, 7), np.full(7, h + .114 + rad)], rad, L[("rubber", "hose", "lgrey", "blue", "rubber", "orange", "hose", "lgrey")[k]], 8)
        for x in (.25, w - .25):
            b.box(x - .02, x + .02, yy - .15, yy + .15, h, h + .10, L["zinc"], .002)
    ymax = max(d - .25, y0 + .6)
    for k in range(int(r.integers(4, 8))):
        x, y = r.uniform(.25, w - .25), r.uniform(y0 + .42, ymax); a, c, e = r.uniform(.16, .5), r.uniform(.16, .42), r.uniform(.10, .36); t = r.random()
        if t < .22:
            ffu(b, x, y, h, .5, .5, .22); continue
        mm = ("white2", "lgrey", "grey", "foupm", "white3")[r.integers(5)]
        b.box(x - a / 2, x + a / 2, y - c / 2, y + c / 2, h + .012, h + e, L[mm], .006); b.box(x - a / 2 + .02, x + a / 2 - .02, y - c / 2 + .02, y + c / 2 - .02, h, h + .014, L["black"], .001)
        vent(b, x, h + e * .5, a * .6, e * .4, y - c / 2, "void", 5); b.boxes([[x - a / 2 + .03, y - c / 2 - .001, h + e * .86]], [[.008, .003, .008]], L[("led_g", "led_a", "led_b")[r.integers(3)]], .0)
        b.boxes([[x + a * .25, y - c / 2 - .001, h + e * .86]], [[.05, .002, .018]], L["white3"], .0)
        if t < .6:
            tx, ty = np.clip(x + r.uniform(-.5, .5), .1, w - .1), min(y + r.uniform(.1, .4), d - .06)
            for j in range(int(r.integers(1, 4))):
                b.tube([[x + .03 * j, y, h + e], [x + .03 * j, y, h + e + .10 + .03 * j], [tx + .03 * j, ty, h + e + .10 + .03 * j], [tx + .03 * j, ty, h]], .011, L[("hose", "rubber", "lgrey")[j % 3]], 8, fillet=.07)
    for k in range(big):
        x = r.uniform(.35, w - .35); y = r.uniform(y0 + .5, ymax); rad = r.choice([.09, .11, .14]); mt = r.choice(["zinc", "steel", "white2"])
        if r.random() < .5:
            duct(b, x, y, h, zc, rad, mt)
        else:
            b.cyls([[x, y, h]], [[x, y, h + .18]], rad + .012, L[mt], 28); x2, y2 = x + r.uniform(-.25, .25), y + r.uniform(.05, .35)
            flex(b, [[x, y, h + .16], [x, y, h + .55], [x2, y2, h + .95], [x2, y2, zc - .45]], rad, "zinc", .2); b.cyls([[x2, y2, zc - .50]], [[x2, y2, zc]], rad + .012, L[mt], 28); collar(b, x2, y2, zc, rad + .012)
    x = r.uniform(.2, w * .6); y = y0 + r.uniform(.3, .5)
    for k in range(int(r.integers(3, 7))):                                   # rising process lines
        q = x + .055 * k; rad = r.choice([.0095, .0127, .019])
        if zc > 5.2:                                                         # under the crane: back over the tool first
            b.tube([[q, y, h], [q, y, h + 1.30 + .05 * k], [q, 3.95 + .05 * k, h + 1.30 + .05 * k], [q, 3.95 + .05 * k, 5.2]], rad, L["steel"], 10, fillet=.09); collar(b, q, 3.95 + .05 * k, 5.2, rad, "steel", .016)
        else:
            b.cyls([[q, y, h]], [[q, y, zc]], rad, L["steel"], 10); collar(b, q, y, zc, rad, "steel", .016)
        if r.random() < .7:
            z = h + r.uniform(.35, .8); b.cyls([[q, y, z]], [[q, y, z + .05]], .020, L["steel"], 12); b.boxes([[q, y - .035, z + .025]], [[.012, .05, .012]], L[("greenp", "redbtn", "amber", "bluebtn")[r.integers(4)]], .003)
        if r.random() < .3:                                                  # pressure gauge
            z = h + 1.25; b.cyls([[q, y - .05, z]], [[q, y - .02, z]], .028, L["steel"], 20); b.cyls([[q, y - .052, z]], [[q, y - .049, z]], .024, L["white3"], 20)
    b.box(x - .06, x + .055 * 6 + .02, y + .02, y + .04, h + 1.05, h + 1.09, L["zinc"], .002)


def ids(b, w, h, info, x=None, z=None):
    plate(b, x if x is not None else w * .5, z if z is not None else h - .12)


# ---------------------------------------------------------------------------------------------- inside windows
def in_robot(b, w, d, h):
    """Transfer robot in a mini-environment."""
    L = LIB
    b.cyls([[w * .5, d * .55, 0]], [[w * .5, d * .55, h * .42]], .075, L["white3"], 24); b.cyls([[w * .5, d * .55, h * .42]], [[w * .5, d * .55, h * .48]], .085, L["alu"], 24)
    b.boxes([[w * .5 + .10, d * .55, h * .52]], [[.30, .07, .035]], L["alu"], .01, rotz=.5); b.boxes([[w * .5 + .10, d * .45, h * .58]], [[.34, .05, .012]], L["white3"], .004, rotz=-.6)
    b.cyls([[w * .5 + .26, d * .36, h * .60]], [[w * .5 + .26, d * .36, h * .601]], .15, L["wafer"], 48)
    for k in range(3):
        b.cyls([[w * (.12 + .02 * k), d - .03, 0]], [[w * (.12 + .02 * k), d - .03, h]], .008, L["hose"], 8)


def in_foups(b, w, d, h):
    """Dark shelves with parked carriers (simple blocks with a brown stripe)."""
    L = LIB; n = max(1, int(w / .5)); m = max(1, int(h / .46))
    for j in range(m):
        z = .02 + j * .45
        b.box(0, w, .06, d, z, z + .02, L["zinc"], .002)
        for i in range(n):
            if (i * 7 + j * 5) % 6 == 0:
                continue
            x = (i + .5) * w / n; b.box(x - .20, x + .20, .12, .46, z + .03, z + .34, L["foup"], .03); b.box(x - .062, x + .062, .117, .122, z + .06, z + .31, L["copper2"], .003)
            b.box(x - .07, x + .07, .20, .34, z + .34, z + .365, L["foupm"], .004)


def in_wet(b, w, d, h):
    """Baths under a row of nozzles, robot rail on top."""
    L = LIB; n = max(2, int(w / .45))
    b.box(0, w, .10, d, .02, .16, L["white3"], .01)
    for i in range(n):
        x = (i + .5) * w / n; b.box(x - .17, x + .17, .16, d - .08, .15, .24, L["white3"], .012); b.box(x - .15, x + .15, .18, d - .10, .232, .243, L["teal"] if i % 2 else L["clear"], .002)
        b.tube([[x - .1, d - .06, .16], [x - .1, d - .06, .42], [x - .1, d * .5, .42]], .010, L["frost"], 8, fillet=.03)
    b.box(0, w, d - .10, d - .05, h - .16, h - .11, L["alu"], .003); b.box(w * .55, w * .55 + .14, d - .30, d - .06, h - .30, h - .10, L["white3"], .01); b.box(w * .55 + .02, w * .55 + .12, d - .28, d - .20, .30, h - .28, L["alu"], .004)


def in_cmp(b, w, d, h):
    """Polishing platen with a head and slurry arm."""
    L = LIB; c = (w * .5, d * .52)
    b.cyls([[*c, 0]], [[*c, h * .20]], min(w, d) * .44, L["lgrey"], 48); b.cyls([[*c, h * .20]], [[*c, h * .23]], min(w, d) * .43, L["teal"], 48)
    b.cyls([[c[0] + .08, c[1] - .05, h * .23]], [[c[0] + .08, c[1] - .05, h * .38]], .13, L["white3"], 36); b.cyls([[c[0] + .08, c[1] - .05, h * .38]], [[c[0] + .08, c[1] - .05, h]], .045, L["steel"], 20)
    b.boxes([[c[0] - .16, c[1] - .02, h * .34]], [[.42, .045, .03]], L["steel"], .006, rotz=.6)


# ---------------------------------------------------------------------------------------------------- the tools
def _ports(b, xs, full, mat="white", y=0.0, seed=0, opt=2.35):
    f = []
    for i, x in enumerate(xs):
        port(b, x, i, full[i % len(full)], seed, mat, y)
        if full[i % len(full)]:
            f.append((x, y + YF, .900))
        optical(b, x, opt, post=i == len(xs) - 1)
    return f


def etch(v=0):
    """Dry-etch cluster: low equipment front end with blue posts, robot behind smoky windows, chambers on a transfer module."""
    b = B(); L = LIB; w, h, d = 2.30, 2.30, .95; fr = [(1, 0, 1), (1, 1, 1), (0, 1, 1)][v % 3]
    frame(b, w, d, h); sides(b, w, d, h, "white"); top(b, w, d, h)
    for x in (.03, w - .03):
        b.box(x - .03, x + .03, -.018, .02, .06, h + .01, L["blue"], .006)
    X = [.36, .865, 1.370]; f = _ports(b, X, fr, "white", 0, v, h)
    pan(b, .06, .124, .10, 1.50, "white"); pan(b, 1.606, w - .06, .10, .86, "white2"); vent(b, 1.92, .30, .42, .20)
    pan(b, 1.606, w - .06, .86, 1.50, "white"); emo(b, 2.15, 1.40); monitor(b, 1.90, 1.36, 0 + v * 3, 0, .22)
    b.box(.06, w - .06, -.004, .02, 1.500, 1.560, L["blue"], .003)
    for i in range(3):
        x0 = .06 + i * .727; pan(b, x0, x0 + .727, 1.56, 1.64, "white"); pan(b, x0, x0 + .727, 2.14, h, "white"); pan(b, x0, x0 + .05, 1.64, 2.14, "white"); pan(b, x0 + .677, x0 + .727, 1.64, 2.14, "white")
        window(b, x0 + .05, x0 + .677, 1.64, 2.14, 0, "smoke", .55, in_robot if i == 1 else None, "led_w" if i == 1 else None)
    plate(b, 1.15, 2.22); b.lab("warn_pinch", .35, 2.215, .075, 0); b.lab("danger_hv", 1.95, 2.215, .075, 0); b.lab("note_pm", 2.16, 1.10, .20, 0)
    for x in (.42, 1.15, 1.88):
        ffu(b, x, .48, h)
    tower(b, .16, .10, h, 2 if v != 1 else 1)
    # cluster behind
    a = np.radians(np.arange(8) * 45 + 22.5); c = np.array([1.15, 1.95])
    b.body(np.c_[c[0] + .78 * np.cos(a), c[1] + .78 * np.sin(a)], [(.72, 0), (1.24, 0), (1.26, .01)], L["steel"]); b.cyls([[*c, 1.26]], [[*c, 1.30]], .55, L["alu"], 48); b.bolts([[c[0] + .60 * math.cos(q), c[1] + .60 * math.sin(q), 1.258] for q in np.linspace(0, 6.28, 24, endpoint=False)], .012, .012, L["zinc"], (0, 0, 1))
    b.cyls([[*c, 1.30]], [[*c, 1.42]], .16, L["black"], 32)
    r = np.random.default_rng(v)
    for i, (cx, cy) in enumerate(((.30, 1.72), (2.00, 1.72), (.34, 2.62), (1.96, 2.62), (1.15, 2.95))):
        m = ("lgrey", "white2", "grey")[i % 3]
        b.box(cx - .34, cx + .34, cy - .36, cy + .36, .10, 1.32, L[m], .008); b.cyls([[cx, cy, 1.32]], [[cx, cy, 1.52]], .29, L["alu"], 40); b.lathe([[.29, 1.52], [.285, 1.60], [.22, 1.70], [.10, 1.745], [0, 1.75]], L["steel"], 40, (cx, cy, 0))
        b.box(cx - .20, cx + .16, cy - .16, cy + .18, 1.70, 2.02, L["foupm" if i % 2 else "lgrey"], .006); vent(b, cx - .02, 1.88, .26, .12, cy - .16)
        b.boxes([[cx + .10, cy - .162, 1.98]], [[.012, .003, .008]], L["led_g"], 0); b.tube([[cx + .16, cy, 1.86], [cx + .32, cy, 1.86], [cx + .32, cy + .2, 1.40], [cx + .32, cy + .34, 1.0]], .022, L["hose"], 10, fillet=.09)
        b.tube([[cx - .26, cy + .2, 1.5], [cx - .30, cy + .24, 2.2], [cx - .30, cy + .24, 2.45], [w / 2, cy + .3, 2.45]], .011, L["steel"], 8, fillet=.08)
    b.box(.2, w - .2, 2.18, 2.40, 2.40, 2.46, L["zinc"], .003)
    for k in range(5):
        b.cyls([[.2, 2.21 + .038 * k, 2.475]], [[w - .2, 2.21 + .038 * k, 2.475]], .012, L[("rubber", "hose", "blue", "lgrey", "rubber")[k]], 8)
    duct(b, 1.15, 3.1, 1.32, 5.2, .10); duct(b, .34, 2.86, 1.32, 5.2, .07, "steel")
    return b, dict(w=w, d=3.35, h=h, foups=f, name="ETX")


def cvd(v=0):
    """Deposition cluster: tall gloss upper panels, navy header, flush screen."""
    b = B(); L = LIB; w, h, d = 2.62, 2.86, 1.15; fr = [(1, 1, 0, 1), (0, 1, 1, 1), (1, 1, 1, 0)][v % 3]
    frame(b, w, d, h); sides(b, w, d, h, "white3"); top(b, w, d, h, "white3")
    X = [.30, .805, 1.310, 1.815]; f = _ports(b, X, fr, "white3", 0, v + 1, h)
    pan(b, 0, .064, .10, 1.50, "white3"); pan(b, 2.051, w, .10, .72, "white3"); vent(b, 2.33, .28, .40, .22); pan(b, 2.051, w, .72, 1.50, "white3")
    screen(b, 2.33, 1.27, .36, 1 + v * 4); emo(b, 2.52, .98); b.lab("note_spc", 2.24, .90, .16, 0); latch(b, 2.10, .5)
    b.box(0, w, -.006, .02, 1.500, 1.575, L["navy"], .003); plate(b, .40, 1.5375, .22, -.006)
    for i in range(3):
        x0 = w * i / 3; pan(b, x0, x0 + w / 3, 1.575, 2.60, "gloss", 0, .022, .003, .006); screws(b, x0, x0 + w / 3, 1.575, 2.60)
    b.box(0, w, -.004, .02, 2.60, 2.64, L["navy"], .003)
    for i in range(6):
        pan(b, w * i / 6, w * (i + 1) / 6, 2.64, h, "white3"); vent(b, w * (i + .5) / 6, 2.75, .30, .10)
    b.lab("caut_hot", .22, 2.48, .08, 0); b.lab("danger_hv", 2.42, 2.48, .08, 0); b.lab("warn_laser", 1.32, 2.50, .07, 0)
    tower(b, w - .10, .08, h, 2, 5); roof(b, w, 1.15, h, 20 + v, .62, 0)
    for i, cx in enumerate((.65, 1.97)):
        rear(b, cx - .55, cx + .55, 1.20, 3.10, 2.10, "white2", 2); b.cyls([[cx, 1.80, 2.10], [cx, 2.62, 2.10]], [[cx, 1.80, 2.34], [cx, 2.62, 2.34]], .30, L["alu"], 36)
        for yy in (1.80, 2.62):
            b.box(cx - .22, cx + .22, yy - .20, yy + .20, 2.34, 2.62, L["foupm"], .008); b.tube([[cx + .2, yy, 2.5], [cx + .45, yy, 2.5], [cx + .45, yy + .1, 2.1]], .024, L["hose"], 10, fillet=.1)
    roof(b, w, 3.0, 2.10, 40 + v, 1.35, 1)
    return b, dict(w=w, d=3.15, h=h, foups=f, name="CVD")


def wet(v=0):
    """Wet bench: stainless skirt, long windows with baths behind them, fat exhaust ducts."""
    b = B(); L = LIB; w, h, d = 3.42, 2.52, 1.55; fr = [(1, 1), (0, 1)][v % 2]
    frame(b, w, d, h); sides(b, w, d, h, "white"); top(b, w, d, h, "white", 4)
    X = [.30, .805]; f = _ports(b, X, fr, "white", 0, v + 2, h)
    pan(b, 0, .064, .10, 1.50, "white"); pan(b, 0, 1.041, 1.50, h, "white"); screen(b, .52, 1.80, .34, 5 + v); plate(b, .52, 2.36); emo(b, .92, 1.62)
    x0 = 1.041; n = 4; dw = (w - x0) / n
    for i in range(n):
        a, c = x0 + i * dw, x0 + (i + 1) * dw
        door(b, a, c, .10, .92, "steelx", 0, 1 if i % 2 else -1, 1, .72, .016)
        for p, q in ((a, a + .035), (c - .035, c)):
            pan(b, p, q, .92, 2.02, "steel")
        pan(b, a, c, .92, .98, "steelx"); pan(b, a, c, 1.96, 2.02, "steelx")
        window(b, a + .035, c - .035, .98, 1.96, 0, "glass" if v % 2 == 0 else "amberw", .85, in_wet, "strip", "foupm", "white3")
        pan(b, a, c, 2.02, h, "white"); vent(b, (a + c) / 2, 2.38, .34, .08); b.lab(("caut_chem", "danger_hv", "caut_chem", "caut_hot")[i], a + .17, 2.14, .085, 0)
        latch(b, c - .06, 1.45, 0, 1) if i % 2 else latch(b, a + .06, 1.45, 0, 1)
    for i, x in enumerate((1.45, 2.25, 3.02)):
        duct(b, x, 1.05, h, 5.2, .15 if i != 1 else .11, "white2" if i != 1 else "zinc")
    b.lab("pipe_ac", 1.45, 3.1, .07, 1.05 - .15)
    tower(b, .12, .10, h, 2); roof(b, w, d, h, 60 + v, .50, 0)
    rear(b, .1, w - .1, d, d + 1.1, 2.0, "white2"); roof(b, w, d + 1.0, 2.0, 61 + v, d + .15, 1)
    return b, dict(w=w, d=d + 1.1, h=h, foups=f, name="WET")


def furnace(v=0):
    """Two vertical furnaces: very tall, navy stripe, carrier carousel behind glass."""
    b = B(); L = LIB; w, h, d = 2.20, 3.42, 2.9; f = []
    frame(b, w, d, h); sides(b, w, d, h, "white2", n=3); top(b, w, d, h, "white2")
    for k in range(2):
        with b.at(k * 1.10):
            f += [(x + k * 1.10, y, z) for x, y, z in _ports(b, [.295, .800], [(1, 1), (1, 0), (0, 1)][(k + v) % 3], "white2", 0, v + k, h)]
            pan(b, 0, .059, .10, 1.50, "white2"); pan(b, 1.036, 1.10, .10, 1.50, "white2")
            pan(b, 0, .12, 1.50, 2.62, "white2"); pan(b, .98, 1.10, 1.50, 2.62, "white2"); pan(b, .12, .98, 1.50, 1.62, "white2"); pan(b, .12, .98, 2.54, 2.62, "white2")
            window(b, .12, .98, 1.62, 2.54, 0, "smoke", .62, in_foups, "led_w", wall="dark")
            pan(b, 0, .30, 2.62, h, "navy"); pan(b, .30, 1.10, 2.62, h, "white2"); plate(b, .70, 3.26, .30)
            screen(b, .72, 2.96, .22, 5 + v + k); b.lab("caut_hot", .42, 2.74, .07, 0); b.lab("danger_hv", .62, 2.74, .07, 0)
            emo(b, 1.04, 1.58); tower(b, .15, .10, h, 2 if k else (1 if v == 1 else 2), 4)
            b.cyls([[.55, 1.6, h]], [[.55, 1.6, h + .35]], .34, L["steel"], 40); b.tube([[.55, 1.6, h + .30], [.55, 1.6, h + .62], [.55, 2.3, h + .62], [.55, 2.3, 5.2]], .10, L["zinc"], 28, fillet=.16); collar(b, .55, 2.3, 5.2, .10)
            for q in range(4):
                b.tube([[.25 + .06 * q, 2.4, h], [.25 + .06 * q, 2.4, h + .3 + .05 * q], [.25 + .06 * q, 1.7, h + .3 + .05 * q], [.40 + .03 * q, 1.62, h + .2]], .017, L["rubber"], 8, fillet=.09)
    roof(b, w, 2.6, h, 80 + v, .70, 0)
    return b, dict(w=w, d=d, h=h, foups=f, name="FUR")


def cmp_(v=0):
    """Polisher: big bright windows with platens and heads."""
    b = B(); L = LIB; w, h, d = 3.32, 2.34, 1.9; fr = [(1, 0, 1), (1, 1, 1)][v % 2]
    frame(b, w, d, h); sides(b, w, d, h, "white3"); top(b, w, d, h, "white3")
    f = _ports(b, [.30, .805, 1.310], fr, "white3", 0, v + 3, h)
    pan(b, 0, .064, .10, 1.50, "white3"); pan(b, 0, 1.546, 1.50, h, "white3"); b.box(0, 1.546, -.004, .02, 1.50, 1.54, L["teal"], .002); screen(b, .32, 1.92, .32, 2 + v * 3); plate(b, .95, 2.20); b.lab("note_own", .82, 1.84, .24, 0); b.lab("note_pm", 1.06, 1.84, .24, 0); emo(b, 1.38, 1.72)
    x0 = 1.546; dw = (w - x0) / 2
    for i in range(2):
        a, c = x0 + i * dw, x0 + (i + 1) * dw
        door(b, a, c, .10, .96, "white3", 0, 1 if i else -1, 0, .60); vent(b, (a + c) / 2, .28, .46, .16)
        pan(b, a, a + .05, .96, 2.02, "white3"); pan(b, c - .05, c, .96, 2.02, "white3"); pan(b, a, c, 2.02, h, "teal" if v % 2 == 0 else "white3")
        window(b, a + .05, c - .05, .96, 2.02, 0, "glass", 1.05, in_cmp, "strip", "black", "white3")
    monitor(b, 2.38, 1.42, 6 + v, -.0, .20, .34); b.lab("caut_chem", 2.0, 2.18, .09, 0); b.lab("warn_pinch", 2.92, 2.18, .09, 0)
    tower(b, .12, .10, h, 1 if v == 1 else 2); roof(b, w, d, h, 100 + v, .7, 1)
    b.box(.2, 2.2, d, d + .9, .1, 1.8, L["lgrey"], .01)
    return b, dict(w=w, d=d + .9, h=h, foups=f, name="CMP")


def metro(v=0):
    """Metrology: small, on feet, pale blue doors, operator monitor."""
    b = B(); L = LIB; w, h, d = 1.66, 2.02, 1.7; fr = [(1, 1), (0, 1), (1, 0)][v % 3]
    b.box(.01, w - .01, .014, d, .14, h - .01, L["dark"], .003)
    for x in (.12, w - .12):
        for y in (.15, d - .15):
            b.cyls([[x, y, 0]], [[x, y, .03]], .05, L["zinc"], 20); b.cyls([[x, y, .03]], [[x, y, .14]], .022, L["steel"], 12)
    sides(b, w, d, h, "white", .14); top(b, w, d, h, "white", 2)
    f = _ports(b, [.300, .805], fr, "white", 0, v + 4, h)
    pan(b, 0, .064, .14, 1.50, "white"); door(b, 1.041, w, .14, 1.02, "pblue", 0, 1, 0, .7); pan(b, 1.041, w, 1.02, 1.50, "white")
    pan(b, 0, .83, 1.50, h, "pblue"); pan(b, .83, w, 1.50, h, "white"); plate(b, .42, 1.88); b.lab("warn_laser", .22, 1.62, .08, 0); b.lab("note_spc", .60, 1.68, .18, 0)
    monitor(b, 1.36, 1.44, 3 + v * 2, 0, .26, .36); emo(b, 1.56, 1.80); screen(b, 1.16, 1.76, .20, 2 + v)
    tower(b, .10, .10, h, 2 if v != 2 else 1, 3); ffu(b, .50, .62, h, .60, .60, .24); ffu(b, 1.15, .62, h, .60, .60, .24); roof(b, w, d, h, 120 + v, 1.05, 0)
    return b, dict(w=w, d=d, h=h, foups=f, name="MET")


def implant(v=0):
    """Ion implanter: heavy warm-grey slabs, hazard stripe, few openings."""
    b = B(); L = LIB; w, h, d = 3.30, 2.72, 3.3; fr = [(1, 1, 0), (0, 1, 1)][v % 2]
    frame(b, w, d, h); sides(b, w, d, h, "beige", n=3); top(b, w, d, h, "beige")
    f = _ports(b, [.30, .805, 1.310], fr, "white2", 0, v + 5, h)
    pan(b, 0, .064, .10, 1.50, "beige"); pan(b, 0, 1.546, 1.50, 2.30, "beige"); pan(b, 0, w, 2.30, h, "white2")
    e = [1.546, 2.42, w]
    for i, (a, c) in enumerate(zip(e, e[1:])):
        door(b, a, c, .10, 2.30, "beige", 0, 1 if i else -1, 1, 1.15); vent(b, (a + c) / 2, .32, .50, .26); vent(b, (a + c) / 2, 2.12, .50, .16)
    n = 22
    for k in range(n):                                              # hazard stripe
        xa = 1.56 + (w - 1.58) * k / n; s = (w - 1.58) / n
        b.quads([[[xa, -.0012, 1.62], [xa + s, -.0012, 1.62], [xa + s + .04, -.0012, 1.68], [xa + .04, -.0012, 1.68]]], L["yellow"] if k % 2 else L["tape"])
    b.lab("danger_hv", 2.0, 1.86, .14, 0); b.lab("warn_laser", 2.86, 1.86, .14, 0); screen(b, .46, 1.92, .36, 1 + v * 4); plate(b, 1.10, 2.10); emo(b, 1.42, 1.74); emo(b, 3.22, 1.50); b.lab("note_loto", 1.02, 1.76, .24, 0)
    tower(b, w - .12, .12, h, 2); roof(b, w, d, h, 140 + v, .8, 2)
    return b, dict(w=w, d=d, h=h, foups=f, name="IMP")


def track(v=0, hero=None):
    """Coater / developer: five ports, a wall of small service doors, long smoky band."""
    b = B(); L = LIB; w, h, d = 3.42, 2.74, 1.25; fr = hero if hero is not None else [(1, 1, 0, 1, 1), (1, 0, 1, 1, 1)][v % 2]
    frame(b, w, d, h); sides(b, w, d, h, "white3"); top(b, w, d, h, "white3", 4)
    x0 = w / 2 - 2 * LP; X = [x0 + LP * i for i in range(5)]; f = _ports(b, X, fr, "white3", 0, v + 6, h)
    a0, a1 = X[0] - .236, X[-1] + .236
    for a, c in ((0, a0), (a1, w)):
        door(b, a, c, .10, 1.50, "white3", 0, 1 if a else -1, 0, .95)
    screen(b, (a1 + w) / 2, 1.27, .28, 4 + v); emo(b, a0 / 2, 1.32 if hero is None else 1.06); b.lab("note_pm", a0 / 2, 1.10 if hero is None else .80, .20, 0)
    if hero is not None:
        screen(b, a0 / 2, 1.30, .26, 2, -.002, .014)
    n = 6; dw = w / n
    for i in range(n):
        a, c = i * dw, (i + 1) * dw
        pan(b, a, c, 1.50, 1.60, "white3"); pan(b, a, a + .03, 1.60, 1.98, "white3"); pan(b, c - .03, c, 1.60, 1.98, "white3")
        window(b, a + .03, c - .03, 1.60, 1.98, 0, "smoke" if hero is None else "glass", .5, in_robot if i in (1, 3, 4) else None, ("led_a" if i % 2 else None) if hero is None else "strip", wall="grey" if hero is None else "white3")
        door(b, a, c, 1.98, 2.46, "white3", 0, 1 if i % 2 else -1, 2); m = (a + c) / 2
        b.box(m - .062, m + .062, -.0014, .004, 1.996, 2.026, L["satin"], .001); b.box(m - .054, m + .054, -.0018, .002, 2.002, 2.020, L["void"], 0)          # pull along the lower edge
        plate(b, m - .13, 2.418, .13, -.0004); b.lab(("warn_pinch", "caut_hot", "caut_chem")[i % 3], m + .15, 2.395, .062, 0)
        if i % 2:
            vent(b, m, 2.13, .26, .050, 0, rows=3)
        else:
            b.lab("note_own" if i % 4 else "note_loto", m + .13, 2.20, .115, 0)
    b.box(0, w, -.005, .02, 2.46, h, L["navy"], .003); b.lab("trk_id", .42, 2.60, .17, -.005) if hero is not None else plate(b, .45, 2.60, .34, -.005)
    b.lab("warn_pinch", w - .5, 2.60, .10, -.005); b.lab("caut_chem", w - .85, 2.60, .10, -.005)
    for x in (.30, .98, 1.70, 2.40, 3.10):
        ffu(b, x, .55, h, .60, .66, .24)
    tower(b, .10, .06, h, 2, 5); tower(b, w - .10, .06, h, 3 if v else 2, 4)
    rear(b, 0, w, d, d + 2.0, 2.35, "white3", 4); roof(b, w, d + 1.9, 2.35, 160 + v, d + .3, 1)
    return b, dict(w=w, d=d + 2.0, h=h, foups=f, name="TRK")


def stocker(v=0):
    """Carrier stocker: tall flush wall, glass slot with racks, two manual ports."""
    b = B(); L = LIB; w, h, d = 2.90, 4.20, 1.9
    frame(b, w, d, h); sides(b, w, d, h, "white2", n=2); top(b, w, d, h, "white2")
    zs = [.10, .86, 1.52, 2.42, 3.32, h]
    f = []
    for i in range(3):
        a, c = i * w / 3, (i + 1) * w / 3
        for k in range(5):
            if i == 1 and k == 1:
                pan(b, a, a + .12, zs[k], zs[k + 1], "white2"); pan(b, c - .12, c, zs[k], zs[k + 1], "white2")
                b.box(a + .12, c - .12, 0, .6, zs[k], zs[k] + .04, L["steel"], .003); b.box(a + .12, c - .12, .60, .62, zs[k], zs[k + 1], L["dark"], .003); f.append(((a + c) / 2, .22, zs[k] + .04))
                b.box(a + .12, c - .12, -.10, .0, zs[k] - .03, zs[k] + .036, L["lgrey"], .006); continue
            if i != 1 and k in (2, 3):
                pan(b, a, a + .10, zs[k], zs[k + 1], "white2"); pan(b, c - .10, c, zs[k], zs[k + 1], "white2"); pan(b, a + .10, c - .10, zs[k], zs[k] + .06, "white2"); pan(b, a + .10, c - .10, zs[k + 1] - .06, zs[k + 1], "white2")
                window(b, a + .10, c - .10, zs[k] + .06, zs[k + 1] - .06, 0, "smoke", .8, in_foups, None, wall="dark"); continue
            pan(b, a, c, zs[k], zs[k + 1], "gloss" if (k == 4 and v == 0) else "white2"); screws(b, a, c, zs[k], zs[k + 1])
    b.lab("stk", w / 2, 2.98, .20, 0); screen(b, w / 2, 1.95, .34, 6 + v); emo(b, w / 2 + .34, 1.80); b.lab("warn_hoist", w / 2, 2.62, .11, 0); vent(b, .48, .36, .5, .2); vent(b, 2.42, .36, .5, .2)
    tower(b, w / 2 + .40, .06, h, 2, 4)
    return b, dict(w=w, d=d, h=h, foups=f, name="INS")


def gas(v=0):
    """Dark red (or light grey) gas cabinets with round windows and a stainless manifold on top."""
    b = B(); L = LIB; w, h, d = 1.30, 2.06, .62; col = ("red", "beige")[v]
    frame(b, w, d, h, .08); sides(b, w, d, h, col, .08, 1); top(b, w, d, h, col, 2)
    for i in range(2):
        a, c = i * w / 2, (i + 1) * w / 2
        door(b, a, c, .08, h - .16, col, 0, 1 if i else -1, 1, 1.1); pan(b, a, c, h - .16, h, col)
        x = (a + c) / 2; b.box(x - .13, x + .13, -.006, .004, 1.38, 1.72, L["black"], .01); b.quads([[[x - .11, -.0066, 1.40], [x + .11, -.0066, 1.40], [x + .11, -.0066, 1.70], [x - .11, -.0066, 1.70]]], L["glass2"])
        b.lab("danger_hv" if i else "caut_chem", x, 1.24, .09, 0); vent(b, x, .22, .30, .12); b.cyls([[x, -.012, h - .08]], [[x, 0, h - .08]], .035, L["white3"], 24); b.boxes([[x + .008, -.013, h - .072]], [[.028, .002, .003]], L["redbtn"], 0, rot=[[.8, 0, -.6], [0, 1, 0], [.6, 0, .8]])
    duct(b, w / 2, .34, h, 5.2, .09, "zinc")
    for k in range(6):
        x = .14 + .05 * k; b.cyls([[x, .3, h]], [[x, .3, 5.2]], .0095, L["steel"], 10); collar(b, x, .3, 5.2, .0095, "steel", .014); b.cyls([[x, .3, h + .2 + .08 * (k % 3)]], [[x, .3, h + .26 + .08 * (k % 3)]], .019, L["steel"], 12)
    b.lab("pipe_ex", w / 2 + .0, h + .9, .055, .34 - .09); tower(b, w - .08, .08, h, 2, 3)
    return b, dict(w=w, d=d, h=h, foups=[], name="ALD")


def filler(w, v=0):
    """Closing panel between tools with a notice, an extinguisher or a hand station."""
    b = B(); L = LIB; h = 2.30; b.box(.004, w - .004, .10, .16, 0, h, L["dark"], .002)
    pan(b, 0, w, .06, h, "white2", .08)
    if w > .30:
        b.lab(("note_pm", "note_loto", "note_esc", "note_own")[v % 4], w / 2, 1.50, .28, .08)
        if v % 2:
            b.cyls([[w / 2, -.02, .50]], [[w / 2, -.02, .92]], .07, L["redbtn"], 24); b.lathe([[.07, .92], [.05, .96], [.02, .98], [.02, 1.02], [0, 1.02]], L["redbtn"], 24, (w / 2, -.02, 0)); b.boxes([[w / 2, -.02, 1.03]], [[.05, .03, .03]], L["black"], .004); b.lab("fire", w / 2, 1.18, .12, .08)
    return b, dict(w=w, d=.16, h=h, foups=[], name="INS")


TYPES = dict(etch=etch, cvd=cvd, wet=wet, furnace=furnace, cmp=cmp_, metro=metro, implant=implant, track=track, stocker=stocker, gas=gas)
VARIANTS = dict(etch=3, cvd=3, wet=2, furnace=3, cmp=2, metro=3, implant=2, track=2, stocker=2, gas=1)
ROW = dict(etch=0, cvd=1, wet=2, furnace=3, cmp=4, metro=5, implant=6, track=7, stocker=11, gas=9)      # line in the tool-ID atlas


# ---------------------------------------------------------------------------------------------- the EUV scanner
def service_window(b, X, zc, w, h, y):
    """Window into the source: a machined ring with a rubber bead and socket screws, thick laser-safety glass, behind it a ribbed shaft that ends at the port of the
    vessel, where the light is violet. X = its middle, y = the skin. Local: u to the right, v up, d into the machine."""
    L = LIB; n = 12
    ring = lambda out, d: np.c_[(q := rrect(w + 2 * out, h + 2 * out, max(.012, .055 + out), n))[:, 0] + X, np.full(len(q), y + d), q[:, 1] + zc]
    # ring: bead, inner bevel, face, outer bevel, edge; then the reveal behind the glass
    b.loft([ring(.000, .014), ring(.001, .006), ring(.005, .002), ring(.010, .004), ring(.012, .010)], L["rubber"], 50)
    b.loft([ring(.011, .012), ring(.013, -.004), ring(.024, -.0175), ring(.0255, -.0185), ring(.0655, -.0185), ring(.0670, -.0178), ring(.0715, -.0125), ring(.0720, .004)], L["satin"], 24)
    b.loft([ring(.000, .030), ring(.000, .012)], L["black"], 40)
    R0, R1 = ring(.069, .0), rrect(w + 2 * .074, h + 2 * .074, .002, n); b.loft([R0, np.c_[R1[:, 0] + X, np.full(len(R1), y), R1[:, 1] + zc]], L["white3"], 20)      # skin up to the round corners of the ring
    P = rrect(w + 2 * .0455, h + 2 * .0455, .10, 5); seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); s = np.r_[0, np.cumsum(seg)]; m = 26
    q = (np.arange(m) + .5) * s[-1] / m; Q = np.r_[P, P[:1]]; B_ = np.stack([np.interp(q, s, Q[:, k]) for k in (0, 1)], 1)
    c = np.c_[B_[:, 0] + X, np.full(m, y - .0185), B_[:, 1] + zc]
    b.cyls(c - [0, .0006, 0], c + [0, .002, 0], .0125, L["zinc"], 28); b.cyls(c - [0, .0088, 0], c, .0078, L["steel"], 28, r1=.0080); b.cyls(c - [0, .0092, 0], c - [0, .0086, 0], .0044, L["void"], 6)
    # the glass: one clean pane, a printed line along its lower edge
    g = rrect(w + .004, h + .004, .056, n); b.add(np.c_[g[:, 0] + X, np.full(len(g), y + .012), g[:, 1] + zc], np.tile([0, -1.0, 0], (len(g), 1)), np.arange(len(g)), [len(g)], L["laserglass"])
    b.lab("win_od", X - w / 2 + .20, zc - h / 2 + .034, .017, y + .0128)
    # shaft: a square tunnel with ribs; the vessel of the source comes in at an angle and closes its far end
    W, H = w / 2 + .24, h / 2 + .30; K = L["shaft"]; ca, sa = math.cos(math.radians(PL.VES_YAW)), math.sin(math.radians(PL.VES_YAW))
    px, py = X - .42 * ca, y + .012 + .42 * sa                                                              # middle of the flange
    far = lambda x: py + (x - px) * ca / sa                                                                # how deep its face lies at x
    b.box(X - W - .02, X - W, y + .034, far(X - W) + .10, zc - H, zc + H, K, .001); b.box(X + W, X + W + .02, y + .034, far(X + W) + .04, zc - H, zc + H, K, .001)
    b.box(X - W, X + W, y + .034, far(X + W) + .04, zc - H - .02, zc - H, K, .001); b.box(X - W, X + W, y + .034, far(X + W) + .04, zc + H, zc + H + .02, K, .001)
    b.box(X - W, X - w / 2 - .012, y + .030, y + .036, zc - H, zc + H, K, .001); b.box(X + w / 2 + .012, X + W, y + .030, y + .036, zc - H, zc + H, K, .001)
    b.box(X - W, X + W, y + .030, y + .036, zc + h / 2 + .012, zc + H, K, .001); b.box(X - W, X + W, y + .030, y + .036, zc - H, zc - h / 2 - .012, K, .001)
    for k, d in enumerate((.085, .235, .385, .535)):
        t = .050 + .022 * k; q = y + d
        x0 = max(X - W, px + (q + .06 - py) * sa / ca)                                                      # the rib ends where the slanted plate begins
        b.box(X + W - t, X + W, q, q + .028, zc - H, zc + H, L["satin"], .0025)
        if x0 < X - W + .01:
            b.box(X - W, X - W + t, q, q + .028, zc - H, zc + H, L["satin"], .0025)
        for z0, z1 in ((-H, -H + t), (H - t, H)):
            b.box(x0, X + W, q, q + .028, zc + z0, zc + z1, L["satin"], .0025)
        z = np.arange(-H + .10, H - .05, .115)
        b.cyls(np.c_[np.full(len(z), X + W - t / 2), np.full(len(z), q - .006), zc + z], np.c_[np.full(len(z), X + W - t / 2), np.full(len(z), q), zc + z], .0085, L["steel"], 6)
    for k, (z, r, m_) in enumerate(((-H + .115, .017, "steel"), (-H + .165, .011, "steel"), (H - .150, .021, "steel"))):
        x = X + W - .185 - .03 * k
        b.cyls([[x, y + .05, zc + z]], [[x, far(x) + .02, zc + z]], r, L[m_], 20)
        for d in (.16, .31, .46):
            b.cyls([[x, y + d, zc + z]], [[x, y + d + .035, zc + z]], r + .007, L["zinc"], 20)
    r_ = np.random.default_rng(4)
    for k in range(6):                                              # a loom of hoses that hangs in the upper left corner and dives into the plate
        x = X - W + .13 + .021 * k; z = zc + H - .16 - .012 * (k % 2)
        b.tube([[x, y + .05, z + .10], [x, y + .07, z + .02], [x + .04, y + .11, z - .030 - .012 * k], [x + .10, far(x + .10) - .05, z - .05], [x + .12, far(x + .12) + .03, z - .06]], r_.uniform(.0055, .0085), L[("hose", "rubber", "orange", "hose", "lgrey", "rubber")[k]], 10, fillet=.03)
    b.quads([[[X + a, y + .040, zc + h / 2 + .17 + c] for a, c in ((w / 2, -.022), (-w / 2, -.022), (-w / 2, .022), (w / 2, .022))]], L["servlight"])      # service lamp above the window, turned towards the vessel
    # front plate of the vessel with the flange around its open end; what lies behind is built in cleanroom_vessel
    with b.at(px, py, zc, R=[[sa, 0, ca], [ca, 0, -sa], [0, 1, 0]]):      # local x to the right, y up, z back towards the lens
        x0, x1 = (X - W - .02 - px) / sa, (X + W + .02 - px) / sa; q = rrect(x1 - x0, 2 * H + .04, .002, 32); c = rrect(.912, .912, .4559, 32)
        b.loft([np.c_[q[:, 0] + (x0 + x1) / 2, q[:, 1], np.full(len(q), -.0)], np.c_[c, np.full(len(c), .0)]], K, 20)
        b.lathe([[.455, .0], [.455, .036], [.449, .042], [.352, .042], [.346, .036], [.346, .020], [.300, .020], [.296, .024], [.276, .024], [.268, .016], [.268, -.034]], L["satin"], 160)
        a = np.arange(24) * math.pi / 12 + .13; c = np.c_[np.cos(a) * .400, np.sin(a) * .400, np.full(24, .042)]
        b.cyls(c, c + [0, 0, .016], .0150, L["steel"], 6); b.cyls(c, c + [0, 0, .003], .0215, L["zinc"], 24); b.cyls(c + [0, 0, .015], c + [0, 0, .024], .0085, L["steel"], 16)
        for x, z in ((.60, .33), (.62, -.36), (-.46, .43)):               # sight pipes and a gauge on the plate
            b.cyls([[x, z, 0]], [[x, z, .07]], .034, L["satin"], 32); b.cyls([[x, z, .055]], [[x, z, .068]], .048, L["satin"], 32)


def scanner(length=12.4, h=3.28, win=(.68, 1.42, .94, .46), zc=7.2):
    """Long flank of the exposure tool. Positions s are measured from the end beside the track (x = length - s). First comes the service window into the source."""
    b = B(); L = LIB; y = .06; X = lambda s: length - s
    ws, wz, ww, wh = win; e = [0.0, 1.36, 2.26, 3.16, 4.36, 5.26, 6.16, 7.36, 8.26, 9.16, 10.2, 11.2, length]
    # carcass, open behind the window
    b.box(.01, X(2.75), y + .03, 3.6, .10, h - .01, L["void"], .002); b.box(X(2.75), X(e[1]) - .01, y + .03, .45, .10, h - .01, L["void"], .002); b.box(.02, X(0) - .02, y + .06, 3.5, 0, .11, L["void"], .002)      # room for the vessel
    b.box(X(e[1]) - .01, X(0) - .01, y + .03, .85, .10, .84, L["void"], .002); b.box(X(e[1]) - .01, X(0) - .01, y + .03, .90, 2.02, h - .01, L["void"], .002)
    b.box(X(.03), X(0) - .012, y + .03, 1.7, .12, h - .02, L["void"], .002); b.box(X(e[1]) - .01, X(e[1]) + .010, y + .03, .50, .12, h - .02, L["void"], .002)
    for k in range(4):
        b.box(0, .012, y + .03 + k * .88, y + .026 + (k + 1) * .88, .12, h, L["white3"], .003)
    with b.at(length, y, 0, r=90):                                   # the end above the roof of the track: flaps, louvres, a cable duct, a junction box, pipes
        for k in range(4):
            a, c = .03 + k * .88, .026 + (k + 1) * .88; m = "lpanel" if k == 2 else "white3"
            pan(b, a, c, .12, 2.36, "white3", 0, .012); pan(b, a, c, 3.12, h, "white3", 0, .012)
            if k % 2:
                pan(b, a, c, 2.36, 3.12, m, 0, .012); vent(b, (a + c) / 2, 2.84, .50, .24); screws(b, a, c, 2.36, 3.12)
            else:
                door(b, a, c, 2.36, 3.12, m, 0, -1 if k else 1, 2, 2.76, .012)
        b.box(.06, 3.46, -.052, 0, 3.150, 3.215, L["lgrey"], .003); b.boxes([[x, -.026, 3.1825] for x in (.92, 1.80, 2.68)], [[.012, .056, .070]], L["zinc"], .001)
        b.box(.50, .74, -.095, 0, 2.66, 2.96, L["lgrey"], .005); b.lab("danger_hv", .62, 2.77, .10, -.0955); b.boxes([[.66, -.097, 2.92], [.69, -.097, 2.92]], [[.010, .004, .010]], L["led_g"], 0)
        for j, m in enumerate(("lgrey", "hose", "orange")):
            b.tube([[.56 + .055 * j, -.045, 2.96], [.56 + .055 * j, -.045, 3.05 + .02 * j], [.60 + .055 * j, -.028, 3.15]], .011, L[m], 8, fillet=.03)
        for j, (r, m) in enumerate(((.021, "steel"), (.014, "steel"), (.017, "greenp"))):
            b.cyls([[2.36 + .075 * j, -.048, 2.30]], [[2.36 + .075 * j, -.048, 3.30]], r, L[m], 14); b.boxes([[2.36 + .075 * j, -.024, z] for z in (2.52, 3.02)], [[.050, .050, .018]], L["zinc"], .001)
        b.lab("caut_hot", 1.35, 3.04, .085, 0); b.lab("scn_a", .16, 3.02, .055, 0)
    tone = ("white3", "white3", "white3", "lpanel", "white3", "white3", "lpanel", "white3", "white3", "white3", "lpanel", "white3")
    for i, (sa, sc) in enumerate(zip(e, e[1:])):
        a, c = X(sc), X(sa); glass = i in (3, 4, 7, 8); m = tone[i]
        if i == 0:                                                   # the module with the window: skin in four strips around the ring
            o = .070; x0, x1, z0, z1 = X(ws) - ww / 2 - o, X(ws) + ww / 2 + o, wz - wh / 2 - o, wz + wh / 2 + o
            pan(b, a, c, .12, .86, m, y, .024, .0030, .004); pan(b, a, c, 1.98, 2.12, "navy", y, .024, .0030, .004)
            b.boxes([[(a + c) / 2, y + .012, (.86 + z0) / 2], [(a + c) / 2, y + .012, (1.98 + z1) / 2]], [[c - a - .006, .024, z0 - .86 - .003], [c - a - .006, .024, 1.98 - z1 - .003]], L[m], .0035)
            b.boxes([[(a + x0) / 2 + .0015, y + .012, wz], [(c + x1) / 2 - .0015, y + .012, wz]], [[x0 - a - .003, .024, z1 - z0], [c - x1 - .003, .024, z1 - z0]], L[m], .0005)
        elif glass:                                                  # dark glass strip
            pan(b, a, c, .12, 1.42, m, y, .024, .0030, .004); pan(b, a, c, 1.80, 2.12, m, y, .024, .0030, .004)
            p, q = (.012 if i in (4, 8) else 0), (.012 if i in (3, 7) else 0)
            b.box(a + p, c - q, y + .004, y + .012, 1.425, 1.795, L["black"], .001)
            b.quads([[[a + p + .002, y + .0032, 1.428], [c - q - .002, y + .0032, 1.428], [c - q - .002, y + .0032, 1.792], [a + p + .002, y + .0032, 1.792]]], L["glass2"])
        else:
            pan(b, a, c, .12, 2.12, m, y, .024, .0030, .004)
        pan(b, a, c, 2.17, h, m, y, .024, .0030, .004)
        for z in ((.34, .70, .95, 1.90) if i == 0 else (.34, 1.30) if glass else (.34, 1.96)):
            for x in (a + .035, c - .035):                           # quarter-turn locks, with a washer where the lens comes close
                if i < 2:
                    b.cyls([[x, y - .0006, z]], [[x, y + .003, z]], .0105, L["satin"], 32)
                b.cyls([[x, y - .0014, z]], [[x, y + .003, z]], .0070, L["zinc"], 24); b.cyls([[x, y - .0018, z]], [[x, y, z]], .0032, L["void"], 6)
        if i in (2, 5, 9):
            latch(b, a + .06, 1.10, y, 0)
    service_window(b, X(ws), wz, ww, wh, y)
    for z in (wz - .17, wz + .17):                                   # hinges on one side of the ring, clamps on the other
        hx = X(ws) - ww / 2 - .092; b.box(hx - .020, hx + .020, y - .016, y, z - .040, z + .040, L["steel"], .003); b.cyls([[hx + .018, y - .019, z - .044]], [[hx + .018, y - .019, z + .044]], .0085, L["steel"], 20)
        cx = X(ws) + ww / 2 + .088; b.cyls([[cx, y - .030, z]], [[cx, y, z]], .0100, L["steel"], 20); b.boxes([[cx - .018, y - .030, z]], [[.070, .014, .024]], L["steel"], .004); b.cyls([[cx, y - .044, z]], [[cx, y - .037, z]], .0165, L["black"], 24)
    for a, c in zip(e, e[1:]):                                       # recessed grips of the lift-off panels
        q = X((a + c) / 2); b.box(q - .058, q + .058, y - .0012, y + .004, 2.265, 2.297, L["satin"], .001); b.box(q - .050, q + .050, y - .0016, y + .002, 2.271, 2.291, L["void"], .0005)
    b.box(X(1.36), X(0), y + .004, y + .016, 2.12, 2.17, L["black"], .001); b.box(0, X(1.36), y + .004, y + .016, 2.12, 2.17, L["black"], .001)
    for k in range(10):                                              # status lamps behind the dark glass: small and coloured
        q = X(2.0 + .9 * k)
        for j, c_ in enumerate(("led_g", "led_g", "led_b") if k % 3 else ("led_g", "led_a", "led_b")):
            b.boxes([[q + .040 * (j - 1), y + .0036, 2.145]], [[.016, .001, .006]], L[c_], 0)
        b.boxes([[q + .16, y + .0036, 2.145]], [[.110, .001, .005]], L["lgrey"], 0)
    b.lab("win_name", X(.42), 2.05, .100, y); b.lab("win_sub", X(1.02), 2.05, .046, y)
    for n, s, z, q in (("warn_laser", .30, 1.035, .100), ("win_note", .80, 1.035, .066), ("scn_id", 5.8, 2.66, .30), ("scn_id", .68, 2.74, .30), ("scn_id", 1.86, 1.78, .125), ("scn_b", 2.17, 2.05, .034), ("scn_c", 3.07, 2.05, .034), ("danger_hv", 1.60, 1.40, .085),
                       ("caut_mag", 2.6, 1.78, .09), ("note_loto", 2.02, 1.32, .24), ("warn_pinch", 4.8, 1.10, .09)):
        b.lab(n, X(s), z, q, y)
    emo(b, X(1.52), 1.10, y); emo(b, X(3.76), 1.10, y)
    for s, w in ((.36, .44), (1.00, .44), (1.80, .50), (4.8, .60), (7.8, .60)):
        vent(b, X(s), .52 if s < 1.3 else .32, w, .20, y)
    b.box(.10, X(.05), y - .034, y - .004, 3.205, 3.245, L["alu"], .003); b.boxes([[.14 + .62 * k, y - .019, 3.225] for k in range(int((length - .2) / .62))], [[.020, .036, .052]], L["zinc"], .002)      # cable duct along the upper edge
    for s in (.10, 1.62, 3.00, 4.62, 6.4, 8.6, 10.6):                  # junction boxes with a drop of conduit
        x = X(s); b.box(x - .050, x + .050, y - .058, y - .001, 3.085, 3.190, L["lgrey"], .005); screws(b, x - .050, x + .050, 3.085, 3.190, y - .058, .011); b.cyls([[x, y - .026, 3.185]], [[x, y - .026, 3.21]], .011, L["zinc"], 14)
        b.boxes([[x + .030, y - .0585, 3.170]], [[.006, .002, .006]], L["led_g"], 0)
    for i, (a, c) in enumerate(zip(e, e[1:])):
        x0, x1 = X(c), X(a)
        b.box(x0 + .012, x1 - .012, y - .0006, y + .004, 2.985, 2.990, L["void"], 0)                          # joint between the lift-off cover and the strip above it
        q = np.linspace(x0 + .05, x1 - .05, 5); b.cyls(np.c_[q, np.full(5, y - .0016), np.full(5, 2.965)], np.c_[q, np.full(5, y + .002), np.full(5, 2.965)], .0058, L["zinc"], 14)
        for z in (2.36, 2.83):                                                                                # hinges of the cover
            b.box(x0 + .016, x0 + .044, y - .009, y + .001, z - .035, z + .035, L["zinc"], .002); b.cyls([[x0 + .014, y - .009, z - .036]], [[x0 + .014, y - .009, z + .036]], .0060, L["steel"], 12)
    q = X(1.86); b.box(q - .27, q + .27, y - .030, y, 2.46, 2.90, L["satin"], .006); screen(b, q, 2.685, .46, 5, y - .030, .018)      # status of the light source, to be read from the walkway
    b.tube([[q + .20, y - .015, 2.88], [q + .20, y - .015, 3.21]], .008, L["zinc"], 12)
    with b.at(X(2.70), y - .05, 2.62):                               # stack light on the wall
        tower(b, 0, 0, 0, 2, 4, pole=.02); b.box(-.02, .02, .0, .05, -.02, .0, L["black"], .003)
    top(b, length, 3.6, h, "white3", 8)
    for k in range(12):
        x = .55 + k * 1.03
        if k % 4 == 3:
            handler(b, x, h, mat=("white2", "lgrey")[k == 7]); b.lathe([[.150, h + .410], [.150, h + .418], [.112, h + .420], [.106, h + .470]], L["zinc"], 40, (x, .9, 0))
            spiral(b, [[x, .9, h + .42], [x, .9, h + 1.00], [x, 3.98, h + 1.00], [x, 3.98, 5.2]], .10, "zinc", .24); collar(b, x, 3.98, 5.2, .10)
        else:
            ffu(b, x, .62, h, .92, .92, .24)
    for x in np.arange(.3, length, 1.2):                              # service railing along the far side
        b.cyls([[x, 1.62, h]], [[x, 1.62, h + .95]], .017, L["alu"], 12)
    for z in (.50, .95):
        b.cyls([[.3, 1.62, h + z]], [[length - .3, 1.62, h + z]], .017, L["alu"], 12)
    roof(b, length, 3.45, h, 9, 1.75, 0, zc=zc)
    return b, dict(w=length, d=3.6, h=h, foups=[], name="SCN")


def bridge_crane(span=(4.98, 10.55), y=(26.2, 39.4), at=.38, z=6.32):
    """White bridge crane under the high ceiling over the scanner. World coordinates."""
    b = B(); L = LIB; W = L["cranew"]; x0, x1 = span; y0, y1 = y; ym = y0 + (y1 - y0) * at
    for x in span:                                                   # runway beams on brackets from the ceiling
        for dz, w, t in ((0, .16, .016), (.27, .16, .016)):
            b.box(x - w / 2, x + w / 2, y0, y1, z + dz - t / 2, z + dz + t / 2, W, .002)
        b.box(x - .006, x + .006, y0, y1, z, z + .27, W, 0); b.box(x - .022, x + .022, y0 + .05, y1 - .05, z + .278, z + .312, L["zinc"], .002)
        q = np.arange(y0 + .5, y1, 2.4)
        for s in (-1, 1):
            b.boxes(np.c_[np.full(len(q), x + s * .115), q, np.full(len(q), z + .58)], [[.05, .05, 1.24]], W, .003)
            b.boxes(np.c_[np.full(len(q), x + s * .115), q, np.full(len(q), 7.193)], [[.135, .150, .014]], L["steel"], .002)          # base plates on the ceiling, two bolts each
            for e in (-.052, .052):
                b.cyls(np.c_[np.full(len(q), x + s * .115), q + e, np.full(len(q), 7.172)], np.c_[np.full(len(q), x + s * .115), q + e, np.full(len(q), 7.186)], .011, L["zinc"], 6)
        b.boxes(np.c_[np.full(len(q), x), q, np.full(len(q), z - .035)], [[.30, .09, .05]], W, .003)
    for x in span:                                                   # end trucks
        b.box(x - .10, x + .10, ym - .85, ym + .85, z + .33, z + .52, W, .006)
        for s in (-1, 1):
            b.cyls([[x - .05, ym + s * .66, z + .39]], [[x + .05, ym + s * .66, z + .39]], .075, L["zinc"], 28); b.box(x - .06, x + .06, ym + s * .85, ym + s * .90, z + .37, z + .47, L["black"], .008)
    for s in (-1, 1):                                                # two box girders with a trolley between them
        b.box(x0, x1, ym + s * .42 - .09, ym + s * .42 + .09, z + .22, z + .54, W, .005); b.box(x0 + .1, x1 - .1, ym + s * .42 - .02, ym + s * .42 + .02, z + .54, z + .565, L["zinc"], .001)
    xt = x0 + (x1 - x0) * .36
    b.box(xt - .42, xt + .42, ym - .52, ym + .52, z + .575, z + .64, W, .005); b.cyls([[xt - .30, ym, z + .78]], [[xt + .30, ym, z + .78]], .13, L["lgrey"], 32); b.box(xt + .20, xt + .52, ym - .16, ym + .16, z + .64, z + .92, L["orange"], .01)
    for dx in (-.05, .05):
        b.cyls([[xt + dx, ym, z - .42]], [[xt + dx, ym, z + .70]], .006, L["steel"], 10)
    b.box(xt - .09, xt + .09, ym - .06, ym + .06, z - .62, z - .40, L["yellow"], .02); b.tube([[xt, ym, z - .62], [xt, ym, z - .72], [xt + .06, ym, z - .80], [xt, ym, z - .87], [xt - .06, ym, z - .82]], .014, L["steel"], 12, fillet=.03)
    b.tube([[x0 + .2, ym + .60, z + .50], [x0 + 1.2, ym + .60, z + .30], [x0 + 2.2, ym + .60, z + .52], [x0 + 3.2, ym + .60, z + .32]], .014, L["rubber"], 8, fillet=.3)
    for s, r in ((-1, 0), (1, 180)):                                 # capacity plate on both girders
        with b.at((x0 + x1) / 2 + .7, ym + s * .512, 0, r=r):
            b.lab("crane", 0, z + .38, .20, 0)
    return b


# ----------------------------------------------------------------------------------------- hanging side racks
def side_rack(n=4):
    """Side-track buffer: trays beside the rail at vehicle height, hung from the ceiling. x along the rail, front (open side) -y, FOUP base z = 3.94."""
    b = B(); L = LIB; w = n * .53; z = 3.925
    for yy in (-.17, .17):
        b.box(0, w, yy - .02, yy + .02, z - .060, z - .015, L["alu"], .003)
    for i in range(n):
        x = (i + .5) * .53
        b.box(x - .215, x + .215, -.185, .185, z - .015, z - .004, L["steelx"], .003)
        for sx in (-1, 1):
            b.box(sx * .205 + x - .014, sx * .205 + x + .014, -.17, .17, z - .004, z + .034, L["white3"], .006); b.box(sx * .205 + x - .013, sx * .205 + x + .013, -.186, -.170, z - .004, z + .030, L["redbtn"], .003)
        for px, py in ((-.115, .080), (.115, .080), (0, -.120)):
            b.lathe([[.009, z - .004], [.009, z + .006], [.004, z + .015], [0, z + .016]], L["chrome"], 12, (x + px, py, 0))
        b.box(x - .06, x + .06, .185, .20, z - .05, z + .0, L["white3"], .002); b.lab(f"code_{i % 4}", x, z - .037, .024, -.1902)
    for x in (.02, w / 2, w - .02):
        b.box(x - .018, x + .018, .205, .241, z - .07, 7.18, L["alu"], .003); b.box(x - .018, x + .018, -.19, .241, z - .090, z - .060, L["alu"], .003)
        b.boxes([[x, .223, 7.185]], [[.10, .10, .012]], L["alu"], .002)
    b.box(0, w, .200, .212, z + .16, z + .19, L["alu"], .002)
    return b, dict(w=w, foups=[((i + .5) * .53, 0, 3.940) for i in range(n)])
