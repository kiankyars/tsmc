"""Shot 3 overhead hoist vehicle. Metres.

Vehicle frame: x across the track (+x = right of travel, the tool side), +y = direction of travel, z = 0 at the underside of the rail.
"""
import math
import numpy as np
from .cleanroom_kit import B, LIB, rrect, inset
from .cleanroom_foup import foup, hand, _round, HAND_TOP, BELTS

Z_FOUP = -0.860                             # FOUP base when carried
W, LN = 0.225, 0.449                        # half width, half length


def _cover_outline(grow=0.0):
    """Front cover seen from above: flat towards the bay, big soft corners outside, front face very slightly crowned."""
    P = [(-W, .250), (W, .250), (W, .449)]
    xs = np.linspace(.150, -.150, 9)
    P += [(x, .449 - .007 * (x / .15) ** 2 + .0035) for x in xs][1:-1]
    P += [(-W, .449)]
    r = [.010, .010, .078] + [0] * 7 + [.078]
    q = _round(P, r, 9)
    return inset(q, -grow) if grow else q


def cover(b):
    """One end cover with everything on it, for the front (+y)."""
    L = LIB; o = _cover_outline()
    g = .0032
    b.body(o, [(-.7435, .002), (-.7420, .0004), (-.7405, 0), (-.500, 0), (-.180, 0), (-.1788, 0), (-.1775, g), (-.1750, g), (-.1737, 0), (-.078, 0), (-.068, .0025), (-.061, .009)], L["cover"], True, True, 34)
    b.body(o, [(-.7435, .012), (-.788, .012)][::-1], L["dark"], False, False)
    b.body(_cover_outline(.0035), [(-.7860, .003), (-.7845, .0005), (-.7820, 0), (-.7490, 0), (-.7465, .0005), (-.7450, .003)], L["rubber"], True, True, 50)
    b.body(o, [(-.880, .022), (-.877, .012), (-.870, .004), (-.861, 0), (-.7890, 0), (-.7875, .002)], L["cover"], True, True, 40)
    with b.at(r=180):                                                       # now the outer face looks toward -y at y = -.449
        y = -.4525
        b.box(-.150, .150, y - .0004, y + .01, -.1500, -.1290, L["dark"], .003)                    # sensor slot
        b.boxes([[-.09, y - .0009, -.1395], [.09, y - .0009, -.1395]], [[.010, .002, .005]], L["led_b"], .0004)
        for x in (-.04, 0, .04):
            b.cyls([[x, y - .0010, -.1395]], [[x, y, -.1395]], .0055, L["glass"], 12)
        b.quads([[[-.105, y - .0006, -.262], [.105, y - .0006, -.262], [.105, y - .0006, -.184], [-.105, y - .0006, -.184]]], L["vid"])
        b.box(-.098, -.012, y - .0035, y + .01, -.486, -.424, L["black"], .003)                    # display
        b.quads([[[-.092, y - .0040, -.481], [-.018, y - .0040, -.481], [-.018, y - .0040, -.430], [-.092, y - .0040, -.430]]], L["disp"])
        b.box(-.080, -.046, y - .0025, y + .01, -.552, -.518, L["dark"], .003)                     # camera
        b.cyls([[-.063, y - .0045, -.535]], [[-.063, y - .002, -.535]], .010, L["black"], 16); b.cyls([[-.063, y - .0050, -.535]], [[-.063, y - .0044, -.535]], .006, L["glass"], 14)
        a = np.radians(np.arange(6) * 60 + 30)
        P = np.r_[[[0, 0]], np.c_[np.cos(a), np.sin(a)]] * .0145 + [.048, -.535]                   # speaker
        b.cyls(np.c_[P[:, 0], np.full(7, y - .0006), P[:, 1]], np.c_[P[:, 0], np.full(7, y + .002), P[:, 1]], .0048, L["void"], 10)
        b.cyls([[.078, y - .004, -.452]], [[.078, y + .004, -.452]], .021, L["yellow"], 28)       # emergency stop
        b.cyls([[.078, y - .014, -.452]], [[.078, y - .003, -.452]], .0095, L["redbtn"], 20)
        b.cyls([[.078, y - .021, -.452]], [[.078, y - .013, -.452]], .0155, L["redbtn"], 28, r1=.0170)
        b.cyls([[.078, y - .0245, -.452]], [[.078, y - .021, -.452]], .0115, L["redbtn"], 28, r1=.0155)
        b.lab("warn_pinch", -.070, -.622, .040, y, w=.092); b.lab("caut_mag", .048, -.622, .040, y, w=.092)
        for sx in (-1, 1):
            for z in (-.215, -.700):
                b.cyls([[sx * .135, y + .0012, z]], [[sx * .135, y + .004, z]], .0055, L["black"], 12)
        b.lab("warn_hoist", -.055, -.826, .036, y + .0005); b.lab("danger_hv", .050, -.826, .036, y + .0005)
        for sx in (-1, 1):
            b.box(sx * .128 - .010, sx * .128 + .010, y - .0012, y + .01, -.832, -.820, L["amber"], .002)
            b.boxes([[sx * .128, y - .0016, -.826]], [[.012, .001, .005]], L["led_a"], .0002)
    # the narrow faces beside the FOUP bay
    for s in (-1, 1):
        with b.at(s * W, .318, 0, r=90 * s):
            b.quads([[[-.050, -.0006, -.258], [.050, -.0006, -.258], [.050, -.0006, -.221], [-.050, -.0006, -.221]]], L["vid"])
            b.boxes([[0, -.0004, -.300]], [[.060, .002, .006]], L["led_g"] if s < 0 else L["dark"], .0008)
            zz = np.arange(-.440, -.360, .012)
            b.boxes(np.c_[np.zeros(len(zz)), np.full(len(zz), .0004), zz], [[.070, .002, .0045]], L["void"], .0006)
            for z in (-.110, -.560, -.705):
                b.cyls([[-.045, .0002, z]], [[-.045, .004, z]], .0045, L["black"], 10); b.cyls([[.045, .0002, z]], [[.045, .004, z]], .0045, L["black"], 10)
            b.lab("esd", 0, -.826, .022, 0)
            b.lab("warn_pinch", 0, -.640, .034, 0)
    # inner wall towards the bay: dark plate, rollers that steady the FOUP
    b.box(-.205, .205, .2465, .2510, -.735, -.075, L["foupm"], .001)
    for sx in (-1, 1):
        b.box(sx * .150 - .010, sx * .150 + .010, .236, .247, -.80, -.45, L["zinc"], .002)
        b.cyls([[sx * .150, .236, -.62], [sx * .150, .236, -.72]], [[sx * .150, .224, -.62], [sx * .150, .224, -.72]], .012, L["rubber"], 14)
    b.box(-.200, .200, .236, .252, -.874, -.842, L["lgrey"], .003)


def body(b, bars=True):
    L = LIB
    cover(b)
    with b.at(r=180):
        cover(b)
    # black collar plate on top, pivots
    b.body(rrect(.436, .884, .075, 7), [(-.058, .010), (-.052, .002), (-.016, 0), (-.012, .003)], L["black"])
    for y in (-.19, .19):
        b.lathe([[.082, -.012], [.080, -.004], [.050, -.003], [.046, .004], [.030, .005], [.030, .032]], L["zinc"], 28, (0, y, 0))
        a = np.radians(np.arange(8) * 45 + 20); b.bolts(np.c_[.066 * np.cos(a), y + .066 * np.sin(a), np.full(8, -.004)], .005, .003, L["black"], (0, 0, 1))
        bogie(b, y)
    b.boxes([[0, 0, -.006]], [[.10, .16, .012]], L["grey"], .003)
    b.tube([[.05, .06, -.004], [.05, .10, .012], [.02, .15, .018], [.0, .19, .05]], .005, L["rubber"], 8, fillet=.02)
    # hoist unit between the covers
    b.box(-.208, .208, -.250, .250, -.150, -.056, L["dark"], .003)
    b.box(-.190, .190, -.236, .236, -.372, -.150, L["lgrey"], .006)
    b.box(-.196, -.189, -.222, .222, -.352, -.166, L["white3"], .003); b.box(.189, .196, -.222, .222, -.352, -.166, L["white3"], .003)
    for s in (-1, 1):
        with b.at(s * .196, 0, 0, r=90 * s):
            r = np.random.default_rng(3)
            yy, zz = np.meshgrid(np.linspace(-.18, .18, 13), np.linspace(-.335, -.185, 6)); m = r.random(yy.shape) < .55
            b.cyls(np.c_[yy[m], np.full(m.sum(), -.0005), zz[m]], np.c_[yy[m], np.full(m.sum(), .001), zz[m]], .0042, L["void"], 8)
            b.box(-.205, -.165, -.008, .002, -.34, -.18, L["black"], .002); b.boxes([[-.185, -.0085, -.20], [-.185, -.0085, -.215]], [[.004, .001, .004]], L["led_g"], .0003)
            b.lab("caut_mag", .13, -.325, .026, -.0005)
        b.cyls([[s * .15, -.05, -.120]], [[s * .213, -.05, -.120]], .036, L["zinc"], 24); b.cyls([[s * .213, -.05, -.120]], [[s * .221, -.05, -.120]], .024, L["black"], 20)
        b.tube([[s * .200, .02, -.10], [s * .212, .08, -.125], [s * .212, .16, -.125], [s * .200, .225, -.10]], .0055, L["rubber"], 8, fillet=.03)
        b.tube([[s * .200, .02, -.115], [s * .214, .09, -.142], [s * .214, .15, -.142], [s * .200, .225, -.115]], .004, L["orange"], 8, fillet=.03)
    b.box(-.165, .165, -.215, .215, -.392, -.372, L["dark"], .003)
    with b.at(r=-90):
        for x, y in BELTS:
            b.box(x - .022, x + .022, y - .014, y + .014, -.402, -.390, L["zinc"], .002)
            b.cyls([[x - .012, y, -.400]], [[x + .012, y, -.400]], .008, L["steel"], 14)
    if bars:
        dropbars(b)


def dropbars(b, open_=0.0):
    """Two thin bars under the FOUP that catch it if the hoist lets go."""
    L = LIB
    for x in (-.085, .085):
        for s in (-1, 1):
            b.boxes([[x, s * (.121 + .235 * open_), -.8785]], [[.026, .236, .007]], L["alu"], .0015)
            b.boxes([[x, s * (.010 + .235 * open_), -.8755]], [[.030, .012, .013]], L["rubber"], .002)


def bogie(b, y):
    L = LIB
    b.boxes([[0, y, .070]], [[.128, .150, .056]], L["grey"], .006)
    b.boxes([[0, y, .108]], [[.080, .200, .022]], L["alu"], .004)
    for sx in (-1, 1):
        for dy in (0.0,):
            c = np.array([sx * .118, y + dy, .0825])
            b.cyls([c - [.015, 0, 0]], [c + [.015, 0, 0]], .0620, L["rubber"], 36)
            b.cyls([c - [.0162, 0, 0]], [c + [.0162, 0, 0]], .046, L["alu"], 30)
            b.cyls([c - [.0180, 0, 0]], [c + [.0180, 0, 0]], .014, L["steel"], 16)
        for dy in (-.078, .078):
            b.cyls([[sx * .050, y + dy, .119]], [[sx * .050, y + dy, .139]], .021, L["orange"] if sx * dy > 0 else L["lgrey"], 24)
            b.cyls([[sx * .050, y + dy, .139]], [[sx * .050, y + dy, .144]], .007, L["steel"], 10)
    b.boxes([[0, y, .124]], [[.036, .070, .012]], L["black"], .002)


def meshes():
    """-> dict of meshes: empty, loaded (three kinds), and the parts of a vehicle that is hoisting."""
    out = {}
    b = B(); body(b)
    with b.at(z=Z_FOUP, r=-90):
        with b.at(z=0.020):
            hand(b)
    out["empty"] = b.mesh("veh_empty")
    for i, (h, sh) in enumerate((("white", "foup"), ("black", "foup"), ("white", "foup"))):
        b = B(); body(b)
        with b.at(z=Z_FOUP, r=-90):
            hand(b); foup(b, tag=i + 2, handle=h, shell=sh, wafers=(25, 25, 19)[i], seed=i)
        out[f"loaded{i}"] = b.mesh(f"veh_loaded{i}")
    b = B(); body(b, bars=False); out["body"] = b.mesh("veh_body")
    b = B()
    with b.at(r=-90):
        hand(b); foup(b, tag=0, handle="white")
    out["hand"] = b.mesh("veh_hand")
    b = B()                                                                 # belts, one metre long, hanging from z = 0
    with b.at(r=-90):
        for x, y in BELTS:
            b.boxes([[x, y, -.5]], [[.015, .0016, 1.0]], LIB["belt"], .0003)
    out["belts"] = b.mesh("veh_belts")
    b = B()
    for x in (-.085, .085):
        b.boxes([[x, .121, -.8785]], [[.026, .236, .007]], LIB["alu"], .0015); b.boxes([[x, .010, -.8755]], [[.030, .012, .013]], LIB["rubber"], .002)
    out["bar"] = b.mesh("veh_bar")
    return out


BELT_TOP = -.398
