"""Shot 3 wafer carrier (FOUP) and the hoist hand that grips it. Metres.

FOUP frame: width along x (426 mm), door toward +y, rear window toward -y, base plane z = 0, top flange z = 0.338.
"""
import math
import numpy as np
from .cleanroom_kit import B, LIB, rrect, inset, rz

H = 0.338
WAFER_Z0, PITCH = 0.047, 0.010
BELTS = [(-0.072, -0.052), (0.072, -0.052), (0.0, 0.058)]      # where the three belts hang


def _round(poly, r, n=4):
    """Round every corner of a closed polygon; r per corner."""
    P = np.asarray(poly, float); out = []
    m = len(P); r = np.broadcast_to(np.asarray(r, float), (m,))
    for k in range(m):
        a, b, c = P[k - 1], P[k], P[(k + 1) % m]
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u /= lu; v /= lv
        ang = math.acos(np.clip(u @ v, -1, 1))
        if r[k] <= 0 or ang > math.pi - 1e-3:
            out.append(b); continue
        t = min(r[k] / math.tan(ang / 2), 0.49 * lu, 0.49 * lv); rr = t * math.tan(ang / 2)
        w = (u + v) / np.linalg.norm(u + v); ctr = b + w * (rr / math.sin(ang / 2))
        e0, e1 = b + u * t - ctr, b + v * t - ctr
        om = math.acos(np.clip(e0 @ e1 / rr ** 2, -1, 1))
        for q in range(n + 1):
            s = q / n; out.append(ctr + (math.sin((1 - s) * om) * e0 + math.sin(s * om) * e1) / math.sin(om))
    return np.array(out)


def shell_outline():
    w = 0.067
    P = [(w, -.1705), (.120, -.1705), (.179, -.088), (.179, .112), (-.179, .112), (-.179, -.088), (-.120, -.1705), (-w, -.1705)]
    return _round(P, [0, .022, .03, 0, 0, .03, .022, 0], 5)


def foup(b, tag=0, handle="white", shell="foup", wafers=25, seed=0):
    L = LIB; S, D = L[shell], L["foupm"]
    out = shell_outline()
    n = len(out)
    prof = [(.020, .006), (.026, 0.0), (.286, 0.0), (.296, .004), (.3015, .012)]
    rings = [np.c_[inset(out, d) if d else out, np.full(n, z)] for z, d in prof]
    # the last point and the first one leave the window open between them
    b.loft(rings, S, 30, closed=False)
    top = rings[-1]
    b.add(top, np.tile([0, 0, 1.0], (n, 1)), np.arange(n), [n], S)
    w, y = .067, -.1705
    b.box(-w, w, y, y + .006, .020, .036, S, .0015); b.box(-w, w, y + .001, y + .008, .289, .3005, S, .0015)
    # window: copper-brown sheet in a thin frame, wafer comb behind it
    b.box(-w, w, y + .0015, y + .0040, .036, .289, L["copper"], .0008)
    for s in (-1, 1):
        b.box(s * w - .003, s * w + .003, y - .0022, y + .003, .032, .293, S, .0012)
    b.box(-w, w, y - .0022, y + .003, .032, .038, S, .0012); b.box(-w, w, y - .0022, y + .003, .287, .293, S, .0012)
    k = np.arange(26); zc = WAFER_Z0 - .005 + PITCH * k
    for x in (-.026, .026):
        b.boxes(np.c_[np.full(26, x), np.full(26, y + .016), zc], [[.016, .018, .0036]], L["comb"], .0008)
        b.box(x - .009, x + .009, y + .006, y + .009, .036, .289, D, .001)
    # wafers
    r = np.random.default_rng(seed + 5)
    keep = np.arange(25) if wafers >= 25 else np.sort(r.permutation(25)[:wafers])
    zw = WAFER_Z0 + PITCH * keep
    b.cyls(np.c_[np.zeros(len(zw)), np.full(len(zw), .003), zw], np.c_[np.zeros(len(zw)), np.full(len(zw), .003), zw + .0014], .150, L["wafer"], 72)
    # clear grips with steel screws either side of the window
    for s in (-1, 1):
        x = s * .049
        b.box(x - .006, x + .006, y - .020, y - .011, .092, .246, L["clear"], .003)
        for z in (.096, .242):
            b.cyls([[x, y - .012, z]], [[x, y, z]], .0065, L["clear"], 12)
            b.cyls([[x, y - .0225, z]], [[x, y - .0195, z]], .0052, L["chrome"], 12)
    # card holder and labels
    b.box(-.036, .036, y - .014, y - .002, .026, .070, L["frost"], .003)
    b.box(-.031, .031, y - .010, y - .006, .033, .064, L["white"], .0005)
    q = L["uv"][f"foup_{tag % 8}"]
    b.sheet(.074, .112, .262, .279, y - .0008, L["label"], q[:4]); b.sheet(-.029, .029, .0350, .0611, y - .0146, L["label"], q[:4])
    # ribs on the slanted faces, along the sides and over the top
    for s in (-1, 1):
        c = np.array([s * .1505, -.1275]); a = math.atan2(.0825, .059) * s
        z = np.arange(.052, .285, .021)
        b.boxes(np.c_[np.full(len(z), c[0]), np.full(len(z), c[1]), z], [[.064, .005, .0055]], S, .0018, rotz=a if s > 0 else math.pi + a)
        b.boxes([[s * .1795, .070, .16]], [[.004, .010, .25]], S, .0015); b.boxes([[s * .1795, .092, .16]], [[.004, .010, .25]], S, .0015)
        q2 = L["uv"][f"code_{tag % 4}"]
        with b.at(s * .1792, -.02, 0, r=90 * s):
            b.sheet(-.034, .034, .262, .284, -.0008, L["label"], q2[:4])
    for x in (-.15, -.1, .1, .15):
        b.box(x - .004, x + .004, -.075, .108, .3005, .3065, S, .002)
    for x in (-.05, 0, .05):
        b.box(x - .003, x + .003, -.150, -.075, .3005, .3055, S, .002)
    # front frame and door
    fr = rrect(.400, .316, .026, 5)
    R = np.array([[1, 0, 0], [0, 0, -1.0], [0, 1, 0]])                      # prism axis -> -y
    with b.at(0, .118, .165, R=R):
        b.body(fr, [(-.036, .002), (-.034, 0), (-.003, 0), (0, .003)], D)
    with b.at(0, .1645, .165, R=R):
        b.body(rrect(.376, .292, .022, 5), [(0, .002), (.002, 0), (.012, 0)], D, True, False)
    for s in (-1, 1):                                                       # latch keys and registration pin holes, seen when the door faces the lens
        b.box(s * .115 - .012, s * .115 + .012, .1640, .1655, .160, .170, L["void"], .0002)
        b.cyls([[s * .14, .1640, .165 + s * .09]], [[s * .14, .1656, .165 + s * .09]], .009, L["void"], 14)
    # base plate, conveyor rails, coupling cups underneath
    b.body(_round([(-.150, -.172), (.150, -.172), (.196, -.120), (.196, .120), (-.196, .120), (-.196, -.120)], .018), [(.004, .003), (.007, 0), (.017, 0), (.020, .003)], D)
    for s in (-1, 1):
        b.box(s * .176 - .016, s * .176 + .016, -.11, .11, 0, .010, D, .003)
        b.box(s * .09 - .004, s * .09 + .004, -.13, .11, 0.001, .008, D, .001)
    b.boxes([[0, yy, .0045] for yy in (-.11, -.06, 0, .06)], [[.17, .007, .007]], D, .001)
    for x, yy in ((-.115, .080), (.115, .080), (0, -.120)):
        b.lathe([[.0, .0052], [.010, .0045], [.017, .0008], [.021, .0008], [.022, .005]], L["lgrey"], 20, (x, yy, 0))
    b.box(-.045, .045, .020, .050, .0005, .006, L["orange"], .001)
    # top flange for the hoist
    b.boxes([[0, 0, .312]], [[.086, .086, .022]], D, .004)
    b.body(rrect(.142, .142, .012, 4), [(.3215, .002), (.3235, 0), (.336, 0), (.338, .002)], D)
    b.cyls([[0, 0, .3375]], [[0, 0, .3384]], .0125, L["void"], 20)
    b.lathe([[.0125, .3380], [.0145, .3395], [.019, .3395], [.021, .3380]], D, 24)
    b.bolts([[sx * .042, sy * .042, .338] for sx in (-1, 1) for sy in (-1, 1)], .0055, .002, L["zinc"], (0, 0, 1), 10)
    for a in range(4):                                                      # centring notches
        with b.at(r=90 * a):
            b.boxes([[0, -.0705, .3300]], [[.016, .004, .0125]], L["void"], .0005)
    # side handles
    hm = L[handle]
    for s in (-1, 1):
        with b.at(0, 0, 0, sx=s):
            b.tube([[.176, .058, .226], [.206, .058, .226], [.206, -.060, .206], [.206, -.066, .150], [.176, -.066, .140]], .0085, hm, 10, fillet=.016)
            b.box(.1765, .1845, -.090, .078, .128, .238, hm, .003)
            b.boxes([[.200, .0, .216]], [[.012, .100, .012]], hm, .004)
            b.bolts([[.1845, -.078, .14], [.1845, .066, .14], [.1845, -.078, .226], [.1845, .066, .226]], .004, .0015, L["zinc"], (1, 0, 0), 8)


def hand(b):
    """Gripper of the hoist, holding the flange. Same frame as the FOUP."""
    L = LIB; z = .3445
    b.body(rrect(.212, .168, .010, 3), [(z, .001), (z + .0015, 0), (z + .0125, 0), (z + .014, .0015)], L["alu"])
    b.body(rrect(.158, .100, .006, 3), [(z + .014, 0), (z + .030, 0), (z + .032, .002)], L["lgrey"])
    b.box(-.078, .078, -.0905, -.0840, z - .004, z + .020, L["white3"], .0015)
    for s in (-1, 1):                                                       # claws under the flange
        for yy in (-.034, .034):
            b.box(s * .0735 - .003, s * .0735 + .005 * 1.6, yy - .011, yy + .011, .309, z + .002, L["steel"], .001)
            b.box(min(s * .055, s * .0775), max(s * .055, s * .0775), yy - .011, yy + .011, .3145, .3205, L["steel"], .001)
        b.box(s * .098 - .011, s * .098 + .011, -.030, .030, z + .014, z + .036, L["black"], .002)
        b.cyls([[s * .098, -.045, z + .024]], [[s * .098, -.030, z + .024]], .007, L["zinc"], 12)
        b.tube([[s * .06, .03, z + .031], [s * .075, .05, z + .045], [s * .098, .02, z + .037]], .0022, L["rubber"], 6, fillet=.01)
    for x, yy in BELTS:
        b.boxes([[x - .0115, yy, z + .034], [x + .0115, yy, z + .034]], [[.003, .026, .046]], L["alu"], .0008)
        b.cyls([[x - .0145, yy, z + .046]], [[x + .0145, yy, z + .046]], .0065, L["zinc"], 14)
        b.cyls([[x - .010, yy, z + .046]], [[x + .010, yy, z + .046]], .0095, L["zinc"], 16)
        b.boxes([[x, yy, z + .062]], [[.019, .005, .014]], L["steel"], .0008)
        b.bolts([[x - .005, yy - .0025, z + .062], [x + .005, yy - .0025, z + .062]], .0018, .0012, L["black"])
    b.boxes([[-.040, -.0915, z + .010], [.052, -.0915, z + .010]], [[.004, .002, .004]], L["led_g"], .0005)
    b.lathe([[0, z + .052], [.016, z + .052], [.018, z + .049], [.018, z + .032]], L["black"], 20)


HAND_TOP = .3445 + .055                                                     # belts start here
