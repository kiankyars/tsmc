"""Shot 3 building: raised floor, matte ceiling grid with thin light lines, soffits, bay ceilings, columns, tape, signs. Metres."""
import math
import numpy as np
import bpy
from . import cleanroom_plan as P, cleanroom_mats as cm
from .cleanroom_kit import B, LIB, instances, place, rrect

Y0, Y1 = -31.0, 231.8
XS = 46.0                                   # how far the bays reach to the sides
GY = 0.2                                    # ceiling tees cross at y = GY + 1.2 k
WHITE, YELLOW = (0.955, 1.0, 0.985), (1.0, 0.67, 0.020)
WALL_R, WALL_L = 21.8, 21.8                # bulkheads that separate white and yellow light beside the aisle
POWER = 78.0


def bays():
    return [(1, y + P.BAY_OPEN / 2) for y in P.BAYS_R if y < Y1] + [(-1, y + P.BAY_OPEN / 2) for y in P.BAYS_L if y < Y1]


def tile_map(seed=11):
    """One pixel per floor tile: kind, tilt x, tilt y, tone."""
    r = np.random.default_rng(seed)
    x0, y0 = -46.2, -31.2; nx, ny = 154, 490
    k = np.zeros((ny, nx)); xc = x0 + .3 + .6 * np.arange(nx)
    aisle = np.abs(xc) < 4.0
    for i in np.where(aisle)[0]:                                            # short runs along the aisle
        y = 0
        while y < ny:
            n = int(r.integers(2, 9)); c = r.random(); ax = abs(xc[i])
            p = (.34, .12, .10) if ax < 1.0 else ((.22, .08, .20) if ax < 2.4 else (.30, .10, .06))
            kind = .25 if c < p[0] else (.5 if c < p[0] + p[1] else (1.0 if c < sum(p) else 0))
            if kind == 1.0:
                n = int(r.integers(1, 5))
            k[y:y + n, i] = kind; y += n
    side = ~aisle
    q = r.random((ny, nx)); k[:, side] = np.where(q < .30, .25, np.where(q < .40, .5, np.where(q < .46, 1.0, 0)))[:, side]
    a = np.stack([k, r.random((ny, nx)), r.random((ny, nx)), r.random((ny, nx))], -1).astype(np.float32)
    im = bpy.data.images.new("tiles", nx, ny, alpha=True, float_buffer=True, is_data=True)
    im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(a.ravel()); im.update()
    return im, (x0, y0, x0 + .6 * nx, y0 + .6 * ny)


def strips(b, axis, c, a0, a1, z, mat, body, seg=2.4):
    """A continuous light line: aluminium body, glowing tube below it, hairline joints."""
    n = max(1, int(round((a1 - a0) / seg))); e = np.linspace(a0, a1, n + 1); m = (e[1:] + e[:-1]) / 2; w = (e[1] - e[0])
    if axis == "y":
        b.boxes(np.c_[np.full(n, c), m, np.full(n, z - .022)], [[.082, w - .002, .044]], body, .003)
        b.boxes(np.c_[np.full(n, c), m, np.full(n, z - .053)], [[.044, w - .030, .022]], mat, .006)
    else:
        b.boxes(np.c_[m, np.full(n, c), np.full(n, z - .022)], [[w - .002, .082, .044]], body, .003)
        b.boxes(np.c_[m, np.full(n, c), np.full(n, z - .053)], [[w - .030, .044, .022]], mat, .006)


def build():
    L = LIB
    M = {}
    M["w"] = cm.glow("strip_white", WHITE, POWER, camera=26); M["y"] = cm.glow("strip_yellow", YELLOW, POWER * 1.12, camera=22)
    M["bw"] = cm.glow("strip_bay_white", WHITE, POWER * .667, camera=26); M["by"] = cm.glow("strip_bay_yellow", YELLOW, POWER * .373, camera=22)      # the lines in the bays stand 2.4 m apart
    blank = cm.panels("ceil_blank", "#c3c4c1", (1.2, 1.2), 0.80, 0.0, origin=(-.6, GY), var=.06, fill=(P.Y_LITHO, .03, .13))
    filt = cm.filter_face("ceil_filter", "#bcbebd", (1.2, 1.2), origin=(-.6, GY), fill=(P.Y_LITHO, .03, .16))
    bayc = cm.bay_ceiling("ceil_bay", (1.2, 1.2), (0, GY), WALL_R)
    sof = cm.panels("soffit", "#d2d2cd", (1.2, 1.0), 0.45, 0.006, "#4a4b4b", axes=("y", "z"), origin=(GY, 5.2), var=.03)
    wall = cm.panels("bulkhead", "#d2d2cd", (1.2, 1.3), 0.45, 0.006, "#4a4b4b", axes=("x", "z"), origin=(0, 0), var=.03)
    # floor
    im, ext = tile_map()
    fl = cm.floor("floor", im, ext)
    b = B(); x0, y0, x1, y1 = ext; b.quads([[[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]], fl); b.object("floor")
    # aisle ceiling: cells, tees, light lines
    b = B(); z = P.Z_CEIL
    xe = np.array([-4.8, -4.2, -3.0, -1.8, -.6, .6, 1.8, 3.0, 4.2, 4.8]); ye = np.arange(GY - 26 * 1.2, Y1 + 1.2, 1.2)
    r = np.random.default_rng(5)
    i, j = [a.ravel() for a in np.meshgrid(np.arange(len(xe) - 1), np.arange(len(ye) - 1))]
    isf = np.isin(i, (2, 4, 6)) & (r.random(len(i)) < .94) | (np.isin(i, (3, 5)) & ((j % 3) == 1)) | (np.isin(i, (1, 7)) & ((j % 3) == 0))
    hole = (i == 4) & (np.abs((ye[j] + ye[j + 1]) / 2 - P.Y_IN) < .3)                                       # the cell we fall through
    for m, mat, dz in ((isf & ~hole, filt, .012), (~isf & ~hole, blank, 0.0)):
        a, c = i[m], j[m]; zz = np.full(len(a), z + dz)
        q = np.stack([np.c_[xe[a], ye[c], zz], np.c_[xe[a], ye[c + 1], zz], np.c_[xe[a + 1], ye[c + 1], zz], np.c_[xe[a + 1], ye[c], zz]], 1)
        b.quads(q, mat)
    b.boxes([[x, (ye[0] + ye[-1]) / 2, z - .004] for x in xe[1:-1]], [[.052, ye[-1] - ye[0], .034]], L["alu"], .003)
    b.boxes(np.c_[np.zeros(len(ye)), ye, np.full(len(ye), z - .002)], [[9.6, .052, .030]], L["alu"], .003)
    nod = np.stack(np.meshgrid(xe[1:-1], ye[(ye < 70)]), -1).reshape(-1, 2)
    b.boxes(np.c_[nod, np.full(len(nod), z - .012)], [[.090, .090, .034]], L["zinc"], .004)
    b.object("ceiling")
    b = B()
    for x in (-4.2, -1.8, 1.8, 4.2):
        strips(b, "y", x, ye[0], P.Y_LITHO, z - .02, M["w"], L["alu"]); strips(b, "y", x, P.Y_LITHO, 118.0, z - .02, M["y"], L["alu"]); strips(b, "y", x, 118.0, 197.2, z - .02, M["y"], L["alu"], 7.2)
    # bay ceilings and their light lines run across
    zb = P.Z_BAY; H0, H1 = P.SCN_BAY; XH = 7.8                               # over the scanner the ceiling stays as high as in the aisle, as far as XH
    for s, wl in ((1, WALL_R), (-1, WALL_L)):
        xa, xb = s * P.X_SOFFIT, s * XS
        for x0, x1, y0, y1 in (((xa, xb, ye[0], H0), (XH, xb, H0, H1), (xa, xb, H1, Y1)) if s > 0 else ((xb, xa, ye[0], Y1),)):
            b.quads([[[x0, y0, zb], [x0, y1, zb], [x1, y1, zb], [x1, y0, zb]]], bayc)
        cs = sorted(c for q, c in bays() if q == s); ys = []
        for c0, c1 in zip(cs, cs[1:] + [cs[-1] + 14.4]):                   # a line over every bay and evenly spaced ones between
            n = max(1, int(round((c1 - c0) / (2.4 if c0 < 90 else 7.2)))); ys += [(c0 + (c1 - c0) * k / n, c0 < 90) for k in range(n)]
        for yy, near in ys:
            if ye[0] + .5 < yy < Y1 - .5:
                lo, hi = sorted((s * (XH + .3 if s > 0 and H0 - .1 < yy < H1 + .1 else 5.4), s * (XS - 1)))
                strips(b, "x", yy, lo, hi, zb, M["bw"] if yy < wl else M["by" if near else "y"], L["alu"], 3.9 if yy < 80 else 13)
        # soffit between the two ceiling heights, with a trim along its lower edge
        for y0, y1 in (((ye[0], H0), (H1, Y1)) if s > 0 else ((ye[0], Y1),)):
            c = [[s * P.X_SOFFIT, y0, zb], [s * P.X_SOFFIT, y1, zb], [s * P.X_SOFFIT, y1, z], [s * P.X_SOFFIT, y0, z]]
            b.quads([c if s < 0 else c[::-1]], sof)
            b.box(s * 4.8 - .03, s * 4.8 + .03, y0, y1, zb - .05, zb + .02, L["alu"], .004)
        b.box(min(s * 4.8, s * XS), max(s * 4.8, s * XS), wl - .03, wl + .03, 4.28, zb, wall, .004); b.box(min(s * 4.8, s * XS), max(s * 4.8, s * XS), wl - .045, wl + .045, 4.22, 4.29, L["alu"], .004)
        with b.at(s * 6.75, wl - .03, 0):                                     # why the light changes here
            b.box(-.80, .80, -.030, 0, 4.50, 4.94, L["white3"], .004); b.lab("zone", 0, 4.72, .40, -.0305)
        X = s * (XS - .01); c = [[X, ye[0], 0], [X, Y1, 0], [X, Y1, zb], [X, ye[0], zb]]
        b.quads([c if s < 0 else c[::-1]], sof)
    # the high ceiling over the scanner: three walls, panels, two light lines along the crane
    xa = P.X_SOFFIT
    b.quads([[[xa, H0, z], [xa, H1, z], [XH, H1, z], [XH, H0, z]]], cm.bay_ceiling("ceil_high", (1.2, 1.2), (0, GY), WALL_R, 0.0, 0.0))
    b.quads([[[XH, H0, zb], [XH, H0, z], [XH, H1, z], [XH, H1, zb]]], sof)
    b.quads([[[xa, H0, zb], [xa, H0, z], [XH, H0, z], [XH, H0, zb]], [[XH, H1, zb], [XH, H1, z], [xa, H1, z], [xa, H1, zb]]], wall)
    b.box(XH - .03, XH + .03, H0, H1, zb - .05, zb + .02, L["alu"], .004)
    for yy in (H0, H1):
        b.box(xa, XH, yy - .03, yy + .03, zb - .05, zb + .02, L["alu"], .004)
    strips(b, "y", 6.6, H0 + .1, H1 - .1, z - .02, M["y"], L["alu"])
    for yy, sg in ((ye[0], 1), (Y1, -1)):
        c = [[-XS, yy, 0], [XS, yy, 0], [XS, yy, z], [-XS, yy, z]]
        b.quads([c[::-1] if sg > 0 else c], wall)
    b.object("lights_and_soffits")
    # sprinkler heads in blank panels, 2.4 x 3.6 m apart
    b = B()
    b.lathe([[.0, 0], [.034, 0], [.034, -.004], [.016, -.010], [.012, -.030], [.0, -.030]][::-1], L["chrome"], 20)
    b.boxes([[.010, 0, -.040], [-.010, 0, -.040]], [[.003, .006, .024]], L["chrome"], .001); b.cyls([[0, 0, -.053]], [[0, 0, -.050]], .015, L["chrome"], 16); b.cyls([[0, 0, -.050]], [[0, 0, -.030]], .0025, L["redbtn"], 8)
    spr = b.object("sprinkler")
    yy = np.arange(GY + .6 - 24 * 1.2, 160, 3.6)
    p = np.concatenate([np.c_[np.full(len(yy), x), yy, np.full(len(yy), z)] for x in (-3.6, -1.2, 1.2, 3.6)])
    bx, by = np.meshgrid(np.arange(6.6, 40, 2.4), yy); q = np.c_[bx.ravel(), by.ravel(), np.full(bx.size, zb)]
    qr = q[~((q[:, 0] < XH) & (q[:, 1] > H0) & (q[:, 1] < H1))]
    instances("sprinklers", spr, np.r_[p, qr, q * [-1, 1, 1]])
    tape(); columns(); overhead(); shaft()
    return M


def shaft():
    """Inside of the filter unit we fall out of: folded white sheet, corner angles, rivets, gasket, the frame on the ceiling grid."""
    L = LIB; b = B(); a = .574; z0, z1 = P.Z_CEIL - .012, 9.40; seams = (7.58, 8.02, 8.46, 8.90)
    with b.at(0, P.Y_IN, 0):
        for k in range(4):
            with b.at(r=90 * k):
                b.quads([[[-a, a, z0], [a, a, z0], [a, a, z1], [-a, a, z1]]], L["white2"])
                b.box(-a, -a + .034, a - .003, a + .001, z0, z1, L["alu"], .0008); b.box(a - .034, a, a - .003, a + .001, z0, z1, L["alu"], .0008)
                q = np.arange(z0 + .16, z1, .11)
                for s in (-1, 1):
                    b.cyls(np.c_[np.full(len(q), s * (a - .017)), np.full(len(q), a - .0055), q], np.c_[np.full(len(q), s * (a - .017)), np.full(len(q), a - .002), q], .0050, L["zinc"], 10)
                for z in seams:
                    b.box(-a, a, a - .009, a, z - .016, z + .016, L["alu"], .002); b.box(-a, a, a - .0010, a, z - .021, z - .016, L["void"], 0)
                    x = np.linspace(-a + .08, a - .08, 9); b.cyls(np.c_[x, np.full(9, a - .012), np.full(9, z)], np.c_[x, np.full(9, a - .008), np.full(9, z)], .0055, L["zinc"], 10)
                b.box(-a, a, a - .020, a, z0, z0 + .060, L["alu"], .003); b.box(-a, a, a - .014, a, z0 + .060, z0 + .074, L["black"], .002)       # frame and gasket
        b.lab("note_pm", -.30, 7.80, .13, a - .0012); b.quads([[[-a, -a, z1], [-a, a, z1], [a, a, z1], [a, -a, z1]]], L["lgrey"])
    b.object("filter_shaft")


def tape():
    """Dashed tape along the tool fronts and around the walkway."""
    L = LIB; b = B(); n = int((150 - Y0) / .15); y = Y0 + .15 * (np.arange(n) + .5); k = np.arange(n) % 2
    r = np.random.default_rng(2)
    for x in (-3.28, 3.28):
        for v, m in ((0, L["tape"]), (1, L["tapel"])):
            q = y[k == v]
            b.boxes(np.c_[np.full(len(q), x) + r.normal(0, .0006, len(q)), q, np.full(len(q), .0006)], [[.050, .150, .0012]], m, 0)
    for s, c in bays():
        if c > 70:
            continue
        for e in (-1.95, 1.95):
            n = int(12 / .15); xx = 3.28 + .15 * (np.arange(n) + .5); kk = np.arange(n) % 2
            for v, m in ((0, L["tape"]), (1, L["tapel"])):
                q = xx[kk == v]; b.boxes(np.c_[s * q, np.full(len(q), c + e * .92), np.full(len(q), .0006)], [[.150, .050, .0012]], m, 0)
    b.object("tape")


def columns():
    """Stainless-clad building columns at the corner of every bay opening."""
    L = LIB; b = B(); names = ["col_a", "col_b", "col_c", "col_d", "col_e", "col_f"]; bn = ["bay_1", "bay_2", "bay_3", "bay_4"]
    for i, (s, c) in enumerate(bays()):
        y = c - P.BAY_OPEN / 2 - .36
        if y > 150 or y < -28:
            continue
        x = s * 4.36
        with b.at(x, y, 0, r=-90 if s > 0 else 90):
            b.prism(rrect(.62, .62, .045, 4), 0.10, P.Z_BAY, L["clad"]); b.prism(rrect(.64, .64, .05, 4), 0, .10, L["dark"])
            for z in (1.32, 2.62, 3.92):
                b.box(-.312, .312, -.3125, .3125, z - .002, z + .002, L["dark"], 0)
            b.lab(names[i % 6], 0, 2.18, .16, -.312)
            b.lab("fire", 0, 1.72, .15, -.312)
            if i % 2:
                b.box(-.10, .10, -.36, -.31, 1.05, 1.35, L["redbtn"], .008); b.lab("note_loto", .19, 1.45, .21, -.312)
            else:
                b.lab("note_pm", -.12, 1.40, .24, -.312); b.lab("note_own", .13, 1.42, .24, -.312)
            for dx in (-.33,):
                b.tube([[dx, -.12, 0], [dx, -.12, P.Z_BAY]], .021, L["steel"], 12); b.tube([[dx, -.02, 0], [dx, -.02, P.Z_BAY]], .013, L["steel"], 10)
        # bay sign on the soffit above the opening
        with b.at(s * 4.795, c, 0, r=-90 if s > 0 else 90):
            b.box(-.46, .46, -.035, -.002, 5.36, 5.68, L["white3"], .004); b.lab(bn[(0 if c < 12 else 1) if c < 21 else 2 + i % 2], 0, 5.52, .30, -.035)
    b.object("columns")


def overhead():
    """Cable ladders, pipes and strut along the aisle between the lower and upper rails."""
    L = LIB
    b = B(); w = .30
    for s in (-1, 1):
        b.box(s * w / 2 - .012, s * w / 2 + .012, 0, 2.4, 0, .06, L["zinc"], .002)
    b.boxes([[0, .15 + .3 * k, .014] for k in range(8)], [[w, .022, .014]], L["zinc"], .001)
    r = np.random.default_rng(8)
    for k in range(9):
        x = -.12 + .028 * k + r.uniform(-.004, .004); rad = r.uniform(.007, .013)
        b.tube([[x, 0, .024 + rad], [x + .004, 1.2, .024 + rad], [x, 2.4, .024 + rad]], rad, (L["rubber"], L["hose"], L["lgrey"], L["blue"])[r.integers(4)], 8, caps=False)
    for yy in (.35, 1.55):
        for s in (-1, 1):
            b.cyls([[s * .17, yy, -.03]], [[s * .17, yy, .52]], .005, L["zinc"], 6)
        b.box(-.19, .19, yy - .02, yy + .02, -.041, 0, L["zinc"], .002)
    lad = b.object("ladder")
    ys = np.arange(-24.0, 200, 2.4)
    instances("ladders", lad, np.r_[np.c_[np.full(len(ys), -2.42), ys, np.full(len(ys), 6.66)], np.c_[np.full(len(ys), 2.62), ys, np.full(len(ys), 6.66)]])
    b = B()
    for x, z, rad, m in ((-3.05, 6.62, .045, "steel"), (-3.20, 6.62, .030, "steel"), (3.22, 6.60, .038, "steel"), (3.34, 6.60, .025, "greenp"), (3.12, 6.60, .022, "steel")):
        b.cyls([[x, Y0, z]], [[x, 200, z]], rad, L[m], 16)
    yy = np.arange(-24, 120, 2.4)
    for x in (-3.12, 3.22):
        b.boxes(np.c_[np.full(len(yy), x), yy, np.full(len(yy), 6.545)], [[.42, .041, .041]], L["zinc"], .002)
        for s in (-1, 1):
            b.cyls(np.c_[np.full(len(yy), x + s * .19), yy, np.full(len(yy), 6.52)], np.c_[np.full(len(yy), x + s * .19), yy, np.full(len(yy), 7.2)], .005, L["zinc"], 6)
    b.object("pipes")
