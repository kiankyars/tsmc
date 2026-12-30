"""Shot 3 of DESCENT: out of the ceiling, down the aisle, along with one carrier into the yellow zone, and on through the skin of the scanner.

Unit 1 m. cleanroom_plan = where and when, cleanroom_traffic = vehicle simulation, the other cleanroom_* files build the parts.
"""
import math
import os
import numpy as np
import bpy
from mathutils import Matrix
from fab.core import bake_camera, world_bg
from . import cleanroom_plan as P, cleanroom_traffic as T
from .cleanroom_kit import B, LIB, library, instances, place, animate


def grade(f):
    from . import cleanroom_light as CL
    y, k = CL.yellow(f), CL.inside(f)                                 # white world -> yellow world (its colours are made in cleanroom_light) -> the look of the next shot
    m = lambda a, b: a + (b - a) * k
    return dict(exposure=CL.exposure(f), wb=(1.0, 1.0, 1.0), look="AgX - High Contrast", sat=m(1.12 + 0.24 * y, 1.05), bloom=m(0.032, 0.085), bloom_radius=m(1.0, 1.15), streak=m(0.0, 0.05), vignette=m(0.14, 0.16), grain=0.010)


META = dict(name="cleanroom", frames=(P.F0, P.F1), spp=12, mblur=True, grade=grade)

# what stands where along the aisle: (side, y of the first tool, [types]); the rest is drawn at random
SECTIONS = {
    (1, -7.2): [("etch", 0), ("furnace", 0), ("cvd", 1), ("etch", 2)],
    (1, 7.2): [("cvd", 0), ("wet", 0), ("etch", 1), ("metro", 0)],
    (1, 21.6): [("metro", 1), ("stocker", 1), ("gas", 1), ("etch", 0)],      # around the hero pair: their places are in HERO_ROW
    (-1, 0.0): [("furnace", 1), ("etch", 0), ("cmp", 0), ("furnace", 2)],
    (-1, 14.4): [("implant", 0), ("cvd", 2), ("metro", 2), ("etch", 1)],
    (-1, 28.8): [("track", 0), ("metro", 0), ("track", 1), ("gas", 0)],
}


HERO_ROW = [P.SCN_Y0 + P.SCN_L + .06, P.SCN_Y0 + P.SCN_L + 1.78, 21.70, P.SCN_Y0 + P.SCN_L + 4.74]      # y where these four begin: gas cabinets before the track, the rest behind the scanner


def tools(seed=5):
    """Tools along the aisle and in the bays, FOUPs on their ports. -> list of port FOUP positions for the instancer."""
    from . import cleanroom_tools as TL
    r = np.random.default_rng(seed)
    lib = {}

    def get(kind, v):
        k = (kind, v if kind == "gas" else v % TL.VARIANTS[kind])
        if k not in lib:
            b, info = TL.TYPES[kind](k[1]); lib[k] = (b.mesh(f"tool_{kind}{k[1]}"), info)
        return lib[k]
    foups = []

    def put(kind, v, x, y, deg, tag=""):
        me, info = get(kind, v)
        a = math.radians(deg); c, s = math.cos(a), math.sin(a)
        place(me, f"{kind}{tag}", (x, y, 0), a, props={"tid": int(TL.ROW[kind] * 8 + r.integers(8))})
        for fx, fy, fz in info["foups"]:
            foups.append((x + fx * c - fy * s, y + fx * s + fy * c, fz, a))
        return info["w"]
    # rows along the aisle
    kinds_w = ["etch", "cvd", "wet", "furnace", "cmp", "metro", "implant", "stocker", "gas"]
    kinds_y = ["track", "metro", "stocker", "track", "etch", "gas", "cvd", "furnace"]
    for side, opens in ((1, P.BAYS_R), (-1, P.BAYS_L)):
        for y0, y1 in zip(opens, opens[1:]):
            a, e = y0 + P.BAY_OPEN, y1 - .74
            if a > 215:
                continue
            seq = SECTIONS.get((side, round(a, 1)))
            if seq is None:
                seq, left = [], e - a
                while left > 1.4:
                    ks = [k for k in (kinds_w if a < 20 else kinds_y) if get(k, 0)[1]["w"] < left and (not seq or seq[-1][0] != k)]
                    if not ks:
                        break
                    k = ks[r.integers(len(ks))]; v = int(r.integers(TL.VARIANTS[k])); seq.append((k, v)); left -= get(k, v)[1]["w"] + .02
            widths = [get(k, v)[1]["w"] for k, v in seq]
            gap = (e - a - sum(widths)) / max(1, len(seq))
            y = a + .5 * gap
            for i, ((k, v), w) in enumerate(zip(seq, widths)):
                if side > 0 and abs(a - 21.6) < .01:
                    y = HERO_ROW[i]
                if side > 0:
                    put(k, v, P.XF, y + w, -90)
                else:
                    put(k, v, -P.XF, y, 90)
                y += w + gap
    # rows behind the scanner, either side of the oval
    for x, deg, seq in ((10.96, 90, (("track", 1), ("metro", 1), ("track", 0), ("cvd", 0), ("metro", 0), ("track", 1), ("etch", 0), ("track", 0))), (14.04, -90, (("track", 0), ("stocker", 1), ("track", 1), ("metro", 2), ("furnace", 0), ("track", 0), ("track", 1)))):
        y = 23.0
        for k, v in seq:
            w = get(k, v)[1]["w"]
            if y + w < 46.6:
                put(k, v, x, y if deg > 0 else y + w, deg, "_oval"); y += w + .06
    # the hero pair: track whose last port is free, then the scanner with its service window and a bridge crane above
    b, info = TL.track(0, hero=(0, 0, 1, 0, 1)); top = P.TRACK_TOP
    place(b.mesh("tool_hero_track"), "hero_track", (P.XF, top, 0), math.radians(-90), props={"tid": 57})
    for fx, fy, fz in info["foups"]:
        foups.append((P.XF + fy, top - fx, fz, math.radians(-90)))
    b, info = TL.scanner(P.SCN_L, win=(P.SEAM_Y - P.SCN_Y0, P.WIN_Z, P.WIN_W, P.WIN_H), zc=P.Z_CEIL); place(b.mesh("tool_scanner"), "scanner", (P.XF, P.SCN_Y0 + info["w"], 0), math.radians(-90))
    TL.bridge_crane((4.98, 7.66), P.SCN_BAY).object("crane")
    for k, x in enumerate((-4.38, -1.46, 1.46)):                          # stockers close the far end of the aisle
        put("stocker", k, x, 229.6, 0, "_end")
    # bays: rows on both sides of the loop
    from .cleanroom_room import bays, WALL_L, WALL_R
    for side, c in bays():
        if c > 150 or c < -14:
            continue
        for up in (1, -1):
            x = 17.8 if side > 0 and ((abs(c - 19.8) < .1 and up > 0) or (abs(c - 48.8) < .1 and up < 0)) else 8.5      # room for the oval
            while x < 41:
                pool = ("etch", "cvd", "wet", "furnace", "cmp", "metro", "implant") if c < 20 else ("track", "metro", "etch", "cvd", "furnace")
                k = pool[r.integers(len(pool))]; v = int(r.integers(TL.VARIANTS[k])); w = get(k, v)[1]["w"]
                yy = c + up * 1.64
                if up > 0:                                             # front faces -y
                    put(k, v, side * x if side > 0 else -x - w, yy, 0)
                else:
                    put(k, v, x + w if side > 0 else -x, yy, 180)
                x += w + r.uniform(.03, .5)
    return np.array(foups)


def racks(seed=9):
    """Side-track buffers with parked carriers."""
    from . import cleanroom_tools as TL
    r = np.random.default_rng(seed)
    b, info = TL.side_rack(4); me = b.mesh("side_rack"); out = []
    spots = [(-1.94, y, 90) for y in (5.4, 7.7, 13.0, 19.6, 28.4, 30.7, 45.2, 47.5, 62.0, 69.0)] + [(1.94, y, -90) for y in (62.5, 64.8, 76.4, 78.7, 90.0, 92.3)] + [(-1.94, y, 90) for y in np.arange(72.0, 140, 9.0)]
    for x, y, deg in spots:
        a = math.radians(deg); c, s = math.cos(a), math.sin(a)
        place(me, "rack", (x, y, 0), a)
        for fx, fy, fz in info["foups"]:
            if r.random() < .72:
                out.append((x + fx * c - fy * s, y + fx * s + fy * c, fz, a))
    return np.array(out)


def traffic():
    """Vehicles: one object each, keyed on every frame from the simulation."""
    from . import cleanroom_vehicle as V
    d = T.load(); pos = d["pos"]; n = pos.shape[1]; fr = np.arange(len(pos))
    me = V.meshes(); hero = d["hero"]
    r = np.random.default_rng(1)
    for i in range(n):
        p = pos[:, i]
        if p[:, 1].max() < -16 or p[:, 1].min() > 230:
            continue
        hoist = i == hero or d["drop"][:, i].max() > 0
        key = "body" if hoist else (f"loaded{i % 3}" if d["loaded"][i] else "empty")
        ob = place(me[key], f"v{i:03d}", props={"vid": int(d["ident"][i]) % 256, "vdisp": int(r.integers(32))})
        rot = np.zeros((len(p), 3)); rot[:, 2] = p[:, 3]
        animate(ob, fr, loc=p[:, :3], rot=rot)
        if not hoist:
            continue
        dr = d["drop"][:, i]
        q = p[:, :3].copy(); q[:, 2] += V.Z_FOUP - dr
        q[:, 1] += .0022 * np.sin(fr / 24 * 2 * math.pi / 3.4 + i) * np.clip(dr / 1.2, 0, 1) * (1 - np.clip((dr - T.P.LIFT + .25) / .2, 0, 1))      # a few millimetres of swing
        h = place(me["hand"], f"hand{i:03d}"); animate(h, fr, loc=q, rot=rot)
        t = p[:, :3].copy(); t[:, 2] += V.BELT_TOP
        ln = V.BELT_TOP - (V.Z_FOUP + V.HAND_TOP) + dr
        s = np.ones((len(p), 3)); s[:, 2] = np.maximum(ln, .02)
        w = place(me["belts"], f"belts{i:03d}"); animate(w, fr, loc=t, rot=rot, scale=s)
        # the drop bars swing clear just before the hoist starts
        if i == hero:
            op = P.smooth(fr, P.LOWER_F[0] - 8, P.LOWER_F[0] - 1)
        else:
            st = np.argmax(dr > 0) if (dr > 0).any() else 0
            op = P.smooth(fr, st - 9, st - 1) if dr[0] == 0 else np.ones(len(fr))
        for sg in (1, -1):
            off = np.stack([-np.sin(p[:, 3]), np.cos(p[:, 3])], 1) * (sg * .235 * op)[:, None]
            bl = p[:, :3].copy(); bl[:, :2] += off
            rb = rot.copy(); rb[:, 2] += 0 if sg > 0 else math.pi
            bar = place(me["bar"], f"bar{i:03d}{sg}"); animate(bar, fr, loc=bl, rot=rb)
    runs, full = T.Loop().run()
    for k, (p, f) in enumerate(zip(runs, full)):
        ob = place(me[f"loaded{k % 3}" if f else "empty"], f"o{k}", props={"vid": 230 + k, "vdisp": int(r.integers(32))}); rot = np.zeros((len(p), 3)); rot[:, 2] = p[:, 3]
        animate(ob, fr, loc=p[:, :3], rot=rot)
    return d


def hero_leds():
    """PRESENT and PLACED light up when the carrier lands on the middle port."""
    from . import cleanroom_mats as cm
    m = cm.glow("led_hero", (0.10, 1.0, 0.25), 7, sample=False)
    e = next(n for n in m.node_tree.nodes if n.type == "EMISSION")
    for f, v in ((P.F0, 0), (P.LED_F, 0), (P.LED_F + 1, 7)):
        e.inputs[1].default_value = v; e.inputs[1].keyframe_insert("default_value", frame=f)
    b = B()
    for k in (0, 1):
        y = P.STOP_Y + .147 - .042 * k                                 # the port frame runs towards -y
        b.cyls([[P.XF - .0178, y, 1.398]], [[P.XF - .0140, y, 1.398]], .0050, m, 12)
    with b.at(P.XF, P.STOP_Y, 0, r=-90):                              # and the small one above the button on the table
        with b.at(.181, -.444, 0, r=39.9):
            b.boxes([[-.016, -.0052, .819]], [[.010, .001, .0035]], m, 0)
    b.object("hero_leds")


def foup_instances(points):
    from .cleanroom_foup import foup
    src = []
    for i, (h, wf) in enumerate((("white", 25), ("black", 25), ("white", 21))):
        b = B(); foup(b, tag=i + 5, handle=h, wafers=wf, seed=i + 9); src.append(b.object(f"foup_src{i}"))
    r = np.random.default_rng(3); n = len(points)
    rot = np.zeros((n, 3)); rot[:, 2] = points[:, 3]
    instances("foups", src, points[:, :3], rot, index=r.integers(0, 3, n))


def quat(c):
    rt, up, fw = P.basis(c)
    return Matrix((rt, up, -fw)).transposed().to_quaternion()


def camera(f):
    c = P.camera(f)
    ff = float(np.clip(f, P.F0 - 1, P.F1 + 1))
    # what the lens is focused on: far floor, then the aisle, the hero from the moment we begin to turn to it, the landed carrier, the window, the light behind it
    hero = float(np.linalg.norm(P.hero_target(ff) - c["loc"])); fw = P.basis(c)[2]
    k = float(P.smooth(ff, 46, 74)); q = float(P.smooth(ff, P.LOWER_F[1] + 2, P.LOWER_F[1] + 16)); r = float(P.smooth(ff, P.LOWER_F[1] + 12, P.F1 - 18))
    port = max(.35, float((P.PORT - c["loc"]) @ fw)); star = float(np.linalg.norm(P.STAR - c["loc"]))
    mix = lambda a, b, t: math.exp((1 - t) * math.log(a) + t * math.log(b))
    foc = mix(mix(mix(9.0, hero, k), port, q), star, r)
    top = 1 - float(P.smooth(ff, 20, 46)); foc = foc * (1 - top) + 5.0 * top
    fst = mix(mix(5.6, 1.5, k), 2.2, float(P.smooth(ff, 88, 133))); fst = mix(mix(fst, 4.0, q), 24.0 / (2 * .8865 * P.VES_K * 1e3), r) + 5.0 * top      # at the end the iris of the next shot
    return dict(loc=c["loc"], quat=quat(c), lens=c["lens"], focus=foc, fstop=fst, subject=foc)


def build():
    from . import cleanroom_rails as RL, cleanroom_room as RM
    sc = bpy.context.scene
    os.environ.setdefault("CYCLES_METAL_GROW_PERCENT", "10")          # Cycles doubles the number of paths in flight while it sees free memory; 4 million are enough: 2 GB less, the same picture
    if os.environ.get("CR_STATS"):
        from . import cleanroom_stats; cleanroom_stats.on()
    library()
    RM.build()
    RL.build()
    pts = [tools()]; pts.append(racks())
    foup_instances(np.concatenate(pts))
    traffic(); hero_leds()
    from . import cleanroom_mats as cm
    cm.melt(LIB["laserglass"], P.F0 - 1, P.F1 + 1, 235, 246)          # the lens goes through this pane at 247
    try:                                                              # made from the parts of the next shot: if those are being changed, the rest of this shot must still render
        from . import cleanroom_vessel; cleanroom_vessel.build()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[vessel] NOT BUILT, the way out is empty: {e!r}")
    bake_camera(camera, P.F0, P.F1, unit_m=1.0, clip=(.01, 600))
    c = sc.cycles
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces = 5, 3, 4, 24
    c.sample_clamp_indirect = 6.0
    c.adaptive_threshold = 0.022
    world_bg().inputs[1].default_value = 0
