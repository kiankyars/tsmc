"""Shot 1, exterior: blue hour over the fab campus, then the long fall to the main roof. Unit = 1 m."""
import math, os, time
import numpy as np
import bpy
from mathutils import Matrix, Vector
from fab.core import bake_camera
from fab.geo import Build, instances
from . import exterior_plan as P, exterior_sky as sky, exterior_mats as mats, exterior_ground as ground, exterior_bld as bld, exterior_roof as roof, exterior_life as life, exterior_lake as lake, exterior_plant as plant, exterior_steam as steam, exterior_terrace as terrace, exterior_hatch as hatch

F0, F1 = P.F0, P.F1


def grade(f):
    """The iris opens as the bright campus leaves the frame and the darker roof takes over. In the shaft everything but the exposure becomes the next shot's; its lamps are scaled instead, so nothing dims."""
    g = dict(exposure=float(.9 + (P.STOPS - .9) * P.smooth(f, 135, 205)), look="AgX - High Contrast", sat=1.06, bloom=.062, bloom_radius=1.0, streak=.03, vignette=.12, grain=.007)
    if f > P.F1 - 14:
        j = hatch.joint(); w = float(P.smooth(f, P.F1 - 14, P.F1 - 1))
        for k in ("sat", "bloom", "bloom_radius", "vignette", "grain"): g[k] = g[k] * (1 - w) + j[k] * w
        g["streak"] *= 1 - w
        if f > P.F1 - 5: g["look"] = j["look"]
    return g


META = dict(name="exterior", frames=(F0, F1), spp=16, mblur=True, grade=grade)

# which roof kit goes where: block -> (kit, quarter turns, mirrored)
KITS = dict(M=("H", 0, False), E1=("A", 1, False), E2=("B", 1, False), E3=("B", 3, False), E4=("A", 3, False), W1=("B", 1, True), N2=("A", 2, False), N3=("B", 0, False), P1=("A", 0, True), P2=("B", 2, False))


NEAR_ROOFS = ("M", "E1", "E2", "W1", "N2", "E3")


def kit_matrix(blk, turns, mirror):
    """Kit space (250 x 186) onto a block footprint."""
    (x0, x1), (y0, y1) = blk["x"], blk["y"]; c = Vector(((x0 + x1) / 2, (y0 + y1) / 2, blk["z"]))
    return Matrix.Translation(c) @ Matrix.Rotation(turns * math.pi / 2, 4, "Z") @ Matrix.Diagonal((-1 if mirror else 1, 1, 1, 1)) @ Matrix.Translation((-roof.LU / 2, -roof.LV / 2, 0))


def roofs(T):
    T["deck"], T["deckh"] = roof.deck_mat("roof_deck"), roof.deck_mat("roof_deck_hero", hero=True); T["skin"] = mats.concrete("roof_skin", (.27, .262, .245), .45, .85); T["cover"] = mats._paint("roof_cover", (.27, .285, .27), .5, .25)
    need = sorted({k for k, _, _ in KITS.values()}); made = {k: roof.kit(T, k, roof.PLANS[k], 40 + i, k == "H") for i, k in enumerate(need)}
    src = roof.parts(T); names = list(src); pos, rot, sc, idx, lamps = [], [], [], [], []
    for nm, (k, t, mir) in KITS.items():
        ob, place, L = made[k]; Mx = kit_matrix(P.FABS[nm], t, mir)
        o = bpy.data.objects.new(f"roof_{nm}", ob.data); o.matrix_world = Mx; bpy.context.scene.collection.objects.link(o)
        for (part, u, v, z, rz, s) in place:
            p = Mx @ Vector((u, v, z)); d = Mx.to_3x3() @ Vector((math.cos(rz), math.sin(rz), 0)); pos.append(p[:]); rot.append((0, 0, math.atan2(d.y, d.x))); idx.append(names.index(part))
            sc.append((s, 1, 1) if part in ("screen", "rail") else (s, -s if mir else s, s))
        for (u, v, z, nx, ny, kind) in L:
            p = Mx @ Vector((u, v, z)); d = Mx.to_3x3() @ Vector((nx, ny, 0)); lamps.append((*p, d.x, d.y, kind, nm))
    for ob, _, _ in made.values(): bpy.data.objects.remove(ob)
    instances("roof_parts", [src[n] for n in names], np.array(pos), np.array(rot), np.array(sc), np.array(idx)); return lamps


def build():
    t0 = time.time(); tick = lambda s: print(f"  {s:14s}{time.time() - t0:6.1f}s", flush=True)
    sc = bpy.context.scene; c = sc.cycles
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 4, 2, 2, 2, 16
    c.sample_clamp_indirect, c.sample_clamp_direct = 4.0, 60.0; c.volume_bounces = 2; sc.render.motion_blur_shutter = .5
    sky.world(); T = mats.make(); plant.mats(T); tick("materials")
    bld.LAMPS.clear(); bld.APRONS.clear(); bld.DOCKS.clear(); panels = []
    ground.land(T); path_lamps = lake.bowl(T); lake.pond(T); _, S = ground.network(T); S.lamps += [(x, y, 0.0, z, "bollard") for x, y, z in path_lamps]; tick("ground")
    b, bi = Build(), Build()
    for i, (nm, blk) in enumerate(P.FABS.items()):
        (bld.patch_walls if nm in ("P1", "P2") else bld.fab_walls)(b, bi, T, blk, 60 + i)
        if nm == "M":                                                              # the sheet that closes this building just under its roof would lie across our shaft: it goes below the ceiling field
            for q in b.V:
                if len(q) == 4 and np.allclose(q[:, 2], blk["z"] - .6): q[:, 2] = P.RIM - 19.2
    b.object("fabs"); bi.object("fab_rooms"); tick("fabs")
    b, bi = Build(), Build(); bld.slab(b, bi, T); bld.office(b, bi, T); terrace.build(b, T, bld.LAMPS); bld.canopy(b, bi, T, panels)
    bld.bridge(b, bi, T, (82, 104), (174.2, 128), 11, 13.2, 20.6, 1, legs=1); bld.bridge(b, bi, T, (205, 157.8), (205, 208.2), 14, 14, 24, 2); bld.bridge(b, bi, T, (268, -142), (268, -92), 16, 20, 34, 3); bld.bridge(b, bi, T, (360, 24), (408, 24), 12, 22, 34, 4); bld.bridge(b, bi, T, (236, 268), (300, 268), 9, 13, 22, 5, legs=1); bld.bridge(b, bi, T, (-36, 262), (-14, 262), 8, 13, 22, 6)
    b.object("offices"); bi.object("office_rooms"); tick("offices")
    rl = roofs(T); tick("roofs")
    src = plant.parts(T); names = list(src); place, fans, vents, ul = [], [], [], []; b = Build()
    for i, (nm, blk) in enumerate(P.CUPS.items()): v = plant.cup(b, T, blk, place, fans, ul, 80 + i, 1 if nm != "B" else -1); vents += [(*q, nm) for q in v]; ul += [(x + 5.4, y - 5.0, z - 3.4, 0, 0, "up") for x, y, z in v]
    plant.gasyard(b, T, place, ul); plant.construction(b, T, ul); place += plant.lots(b, T, ul); b.object("plant"); b = Build(); plant.pylons(b, T); plant.gasworks(b, T); b.object("far_plant")
    instances("plant_parts", [src[n] for n in names if n != "fan"], np.array([q[1:4] for q in place]), np.array([(0, 0, q[4]) for q in place]), np.array([q[5] for q in place]), np.array([[n for n in names if n != "fan"].index(q[0]) for q in place]))
    fa = np.array(fans); life.spinning("fans", src["fan"], fa[:, :3], fa[:, 3], fa[:, 4]); rng = np.random.default_rng(2)
    steam.plumes(T, [(x, y, z, (.37 * k + .11) % 1.0, 1.0 if nm == "A" else 1.12) for k, (x, y, z, nm) in enumerate(vents)], math.radians(9)); tick("plant")
    ft, fl, occ = plant.fields(T, life.field_blocked(S)); tick("fields")
    life.lamp_posts(T, S); life.traffic(T, S); tick("traffic")
    life.plant(T, S, ft, occ); tick("plants")
    life.city(T); tick("city")
    lit = lambda q: q[6] in NEAR_ROOFS and (q[5] != "rack" or q[6] in ("M", "E1", "W1", "E2"))
    life.lights(T, S, panels, ul, bld.LAMPS, far=[q[:6] for q in rl if not lit(q)], farm=fl); rig = bpy.data.collections["rig"]; roof.lights(T, rig, [q for q in rl if lit(q)]); hatch.build(T, rig); lake.light_ring(T, rig); lake.fog(T)
    sky.mountains(); sky.haze(); tick("haze")
    camera(); tick("done")


def camera():
    mv = P.Move(); sc = bpy.context.scene
    for f, v in ((1, .5), (90, .5), (165, .36), (205, .30), (222, .24), (232, .19), (236, .17), (240, .16)): sc.render.motion_blur_shutter = v; sc.render.keyframe_insert("motion_blur_shutter", frame=f)         # half a frame for the glide, crisper once the roof rushes by, crispest through the hatch, like the next shot
    def cam(f):
        st = mv(f); R, _ = P.view_matrix(st); q = Matrix(R.T.tolist()).to_quaternion()
        d = st["fw"]; z = st["loc"][2]; floor = P.ROOF * float(P.smooth(f, 95, 150)) - 17.95 * float(P.smooth(f, 224, 238)); subj = (z - floor) / max(-d[2], .15)      # what the middle of the picture shows: the ground, the roof, the fan field below
        return dict(loc=st["loc"], quat=q, lens=st["lens"], subject=max(subj, .3))
    if os.environ.get("EXT_CAM"):                                              # look-dev: "x,y,z,lookx,looky,lookz,lens"
        v = [float(q) for q in os.environ["EXT_CAM"].split(",")]; bake_camera(lambda f: dict(loc=v[:3], look=v[3:6], lens=v[6], subject=50.0), F0, F1, unit_m=1.0, clip=(.05, 60000)); return
    bake_camera(cam, F0 - P.PRE, F1, unit_m=1.0, clip=(.05, 60000))
