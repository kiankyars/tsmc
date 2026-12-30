"""The light source behind the service window: the vessel of the next shot, made from that shot's own parts (cleanroom_vessel_*.py, taken over from it), a little larger than life.

Our last three frames stand where its first three do, so bowl, ring, fins and star are the same picture there and the cut carries them across."""
import math
import numpy as np
import bpy
from mathutils import Matrix
from . import cleanroom_plan as P, cleanroom_light as CL, cleanroom_mats as cm
from . import cleanroom_vessel_mats as S, cleanroom_vessel_glow as G, cleanroom_vessel_parts as SP, cleanroom_vessel_time as T

K = P.VES_K
EXPO, BLAZE = -.95, .30                     # exposure of the next shot in its first frames, brightness of its cap there


def _place(objects):
    """From millimetres around the light to our room. Bump depth is measured in the room, so it shrinks too."""
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = P.SIDE * K, (0, 0, K), -P.AXIS * K, P.STAR
    done = set()
    for ob in objects:
        ob.matrix_world = Matrix(M.tolist()) @ ob.matrix_world
        for m in getattr(ob.data, "materials", []) or []:
            if m and m.name not in done:
                done.add(m.name)
                for n in m.node_tree.nodes:
                    if n.type == "BUMP":
                        n.inputs["Distance"].default_value *= K


def _parts():
    """The vessel without its narrow end cap, where our lens comes in, and without the small stop in front of the star. The cap is there for mirrors
    only: its violet shine draws the edges of the dark ring in the next shot. A black sleeve around it all keeps the yellow room out of the gaps."""
    if_cap = SP.if_cap; SP.if_cap = lambda g, m: None
    before = set(bpy.data.objects)
    try:
        m = S.materials(); S.vessel(m)
    finally:
        SP.if_cap = if_cap
    g = SP.Rig(); if_cap(g, m); cap = g.object("if_cap"); cap.visible_camera = cap.visible_shadow = False
    for k in ("cap", "bowl", "hole_ring"):                                   # their patterns are drawn in millimetres around the axis
        nt = m[k].node_tree; tc = nt.nodes.new("ShaderNodeTexCoord")
        for l in [l for l in nt.links if l.from_node.type == "NEW_GEOMETRY" and l.from_socket.name == "Position"]:
            nt.links.new(tc.outputs["Object"], l.to_socket)
    for f in range(P.F0 - 1, P.F1 + 2):
        m["cap_s"].default_value = BLAZE * 2.0 ** -CL.exposure(f); m["cap_s"].keyframe_insert("default_value", frame=f)
    b = bpy.data.materials.new("sleeve"); t = cm.NT(b.node_tree); t.N.clear(); out, e = t.node("ShaderNodeOutputMaterial"), t.node("ShaderNodeEmission")
    e.inputs[0].default_value, e.inputs[1].default_value = (0, 0, 0, 1), 0.0; t.L.new(e.outputs[0], out.inputs[0]); b.cycles.emission_sampling = "NONE"
    z0, z1 = SP.VANE0, SP.VANE1; g = SP.Rig()
    g.lathe([(205.0, z1 + 12), (float(SP.r_wall(z1)) + 9, z1 + 6)] + [(float(SP.r_wall(z)) + 6, float(z)) for z in np.linspace(z1 - 4, z0 + 1, 14)] + [(441.0, z0 - 2), (441.0, -430.0)], b, segs=128)
    g.object("sleeve")
    new = [o for o in bpy.data.objects if o not in before]
    placed = {o for c in bpy.data.collections if not c.name.endswith("_src") for o in c.objects}
    src = {o for c in bpy.data.collections for o in c.objects if any(c.name == q.name for r in bpy.data.collections if r.name.endswith("_src") for q in r.children)}
    top = [o for o in new if o not in src]
    _place(top)
    return new, top


def _lights(gain):
    """Star, violet glow and the two droplet lamps."""
    out = []
    at = lambda p: P.STAR + K * (p[0] * P.SIDE - p[2] * P.AXIS + p[1] * np.array([0, 0, 1.0]))
    for name, col, r, e in (("star", (1.0, .955, 1.0), .5, 1.0), ("glow", (.95, .42, .95), 7.0, .40)):
        o = S.lamp(name, col, r * K); o.data.energy = S.P0 * e * K * K * gain; o.location = P.STAR; out.append(o)
    from fab.core import look_quat
    for a, pw in ((.72 * math.pi, 1.0), (1.52 * math.pi, .55)):
        l = bpy.data.lights.new("illum", "SPOT"); l.color = (.80, .92, 1.0); l.energy = 2.2e6 * pw * K * K * gain; l.spot_size = math.radians(34); l.spot_blend = .7; l.shadow_soft_size = 9 * K
        l.cycles.use_multiple_importance_sampling = False
        o = bpy.data.objects.new("illum", l); bpy.context.scene.collection.objects.link(o)
        o.location = at((330 * math.cos(a), 330 * math.sin(a), 58.0)); o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_quat(o.location, at((0, 0, 40.0))); out.append(o)
    return out


def _glow():
    """The star itself, its glow and the picture of both in the bowl: the same clouds as in the first frames of the next shot."""
    gs = G.gaussians
    cl = dict(core=G.Cloud("core", gs([(.10, 1.0, (.96, .95, 1.0)), (.18, .16, (.84, .84, 1.0)), (.30, .022, (.64, .62, 1.0)), (.48, .003, (.56, .40, 1.0))]), far_mirror=True, mirror=0, wobble=.20, wobble_scale=1.3, seed=5.0),
              halo=G.Cloud("halo", gs(T.HALO), wobble=.10, seed=2.0, mirror=0),
              halo_m=G.Cloud("halo_m", gs([(.055, .05, (.50, .44, 1.0)), (.13, .06, (.56, .31, 1.0)), (.28, .045, (.95, .33, .85)), (.52, .012, (.52, .15, .95))]), mirror=.045, camera=False),
              glare=G.Cloud("glare", gs([(.018, 1.0, (1, .95, 1)), (.055, .030, (.95, .82, 1.0)), (.15, .0015, (.80, .62, 1.0))]), mirror=0),
              veil=G.Cloud("veil", gs([(.055, .567, (.95, .82, 1.0)), (.16, .089, (.80, .62, 1.0)), (.42, .017, (.72, .50, 1.0))]), mirror=0))
    for c in cl.values():
        for n in c.mat.node_tree.nodes:
            if n.type == "MATH" and n.operation == "GREATER_THAN" and abs(n.inputs[1].default_value - 100.0) < 1e-6:
                n.inputs[1].default_value = 100.0 * K
    look = {"core": (3.2, 5200.0), "halo": (26.0, 74.8), "halo_m": (26.0, 74.8)}      # radius mm, brightness in the finished picture
    for f in range(P.F0 - 1, P.F1 + 2):
        e = 2.0 ** -CL.exposure(f); on = f >= P.LOWER_F[0]
        for k, (r, s) in look.items():
            cl[k].key(f, r * K, s * e if on else 0.0, tuple(P.STAR), boil=.02 * (f - P.F1 + 3))
        d = np.asarray(P.camera(f)["loc"], float) - P.STAR; g = float(P.smooth(f, P.LOWER_F[1] + 8, P.F1 - 18))      # veil of light around the star in the lens: takes over from the glow in the port
        for k, v, a in (("glare", 7.33, .60), ("veil", .673, .56)):
            cl[k].key(f, .42 * (1 - a) * float(np.linalg.norm(d)), v * g * e, tuple(P.STAR + a * d))
    return [c.ob for c in cl.values()]


def haze(name="port_haze"):
    """Glow of the gas as it shows in the open end: strongest where the line of sight passes close to the star, gone when the lens reaches the port."""
    m = bpy.data.materials.new(name); t = cm.NT(m.node_tree); t.N.clear()
    out, e, tr, ad, geo = (t.node("ShaderNode" + k) for k in ("OutputMaterial", "Emission", "BsdfTransparent", "AddShader", "NewGeometry"))
    to = t.v("SUBTRACT", tuple(P.STAR), geo.outputs["Position"]); I = geo.outputs["Incoming"]
    dot = t.node("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; t.L.new(to, dot.inputs[0]); t.L.new(I, dot.inputs[1])
    miss = t.node("ShaderNodeVectorMath"); miss.operation = "LENGTH"; t.L.new(t.v("SUBTRACT", to, t.v("SCALE", I, scale=dot.outputs["Value"])), miss.inputs[0]); r = miss.outputs["Value"]      # how far the ray misses the star
    g = lambda s: t.m("EXPONENT", t.m("MULTIPLY", t.m("POWER", t.m("DIVIDE", r, s), 2.0), -1.0))
    c = t.v("ADD", t.v("SCALE", (.86, .62, 1.0), scale=t.m("MULTIPLY", g(.045), 2.2)), t.v("SCALE", (.60, .165, .96), scale=t.m("ADD", t.m("MULTIPLY", g(.17), .75), t.m("MULTIPLY", g(.62), .42))))
    t.put(e.inputs[0], c); t.L.new(e.outputs[0], ad.inputs[0]); t.L.new(tr.outputs[0], ad.inputs[1]); t.L.new(ad.outputs[0], out.inputs[0])
    m.cycles.emission_sampling = "NONE"
    for f in range(P.F0 - 1, P.F1 + 2):
        e.inputs[1].default_value = 1.0 - float(P.smooth(f, P.LOWER_F[1] + 8, P.F1 - 18)); e.inputs[1].keyframe_insert("default_value", frame=f)
    return m


def _disc(name, mat, r, d, n=96):
    """Round sheet across the open end, d behind the flange, facing the lens."""
    a = np.arange(n) * 2 * math.pi / n; o = P.PORT + d * P.AXIS
    V = o + r * (np.cos(a)[:, None] * P.SIDE + np.sin(a)[:, None] * np.array([0, 0, 1.0]))
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], [list(range(n))]); me.materials.append(mat); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def build():
    gain = 2.0 ** (EXPO - CL.exposure(P.F1))
    new, top = _parts(); lamps = _lights(gain); glow = _glow()
    h = _disc("port_haze", haze(), .267, .012)
    for k in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_transmission", "visible_volume_scatter"):
        setattr(h, k, False)
    spill = _disc("port_spill", cm.oneway("port_spill", (.74, .39, 1.0), 10.5), .262, .020)      # what falls out of the port on the tunnel in front of it
    for k in ("visible_camera", "visible_glossy", "visible_shadow", "visible_transmission", "visible_volume_scatter"):
        setattr(spill, k, False)
    # the star lights its vessel only, and no lamp of the room is looked for in there: both would only be noise
    inside = bpy.data.collections.new("vessel_only")
    for o in new:
        if o.type == "MESH":
            inside.objects.link(o)
    for l in lamps:
        l.light_linking.receiver_collection = inside
    room = bpy.data.collections.new("not_in_vessel")
    for o in new:
        if o.type == "MESH":
            room.objects.link(o)
    for c in room.collection_objects:
        c.light_linking.link_state = "EXCLUDE"
    mine = set(new) | set(lamps) | set(glow) | {h}
    n = 0
    for o in bpy.data.objects:
        if o not in mine and o.type == "MESH" and any(m and _lamp(m) for m in o.data.materials):
            o.light_linking.receiver_collection = room; n += 1
    print(f"[vessel] {len(new)} parts, {n} lamps of the room kept out of it")


def _lamp(m):
    return m.node_tree and m.cycles.emission_sampling != "NONE" and any(n.type == "EMISSION" for n in m.node_tree.nodes)
