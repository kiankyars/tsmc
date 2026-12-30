"""Puts the computed gas pictures (source_nova) into the scene: a sheet of pure added light at the distance of the plasma, fixed to the camera.

Things nearer than the plasma cover it, things behind shine through. Pictures are cached per frame under a name made from everything they depend
on, so a change of camera, timing or look recomputes only what changed. Costs no render time worth mentioning."""
import hashlib, inspect, os, time
from pathlib import Path
import numpy as np
from . import source_nova as N, source_time as T

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work/assets/source"
READY = None                                             # frame -> picture, filled by source_prepare before the scene is built


def _tag(f, w):
    eye, x, y, z, tw = N.lens(f)
    k = repr([w, [np.round(v, 7).tolist() for v in (eye, x, y, z)], round(tw, 7), N.shots(f), [np.round(v, 6).tolist() for v in N.sun(f)]]) + repr((N.LOBE.tolist(), N.IN)) + "".join(inspect.getsource(q) for q in (N.bubble, N._lop, N._tracks, N.tracks, N.star, N.plate, N.zoom))
    return hashlib.sha1(k.encode()).hexdigest()[:12]


def pictures(frames, w=960, log=True):
    """Make sure every frame has its picture of the given width -> {frame: path}. Keeps the newest one per frame and width."""
    from fab.look import write_exr
    OUT.mkdir(parents=True, exist_ok=True); h = round(w * 1080 / 2560); d, t0, n = {}, time.time(), 0
    for f in frames:
        p = OUT / f"gas{w}_{f:05d}_{_tag(f, w)}.exr"; d[f] = p
        if not p.exists():
            for old in OUT.glob(f"gas{w}_{f:05d}_*.exr"): old.unlink(missing_ok=True)
            tmp = OUT / f".tmp{os.getpid()}_{f}.exr"; write_exr(tmp, N.plate(float(f), w, h)); os.replace(tmp, p); n += 1
    if n and log: print(f"  [nova] {n} gas pictures {w} wide in {time.time() - t0:.0f}s", flush=True)
    return d


def add(cam, expo, frames=None):
    """expo(f): exposure of the finished picture in stops; the gas is given as it should look after exposure."""
    import bpy
    pics = READY if READY is not None else pictures(frames or [f for f in range(T.F0, T.F1 + 1) if N.shots(float(f))])
    if not pics: return None
    a, b = min(pics), max(pics)
    seq = OUT / f"seq_{hashlib.sha1(repr(sorted(pics.items())).encode()).hexdigest()[:10]}"
    if not (seq / f"g_{b:05d}.exr").exists():
        from fab.look import write_exr
        seq.mkdir(parents=True, exist_ok=True); black = seq / "black.exr"; write_exr(black, np.zeros((8, 16, 3), np.float32))
        for f in range(a, b + 1):
            l = seq / f"g_{f:05d}.exr"
            if not l.exists(): os.link(pics.get(f, black), l)
    im = bpy.data.images.load(str(seq / f"g_{a:05d}.exr")); im.source = "SEQUENCE"; im.colorspace_settings.name = "Linear Rec.709"
    m = bpy.data.materials.new("nova"); nt = m.node_tree; L, K = nt.nodes, nt.links; L.clear()
    tx = L.new("ShaderNodeTexImage"); tx.image = im; tx.interpolation = "Cubic"; tx.extension = "CLIP"
    u = tx.image_user; u.frame_start, u.frame_duration, u.frame_offset, u.use_auto_refresh = a, b - a + 1, a - 1, True
    co = L.new("ShaderNodeTexCoord"); K.new(co.outputs["UV"], tx.inputs["Vector"])
    e, tr, ad, out = L.new("ShaderNodeEmission"), L.new("ShaderNodeBsdfTransparent"), L.new("ShaderNodeAddShader"), L.new("ShaderNodeOutputMaterial")
    bw, m1, m2 = L.new("ShaderNodeRGBToBW"), L.new("ShaderNodeMath"), L.new("ShaderNodeMath"); m1.operation, m2.operation = "MULTIPLY_ADD", "DIVIDE"     # bright gas drowns what is behind it, so the machine does not
    m1.inputs[1].default_value, m1.inputs[2].default_value, m2.inputs[0].default_value = 12.0, 1.0, 1.0                                                 # show through like a double exposure
    K.new(tx.outputs["Color"], bw.inputs[0]); K.new(bw.outputs[0], m1.inputs[0]); K.new(m1.outputs[0], m2.inputs[1])
    lp, m3 = L.new("ShaderNodeLightPath"), L.new("ShaderNodeMath"); m3.operation = "MULTIPLY"     # for the lens only, in the shader as well as by the object's flags
    K.new(lp.outputs["Is Camera Ray"], m3.inputs[1]); K.new(m3.outputs[0], e.inputs[1])
    m4, m5 = L.new("ShaderNodeMath"), L.new("ShaderNodeMath"); m4.operation, m5.operation = "SUBTRACT", "MAXIMUM"; m4.inputs[0].default_value = 1.0; K.new(lp.outputs["Is Camera Ray"], m4.inputs[1])
    K.new(m2.outputs[0], m5.inputs[0]); K.new(m4.outputs[0], m5.inputs[1])
    K.new(m5.outputs[0], tr.inputs[0]); K.new(tx.outputs["Color"], e.inputs[0]); K.new(e.outputs[0], ad.inputs[0]); K.new(tr.outputs[0], ad.inputs[1]); K.new(ad.outputs[0], out.inputs[0]); m.cycles.emission_sampling = "NONE"
    me = bpy.data.meshes.new("nova"); h = 1080 / 2560
    me.from_pydata([(-1, -h, 0), (1, -h, 0), (1, h, 0), (-1, h, 0)], [], [(0, 1, 2, 3)]); uv = me.uv_layers.new(name="UVMap")
    for i, q in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[i].uv = q
    me.materials.append(m); ob = bpy.data.objects.new("nova", me); bpy.context.scene.collection.objects.link(ob); ob.parent = cam
    for k in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_transmission", "visible_volume_scatter"): setattr(ob, k, False)
    for f in range(T.F0 - 1, T.F1 + 2):
        m2.inputs[0].default_value = T.machine(f); m2.inputs[0].keyframe_insert("default_value", frame=f)
        s = N.shots(float(f)); c = T.cam(f); eye, x, y, z, tw = N.lens(f)
        d = max(1e-3, float((eye - np.asarray(s[-1][0])) @ z)) if s else c["subject"]
        d += float(np.interp(f, [T.F_MAIN + 1, T.F_MAIN + 2], [.26, 0]))                                              # behind the whole sheet of tin while there is one
        ob.location = (0, 0, -d); ob.scale = (d * tw, d * tw, 1); on = a <= f <= b and bool(s)
        ob.keyframe_insert("location", frame=f); ob.keyframe_insert("scale", frame=f)
        ob.hide_render = not (on and f in pics); ob.keyframe_insert("hide_render", frame=f)
        m3.inputs[0].default_value = 2.0 ** -expo(f) if on else 0.0; m3.inputs[0].keyframe_insert("default_value", frame=f)
    return ob
