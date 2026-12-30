"""Scene setup, camera baking and rendering. Every shot module builds on this."""
import os as _os
_os.environ.setdefault("CYCLES_METAL_GROW_PERCENT", "10")      # Cycles doubles the number of light paths in flight while it sees free memory; without that 2 to 4 GB less, the same picture
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
FPS, W, H = 24, 2560, 1080


# ---------------------------------------------------------------- scene setup
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs = bpy.context.preferences
    prefs.edit.keyframe_new_interpolation_type = "LINEAR"
    cp = prefs.addons["cycles"].preferences
    cp.compute_device_type = "METAL"
    cp.refresh_devices()
    for d in cp.devices:
        d.use = d.type == "METAL"
    # Generic kernels are compiled once and cached; specialised ones cost minutes for every new scene.
    cp.kernel_optimization_level = os.environ.get("FAB_KERNELS", "OFF")        # the farm sets FULL: 17% faster per frame
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.fps = FPS
    r.use_persistent_data = True
    r.film_transparent = False
    r.filter_size = 1.5
    r.motion_blur_shutter = 0.5
    r.motion_blur_position = "CENTER"
    sc.view_settings.view_transform = "Raw"
    sc.sequencer_colorspace_settings.name = "sRGB"
    c = sc.cycles
    c.device = "GPU"
    c.use_light_tree = True
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.adaptive_min_samples = 16
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_use_gpu = True
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_quality = "HIGH"
    c.pixel_filter_type = "BLACKMAN_HARRIS"
    c.tile_size = 4096                                   # one tile per frame, so the denoiser never sees a seam
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 6, 3, 4
    c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = 6, 0, 12
    c.sample_clamp_indirect = 8.0
    c.sample_clamp_direct = 0.0
    c.blur_glossy = 0.5
    c.caustics_reflective = c.caustics_refractive = False
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    bg = world_bg()
    bg.inputs[0].default_value = (0, 0, 0, 1)
    bg.inputs[1].default_value = 0
    return sc


def world_bg():
    nt = bpy.context.scene.world.node_tree
    for n in nt.nodes:
        if n.type == "BACKGROUND":
            return n
    out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs[0], out.inputs[0])
    return bg


# --------------------------------------------------------------------- camera
def look_quat(loc, target, up=(0, 0, 1), roll=0.0):
    """Quaternion for a camera at loc looking at target; roll in radians."""
    z = (Vector(loc) - Vector(target)).normalized()
    u = Vector(up).normalized()
    if abs(z.dot(u)) > 0.99999:
        u = Vector((0, 1, 0)) if abs(z.y) < 0.9 else Vector((1, 0, 0))
    x = u.cross(z).normalized()
    y = z.cross(x)
    q = Matrix((x, y, z)).transposed().to_quaternion()
    return q @ Quaternion((0, 0, 1), roll)


def bake_camera(fn, f0, f1, unit_m=1.0, name="Cam", sensor=36.0, clip=(0.01, 1e5)):
    """fn(frame: float) -> dict(loc, look|quat, up?, roll?, lens(mm), focus?, fstop?, subject?).

    Keys every frame (plus one either side, so motion blur is right at the ends).
    `subject` is the distance to what the viewer is looking at, used for the scale bar.
    """
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    sc = bpy.context.scene
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    cd.sensor_width = sensor
    cd.clip_start, cd.clip_end = clip
    cd["unit_m"] = float(unit_m)
    prev = None
    for f in range(int(f0) - 1, int(f1) + 2):
        s = fn(float(f))
        loc = Vector(s["loc"])
        q = s["quat"] if "quat" in s else look_quat(loc, s["look"], s.get("up", (0, 0, 1)), s.get("roll", 0.0))
        if prev is not None and prev.dot(q) < 0:
            q = -q
        prev = q
        cam.location, cam.rotation_quaternion = loc, q
        cd.lens = s.get("lens", 28.0)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        cd.keyframe_insert("lens", frame=f)
        subj = s.get("subject", s.get("focus"))
        if subj is None:
            subj = (Vector(s["look"]) - loc).length if "look" in s else 1.0
        cd["subject"] = float(subj)
        cd.keyframe_insert('["subject"]', frame=f)
        if s.get("fstop"):
            cd.dof.use_dof = True
            cd.dof.focus_distance = s.get("focus", subj)
            cd.dof.aperture_fstop = s["fstop"]
            cd.dof.keyframe_insert("focus_distance", frame=f)
            cd.dof.keyframe_insert("aperture_fstop", frame=f)
    return cam


def smooth(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def spline(keys, tension=None):
    """C2 cubic spline through {frame: vector or number}. Use for camera moves (no kinks)."""
    from scipy.interpolate import CubicSpline
    ks = sorted(keys)
    v = np.array([np.atleast_1d(np.asarray(keys[k], float)) for k in ks])
    cs = CubicSpline(np.array(ks, float), v, bc_type="clamped" if tension == "clamped" else "natural")
    scalar = np.ndim(keys[ks[0]]) == 0

    def f(t):
        r = cs(np.clip(t, ks[0], ks[-1])) if tension == "clamped" else cs(t)
        return float(r[0]) if scalar else r
    return f


def logspline(keys):
    """Spline in log space, for anything that zooms over orders of magnitude."""
    g = spline({k: math.log(v) for k, v in keys.items()})
    return lambda t: math.exp(g(t))


# --------------------------------------------------------------------- render
def camera_info(frame, res):
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    cam = sc.camera.evaluated_get(dg)
    cd = cam.data
    P = cam.calc_matrix_camera(dg, x=res[0], y=res[1])
    V = cam.matrix_world.inverted()
    unit = float(sc.camera.data.get("unit_m", 1.0))
    subj = float(cd.get("subject", 1.0))
    return dict(frame=frame, view=[list(r) for r in V], proj=[list(r) for r in P], lens=cd.lens, sensor=cd.sensor_width,
                unit_m=unit, subject=subj, width_m=subj * cd.sensor_width / cd.lens * unit)


def render(frames, out, scale=1.0, spp=64, thr=None, crop=None, aux=False, mblur=False, seed=None, log=True, stop=None, raw=False):
    """Render frames to half-float EXR. aux=True writes depth and motion vectors only (one sample, instant shutter).
    raw=True keeps the noise and writes the denoiser's guide passes too, for post/gather.py.
    Skips frames already on disk, so an interrupted run just continues. stop() is asked before each frame: True ends the run early."""
    sc = bpy.context.scene
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r, c = sc.render, sc.cycles
    r.resolution_percentage = 100
    r.resolution_x, r.resolution_y = int(round(W * scale / 2) * 2), int(round(H * scale / 2) * 2)
    r.use_border = r.use_crop_to_border = crop is not None
    if crop:
        r.border_min_x, r.border_max_x = crop[0], crop[2]
        r.border_min_y, r.border_max_y = 1 - crop[3], 1 - crop[1]
    plan, c.samples = (spp, max(spp.values())) if isinstance(spp, dict) else ({}, spp)          # a plan gives every frame its own number of samples
    if thr is not None:
        c.adaptive_threshold = thr
    r.use_motion_blur = mblur
    vl = sc.view_layers[0]
    vl.use_pass_z = vl.use_pass_vector = aux
    vl.use_pass_combined = not aux
    s = r.image_settings
    if aux:
        r.use_motion_blur = False
        c.samples, c.use_adaptive_sampling, c.use_denoising = 1, False, False
        c.pixel_filter_type, r.filter_size = "BOX", 0.01
        if sc.camera and sc.camera.data.dof.use_dof:            # vectors must describe the sharp image
            sc.camera.data.dof.use_dof = False
        s.media_type = "MULTI_LAYER_IMAGE"
        s.file_format = "OPEN_EXR_MULTILAYER"
        s.exr_codec = "ZIP"
        s.color_depth = "16"
    elif raw:
        c.use_denoising = False
        vl.cycles.denoising_store_passes = True
        s.media_type = "MULTI_LAYER_IMAGE"
        s.file_format = "OPEN_EXR_MULTILAYER"
        s.exr_codec = "ZIP"
        s.color_depth = "16"
    else:
        s.media_type = "IMAGE"
        s.file_format = "OPEN_EXR"
        s.exr_codec = "ZIP"
        s.color_depth = "16"
        s.color_mode = "RGB"
    done = []
    for f in frames:
        p = out / f"{f:05d}.exr"
        if p.exists() and p.stat().st_size > 1000:
            done.append(p)
            continue
        if stop and stop():
            break
        t = time.time()
        sc.frame_set(f)
        c.seed = (f if f > 0 else f + 100000) if seed is None else seed          # Blender turns negative seeds into 0: the frames before the first one would all get the same noise
        if f in plan and not aux:
            c.samples = plan[f]
        tmp = out / f".tmp_{os.getpid()}_{f:05d}.exr"
        r.filepath = str(tmp)
        r.use_file_extension = False
        bpy.ops.render.render(write_still=True)
        (out / f"{f:05d}.json").write_text(json.dumps(camera_info(f, (r.resolution_x, r.resolution_y))))
        os.replace(tmp, p)
        done.append(p)
        if log:
            print(f"[frame {f}] {time.time() - t:.1f}s", flush=True)
    return done
