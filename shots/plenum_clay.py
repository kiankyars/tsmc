"""CPU sketch of the plenum shot: a small z-buffer rasteriser (numba, no Blender rendering) to judge the move, layout and
occlusion while the GPU queue is busy.

    .venv/bin/python -m shots.plenum_clay --frames 6,14,22,30,38,44,50 --scale .3
"""
import argparse, importlib, math, time
from pathlib import Path
import numpy as np
import numba as nb


@nb.njit(cache=True, fastmath=True)
def _raster(V, T, C, N, zbuf, ibuf, nbuf, fx, cx, cy, near, base):
    """V (n,3) camera space (x right, y up, z forward). T (m,3). C (m,) material ids. Flat normals N (m,3)."""
    h, w = zbuf.shape
    px = np.empty((4, 3))
    for t in range(T.shape[0]):
        a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
        if a[2] < near and b[2] < near and c[2] < near:
            continue
        # clip to the near plane
        k = 0
        tri = (a, b, c)
        for i in range(3):
            p, q = tri[i], tri[(i + 1) % 3]
            if p[2] >= near:
                px[k, 0], px[k, 1], px[k, 2] = p[0], p[1], p[2]; k += 1
            if (p[2] >= near) != (q[2] >= near):
                s = (near - p[2]) / (q[2] - p[2])
                px[k, 0], px[k, 1], px[k, 2] = p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]), near; k += 1
        for j in range(1, k - 1):
            x0, y0, z0 = cx + fx * px[0, 0] / px[0, 2], cy - fx * px[0, 1] / px[0, 2], 1 / px[0, 2]
            x1, y1, z1 = cx + fx * px[j, 0] / px[j, 2], cy - fx * px[j, 1] / px[j, 2], 1 / px[j, 2]
            x2, y2, z2 = cx + fx * px[j + 1, 0] / px[j + 1, 2], cy - fx * px[j + 1, 1] / px[j + 1, 2], 1 / px[j + 1, 2]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(ar) < 1e-9:
                continue
            xa, xb = max(0, int(math.floor(min(x0, x1, x2)))), min(w - 1, int(math.ceil(max(x0, x1, x2))))
            ya, yb = max(0, int(math.floor(min(y0, y1, y2)))), min(h - 1, int(math.ceil(max(y0, y1, y2))))
            if xb - xa > 4 * w or yb - ya > 4 * h:
                continue
            for y in range(ya, yb + 1):
                for x in range(xa, xb + 1):
                    X, Y = x + .5, y + .5
                    l1 = ((X - x0) * (y2 - y0) - (x2 - x0) * (Y - y0)) / ar
                    l2 = ((x1 - x0) * (Y - y0) - (X - x0) * (y1 - y0)) / ar
                    l0 = 1 - l1 - l2
                    if l0 < -1e-6 or l1 < -1e-6 or l2 < -1e-6:
                        continue
                    iz = l0 * z0 + l1 * z1 + l2 * z2
                    if iz > zbuf[y, x]:
                        zbuf[y, x] = iz
                        ibuf[y, x] = base + C[t]
                        nbuf[y, x, 0], nbuf[y, x, 1], nbuf[y, x, 2] = N[t, 0], N[t, 1], N[t, 2]


@nb.njit(cache=True, fastmath=True, parallel=True)
def _shade(zbuf, ibuf, nbuf, col, emi, R, o, fx, cx, cy, LP, LI, amb):
    h, w = zbuf.shape
    out = np.zeros((h, w, 3), np.float32)
    for y in nb.prange(h):
        for x in range(w):
            i = ibuf[y, x]
            if i < 0:
                continue
            z = 1 / zbuf[y, x]
            X, Y = (x + .5 - cx) / fx * z, -(y + .5 - cy) / fx * z
            p0 = o[0] + R[0, 0] * X + R[1, 0] * Y + R[2, 0] * z
            p1 = o[1] + R[0, 1] * X + R[1, 1] * Y + R[2, 1] * z
            p2 = o[2] + R[0, 2] * X + R[1, 2] * Y + R[2, 2] * z
            n0, n1, n2 = nbuf[y, x, 0], nbuf[y, x, 1], nbuf[y, x, 2]
            v0, v1, v2 = o[0] - p0, o[1] - p1, o[2] - p2
            if n0 * v0 + n1 * v1 + n2 * v2 < 0:
                n0, n1, n2 = -n0, -n1, -n2
            e = amb * (.65 + .35 * n2)
            for k in range(LP.shape[0]):
                a, b, c = LP[k, 0] - p0, LP[k, 1] - p1, LP[k, 2] - p2
                d2 = a * a + b * b + c * c + .04
                if d2 > 2500:
                    continue
                q = (a * n0 + b * n1 + c * n2) / math.sqrt(d2)
                if q > 0:
                    e += LI[k] * q / d2
            for c_ in range(3):
                out[y, x, c_] = col[i, c_] * e + emi[i, c_]
    return out


def mat_colors(m):
    """Rough (albedo, emission) of a Blender material."""
    nt = m.node_tree
    b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is not None:
        c = np.array(b.inputs["Base Color"].default_value[:3])
        if b.inputs["Base Color"].is_linked:
            n = b.inputs["Base Color"].links[0].from_node
            if n.type == "HUE_SAT":
                c = np.array(n.inputs["Color"].default_value[:3])
            elif m.get("clay") is not None:
                c = np.array(m["clay"])
        if m.get("clay") is not None:
            c = np.array(m["clay"])
        return c * (.8 if b.inputs["Metallic"].default_value > .5 else 1.0), np.zeros(3)
    e = next((n for n in nt.nodes if n.type == "EMISSION"), None)
    if e is not None:
        s = m.get("clay_emit", e.inputs[1].default_value)
        return np.zeros(3), np.array(e.inputs[0].default_value[:3]) * s
    return np.array(m.get("clay", (0, 0, 0))), np.zeros(3)


class Clay:
    def __init__(self, lights, amb=.012, mod=None):
        import bpy
        self.bpy = bpy
        self.mod, self.glow, self.skip = mod, {}, set()                  # the shot can bring its own formulas for light (plenum.sketch_light, plenum_glow)
        self.mats, self.col, self.emi, self.meshes = {}, [], [], {}
        self.LP = np.array([l[0] for l in lights], np.float64).reshape(-1, 3)
        self.LI = np.array([l[1] for l in lights], np.float64)
        self.amb = amb

    def mid(self, m):
        k = m.name if m else ""
        if k not in self.mats:
            self.mats[k] = len(self.col)
            a, e = mat_colors(m) if m else (np.array([.5] * 3), np.zeros(3))
            if m and m.get("glow"):
                self.glow[len(self.col)] = m["glow"]
            if k.startswith("veil"):
                self.skip.add(len(self.col))
            self.col.append(a); self.emi.append(e)
        return self.mats[k]

    def mesh(self, ob):
        me = ob.data
        k = me.as_pointer()
        if ob.original.data.shape_keys:                                  # changes from frame to frame
            self.meshes.pop(k, None)
        if k in self.meshes:
            return self.meshes[k]
        me.calc_loop_triangles()
        n, nv = len(me.loop_triangles), len(me.vertices)
        V = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", V)
        T = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("vertices", T)
        P = np.empty(n, np.int32); me.loop_triangles.foreach_get("material_index", P)
        V, T = V.reshape(-1, 3).astype(np.float64), T.reshape(-1, 3)
        ids = np.array([self.mid(s.material) for s in ob.material_slots] or [self.mid(None)], np.int32)
        C = ids[np.clip(P, 0, len(ids) - 1)]
        N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]) if n else np.zeros((0, 3))
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        c = (V.min(0) + V.max(0)) / 2 if nv else np.zeros(3)
        r = np.linalg.norm(V - c, axis=1).max() if nv else 0
        self.meshes[k] = (V, T, C, N, c, r)
        return self.meshes[k]

    def frame(self, f, w, h, min_px=.7):
        bpy = self.bpy
        sc = bpy.context.scene
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cam = sc.camera.evaluated_get(dg)
        M = np.array(cam.matrix_world)
        o = M[:3, 3].copy()
        R = np.stack([M[:3, 0], M[:3, 1], -M[:3, 2]])
        fx = cam.data.lens / cam.data.sensor_width * w
        near = cam.data.clip_start
        zb = np.zeros((h, w)); ib = np.full((h, w), -1, np.int32); nbuf = np.zeros((h, w, 3), np.float32)
        kx, ky = w / 2 / fx, h / 2 / fx
        nx, ny = math.hypot(1, kx), math.hypot(1, ky)
        for it in dg.object_instances:
            ob = it.object
            if ob.type != "MESH" or not it.show_self or ob.hide_render:
                continue
            V, T, C, N, c, r = self.mesh(ob)
            if self.skip:
                k = ~np.isin(C, list(self.skip))
                if not k.all():
                    T, C, N = T[k], C[k], N[k]
            if not len(T):
                continue
            W = np.array(it.matrix_world)
            A = W[:3, :3]
            s = np.abs(np.linalg.det(A)) ** (1 / 3)
            q = R @ (A @ c + W[:3, 3] - o)
            rr = r * max(np.linalg.norm(A, axis=0))
            if q[2] < -rr or abs(q[0]) - q[2] * kx > rr * nx or abs(q[1]) - q[2] * ky > rr * ny:
                continue
            if q[2] > 0 and rr * fx / max(q[2], 1e-3) < min_px:
                continue
            v = (V @ A.T + (W[:3, 3] - o)) @ R.T
            nn = (N @ A.T)
            _raster(v, T, C, nn, zb, ib, nbuf, fx, w / 2, h / 2, near, 0)
        if not hasattr(self.mod, "sketch_light"):
            return _shade(zb, ib, nbuf, np.array(self.col), np.array(self.emi), R, o, fx, w / 2, h / 2, self.LP, self.LI, self.amb)
        from shots import plenum_glow as pg
        img = np.zeros((h, w, 3), np.float32)
        yy, xx = np.nonzero(ib >= 0)
        z = 1 / zb[yy, xx]; q = np.stack([(xx + .5 - w / 2) / fx * z, -(yy + .5 - h / 2) / fx * z, z], 1)
        P = o + q @ R; d = np.linalg.norm(q, axis=1); I = ib[yy, xx]; N = nbuf[yy, xx].astype(float)
        N *= np.where(((o - P) * N).sum(1) < 0, -1, 1)[:, None]
        E = np.array(self.emi)[I]
        for i, g in self.glow.items():
            k = I == i
            if k.any():
                E[k] = pg.sketch(g, P[k], d[k], f)
        steel = np.array([bool(self.bpy.data.materials[k].get("steel")) if k else False for k in self.mats])[I]
        img[yy, xx] = pg.sketch_air(P, d, f, np.array(self.col)[I] * self.mod.sketch_light(P, N) + E, steel)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default="plenum"); ap.add_argument("--frames", default="6,14,22,30,38,44,50")
    ap.add_argument("--scale", type=float, default=.3); ap.add_argument("--tag", default="clay"); ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--amb", type=float, default=.02); ap.add_argument("--ss", type=int, default=2); ap.add_argument("--ev", type=float, default=0); ap.add_argument("--crop")
    a = ap.parse_args()
    from fab import core, look
    t = time.time()
    core.reset()
    mod = importlib.import_module(f"shots.{a.shot}")
    mod.build()
    print(f"[build] {time.time() - t:.1f}s")
    fr = []
    for p in a.frames.split(","):
        if "-" in p:
            x, y = p.split("-"); y, _, st = y.partition(":"); fr += range(int(x), int(y) + 1, int(st or 1))
        else:
            fr.append(int(p))
    cl = Clay(getattr(mod, "CLAY_LIGHTS", []), a.amb, mod)
    w, h = int(core.W * a.scale), int(core.H * a.scale)
    ims = []
    cr = [float(v) for v in a.crop.split(",")] if a.crop else None
    prev = core.WORK / "preview" / a.shot; prev.mkdir(parents=True, exist_ok=True)
    for f in fr:
        t = time.time()
        im = cl.frame(f, w * a.ss, h * a.ss).reshape(h, a.ss, w, a.ss, 3).mean((1, 3))
        if cr:
            im = im[int(cr[1] * h):int(cr[3] * h), int(cr[0] * w):int(cr[2] * w)]
        g = mod.grade(f) if callable(getattr(mod, "grade", None)) else {}
        im = look.tonemap(look.glare(np.ascontiguousarray(im) * 2.0 ** (a.ev + g.get("exposure", 0)), g.get("bloom", .05)), "AgX - Medium High Contrast")
        ims.append(im)
        print(f"[clay {f}] {time.time() - t:.1f}s")
    h, w = ims[0].shape[:2]
    cols = min(a.cols, len(ims)); rows = math.ceil(len(ims) / cols)
    sheet = np.zeros((rows * (h + 4), cols * (w + 4), 3), np.float32)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols); sheet[r * (h + 4):r * (h + 4) + h, c * (w + 4):c * (w + 4) + w] = im
    p = prev / f"{a.tag}.png"; look.save_png(p, sheet); print("SHEET", p, fr)


if __name__ == "__main__":
    main()
