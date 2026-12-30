"""Fast numpy geometry. Everything hard-surface gets a chamfer with face-weighted normals so edges catch light."""
import math
import numpy as np
import bpy


def _arr(x, n=None, k=3):
    a = np.asarray(x, np.float64)
    if n is None:
        return a.reshape(-1, k)
    return np.broadcast_to(a.reshape(-1, k) if a.ndim > 1 or a.size == k else a.reshape(-1, 1), (n, k)).copy()


class Build:
    """Collects polygons of any size, then makes one mesh object. Several materials allowed."""

    def __init__(self):
        self.V, self.N, self.L, self.T, self.M, self.UV = [], [], [], [], [], []
        self.nv = 0
        self.mats = []

    def mat(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def add(self, verts, normals, loops, totals, mat, uv=None):
        verts = np.asarray(verts, np.float32)
        loops = np.asarray(loops, np.int32)
        totals = np.asarray(totals, np.int32)
        self.V.append(verts)
        self.N.append(np.asarray(normals, np.float32) if normals is not None else np.zeros_like(verts))
        self.L.append(loops + self.nv)
        self.T.append(totals)
        self.M.append(np.full(len(totals), self.mat(mat), np.int32) if not isinstance(mat, np.ndarray) else mat)
        self.UV.append(np.asarray(uv, np.float32) if uv is not None else np.zeros((len(loops), 2), np.float32))
        self.nv += len(verts)

    # ---- boxes -------------------------------------------------------------
    def boxes(self, centers, sizes, mat, chamfer=0.004, rotz=0.0, rot=None):
        """centers (n,3), full sizes (n,3) or one size; chamfer in scene units; rotz radians per box."""
        c = _arr(centers)
        n = len(c)
        h = _arr(sizes, n) / 2
        ch = np.minimum(np.broadcast_to(np.asarray(chamfer, float), (n,)), h.min(1) * 0.98)
        v = _BOX_S[None] * h[:, None]                         # (n,24,3) corners
        off = _BOX_S[None] * (1 - _BOX_N[None]) * ch[:, None, None]
        v = v - off
        nn = np.broadcast_to(_BOX_S * _BOX_N, (n, 24, 3)).copy()
        if rot is not None:
            R = np.asarray(rot, float).reshape(-1, 3, 3)
            R = np.broadcast_to(R, (n, 3, 3))
            v, nn = np.einsum("nij,nkj->nki", R, v), np.einsum("nij,nkj->nki", R, nn)
        elif np.any(np.asarray(rotz) != 0):
            a = np.broadcast_to(np.asarray(rotz, float), (n,))
            co, si = np.cos(a)[:, None], np.sin(a)[:, None]
            for q in (v, nn):
                x, y = q[..., 0].copy(), q[..., 1].copy()
                q[..., 0], q[..., 1] = x * co - y * si, x * si + y * co
        v = v + c[:, None]
        loops = (_BOX_L[None] + 24 * np.arange(n)[:, None]).reshape(-1)
        # box-projected UVs in scene units, so textures keep real scale
        hv = np.repeat(h, len(_BOX_L), 0).reshape(n, -1, 3)
        loc = (_BOX_S[_BOX_L][None] * hv)
        ax = _BOX_AX[None]
        u = np.where(ax == 0, loc[..., 1], loc[..., 0])
        w = np.where(ax == 2, loc[..., 1], loc[..., 2])
        self.add(v.reshape(-1, 3), nn.reshape(-1, 3), loops, np.tile(_BOX_T, n), mat, np.stack([u, w], -1).reshape(-1, 2))
        return self

    def box(self, x0, x1, y0, y1, z0, z1, mat, chamfer=0.004):
        return self.boxes([[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]], [[abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)]], mat, chamfer)

    # ---- cylinders, tubes, lathes --------------------------------------------
    def cyls(self, p0, p1, r, mat, segs=16, caps=True, r1=None):
        """Straight cylinders or cones from p0 to p1."""
        p0, p1 = _arr(p0), _arr(p1)
        n = max(len(p0), len(p1))
        p0, p1 = np.broadcast_to(p0, (n, 3)), np.broadcast_to(p1, (n, 3))
        r0 = np.broadcast_to(np.asarray(r, float), (n,))
        r1 = r0 if r1 is None else np.broadcast_to(np.asarray(r1, float), (n,))
        d = p1 - p0
        ln = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(ln, 1e-12)
        ref = np.where(np.abs(d[:, 2:3]) > 0.95, [[1.0, 0, 0]], [[0, 0, 1.0]])
        a = np.cross(ref, d); a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(d, a)
        th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        rad = a[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]
        lo, hi = p0[:, None] + rad * r0[:, None, None], p1[:, None] + rad * r1[:, None, None]
        v = np.stack([lo, hi], 1).reshape(-1, 3)
        nn = np.stack([rad, rad], 1).reshape(-1, 3)
        i = np.arange(segs); j = (i + 1) % segs
        q = np.stack([i, j, j + segs, i + segs], 1).reshape(-1)
        loops = (q[None] + (2 * segs * np.arange(n))[:, None]).reshape(-1)
        uu = np.stack([i, i + 1, i + 1, i], 1) / segs
        vv = np.stack([0 * i, 0 * i, 0 * i + 1, 0 * i + 1], 1)
        uv = np.tile(np.stack([uu, vv], -1).reshape(-1, 2), (n, 1))
        self.add(v, nn, loops, np.full(n * segs, 4), mat, uv)
        if caps:
            for ring, sgn in ((lo, -1), (hi, 1)):
                idx = (np.arange(segs) if sgn > 0 else np.arange(segs)[::-1])
                L = (idx[None] + (segs * np.arange(n))[:, None]).reshape(-1)
                self.add(ring.reshape(-1, 3), np.repeat(d * sgn, segs, 0), L, np.full(n, segs), mat)
        return self

    def tube(self, pts, r, mat, segs=12, fillet=0.0, caps=True, closed=False):
        """Pipe along a polyline; fillet rounds the corners (bend radius)."""
        P = fillet_path(pts, fillet) if fillet > 0 else np.asarray(pts, float)
        n = len(P)
        T = np.gradient(P, axis=0) if not closed else (np.roll(P, -1, 0) - np.roll(P, 1, 0))
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
        a = np.cross(ref, T[0]); a /= np.linalg.norm(a)
        A = [a]
        for k in range(1, n):
            a = A[-1] - T[k] * np.dot(A[-1], T[k])
            A.append(a / max(np.linalg.norm(a), 1e-12))
        A = np.array(A); B = np.cross(T, A)
        th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        rad = A[:, None] * np.cos(th)[None, :, None] + B[:, None] * np.sin(th)[None, :, None]
        rr = np.broadcast_to(np.asarray(r, float), (n,))
        v = (P[:, None] + rad * rr[:, None, None]).reshape(-1, 3)
        rows = n if closed else n - 1
        i = np.arange(segs); j = (i + 1) % segs
        k0 = (np.arange(rows) * segs)[:, None]; k1 = (((np.arange(rows) + 1) % n) * segs)[:, None]
        q = np.stack([k0 + i, k0 + j, k1 + j, k1 + i], -1).reshape(-1)
        self.add(v, rad.reshape(-1, 3), q, np.full(rows * segs, 4), mat)
        if caps and not closed:
            for e, sgn in ((0, -1), (n - 1, 1)):
                idx = np.arange(segs) if sgn > 0 else np.arange(segs)[::-1]
                self.add(v[e * segs:(e + 1) * segs], np.tile(T[e] * sgn, (segs, 1)), idx, [segs], mat)
        return self

    def lathe(self, profile, mat, segs=64, center=(0, 0, 0), axis="z", sharp=30.0, arc=2 * math.pi):
        """Revolve (r, z) points. Corners sharper than `sharp` degrees keep a hard edge."""
        p = np.asarray(profile, float)
        d = np.diff(p, axis=0)
        fn = np.stack([d[:, 1], -d[:, 0]], 1); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        full = abs(arc - 2 * math.pi) < 1e-6
        th = np.linspace(0, arc, segs, endpoint=not full)
        m = len(th); cols = segs if full else segs - 1
        cs = math.cos(math.radians(sharp))
        for k in range(len(d)):
            na = fn[k] if k == 0 or np.dot(fn[k], fn[k - 1]) < cs else fn[k] + fn[k - 1]
            nb = fn[k] if k == len(d) - 1 or np.dot(fn[k], fn[k + 1]) < cs else fn[k] + fn[k + 1]
            na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
            ring = lambda q: np.stack([q[0] * np.cos(th), q[0] * np.sin(th), np.full(m, q[1])], 1)
            v = np.concatenate([ring(p[k]), ring(p[k + 1])])
            nn = np.concatenate([ring((na[0], na[1])), ring((nb[0], nb[1]))])
            i = np.arange(cols); j = (i + 1) % m
            q = np.stack([i, j, j + m, i + m], 1).reshape(-1)
            if axis == "x":
                v, nn = v[:, [2, 0, 1]], nn[:, [2, 0, 1]]
            elif axis == "y":
                v, nn = v[:, [1, 2, 0]], nn[:, [1, 2, 0]]
            self.add(v + np.asarray(center, float), nn, q, np.full(cols, 4), mat)
        return self

    # ---- flat things ---------------------------------------------------------
    def quads(self, corners, mat, uv=None):
        """corners (n,4,3), counter-clockwise seen from the front. uv (n,4,2) or None for 0..1."""
        c = np.asarray(corners, float).reshape(-1, 4, 3)
        n = len(c)
        nn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), (n, 1, 1)) if uv is None else np.asarray(uv, float)
        self.add(c.reshape(-1, 3), np.repeat(nn, 4, 0), np.arange(4 * n), np.full(n, 4), mat, uv.reshape(-1, 2))
        return self

    def prism(self, poly, z0, z1, mat, chamfer=0.0, holes_mat=None):
        """Extrude a convex or simple 2D polygon (counter-clockwise) from z0 to z1."""
        p = np.asarray(poly, float)
        if chamfer > 0:
            inner = inset(p, chamfer)
            rings = [(p, z0), (p, z1 - chamfer), (inner, z1)]
        else:
            rings = [(p, z0), (p, z1)]
        n = len(p); i = np.arange(n); j = (i + 1) % n
        for (a, za), (b, zb) in zip(rings, rings[1:]):
            c = np.stack([np.c_[a[i], np.full(n, za)], np.c_[a[j], np.full(n, za)], np.c_[b[j], np.full(n, zb)], np.c_[b[i], np.full(n, zb)]], 1)
            self.quads(c, mat)
        top, zt = rings[-1]
        self.add(np.c_[top, np.full(n, zt)], np.tile([0, 0, 1.0], (n, 1)), i, [n], mat, top)
        self.add(np.c_[p, np.full(n, z0)], np.tile([0, 0, -1.0], (n, 1)), i[::-1], [n], mat, p[::-1])
        return self

    def grid(self, X, Y, Z, mat, uv=None):
        """Height field or any (h,w) sheet of points, smooth shaded."""
        h, w = X.shape
        v = np.stack([X, Y, Z], -1)
        du, dv = np.gradient(v, axis=1), np.gradient(v, axis=0)
        nn = np.cross(du, dv); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-20)
        a = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None]).reshape(-1)
        L = np.stack([a, a + 1, a + w + 1, a + w], 1).reshape(-1)
        if uv is None:
            uu, vv = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)); uv = np.stack([uu, vv], -1)
        self.add(v.reshape(-1, 3), nn.reshape(-1, 3), L, np.full(len(a), 4), mat, uv.reshape(-1, 2)[L])
        return self

    # ---- finish --------------------------------------------------------------
    def object(self, name, collection=None, hide=False):
        me = self.mesh(name)
        ob = bpy.data.objects.new(name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        ob.hide_render = hide
        return ob

    def mesh(self, name):
        V, N = np.concatenate(self.V), np.concatenate(self.N)
        L, T, M, UV = np.concatenate(self.L), np.concatenate(self.T), np.concatenate(self.M), np.concatenate(self.UV)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel())
        me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L)
        me.polygons.add(len(T))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(T)[:-1]]).astype(np.int32))
        me.polygons.foreach_set("material_index", M)
        for m in self.mats:
            me.materials.append(m)
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", UV.ravel())
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", np.ones(len(T), bool))
        ln = np.linalg.norm(N, axis=1)
        if ln.min() > 1e-6:
            me.normals_split_custom_set_from_vertices((N / ln[:, None]).tolist() if len(N) < 4 else N / ln[:, None])
        me.validate(verbose=False)
        return me


# box template: 24 verts (one per corner per main face), so each vert has exactly one face normal
def _box_template():
    S, Nm = [], []
    for ax in range(3):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    S.append((sx, sy, sz)); e = [0, 0, 0]; e[ax] = 1; Nm.append(e)
    S, Nm = np.array(S, float), np.array(Nm, float)
    idx = {(ax, *map(int, S[k])): k for ax in range(3) for k in range(ax * 8, ax * 8 + 8)}
    faces = []
    for ax in range(3):                                         # 6 main faces
        o = [a for a in range(3) if a != ax]
        for s in (-1, 1):
            f = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0, 0, 0]; k[ax] = s; k[o[0]] = a; k[o[1]] = b; f.append(idx[(ax, *k)])
            faces.append((f, ax))
    for ax in range(3):                                         # 12 edges, running along ax
        o = [a for a in range(3) if a != ax]
        for a in (-1, 1):
            for b in (-1, 1):
                f = []
                for face, s in ((o[0], -1), (o[0], 1), (o[1], 1), (o[1], -1)):
                    k = [0, 0, 0]; k[ax] = s; k[o[0]] = a; k[o[1]] = b; f.append(idx[(face, *k)])
                faces.append((f, o[0]))
    for sx in (-1, 1):                                          # 8 corners
        for sy in (-1, 1):
            for sz in (-1, 1):
                faces.append(([idx[(ax, sx, sy, sz)] for ax in range(3)], 0))
    pos = S * (1 - 0.1 * (1 - Nm))
    L, T, A = [], [], []
    for f, ax in faces:
        p = pos[f]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), p.mean(0)) < 0:
            f = f[::-1]
        L += f; T.append(len(f)); A += [ax] * len(f)
    return S, Nm, np.array(L), np.array(T), np.array(A)


_BOX_S, _BOX_N, _BOX_L, _BOX_T, _BOX_AX = _box_template()


def inset(p, d):
    n = len(p)
    a, b = np.roll(p, 1, 0), np.roll(p, -1, 0)
    e1, e2 = p - a, b - p
    n1 = np.stack([-e1[:, 1], e1[:, 0]], 1) / np.linalg.norm(e1, axis=1, keepdims=True)
    n2 = np.stack([-e2[:, 1], e2[:, 0]], 1) / np.linalg.norm(e2, axis=1, keepdims=True)
    m = n1 + n2
    m /= np.maximum((m * n1).sum(1, keepdims=True), 0.25)
    return p + m * d


def rrect(w, h, r, n=6, cx=0.0, cy=0.0):
    """Rounded rectangle outline, counter-clockwise."""
    pts = []
    for (x, y, a0) in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + x + r * math.cos(a), cy + y + r * math.sin(a)))
    return np.array(pts)


def fillet_path(pts, r, n=8):
    P = np.asarray(pts, float)
    out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        ang = math.acos(np.clip(np.dot(u, v), -1, 1))
        if ang > math.pi - 1e-3:
            out.append(b); continue
        t = min(r / math.tan(ang / 2), lu * 0.49, lv * 0.49)
        rr = t * math.tan(ang / 2)
        p0, p1 = b + u * t, b + v * t
        w = (u + v) / np.linalg.norm(u + v)
        ctr = b + w * (rr / math.sin(ang / 2))
        e0, e1 = p0 - ctr, p1 - ctr
        om = math.acos(np.clip(np.dot(e0, e1) / (np.linalg.norm(e0) * np.linalg.norm(e1)), -1, 1))
        for k in range(n + 1):
            s = k / n
            out.append(ctr + (math.sin((1 - s) * om) * e0 + math.sin(s * om) * e1) / math.sin(om))
    out.append(P[-1])
    return np.array(out)


# ------------------------------------------------------------------ instancing
def instances(name, sources, pos, rot=None, scale=None, index=None, collection=None, attrs=None, realize=False):
    """Scatter thousands or millions of copies cheaply (geometry nodes).

    sources: object or list of objects (they are hidden from render themselves).
    rot: (n,3) euler radians. scale: (n,) or (n,3). index: which source for each point.
    attrs: {name: (n,) or (n,3) floats}, readable in shaders through an Attribute node set to Instancer.
    """
    sources = sources if isinstance(sources, (list, tuple)) else [sources]
    pos = np.asarray(pos, np.float32).reshape(-1, 3)
    n = len(pos)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n); me.vertices.foreach_set("co", pos.ravel())
    def put(nm, data, typ, key):
        a = me.attributes.new(nm, typ, "POINT"); a.data.foreach_set(key, np.ascontiguousarray(data).ravel())
    put("i_rot", np.broadcast_to(np.zeros(3) if rot is None else np.asarray(rot, np.float32), (n, 3)).astype(np.float32), "FLOAT_VECTOR", "vector")
    sc = np.ones((n, 3), np.float32) if scale is None else np.asarray(scale, np.float32)
    if sc.ndim <= 1:
        sc = np.repeat(np.broadcast_to(sc, (n,))[:, None], 3, 1)
    put("i_scale", np.broadcast_to(sc, (n, 3)).astype(np.float32), "FLOAT_VECTOR", "vector")
    put("i_index", np.zeros(n, np.int32) if index is None else np.asarray(index, np.int32), "INT", "value")
    for k, v in (attrs or {}).items():
        v = np.asarray(v, np.float32)
        put(k, v, "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT", "vector" if v.ndim == 2 else "value")
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    lib = bpy.data.collections.new(name + "_src")
    for k, s in enumerate(sources):
        c = bpy.data.collections.new(f"{name}_{k:04d}")         # children are picked in name order
        for col in list(s.users_collection):
            col.objects.unlink(s)
        c.objects.link(s); s.hide_render = False
        lib.children.link(c)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, K = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo"); ci.inputs["Collection"].default_value = lib
    ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    ip = N.new("GeometryNodeInstanceOnPoints"); ip.inputs["Pick Instance"].default_value = True
    def attr(nm, typ):
        a = N.new("GeometryNodeInputNamedAttribute"); a.data_type = typ; a.inputs["Name"].default_value = nm; return a.outputs["Attribute"]
    e2r = N.new("FunctionNodeEulerToRotation"); K.new(attr("i_rot", "FLOAT_VECTOR"), e2r.inputs[0])
    K.new(gi.outputs[0], ip.inputs["Points"]); K.new(ci.outputs[0], ip.inputs["Instance"])
    K.new(attr("i_index", "INT"), ip.inputs["Instance Index"])
    K.new(e2r.outputs[0], ip.inputs["Rotation"]); K.new(attr("i_scale", "FLOAT_VECTOR"), ip.inputs["Scale"])
    last = ip.outputs[0]
    if realize:
        rz = N.new("GeometryNodeRealizeInstances"); K.new(last, rz.inputs[0]); last = rz.outputs[0]
    K.new(last, go.inputs[0])
    md = ob.modifiers.new("inst", "NODES"); md.node_group = ng
    return ob


def spheres(name, pos, radius, mat, attrs=None, collection=None):
    """Millions of perfect spheres as a native point cloud (atoms, droplets, distant lights)."""
    pos = np.asarray(pos, np.float32).reshape(-1, 3)
    n = len(pos)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n); me.vertices.foreach_set("co", pos.ravel())
    a = me.attributes.new("rad", "FLOAT", "POINT"); a.data.foreach_set("value", np.broadcast_to(np.asarray(radius, np.float32), (n,)).copy())
    for k, v in (attrs or {}).items():
        v = np.asarray(v, np.float32)
        t = "FLOAT_VECTOR" if v.ndim == 2 else "FLOAT"
        b = me.attributes.new(k, t, "POINT"); b.data.foreach_set("vector" if v.ndim == 2 else "value", v.ravel())
    ob = bpy.data.objects.new(name, me); me.materials.append(mat)
    (collection or bpy.context.scene.collection).objects.link(ob)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, K = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    at = N.new("GeometryNodeInputNamedAttribute"); at.data_type = "FLOAT"; at.inputs["Name"].default_value = "rad"
    sm = N.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat
    K.new(gi.outputs[0], m2p.inputs["Mesh"]); K.new(at.outputs["Attribute"], m2p.inputs["Radius"])
    K.new(m2p.outputs[0], sm.inputs["Geometry"]); K.new(sm.outputs[0], go.inputs[0])
    md = ob.modifiers.new("pts", "NODES"); md.node_group = ng
    return ob
