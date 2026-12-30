"""Precision-hardware kit for the optics shot: transforms, plates with real holes, lofts, screws, looms, materials."""
import contextlib, math, warnings
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from scipy.spatial.transform import Rotation

from fab.geo import Build, inset, instances, rrect
from fab.mats import srgb

EYE = np.eye(3)
warnings.filterwarnings("ignore", message="Gimbal lock")


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def basis(n, y=(0, 1, 0)):
    """Columns x, y, normal."""
    n = unit(n); y = np.asarray(y, float); y = y - n * np.dot(y, n)
    if np.linalg.norm(y) < 1e-3:
        y = np.array([1.0, 0, 0]) - n * n[0]
    y = unit(y); return np.stack([np.cross(y, n), y, n], 1)


def rotz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def roty(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def rotx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


# ------------------------------------------------------------------- 2D outlines
def circle(r, n=48, c=(0, 0), a0=0.0):
    a = a0 + np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]


def ellipse(rx, ry, n=64, c=(0, 0)):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[c[0] + rx * np.cos(a), c[1] + ry * np.sin(a)]


def slot(l, r, n=10, c=(0, 0), a=0.0):
    """Round-ended slot, total length l, radius r."""
    t = np.linspace(-np.pi / 2, np.pi / 2, n); h = l / 2 - r
    p = np.r_[np.c_[h + r * np.cos(t), r * np.sin(t)], np.c_[-h - r * np.cos(t), -r * np.sin(t)]]
    co, si = math.cos(a), math.sin(a); return p @ np.array([[co, si], [-si, co]]) + np.asarray(c, float)


def round_poly(pts, r, n=5):
    """Polygon (counter-clockwise) with rounded corners; r one radius or one per corner."""
    p = np.asarray(pts, float); m = len(p); r = np.broadcast_to(np.asarray(r, float), (m,)); out = []
    for i in range(m):
        a, b, c = p[i - 1], p[i], p[(i + 1) % m]
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u, v = u / lu, v / lv
        ang = math.acos(np.clip(np.dot(u, v), -1, 1)); t = min(r[i] / math.tan(ang / 2), lu * .48, lv * .48)
        if t < 1e-6 or ang > math.pi - 1e-3:
            out.append(b); continue
        rr = t * math.tan(ang / 2); ctr = b + unit(u + v) * rr / math.sin(ang / 2)
        e0, e1 = b + u * t - ctr, b + v * t - ctr; om = math.acos(np.clip(np.dot(e0, e1) / rr ** 2, -1, 1))
        for k in range(n + 1):
            s = k / n; out.append(ctr + (math.sin((1 - s) * om) * e0 + math.sin(s * om) * e1) / math.sin(om))
    return np.array(out)


def ccw(p):
    x, y = p[:, 0], p[:, 1]; return p if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0 else p[::-1]


# -------------------------------------------------------------------------- Kit
class Kit(Build):
    """Build with a transform stack, crease-aware lofts, plates with holes, and screws collected for instancing."""

    def __init__(self):
        super().__init__(); self.stack = [(EYE, np.zeros(3))]; self.parts = {}

    @contextlib.contextmanager
    def at(self, loc=(0, 0, 0), rot=EYE):
        R0, t0 = self.stack[-1]; self.stack.append((R0 @ rot, R0 @ np.asarray(loc, float) + t0))
        try:
            yield self
        finally:
            self.stack.pop()

    def world(self, p):
        R, t = self.stack[-1]; return np.asarray(p, float) @ R.T + t

    def add(self, verts, normals, loops, totals, mat, uv=None):
        R, t = self.stack[-1]
        v = np.asarray(verts, float) @ R.T + t
        if normals is not None:
            normals = np.asarray(normals, float) @ R.T; normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        super().add(v, normals, loops, totals, mat, uv)

    # screws and other repeated parts: placed now, drawn as instances later
    def put(self, kind, pos, n=(0, 0, 1), spin=0.0, scale=1.0):
        R, t = self.stack[-1]
        for p in np.atleast_2d(np.asarray(pos, float)):
            B = R @ basis(n, (0, 1, 0) if abs(unit(n)[1]) < .95 else (1, 0, 0)) @ rotz(spin)
            self.parts.setdefault(kind, []).append((R @ p + t, Rotation.from_matrix(B).as_euler("xyz"), scale))
        return self

    def loft(self, rings, mat, sharp=50.0, closed=True, n0=None, n1=None, uv=True):
        """Skin through rings (m,n,3). Creases sharper than `sharp` stay hard; small chamfers shade like fillets."""
        Q = np.asarray(rings, float); m, n, _ = Q.shape
        c = n if closed else n - 1; j = (np.arange(c) + 1) % n; i = np.arange(c)
        a, b, d, e = Q[:-1][:, i], Q[:-1][:, j], Q[1:][:, j], Q[1:][:, i]             # face corners (m-1,c,3)
        fn = np.cross(d - a, e - b) * .5; ar = np.linalg.norm(fn, axis=-1, keepdims=True); un = fn / np.maximum(ar, 1e-12)
        cs = math.cos(math.radians(sharp)); N = []
        for dk, di in ((-1, -1), (-1, 1), (1, 1), (1, -1)):                          # neighbours around each corner
            acc = fn.copy()
            for kk, ii in ((dk, 0), (0, di), (dk, di)):
                k = np.arange(m - 1) + kk; ok = (k >= 0) & (k < m - 1); k = np.clip(k, 0, m - 2)
                q = np.arange(c) + ii; okc = np.ones(c, bool) if closed else (q >= 0) & (q < c); q = q % c
                g, u = fn[k][:, q], un[k][:, q]
                w = ((u * un).sum(-1, keepdims=True) > cs) * ok[:, None, None] * okc[None, :, None]
                acc = acc + g * w
            N.append(acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-12))
        if n0 is not None:
            N[0][0], N[1][0] = n0, n0
        if n1 is not None:
            N[2][-1], N[3][-1] = n1, n1
        v = np.stack([a, b, d, e], 2); nn = np.stack(N, 2); f = (m - 1) * c
        ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.concatenate([Q[0], Q[0][:1]]), axis=0), axis=1))]
        hh = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=-1).mean(1))]
        U = np.stack([ln[i], ln[i + 1], ln[i + 1], ln[i]], -1)[None].repeat(m - 1, 0)
        W = np.stack([hh[:-1], hh[:-1], hh[1:], hh[1:]], -1)[:, None].repeat(c, 1)
        self.add(v.reshape(-1, 3), nn.reshape(-1, 3), np.arange(4 * f), np.full(f, 4), mat, np.stack([U, W], -1).reshape(-1, 2))
        return self

    def cap(self, outline, holes, z, mat, up=True):
        """Flat face with holes at height z. UV = local millimetres."""
        loops = [np.asarray(outline, float)] + [np.asarray(h, float) for h in holes]
        P = np.concatenate(loops)
        T = np.array(tessellate_polygon([[Vector((x, y, 0)) for x, y in l] for l in loops]), np.int32).reshape(-1, 3)
        e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
        ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        T = T[np.abs(ar) > 1e-9]; ar = ar[np.abs(ar) > 1e-9]
        flip = (ar > 0) != up; T[flip] = T[flip][:, ::-1]
        self.add(np.c_[P, np.full(len(P), z)], np.tile([0, 0, 1.0 if up else -1.0], (len(P), 1)), T.ravel(), np.full(len(T), 3), mat, P[T.ravel()])
        return self

    def plate(self, outline, t, mat, holes=(), c=0.8, wall=None, back=True, bores=(), deep=None):
        """Plate from z=0 to z=t. holes go through; bores = (x, y, r, depth) are counterbores with a floor. c = chamfer.
        deep = another metal for the inside of the holes, between their two chamfers."""
        o = ccw(np.asarray(outline, float)); hs = [ccw(np.asarray(h, float)) for h in holes]; wall = wall or mat
        bs = [circle(r, 28, (x, y)) for x, y, r, _ in bores]
        z3 = lambda p, z: np.c_[p, np.full(len(p), z)]
        up, dn = np.array([0, 0, 1.0]), np.array([0, 0, -1.0])
        self.cap(inset(o, c), [inset(h, -c) for h in hs] + [inset(b, -c * .5) for b in bs], t, mat)
        self.loft([z3(inset(o, c), 0), z3(o, c), z3(o, t - c), z3(inset(o, c), t)], wall, n0=dn, n1=up)
        for h in hs:
            if deep is None:
                self.loft([z3(inset(h, -c), t), z3(h, t - c), z3(h, c), z3(inset(h, -c), 0)], wall, n0=up, n1=dn)
            else:
                self.loft([z3(inset(h, -c), t), z3(h, t - c)], wall); self.loft([z3(h, t - c), z3(h, c)], deep); self.loft([z3(h, c), z3(inset(h, -c), 0)], wall)
        for b, (x, y, r, dep) in zip(bs, bores):
            self.loft([z3(inset(b, -c * .5), t), z3(b, t - c * .5), z3(b, t - dep)], wall, n0=up)
            self.cap(b, [], t - dep, mat)
        if back:
            self.cap(inset(o, c), [inset(h, -c) for h in hs], 0, mat, up=False)
        return self

    def rbox(self, sx, sy, z0, z1, mat, r=2.0, c=0.6, holes=(), bores=()):
        """Block with rounded corners, standing on the local z=z0 plane."""
        with self.at((0, 0, z0)):
            return self.plate(rrect(sx, sy, r, 5), z1 - z0, mat, holes, c, bores=bores)

    def disc(self, r, z0, z1, mat, c=0.5, n=48, hole=0.0):
        p = [[max(hole, 1e-3), z1], [r - c, z1], [r, z1 - c], [r, z0 + c], [r - c, z0], [max(hole, 1e-3), z0]]
        if hole:
            p = [[hole, z0 + c], [hole, z1 - c], [hole + c, z1]] + p[1:-1] + [[hole + c, z0], [hole, z0 + c]]
        return self.turn(p, mat, n)

    def disc_at(self, loc, r, z0, z1, mat, c=.5, n=20):
        with self.at(loc):
            self.disc(r, z0, z1, mat, c, n)

    def turn(self, profile, mat, n=64, sharp=40.0, arc=None, up=False):
        """Revolve (r, z) around local z. Profiles run from the top centre outward and down; up=True for the reverse."""
        p = np.asarray(profile, float); full = arc is None
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) if full else np.linspace(arc[0], arc[1], n)
        R = np.stack([np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], -1) for r, z in p])
        return self.loft(R if up else R[:, ::-1], mat, sharp, closed=full)

    def cable(self, pts, r, mat, segs=7, n=None):
        """Smooth cable through points (Catmull-Rom)."""
        P = np.asarray(pts, float); n = n or max(10, 6 * (len(P) - 1))
        Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); t = np.linspace(0, len(P) - 1 - 1e-6, n); k = t.astype(int); u = (t - k)[:, None]
        a, b, c, d = Q[k], Q[k + 1], Q[k + 2], Q[k + 3]
        X = .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)
        return self.tube(X, r, mat, segs=segs, caps=True)

    def text(self, s, size, mat, loc=(0, 0, .04), rot=0.0, align="CENTER", font=None):
        """Flat engraved lettering facing local +z."""
        v, t = text_tris(s, size, align, font)
        if len(t):
            with self.at(loc, rotz(rot)):
                self.add(np.c_[v, np.zeros(len(v))], np.tile([0, 0, 1.0], (len(v), 1)), t.ravel(), np.full(len(t), 3), mat, v[t.ravel()])
        return self

    def ticks(self, r0, r1, n, mat, w=.35, z=.04, major=5, extra=2.0, a0=0.0):
        """Engraved graduation around a circle."""
        a = a0 + np.arange(n) * 2 * np.pi / n; e = np.where(np.arange(n) % major == 0, extra, 0)
        c, s = np.cos(a), np.sin(a); q = lambda r, h: np.stack([r * c - h * s, r * s + h * c, np.full(n, z)], 1)
        self.quads(np.stack([q(r0, -w / 2), q(r1 + e, -w / 2), q(r1 + e, w / 2), q(r0, w / 2)], 1), mat)
        return self

    def quads(self, corners, mat, uv=None):
        Q = np.asarray(corners, float); f = len(Q); n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.add(Q.reshape(-1, 3), np.repeat(n, 4, 0), np.arange(4 * f), np.full(f, 4), mat, np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (f, 1)) if uv is None else uv)
        return self

    def pipe(self, pts, r, mat, bend=None, every=95.0, up=(0, 1, 0), clips=True, joints=()):
        """Bent stainless line with saddle clips on straight runs and face-seal fittings at chosen segment middles."""
        P = np.asarray(pts, float); self.tube(P, r, mat, segs=14, fillet=bend or 3.5 * r, caps=True)
        for i, (a, b) in enumerate(zip(P, P[1:])):
            L = np.linalg.norm(b - a); d = (b - a) / L
            if i in joints:
                self.put("vcr", [(a + b) / 2], n=d, scale=r / 4.0)
            if clips and L > 60:
                m = max(1, int(L / every)); 
                for q in (np.arange(m) + .5) / m:
                    if i in joints and abs(q - .5) * L < 26:
                        continue
                    self.put("pclip", [a + d * L * q], n=up, spin=0.0, scale=r / 4.0) if abs(np.dot(d, basis(up)[:, 0])) < .5 else self.put("pclip", [a + d * L * q], n=up, spin=math.pi / 2, scale=r / 4.0)
        return self

    def loom(self, pts, r_bundle, r_cable, mats, count, seed=0, ties=None, spread_end=1.0, segs=6):
        """Bundle of cables along a guide path, slightly tangled, with optional tie wraps."""
        g = np.random.default_rng(seed); P = np.asarray(pts, float)
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        ref = np.array([0.3, 0.2, 0.93]); A = np.cross(T, ref); A /= np.linalg.norm(A, axis=1, keepdims=True); B = np.cross(T, A)
        for i in range(count):
            a, rr = g.uniform(0, 2 * np.pi), r_bundle * math.sqrt(g.uniform(0, 1))
            off = np.cumsum(g.normal(0, .35, len(P))) + a; rad = rr * (1 + g.normal(0, .18, len(P)))
            rad[0] *= spread_end; rad[-1] *= spread_end
            Q = P + A * (rad * np.cos(off))[:, None] + B * (rad * np.sin(off))[:, None]
            self.cable(Q, r_cable * g.uniform(.85, 1.15), mats[g.integers(len(mats))], segs)
        if ties is not None:
            for k in ties[0]:
                with self.at(P[k], basis(T[k])):
                    self.disc(r_bundle * 1.18 + r_cable, -1.6, 1.6, ties[1], .4, 20)
        return self

    def finish(self, name, lib):
        """Mesh object plus one instancer per collected part kind."""
        if self.V:
            self.object(name)
        for k, L in self.parts.items():
            p, r, s = np.array([x[0] for x in L]), np.array([x[1] for x in L]), np.array([x[2] for x in L])
            instances(f"{name}_{k}", lib(k), p, rot=r, scale=s)


_TXT = {}


def text_tris(s, size, align="CENTER", font=None):
    """Triangulated lettering in the plane, cached."""
    key = (s, size, align, font)
    if key not in _TXT:
        cu = bpy.data.curves.new("txt", "FONT"); cu.body, cu.size, cu.align_x, cu.align_y, cu.resolution_u = s, size, align, "CENTER", 3
        path = font or "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf"
        try:
            cu.font = bpy.data.fonts.load(path, check_existing=True)
        except RuntimeError:
            pass
        ob = bpy.data.objects.new("txt", cu); bpy.context.scene.collection.objects.link(ob)
        me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); me.calc_loop_triangles()
        v = np.array([x.co[:2] for x in me.vertices], float).reshape(-1, 2); t = np.array([x.vertices[:] for x in me.loop_triangles], np.int32).reshape(-1, 3)
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        neg = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] < 0; t[neg] = t[neg][:, ::-1]
        _TXT[key] = (v, t); bpy.data.objects.remove(ob); bpy.data.curves.remove(cu)
    return _TXT[key]


# ------------------------------------------------------------------ repeated parts
class Library:
    """Small parts, built once per material and handed out as instance sources."""

    def __init__(self, M):
        self.M, self.done = M, {}

    def __call__(self, kind):
        src = self.done.get(kind)
        if src is None:
            k = Kit(); getattr(self, kind)(k)
            while k.parts:                                                                  # small screws inside a part are baked into it
                todo, k.parts = k.parts, {}
                for sub, L in todo.items():
                    for p, r, sc in L:
                        with k.at(p, Rotation.from_euler("xyz", r).as_matrix() * sc):
                            getattr(self, sub)(k)
            me = k.mesh("lib_" + kind); self.done[kind] = src = me
        ob = bpy.data.objects.new("lib_" + kind, src); bpy.context.scene.collection.objects.link(ob); return ob

    def _screw(self, k, d, mat, washer=True):
        """Socket head cap screw standing on z=0; d = thread diameter."""
        r, h, hx = .82 * d, .95 * d, .47 * d; z = .16 * d if washer else 0
        if washer:
            k.disc(1.05 * d, 0, z, self.M["steel"], .05 * d, 24, hole=0)
        n = 24; a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        hexr = hx / np.cos((a % (np.pi / 3)) - np.pi / 6)
        ring = lambda rr, zz: np.c_[rr * np.cos(a), rr * np.sin(a), np.full(n, zz)]
        k.loft([ring(r, z), ring(r, z + h - .07 * d), ring(r - .07 * d, z + h), ring(hexr + .03 * d, z + h), ring(hexr, z + h - .03 * d), ring(hexr, z + .45 * h)], mat, 50)
        k.cap(ring(hexr, 0)[:, :2], [], z + .45 * h, self.M["black"])

    def m3(self, k): self._screw(k, 3, self.M["steel"])
    def m5(self, k): self._screw(k, 5, self.M["steel"])
    def m8(self, k): self._screw(k, 8, self.M["steel"])
    def m3k(self, k): self._screw(k, 3, self.M["blackox"], False)
    def m5k(self, k): self._screw(k, 5, self.M["blackox"], False)

    def boss(self, k):
        """Turned spot face with concentric rings and a deep centre screw, as on projection-optics frames. 34 mm wide."""
        k.turn([[17, 0], [17, .5], [16.6, .8], [12.2, .8], [12, .5], [11.8, .5], [11.6, .8], [9.4, .8], [9.2, -.6], [6.6, -.6]], self.M["turned"], 48, 25, up=True)
        self._sub(k, 5)

    def _sub(self, k, d):
        with k.at((0, 0, -.6)):
            self._screw(k, d, self.M["steel"], False)
        k.disc(9.2, -1.2, -.62, self.M["black"], .1, 24)

    def dowel(self, k):
        k.disc(2.5, -.5, 1.0, self.M["steel"], .35, 20)

    def vcr(self, k):
        """Face-seal fitting on an 8 mm line, axis z."""
        hexa = lambda r, z: np.c_[circle(r / math.cos(math.pi / 6), 6), np.full(6, z)]
        for z0, z1, r in ((-15, -4, 8.6), (-2.5, 13, 9.6)):
            k.loft([hexa(r - .8, z0), hexa(r, z0 + .8), hexa(r, z1 - .8), hexa(r - .8, z1)], self.M["steel"], 20)
            k.cap(hexa(r - .8, 0)[:, :2], [], z1, self.M["steel"]); k.cap(hexa(r - .8, 0)[:, :2], [], z0, self.M["steel"], up=False)
        k.disc(7.4, -4.2, -2.3, self.M["turned"], .1, 32); k.disc(5.4, -24, -15, self.M["steel"], .3, 24); k.disc(5.4, 13, 21, self.M["steel"], .3, 24)

    def pclip(self, k):
        """Two-part saddle for an 8 mm tube running along x; z points away from the wall."""
        with k.at((0, 0, 0)):
            k.rbox(10, 26, -9, 0, self.M["alu"], 1.2, .4); k.rbox(10, 26, .3, 6.4, self.M["alu"], 1.2, .5)
            k.put("m3", [[0, -9.4, 6.4], [0, 9.4, 6.4]])

    def plug(self, k):
        """Round multi-pin vacuum connector, axis +z, 16 mm wide."""
        k.disc(10, 0, 3, self.M["steel"], .5, 32)
        k.turn([[8, 3], [8, 5], [7.4, 5.6], [7.4, 8], [8.2, 8.6], [8.2, 17], [7.6, 17.8], [5.2, 18.4], [4.6, 24], [3.4, 25]], self.M["alu"], 32, 40, up=True)
        for z in (10, 12, 14):
            k.turn([[8.25, z - .35], [8.55, z], [8.25, z + .35]], self.M["alu"], 32, 20, up=True)

    def smd(self, k):
        """Small sensor head: block with a glass eye."""
        k.rbox(22, 16, 0, 11, self.M["alu"], 2, .5)
        with k.at((3, 0, 11)):
            k.turn([[5.5, 0], [5.5, 3], [4.9, 3.5], [4.1, 3.5], [4.1, 2.2]], self.M["blackox"], 28, 30, up=True); k.disc(4.1, 1.6, 2.2, self.M["glass"], .1, 28)

    def magnet(self, k):
        """Bar magnet of a linear motor, 18 x 74 mm, glued on its yoke."""
        k.rbox(18, 74, 0, 7, self.M["nickel"], 1.4, .7)

    def coil(self, k):
        """Racetrack winding, 52 x 92 mm, in black resin."""
        for i in range(6):
            a, b = 23.5 - 2.75 * i, 43.5 - 2.75 * i; o, h = rrect(2 * a, 2 * b, a - .4, 8), rrect(2 * a - 4.9, 2 * b - 4.9, max(a - 2.8, .6), 8)
            k.plate(o, 9, self.M["copper"], [h], .5, back=False)
        k.rbox(8, 48, 0, 8, self.M["black"], 3.5, .5); k.rbox(55, 96, -4, 4.5, self.M["resin"], 6, .6)

    def puck(self, k):
        """Metal insert bonded into the glass-ceramic, with a flexure neck towards +z."""
        k.disc(13, -1, 3.4, self.M["invar"], .7, 40); k.disc(8, 3.4, 5, self.M["steel"], .4, 32); k.put("m3", [[10.2 * math.cos(a), 10.2 * math.sin(a), 3.4] for a in np.arange(6) * math.pi / 3], scale=.62)

    def vca(self, k):
        """Lorentz actuator that holds a mirror without touching it: magnet can, copper winding, plunger."""
        k.disc(15, 0, 3.6, self.M["alu"], .5, 36); k.disc(12.2, 3.6, 19, self.M["nickel"], .8, 40)
        for i in range(5):
            k.turn([[11, 20 + 1.5 * i], [13.0, 20 + 1.5 * i], [13.5, 20.7 + 1.5 * i], [13.0, 21.4 + 1.5 * i], [11, 21.4 + 1.5 * i]][::-1], self.M["copper"], 40, 25)
        k.disc(11.4, 28.2, 33, self.M["anod"], .7, 36); k.disc(3.4, 33, 41, self.M["steel"], .5, 20); k.disc(6, 41, 43.6, self.M["steel"], .5, 6)
        for a in np.arange(3) * 2 * math.pi / 3 + .4:
            k.put("m3k", [[13.2 * math.cos(a), 13.2 * math.sin(a), 3.6]], scale=.55)

    def cup(self, k):
        """White polymer end stop with a silver knob."""
        k.turn([[9, 0], [9, 9], [8, 10.4], [5.8, 10.4], [5.4, 9.4]], self.M["ptfe"], 32, 30, up=True); k.disc(5.4, 6, 9.4, self.M["ptfe"], .2, 24)
        k.disc(3.6, 9.4, 16, self.M["steel"], .8, 24)


# ---------------------------------------------------------------------- materials
class Nodes:
    """Tiny helper to write shader maths in Python."""

    def __init__(self, nt):
        self.nt, self.N, self.K = nt, nt.nodes, nt.links

    def new(self, t, **kw):
        n = self.N.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def feed(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.K.new(v, sock)
        else:
            sock.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self.feed(n.inputs[i], v)
        return n.outputs[0]

    def v(self, op, a, b=None, scale=None):
        n = self.new("ShaderNodeVectorMath", operation=op); self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if scale is not None:
            self.feed(n.inputs["Scale"], scale)
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs["Vector"]

    def ramp(self, x, a, b, c=0.0, d=1.0, smooth=False):
        n = self.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        for i, v in enumerate((x, a, b, c, d)):
            self.feed(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, f, a, b, kind="RGBA"):
        n = self.new("ShaderNodeMix", data_type=kind); i = 6 if kind == "RGBA" else 2
        self.feed(n.inputs[0], f); self.feed(n.inputs[i], a); self.feed(n.inputs[i + 1], b)
        return n.outputs[2 if kind == "RGBA" else 0]

    def noise(self, vec, scale, detail=3.0, rough=.55, dim="3D"):
        n = self.new("ShaderNodeTexNoise", noise_dimensions=dim); self.feed(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]

    def xyz(self, a):
        n = self.new("ShaderNodeSeparateXYZ"); self.K.new(a, n.inputs[0]); return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x=0.0, y=0.0, z=0.0):
        n = self.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.feed(n.inputs[i], v)
        return n.outputs[0]


def rgba(c):
    return srgb(c) if isinstance(c, str) else (*c[:3], 1.0)


def surf(name, color, rough, metal=0.0, breakup=.06, scale=.03, fine=0.0, aniso=0.0, tint=.05, spec=.5, coat=0.0, emit=None):
    """Base surface in millimetre scale: two sizes of roughness breakup and a little value drift."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); b = next(n for n in x.N if n.type == "BSDF_PRINCIPLED"); I = b.inputs
    I["Base Color"].default_value = rgba(color); I["Metallic"].default_value = metal; I["Specular IOR Level"].default_value = spec
    I["Anisotropic"].default_value = aniso; I["Coat Weight"].default_value = coat; I["Coat Roughness"].default_value = .08
    I["Roughness"].default_value = rough
    if breakup or tint:
        co = x.new("ShaderNodeNewGeometry").outputs["Position"]
        n = x.noise(co, scale, 4)
        if breakup:
            r = x.m("ADD", rough, x.m("MULTIPLY", x.m("SUBTRACT", n, .5), breakup * 4))
            if fine:
                r = x.m("ADD", r, x.m("MULTIPLY", x.m("SUBTRACT", x.noise(co, scale * 24, 2), .5), fine * 4))
            K = x.m("MAXIMUM", r, .02); x.K.new(K, I["Roughness"])
        if tint:
            c = rgba(color); lo, hi = tuple(v * (1 - tint) for v in c[:3]) + (1,), tuple(min(1, v * (1 + tint)) for v in c[:3]) + (1,)
            x.K.new(x.mix(x.ramp(n, .3, .7), lo, hi), I["Base Color"])
    return m


def milled(name, color=(.78, .79, .81), rough=.27, band=9.0, tilt=.010, aniso=.55, along=0):
    """Face-milled aluminium: cutter passes that each catch the light a little differently (UV in millimetres)."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); b = next(n for n in x.N if n.type == "BSDF_PRINCIPLED"); I = b.inputs
    I["Metallic"].default_value = 1.0; I["Anisotropic"].default_value = aniso
    uv = x.new("ShaderNodeUVMap").outputs[0]; u, v, _ = x.xyz(uv)
    if along:
        u, v = v, u
    pos = x.new("ShaderNodeNewGeometry").outputs["Position"]
    q = x.m("DIVIDE", v, band); k = x.m("FLOOR", q); f = x.m("FRACT", q)
    w = x.new("ShaderNodeTexWhiteNoise", noise_dimensions="1D"); x.K.new(k, w.inputs["W"]); r0 = w.outputs["Value"]
    r1, r2, _ = x.xyz(w.outputs["Color"])
    big = x.noise(pos, .012, 3); fib = x.noise(x.comb(x.m("MULTIPLY", u, .015), x.m("MULTIPLY", v, 1.6)), 1.0, 2, dim="2D")
    val = x.m("ADD", x.m("ADD", .90, x.m("MULTIPLY", r1, .13)), x.m("MULTIPLY", x.m("SUBTRACT", fib, .5), .14))
    x.K.new(x.v("SCALE", tuple(color), scale=val), I["Base Color"])
    x.K.new(x.m("ADD", x.m("ADD", rough - .05, x.m("MULTIPLY", r2, .08)), x.m("ADD", x.m("MULTIPLY", x.m("SUBTRACT", big, .5), .22), x.m("MULTIPLY", x.m("SUBTRACT", fib, .5), .10))), I["Roughness"])
    h = x.m("MULTIPLY", x.m("MULTIPLY", f, band), x.m("MULTIPLY", x.m("SUBTRACT", r0, .5), 2 * tilt))
    bp = x.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = 1.0; x.K.new(h, bp.inputs["Height"])
    x.K.new(bp.outputs[0], I["Normal"])
    tg = x.new("ShaderNodeTangent", direction_type="UV_MAP"); x.K.new(tg.outputs[0], I["Tangent"])
    I["Anisotropic Rotation"].default_value = .25 if along else 0.0
    return m


def lathed(name, color=(.70, .70, .71), rough=.24, aniso=.72, depth=.004, blend=1.0):
    """Turned metal: every pass of the tool leaves its own ring, a shade lighter or darker, sharper or duller. UV v runs along the profile in millimetres."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); b = next(n for n in x.N if n.type == "BSDF_PRINCIPLED"); I = b.inputs
    I["Metallic"].default_value = 1.0; I["Anisotropic"].default_value = aniso; _, v, _ = x.xyz(x.new("ShaderNodeUVMap").outputs[0]); pos = x.new("ShaderNodeNewGeometry").outputs["Position"]
    fine, wide = x.noise(x.comb(x.m("MULTIPLY", v, 2.6), 3.3), 1.0, 2, dim="2D"), x.noise(x.comb(x.m("MULTIPLY", v, .16), 7.7), 1.0, 2, dim="2D"); big = x.noise(pos, .02, 3)
    x.K.new(x.v("SCALE", tuple(color), scale=x.m("ADD", .92, x.m("ADD", x.m("MULTIPLY", x.m("SUBTRACT", fine, .5), .30 * blend), x.m("MULTIPLY", x.m("SUBTRACT", wide, .5), .30)))), I["Base Color"])
    x.K.new(x.m("ADD", rough, x.m("ADD", x.m("MULTIPLY", x.m("SUBTRACT", fine, .5), .16 * blend), x.m("ADD", x.m("MULTIPLY", x.m("SUBTRACT", wide, .5), .16), x.m("MULTIPLY", x.m("SUBTRACT", big, .5), .14)))), I["Roughness"])
    bp = x.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = 1.0; x.K.new(x.m("MULTIPLY", fine, depth * blend), bp.inputs["Height"]); x.K.new(bp.outputs[0], I["Normal"])
    x.K.new(x.new("ShaderNodeTangent", direction_type="UV_MAP").outputs[0], I["Tangent"]); I["Anisotropic Rotation"].default_value = .25; return m      # highlights run across the grooves: the bow tie


def amber(name="amber", rough=.34, deep=.55, color=(.47, .365, .28), tint=(.90, .795, .695), scale=9.0):
    """Glass-ceramic, honey brown and clear: part of the light comes straight through (seen soft behind a ground face, sharp behind a polished one),
    part wanders inside and gives the block its body."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); b = next(n for n in x.N if n.type == "BSDF_PRINCIPLED"); I = b.inputs
    pos = x.new("ShaderNodeNewGeometry").outputs["Position"]; n = x.noise(pos, .02, 4); drift = x.m("ADD", .92, x.m("MULTIPLY", n, .16))
    x.K.new(x.v("SCALE", tuple(color), scale=drift), I["Base Color"]); r = x.m("ADD", rough, x.m("MULTIPLY", x.m("SUBTRACT", x.noise(pos, .25, 3), .5), rough * .5)); x.K.new(r, I["Roughness"])
    I["Subsurface Weight"].default_value = 1.0; I["Subsurface Radius"].default_value = (1.0, .66, .44); I["Subsurface Scale"].default_value = scale
    I["Subsurface Anisotropy"].default_value = .3; I["IOR"].default_value = 1.54
    g = x.new("ShaderNodeBsdfRefraction"); g.inputs["Color"].default_value = rgba(tint); g.inputs["IOR"].default_value = 1.54; x.K.new(r, g.inputs["Roughness"])
    f = x.new("ShaderNodeFresnel"); f.inputs["IOR"].default_value = 1.54; mx = x.new("ShaderNodeMixShader"); out = next(n for n in x.N if n.type == "OUTPUT_MATERIAL")
    x.K.new(x.m("MULTIPLY", x.m("SUBTRACT", 1.0, f.outputs[0]), deep), mx.inputs[0]); x.K.new(b.outputs[0], mx.inputs[1]); x.K.new(g.outputs[0], mx.inputs[2]); x.K.new(mx.outputs[0], out.inputs[0])
    return m


def mirror(name, refl=(.62, .625, .645), haze=0.0, haze_rough=.3, haze_tint=(1, 1, 1), foot=0.0):
    """Super-polished multilayer mirror: perfectly sharp, optionally with a trace of wide-angle scatter. foot: the light lands on it as the same soft arc
    that crosses the reticle (UV = position / half size)."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear()
    out = x.new("ShaderNodeOutputMaterial"); g = x.new("ShaderNodeBsdfAnisotropic"); g.inputs["Color"].default_value = rgba(refl); g.inputs["Roughness"].default_value = 0
    s = g.outputs[0]
    if haze:
        h = x.new("ShaderNodeBsdfAnisotropic"); h.inputs["Color"].default_value = rgba(haze_tint); h.inputs["Roughness"].default_value = haze_rough
        mx = x.new("ShaderNodeMixShader"); mx.inputs[0].default_value = haze; x.K.new(s, mx.inputs[1]); x.K.new(h.outputs[0], mx.inputs[2]); s = mx.outputs[0]
    if foot:
        u, v, _ = x.xyz(x.new("ShaderNodeUVMap").outputs[0]); w = x.m("ADD", u, x.m("SUBTRACT", x.m("MULTIPLY", x.m("MULTIPLY", v, v), .50), .16))
        q = x.m("ADD", x.m("POWER", x.m("ABSOLUTE", x.m("DIVIDE", w, .25)), 2.0), x.m("POWER", x.m("ABSOLUTE", x.m("DIVIDE", v, .72)), 3.0))
        e = x.new("ShaderNodeEmission"); core, skirt = x.m("EXPONENT", x.m("MULTIPLY", q, -1.6)), x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", q, -.42)), .10)
        x.K.new(x.v("ADD", x.v("SCALE", (.86, .80, 1.0), scale=core), x.v("SCALE", (.50, .30, 1.0), scale=skirt)), e.inputs[0]); lp = x.new("ShaderNodeLightPath")
        seen = x.m("MULTIPLY", x.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Singular Ray"]), x.m("SUBTRACT", 1.0, x.new("ShaderNodeNewGeometry").outputs["Backfacing"])); x.K.new(x.m("MULTIPLY", seen, foot), e.inputs[1])      # a picture for the lens, no lamp: neither glass nor funnel get light from it
        ad = x.new("ShaderNodeAddShader"); x.K.new(s, ad.inputs[0]); x.K.new(e.outputs[0], ad.inputs[1]); s = ad.outputs[0]; m.cycles.emission_sampling = "NONE"
    x.K.new(s, out.inputs[0]); return m


def glow(name, color, strength, camera=True):
    """Emitter seen by the lens and by perfect mirrors only; real light comes from lamps, so it adds no noise."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear(); m.cycles.emission_sampling = "NONE"
    out, e, lp = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeEmission"), x.new("ShaderNodeLightPath")
    e.inputs[0].default_value = rgba(color); vis = x.m("MAXIMUM", lp.outputs["Is Camera Ray"] if camera else 0.0, lp.outputs["Is Singular Ray"])
    x.K.new(x.m("MULTIPLY", vis, strength), e.inputs[1]); x.K.new(e.outputs[0], out.inputs[0]); return m


# -------------------------------------------------------------------- light in vacuum
def additive(m, x, strength, color, inside=None):
    """Transparent surface that only adds light. Drawn once per crossing: on the far side, or (inside given: 1 when the ray starts within the
    shape) on the near side unless the ray starts within, so that things standing in the light do not switch it off."""
    m.cycles.emission_sampling = "NONE"
    out, e, tr, ad, geo = x.new("ShaderNodeOutputMaterial"), x.new("ShaderNodeEmission"), x.new("ShaderNodeBsdfTransparent"), x.new("ShaderNodeAddShader"), x.new("ShaderNodeNewGeometry")
    back = geo.outputs["Backfacing"]; back = back if inside is None else x.m("SUBTRACT", 1.0, x.m("ABSOLUTE", x.m("SUBTRACT", back, inside)))
    x.feed(e.inputs[0], color); x.K.new(x.m("MULTIPLY", strength, back), e.inputs[1])
    x.K.new(e.outputs[0], ad.inputs[0]); x.K.new(tr.outputs[0], ad.inputs[1]); x.K.new(ad.outputs[0], out.inputs[0])


def hash_(s):
    return sum(ord(c) * (i + 3) for i, c in enumerate(s)) % 97


def _hide(ob, glossy=True):
    ob.visible_shadow = ob.visible_diffuse = ob.visible_transmission = ob.visible_volume_scatter = False; ob.visible_glossy = glossy


def beam(name, A, B, e1, w0, w1, strength, color, streak=.55, grow=1.55, segs=40, crisp=0.0, scale=4.2):
    """Glow of the gas along a light path, integrated exactly along each view ray (no noise). Soft-edged elliptical tube
    from A to B; w0, w1 = half widths (e1 direction, other direction) at each end. Brightness follows flux per area.
    crisp > 0: an evenly filled beam with a clean edge instead, plus a denser core of that strength."""
    if crisp: grow = 1.03
    A, B = np.asarray(A, float), np.asarray(B, float); L = np.linalg.norm(B - A); a = (B - A) / L
    e1 = unit(np.asarray(e1, float) - a * np.dot(e1, a)); e2 = np.cross(a, e1); w0, w1 = np.maximum(w0, .8), np.maximum(w1, .8)
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear()
    geo, lp = x.new("ShaderNodeNewGeometry"), x.new("ShaderNodeLightPath"); D, Ln = geo.outputs["Incoming"], lp.outputs["Ray Length"]
    Q = x.v("SUBTRACT", geo.outputs["Position"], tuple(A))
    q1, q2, qa = (x.v("DOT_PRODUCT", Q, tuple(k)) for k in (e1, e2, a)); d1, d2, da = (x.v("DOT_PRODUCT", D, tuple(k)) for k in (e1, e2, a))

    def near(s):
        """Closest approach to the axis in units of the local beam width."""
        t = x.m("DIVIDE", x.m("MULTIPLY_ADD", da, s, qa) if s is not None else qa, L, clamp=True)
        i1, i2 = (x.m("DIVIDE", 1.0, x.m("MULTIPLY_ADD", t, float(w1[k] - w0[k]), float(w0[k]))) for k in (0, 1))
        x1, x2, v1, v2 = x.m("MULTIPLY", q1, i1), x.m("MULTIPLY", q2, i2), x.m("MULTIPLY", d1, i1), x.m("MULTIPLY", d2, i2)
        vv = x.m("MAXIMUM", x.m("ADD", x.m("MULTIPLY", v1, v1), x.m("MULTIPLY", v2, v2)), 1e-9)
        xv = x.m("ADD", x.m("MULTIPLY", x1, v1), x.m("MULTIPLY", x2, v2))
        return i1, i2, x1, x2, vv, xv, x.m("DIVIDE", x.m("MULTIPLY", xv, -1.0), vv)
    s0 = x.m("MINIMUM", x.m("MAXIMUM", near(None)[6], -2 * L if crisp else 0.0), Ln)
    i1, i2, x1, x2, vv, xv, s = near(s0)
    dd = x.m("MAXIMUM", x.m("SUBTRACT", x.m("ADD", x.m("MULTIPLY", x1, x1), x.m("MULTIPLY", x2, x2)), x.m("DIVIDE", x.m("MULTIPLY", xv, xv), vv)), 0.0)
    sv = x.m("SQRT", vv)
    inside = None
    if crisp:                                                                        # length of the ray inside the ellipse, between the two ends and up to the lens
        h = x.m("DIVIDE", x.m("SQRT", x.m("MAXIMUM", x.m("SUBTRACT", 1.0, dd), 0.0)), sv); dn = x.m("ADD", da, 1e-7)
        pa, pb = x.m("DIVIDE", x.m("MULTIPLY", qa, -1.0), dn), x.m("DIVIDE", x.m("SUBTRACT", L, qa), dn); lo, hi = x.m("MINIMUM", pa, pb), x.m("MINIMUM", x.m("MAXIMUM", pa, pb), Ln)
        t0, t1 = x.m("MAXIMUM", x.m("SUBTRACT", s, h), lo), x.m("MINIMUM", x.m("ADD", s, h), hi); c = x.m("MAXIMUM", x.m("SUBTRACT", t1, t0), 0.0)
        k = x.m("MULTIPLY", sv, 3.6); T = x.m("ADD", x.m("TANH", x.m("MULTIPLY", k, x.m("SUBTRACT", hi, s))), x.m("TANH", x.m("MULTIPLY", k, x.m("SUBTRACT", s, lo))))
        I = x.m("MULTIPLY_ADD", c, .55, x.m("DIVIDE", x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", dd, -9.0)), x.m("MAXIMUM", x.m("MULTIPLY", T, .6 * crisp), 0.0)), sv))
        tl = x.m("DIVIDE", x.m("MULTIPLY_ADD", da, Ln, qa), L); tc = x.m("MAXIMUM", x.m("MINIMUM", tl, 1.0), 0.0)            # where the ray starts
        z = [x.m("DIVIDE", x.m("MULTIPLY_ADD", d, Ln, q), x.m("MULTIPLY_ADD", tc, float(w1[k_] - w0[k_]) * grow, float(w0[k_]) * grow)) for k_, (d, q) in enumerate(((d1, q1), (d2, q2)))]
        inside = x.m("MULTIPLY", x.m("LESS_THAN", x.m("ADD", x.m("MULTIPLY", z[0], z[0]), x.m("MULTIPLY", z[1], z[1])), 1.0), x.m("LESS_THAN", x.m("ABSOLUTE", x.m("SUBTRACT", tl, .5)), .5))
    else:
        k = x.m("MULTIPLY", sv, 1.697)
        T = x.m("ADD", x.m("TANH", x.m("MULTIPLY", k, x.m("SUBTRACT", Ln, s))), x.m("TANH", x.m("MULTIPLY", k, s)))
        I = x.m("MULTIPLY", x.m("DIVIDE", x.m("EXPONENT", x.m("MULTIPLY", dd, -2.0)), sv), x.m("MULTIPLY", T, .6267))
    I = x.m("MULTIPLY", x.m("MULTIPLY", I, x.m("MULTIPLY", i1, i2)), strength)
    if streak:                                                                       # hundreds of sub-beams, one per facet: faint shafts
        v1, v2 = x.m("MULTIPLY", d1, i1), x.m("MULTIPLY", d2, i2)
        if crisp:                                                                    # by how far to the side of the axis the ray passes: the same all along a shaft
            u1, u2 = x.m("DIVIDE", x.m("SUBTRACT", x.m("MULTIPLY", x1, v2), x.m("MULTIPLY", x2, v1)), sv), x.m("MULTIPLY", x.m("DIVIDE", v1, sv), .12)
        else:
            u1, u2 = x.m("MULTIPLY_ADD", v1, s, x1), x.m("MULTIPLY_ADD", v2, s, x2)
        n = x.noise(x.comb(u1, u2, float(hash_(name))), scale, 2.0, .6)
        I = x.m("MULTIPLY", I, x.ramp(n, .34, .66, 1 - streak, 1 + streak))
    additive(m, x, I, rgba(color), inside)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False); R = []
    for t in np.linspace(0, 1, 9):
        w = (w0 + (w1 - w0) * t) * grow; c = A + a * (L * t)
        R.append(c + np.outer(np.cos(th) * w[0], e1) + np.outer(np.sin(th) * w[1], e2))
    b = Build(); R = np.array(R); n = segs
    for u, w in zip(R, R[1:]):
        i = np.arange(n); j = (i + 1) % n
        b.add(np.concatenate([u, w]), None, np.stack([i, j, j + n, i + n], 1).ravel(), np.full(n, 4), m)
    b.add(R[0], None, np.arange(n)[::-1], [n], m); b.add(R[-1], None, np.arange(n), [n], m)
    ob = b.object(name); _hide(ob); return ob


def cone_beam(name, A, B, e1, w0, w1, strength, color, streak=.9, core=.6, scale=8.0, segs=96):
    """A beam that converges on B. Every ray of light keeps its place in the (shrinking) cross-section, and in that picture a view ray is a
    straight line and light per area adds up evenly along it, so the glow is exact even with the lens inside the cone. w0 = (half width along
    e1, across), w1 = half width along e1 at B; the shape stays the same."""
    A, B = np.asarray(A, float), np.asarray(B, float); L = np.linalg.norm(B - A); a = (B - A) / L; e1 = unit(np.asarray(e1, float) - a * np.dot(e1, a)); e2 = np.cross(a, e1); r2 = w0[1] / w0[0]; k = (w1 - w0[0]) / L
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear()
    geo, lp = x.new("ShaderNodeNewGeometry"), x.new("ShaderNodeLightPath"); D, Ln = geo.outputs["Incoming"], lp.outputs["Ray Length"]; Q = x.v("SUBTRACT", geo.outputs["Position"], tuple(A))
    dot = lambda u, w: x.v("DOT_PRODUCT", u, tuple(w))
    W = x.m("MULTIPLY_ADD", dot(Q, a), k, float(w0[0])); g = x.m("MULTIPLY", dot(D, a), k); iW = x.m("DIVIDE", 1.0, W)
    y1, y2 = x.m("MULTIPLY", dot(Q, e1), iW), x.m("MULTIPLY", dot(Q, e2 / r2), iW)
    v1, v2 = x.m("SUBTRACT", dot(D, e1), x.m("MULTIPLY", g, y1)), x.m("SUBTRACT", dot(D, e2 / r2), x.m("MULTIPLY", g, y2))
    lens = x.m("DIVIDE", Ln, x.m("MULTIPLY_ADD", g, Ln, W)); sq = lambda u, w, p, q: x.m("ADD", x.m("MULTIPLY", u, p), x.m("MULTIPLY", w, q)); qa = dot(Q, a); dn = x.m("ADD", dot(D, a), 1e-7); E = .994
    pa, pb = x.m("DIVIDE", x.m("DIVIDE", x.m("MULTIPLY", qa, -1.0), dn), float(w0[0])), x.m("DIVIDE", x.m("DIVIDE", x.m("SUBTRACT", L * E, qa), dn), float(w0[0] + (w1 - w0[0]) * E))      # the two ends
    lo, hi = x.m("MINIMUM", pa, pb), x.m("MINIMUM", x.m("MAXIMUM", pa, pb), lens)
    vv = x.m("MAXIMUM", sq(v1, v2, v1, v2), 1e-9); yv = sq(y1, y2, v1, v2); s = x.m("DIVIDE", x.m("MULTIPLY", yv, -1.0), vv)
    dd = x.m("MAXIMUM", x.m("SUBTRACT", sq(y1, y2, y1, y2), x.m("DIVIDE", x.m("MULTIPLY", yv, yv), vv)), 0.0); sv = x.m("SQRT", vv)
    h = x.m("DIVIDE", x.m("SQRT", x.m("MAXIMUM", x.m("SUBTRACT", 1.0, dd), 0.0)), sv)
    t0, t1 = x.m("MAXIMUM", x.m("SUBTRACT", s, h), lo), x.m("MINIMUM", x.m("ADD", s, h), hi); c = x.m("MAXIMUM", x.m("SUBTRACT", t1, t0), 0.0)
    q = x.m("MULTIPLY", sv, 3.6); T = x.m("ADD", x.m("TANH", x.m("MULTIPLY", q, x.m("SUBTRACT", hi, s))), x.m("TANH", x.m("MULTIPLY", q, x.m("SUBTRACT", s, lo))))
    I = x.m("MULTIPLY_ADD", c, .55, x.m("DIVIDE", x.m("MULTIPLY", x.m("EXPONENT", x.m("MULTIPLY", dd, -9.0)), x.m("MAXIMUM", x.m("MULTIPLY", T, .6 * core), 0.0)), sv))
    I = x.m("MULTIPLY", I, x.m("MULTIPLY", iW, strength / r2)); mid = x.m("MULTIPLY", x.m("ADD", t0, t1), .5); at = lambda k: (x.m("MULTIPLY_ADD", v1, k, y1), x.m("MULTIPLY_ADD", v2, k, y2))
    n = x.noise(x.comb(*at(mid), float(hash_(name))), scale, 2.0, .6); u1, u2 = at(t0); z1, z2 = at(lens)
    f = x.ramp(x.m("SQRT", sq(u1, u2, u1, u2)), .45, 1.0, 0.0, streak)                 # smooth where the ray leaves through the focus itself
    inside = x.m("MULTIPLY", x.m("LESS_THAN", sq(z1, z2, z1, z2), 1.004 ** 2), x.m("LESS_THAN", x.m("ABSOLUTE", x.m("SUBTRACT", x.m("DIVIDE", x.m("MULTIPLY_ADD", dot(D, a), Ln, qa), L * E), .5)), .5))
    additive(m, x, x.m("MULTIPLY", I, x.m("MULTIPLY_ADD", x.ramp(n, .34, .66, -1.0, 1.0), f, 1.0)), rgba(color), inside)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False); i = np.arange(segs); j = (i + 1) % segs; b = Build()
    R = [A + a * (L * t) + 1.004 * (w0[0] + (w1 - w0[0]) * t) * (np.outer(np.cos(th), e1) + np.outer(np.sin(th) * r2, e2)) for t in (0.0, .994)]                          # just short of the wafer: the two must not coincide
    b.add(np.concatenate(R), None, np.stack([i, j, j + segs, i + segs], 1).ravel(), np.full(segs, 4), m); b.add(R[0], None, i[::-1], [segs], m); b.add(R[1], None, i, [segs], m)
    ob = b.object(name); _hide(ob); return ob


def ball_glow(name, c, a, R, strength, color, segs=48):
    """Soft glow around a point, density 1/(r^2+a^2)^2 fading to nothing at radius R, integrated exactly along the ray."""
    m = bpy.data.materials.new(name); x = Nodes(m.node_tree); x.N.clear()
    geo, lp = x.new("ShaderNodeNewGeometry"), x.new("ShaderNodeLightPath"); D, Ln = geo.outputs["Incoming"], lp.outputs["Ray Length"]
    Q = x.v("SUBTRACT", tuple(float(v) for v in c), geo.outputs["Position"])
    s0 = x.v("DOT_PRODUCT", Q, D); b2 = x.m("MAXIMUM", x.m("SUBTRACT", x.v("DOT_PRODUCT", Q, Q), x.m("MULTIPLY", s0, s0)), 0.0)
    B2 = x.m("ADD", b2, a * a); Bq = x.m("SQRT", B2)

    def F(s):
        return x.m("ADD", x.m("DIVIDE", s, x.m("MULTIPLY", x.m("MULTIPLY", B2, 2.0), x.m("ADD", B2, x.m("MULTIPLY", s, s)))),
                   x.m("DIVIDE", x.m("ARCTANGENT", x.m("DIVIDE", s, Bq)), x.m("MULTIPLY", x.m("MULTIPLY", B2, Bq), 2.0)))
    I = x.m("SUBTRACT", F(x.m("SUBTRACT", Ln, s0)), F(x.m("MULTIPLY", s0, -1.0)))
    I = x.m("MAXIMUM", I, 0.0)
    fade = x.ramp(x.m("SQRT", b2), .55 * R, .98 * R, 1.0, 0.0, smooth=True)
    additive(m, x, x.m("MULTIPLY", x.m("MULTIPLY", I, 2 * a ** 3 / math.pi * strength), fade), rgba(color))
    b = Build(); th = np.linspace(0, np.pi, segs // 2 + 1)
    b.lathe(np.c_[R * np.sin(th), -R * np.cos(th)], m, segs, center=c); ob = b.object(name); _hide(ob); return ob
