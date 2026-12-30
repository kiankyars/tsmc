"""Shot 3 modelling kit: Build with a transform stack, smooth lofts with real creases, atlas decals, fast keyframes, shared materials."""
import contextlib, math
import numpy as np
import bpy
from fab.geo import Build, rrect, inset, instances, fillet_path
from . import cleanroom_mats as cm, cleanroom_labels as cl


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def corner_normals(V, F, angle=32.0):
    """Per-corner normals of a quad or triangle soup with shared vertices: faces that meet at less than `angle` are smoothed, area weighted."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    k = F.shape[1]
    P = V[F]
    if k == 4:
        fn = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) / 2
    else:
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) / 2
    ar = np.linalg.norm(fn, axis=1); un = fn / np.maximum(ar, 1e-20)[:, None]
    vid = F.reshape(-1); fid = np.repeat(np.arange(len(F)), k)
    o = np.argsort(vid, kind="stable"); vs, fs = vid[o], fid[o]
    st = np.searchsorted(vs, vid, "left"); en = np.searchsorted(vs, vid, "right")
    acc = np.zeros((len(vid), 3)); cs = math.cos(math.radians(angle))
    for j in range(int((en - st).max())):
        q = np.minimum(st + j, len(vs) - 1); ok = (st + j < en)
        g = fs[q]; d = (un[g] * un[fid]).sum(1)
        acc += np.where((ok & (d > cs))[:, None], fn[g], 0)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.where(ln > 1e-18, acc / np.maximum(ln, 1e-18), un[fid])


class B(Build):
    def __init__(self):
        super().__init__(); self.X = [np.eye(4)]

    def add(self, verts, normals, loops, totals, mat, uv=None):
        X = self.X[-1]
        if len(self.X) > 1:
            verts = np.asarray(verts, float) @ X[:3, :3].T + X[:3, 3]
            normals = np.asarray(normals, float) @ X[:3, :3].T
            if np.linalg.det(X[:3, :3]) < 0:                       # mirrored: turn every face over
                loops, totals = np.asarray(loops), np.asarray(totals)
                e = np.cumsum(totals); s = e - totals
                idx = np.concatenate([np.arange(b - 1, a - 1, -1) for a, b in zip(s, e)]) if len(set(totals.tolist())) > 1 else (e[:, None] - 1 - np.arange(totals[0])[None]).reshape(-1)
                loops = loops[idx]
                uv = np.asarray(uv)[idx] if uv is not None else None
        super().add(verts, normals, loops, totals, mat, uv)

    @contextlib.contextmanager
    def at(self, x=0.0, y=0.0, z=0.0, r=0.0, sx=1.0, sy=1.0, R=None):
        X = np.eye(4); X[:3, :3] = (rz(math.radians(r)) if R is None else np.asarray(R, float)) @ np.diag([sx, sy, 1.0]); X[:3, 3] = (x, y, z)
        self.X.append(self.X[-1] @ X)
        try:
            yield self
        finally:
            self.X.pop()

    def soup(self, V, F, mat, angle=32.0, uv=None):
        """Quads (n,4) or triangles over shared vertices, auto-smoothed. uv per corner (n,k,2)."""
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        nn = corner_normals(V, F, angle); k = F.shape[1]
        self.add(V[F].reshape(-1, 3), nn, np.arange(F.size), np.full(len(F), k), mat, None if uv is None else np.asarray(uv, float).reshape(-1, 2))
        return self

    def loft(self, rings, mat, angle=32.0, closed=True, cap0=False, cap1=False, uv=None):
        """rings: (m, n, 3). Consecutive rings are joined. Outside is to the left of ring direction x ring order (counter-clockwise rings going up)."""
        R = np.asarray(rings, float); m, n, _ = R.shape
        c = n if closed else n - 1
        i = np.arange(c); j = (i + 1) % n
        k = np.arange(m - 1)[:, None] * n
        F = np.stack([k + i, k + j, k + n + j, k + n + i], -1).reshape(-1, 4)
        if uv is not None:
            u, v = uv                                               # u along ring order (m), v around (n)
            U = np.stack([np.broadcast_to(u[:-1, None], (m - 1, c)), np.broadcast_to(u[:-1, None], (m - 1, c)), np.broadcast_to(u[1:, None], (m - 1, c)), np.broadcast_to(u[1:, None], (m - 1, c))], -1)
            vv = np.r_[v, v[:1]] if closed else v
            Vv = np.stack([np.broadcast_to(vv[i][None], (m - 1, c)), np.broadcast_to(vv[i + 1][None], (m - 1, c)), np.broadcast_to(vv[i + 1][None], (m - 1, c)), np.broadcast_to(vv[i][None], (m - 1, c))], -1)
            uv = np.stack([U, Vv], -1).reshape(-1, 4, 2)
        self.soup(R.reshape(-1, 3), F, mat, angle, uv)
        for on, ring, s in ((cap0, R[0], -1), (cap1, R[-1], 1)):
            if on:
                q = ring[::-1] if s < 0 else ring
                d = np.roll(q, -1, 0) - q; e = np.cross(q - q.mean(0), d).sum(0); e /= max(np.linalg.norm(e), 1e-20)
                self.add(q, np.tile(e, (n, 1)), np.arange(n), [n], mat)
        return self

    def body(self, poly, prof, mat, cap0=True, cap1=True, angle=32.0):
        """Vertical body: outline poly (counter-clockwise), prof = [(z, inset), ...] from bottom to top."""
        rings = [np.c_[inset(np.asarray(poly, float), d) if d else np.asarray(poly, float), np.full(len(poly), z)] for z, d in prof]
        return self.loft(rings, mat, angle, True, cap0, cap1)

    def sheet(self, x0, x1, z0, z1, y, mat, uv=(0, 0, 1, 1)):
        """Upright quad that faces -Y, with an atlas rectangle (u0, v0, u1, v1)."""
        u0, v0, u1, v1 = uv
        return self.quads([[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]], mat, [[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])

    def lab(self, name, x, z, h, y, mat=None, w=None):
        """Printed label by name, centre x z, height h, on a surface at y that faces -Y. Labels are thin plates."""
        u = LIB["uv"][name]; w = w or h * u[4]
        return self.sheet(x - w / 2, x + w / 2, z - h / 2, z + h / 2, y - 0.0012, mat or LIB["label"], u[:4])

    def bolts(self, P, r, h, mat, axis=(0, -1, 0), segs=8):
        P = np.asarray(P, float).reshape(-1, 3)
        return self.cyls(P, P + np.asarray(axis, float) * h, r, mat, segs)


# ------------------------------------------------------------------------------------------------- keyframes
def animate(ob, frames, **ch):
    """Linear keys for every frame at once. channels: loc (n,3), rot (n,3), scale (n,3), or a data path given as path=(name, values)."""
    act = bpy.data.actions.new(ob.name)
    slot = act.slots.new(id_type="OBJECT", name=ob.name)
    cb = act.layers.new("L").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    fr = np.asarray(frames, float); n = len(fr)
    names = {"loc": "location", "rot": "rotation_euler", "scale": "scale"}
    for k, v in ch.items():
        path, v = (names[k], np.asarray(v, float)) if k in names else (v[0], np.asarray(v[1], float))
        v = v.reshape(n, -1)
        for c in range(v.shape[1]):
            a = v[:, c]
            fc = cb.fcurves.new(path, index=c)
            if np.ptp(a) < 1e-7:
                fc.keyframe_points.add(1); co = np.array([fr[0], a[0]])
            else:
                fc.keyframe_points.add(n); co = np.stack([fr, a], 1).ravel()
            fc.keyframe_points.foreach_set("co", co)
            fc.keyframe_points.foreach_set("interpolation", np.ones(len(co) // 2, np.int32))      # 1 = linear
            fc.update()
    ad = ob.animation_data_create(); ad.action = act; ad.action_slot = slot
    return act


def place(me, name, loc=(0, 0, 0), rot=0.0, col=None, props=None):
    ob = bpy.data.objects.new(name, me); ob.location = loc; ob.rotation_euler = (0, 0, rot)
    for k, v in (props or {}).items():
        ob[k] = v
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


# ------------------------------------------------------------------------------------------- shared materials
LIB = {}


def library():
    """Every material of the shot, once per scene."""
    LIB.clear()
    from fab.mats import as_image
    paths, uv = cl.make()
    P, M, K, T = cm.paint, cm.metal, cm.plain, cm.tinted
    L = dict(
        cover=P("cover", "#dfddd6", 0.33, 0.02, peel=0.00003), black=K("black", "#1a1a1b", 0.42), rubber=K("rubber", "#111112", 0.68), dark=K("dark", "#0a0a0b", 0.6), void=K("void", "#010101", 0.9, spec=0.0),
        grey=P("grey", "#6d6f72", 0.45), lgrey=P("lgrey", "#a9abab", 0.42), white=P("white", "#dddcd4", 0.40, 0.03, wave=0.0008), white2=P("white2", "#cfd0ca", 0.44, 0.03, wave=0.0008), white3=P("white3", "#d9dadd", 0.38, 0.025, wave=0.0008),
        gloss=P("gloss", "#dcdcd8", 0.11, 0.02, wave=0.0022), blue=P("blue", "#7c89ac", 0.42), pblue=P("pblue", "#9a9dbc", 0.42), navy=P("navy", "#1f2748", 0.38), red=P("red", "#782623", 0.40), yellow=P("yellow", "#f1df2e", 0.42),
        redbtn=K("redbtn", "#b0141b", 0.35), bluebtn=K("bluebtn", "#1d3f86", 0.35), amber=K("amberp", "#d9801a", 0.4), beige=P("beige", "#c9c3b2", 0.5),
        alu=M("alu", "#b9bbbd", 0.30), rail=cm.rail("rail", "#b3b6ba", 0.34), steel=M("steel", "#a9a7a2", 0.29, brush="z", amount=0.25, wave=0.0003, var=0.02), satin=M("satin", "#aeb0b2", 0.36, wave=0.0006, var=0.02), clad=M("clad", "#cfcecb", 0.40, brush="z", amount=0.18, wave=0.0002, var=0.01), steelx=M("steelx", "#a9a7a2", 0.29, brush="x", amount=0.25, wave=0.0003, var=0.02), zinc=M("zinc", "#8f9294", 0.42), chrome=M("chrome", "#c8c8c8", 0.12),
        foup=P("foup", "#201f1f", 0.27, 0.07, spec=0.45), foupm=P("foupm", "#262525", 0.42, 0.05), copper=T("copper", (0.92, 0.580, 0.280), 0.03, 1.56), comb=K("comb", "#8a5a34", 0.35), clear=T("clear", (0.86, 0.88, 0.88), 0.03, 1.49), frost=cm.frost("frost"),
        smoke=T("smoke", (0.10, 0.105, 0.115), 0.02), amberw=T("amberw", (0.62, 0.26, 0.02), 0.02), glass=T("glass", (0.72, 0.76, 0.76), 0.02), belt=P("belt", "#b7b6ae", 0.6), wafer=cm.wafer("wafer"),
        label=cm.decal("label", as_image("labels", paths["labels"]), 0.42), vid=cm.decal("vid", as_image("ids", paths["ids"]), 0.4, cells=(16, 16), attr="vid", alpha=True), disp=cm.decal("disp", as_image("disp", paths["disp"]), 0.12, emit=2.2, cells=(4, 8), attr="vdisp"),
        toolid=cm.decal("toolid", as_image("toolid", paths["toolid"]), 0.4, cells=(8, 12), attr="tid"), screen=cm.decal("screen", as_image("screens", paths["screens"]), 0.10, emit=1.15),
        led_g=cm.glow("led_g", (0.10, 1.0, 0.25), 7, sample=False), led_r=cm.glow("led_r", (1.0, 0.07, 0.03), 6, sample=False), led_a=cm.glow("led_a", (1.0, 0.42, 0.04), 6, sample=False), led_b=cm.glow("led_b", (0.10, 0.35, 1.0), 7, sample=False), led_w=cm.glow("led_w", (0.8, 0.95, 1.0), 6, sample=False),
        tw_r=cm.lens("tw_r", (0.55, 0.03, 0.02)), tw_a=cm.lens("tw_a", (0.75, 0.33, 0.02)), tw_g=cm.lens("tw_g", (0.03, 0.42, 0.12)), tw_b=cm.lens("tw_b", (0.04, 0.12, 0.55)), tw_w=cm.lens("tw_w", (0.6, 0.6, 0.6)),
        tw_gon=cm.glow("tw_gon", (0.06, 1.0, 0.22), 2.6, sample=False), tw_aon=cm.glow("tw_aon", (1.0, 0.45, 0.03), 2.6, sample=False), tw_bon=cm.glow("tw_bon", (0.06, 0.25, 1.0), 2.6, sample=False),
        copper2=K("copper2", "#4a1f0c", 0.18), glass2=K("glass2", "#050607", 0.04, spec=0.8), lpanel=P("lpanel", "#b4b7bb", 0.36, 0.02, wave=0.0008), strip=cm.zone_glow("strip", 16.0),
        shaft=P("shaft", "#a2a3ab", 0.34, 0.02), laserglass=T("laserglass", (0.84, 0.82, 0.88), 0.010, 1.20), violet=cm.violet("violet"), servlight=cm.glow("servlight", (0.58, 0.27, 1.0), 7.0, sample=True), cranew=P("cranew", "#dfe0dc", 0.38, 0.02),
        suit=cm.suit("suit", "#cfd1d0"), suitb=cm.suit("suitb", "#9fb4d2"), hood=cm.suit("hood", "#d9dbda"), mask=P("mask", "#b9cbe0", 0.6), glove=K("glove", "#4f7fb8", 0.36), boot=P("boot", "#bfc3c6", 0.5),
        teal=P("teal", "#4c8a86", 0.4), pipegrey=P("pipegrey", "#8e8f8d", 0.45), hose=K("hose", "#26272a", 0.5), orange=K("orangep", "#c9571a", 0.45), hvline=K("hvline", "#6b3010", 0.6), greenp=P("greenp", "#2f7f55", 0.45), tape=K("tape", "#111112", 0.35), tapel=K("tapel", "#c9c9bd", 0.35),
    )
    for k in ("foup", "foupm", "black"):
        cm.litho_tint(L[k])
    LIB.update(L); LIB["uv"] = uv
    return LIB


def cell(i, cols=4, rows=3):
    """UV rectangle of screen number i."""
    c, r = i % cols, i // cols % rows
    return (c / cols + 0.001, 1 - (r + 1) / rows + 0.001, (c + 1) / cols - 0.001, 1 - r / rows - 0.001)
