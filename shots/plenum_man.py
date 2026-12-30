"""Plenum: one technician, kneeling over an opened unit. He is never closer than seven metres, so only the shape counts: a loose hooded coverall on a real pose.

Body = union of capsules. The coverall is cut wider and longer than the body and dropped over it with a cloth simulation, which gives the folds.
Baked once into work/assets/plenum:  .venv/bin/python -m shots.plenum_man
Person frame: knees on z = 0, facing +y. Metres."""
import hashlib, inspect, math
from pathlib import Path
import numpy as np

CACHE = Path(__file__).resolve().parent.parent / "work" / "assets" / "plenum"
LEAN = 34.0                                                             # upper body bent forward, on top of its round back
HIP = np.array([.0, -.075, .545])
SHANK = .56                                                             # overboots begin here along the lower leg


def _rx(deg):
    """Bend forward (from up towards +y)."""
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])


T = _rx(LEAN)


def joints():
    up = lambda *v: tuple(HIP + T @ np.array(v, float))
    # right knee on the deck, left foot planted, left forearm on the knee, right hand down in the open unit
    return dict(pelvis=tuple(HIP), waist=up(0, .030, .150), chest=up(.004, .074, .335), neck=up(.006, .118, .500), head=up(.012, .176, .640), look=(62, -10),
                sh=[up(-.180, .088, .440), up(.186, .100, .418)], el=[(-.232, .235, .640), (.232, .330, .560)], wr=[(-.090, .455, .625), (.150, .540, .400)], ha=[(-.020, .525, .600), (.112, .600, .345)],
                hip=[(-.092, -.050, .520), (.095, -.075, .500)], kn=[(-.150, .365, .535), (.120, .055, .072)], an=[(-.150, .350, .105), (.135, -.350, .135)], toe=[(-.175, .530, .045), (.150, -.375, .038)])


def _look(J):
    p, w = J["look"]; d, e = math.cos(math.radians(w)), math.sin(math.radians(w))
    return np.array([[d, -e, 0], [e, d, 0], [0, 0, 1.0]]) @ _rx(p)


def _capsules(J):
    """List of (p0, p1, r0, r1, slack, part); part = coverall 0, gloves 1, overboots 2, hood 3."""
    V = lambda a: np.array(a, float); t = lambda *v: T @ V(v)
    n, h, ch = V(J["neck"]), V(J["head"]), V(J["chest"]); R = _look(J); H = lambda *a: h + R @ V(a)
    c = [(V(J["pelvis"]), V(J["waist"]), .136, .122, .034, 0), (V(J["waist"]), ch, .122, .130, .038, 0)]
    for x in (-.045, .045):
        c.append((V(J["waist"]) + t(x, 0, .02), ch + t(x * 1.35, 0, .02), .105, .108, .034, 0))
    c.append((ch + t(0, 0, .05), n, .110, .060, .018, 0))
    c += [(n - t(0, 0, .03), H(0, -.02, -.05), .066, .066, .016, 3), (H(0, -.022, .040), H(0, .018, .036), .083, .080, .012, 3), (H(0, -.020, 0), H(0, .024, -.030), .079, .070, .012, 3), (H(0, .030, -.070), H(0, .036, -.040), .050, .058, .008, 3),
          (H(0, -.034, -.050), n + t(0, -.036, -.045), .062, .088, .018, 3)]
    for i in (0, 1):
        s, e, w, a = (V(J[k][i]) for k in ("sh", "el", "wr", "ha")); o = (-1, 1)[i]
        m = ch + t(o * .07, 0, .055); q0, q1 = n + t(o * .020, -.012, -.040), s + t(-o * .022, 0, -.014)
        c += [(m, s + t(-o * .012, 0, -.030), .090, .050, .018, 0), (q0, q1, .064, .052, .014, 0), (s + t(0, 0, -.020), e, .050, .042, .032, 0), (e, w, .041, .029, .028, 0)]
        d = (a - w) / np.linalg.norm(a - w)
        c += [(w - d * .02, w + d * .03, .034, .032, .005, 1), (w + d * .03, w + d * .16, .036, .020, .003, 1)]
        p, k, an, toe = (V(J[q][i]) for q in ("hip", "kn", "an", "toe")); top = k + (an - k) * SHANK; heel = an + ([0, -.034, -.040] if i == 0 else [0, -.050, .010])
        c += [(V(J["pelvis"]) + [o * .045, 0, -.01], p, .124, .106, .032, 0), (p, k, .090, .062, .038, 0), (k, k + (top - k) * .92, .060, .052, .040, 0), (top - (an - k) * .06, an, .056, .046, .014, 2), (heel, toe, .046, .036, .012, 2)]
    return c


def _mesh(caps, suit):
    import bpy
    from fab.geo import Build
    m = bpy.data.materials.get("tmp") or bpy.data.materials.new("tmp"); b = Build()
    for p0, p1, r0, r1, slack, _ in caps:
        g = slack if suit else 0.0; r0, r1 = r0 + g, r1 + g
        d = p1 - p0; l = np.linalg.norm(d); d = d / l; a = np.cross([0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0], d); a /= np.linalg.norm(a); q = np.cross(d, a)
        th = np.linspace(0, 2 * math.pi, 25); ph = np.linspace(-math.pi / 2, 0, 7)
        rows = [(p0 + d * r0 * math.sin(f), r0 * max(math.cos(f), .02)) for f in ph] + [(p1 - d * r1 * math.sin(f), r1 * max(math.cos(f), .02)) for f in ph[::-1]]
        G = np.array([c[None] + r * (a[None] * np.cos(th)[:, None] + q[None] * np.sin(th)[:, None]) for c, r in rows])
        b.grid(G[..., 0], G[..., 1], G[..., 2], m)
    return b.object("caps")


def _remesh(ob, voxel, smooth):
    import bpy
    r = ob.modifiers.new("r", "REMESH"); r.mode = "VOXEL"; r.voxel_size = voxel
    s = ob.modifiers.new("s", "SMOOTH"); s.factor = .5; s.iterations = smooth
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); ob.modifiers.clear(); ob.data = me
    return ob


def _chain(V, pts):
    """Distance of every vertex to a chain of joints, how far along the chain it sits, and the direction there."""
    best, along, dirs, s0 = np.full(len(V), 9.0), np.zeros(len(V)), np.zeros((len(V), 3)), 0.0
    for p, q in zip(pts, pts[1:]):
        p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; l = np.linalg.norm(d); t = np.clip((V - p) @ d / l ** 2, 0, 1); r = np.linalg.norm(V - p - t[:, None] * d, axis=1)
        m = r < best; best[m], along[m], dirs[m] = r[m], s0 + t[m] * l, d / l; s0 += l
    return best, along, dirs


def _cut(V, J, legs=.13, arms=.15, girth=.055, body=.05):
    """The shape the garment was sewn in: longer in the legs, sleeves and back than the pose leaves room for."""
    R = V.copy(); a = T @ [0, 0, 1.0]; u = (V - HIP) @ a; R += (body * np.maximum(u, 0))[:, None] * a
    side = V - HIP - u[:, None] * a; R += side * (girth * np.clip(u / .1, 0, 1))[:, None]
    rt = _chain(V, [J["pelvis"], J["waist"], J["chest"]])[0]
    for i in (0, 1):
        for names, k, lim in ((("hip", "kn", "an"), legs, .17), (("sh", "el", "wr"), arms, .115)):
            r, s, d = _chain(V, [J[n][i] for n in names]); own = np.clip((lim - r) / .03, 0, 1) * (np.clip((rt - r - .01) / .06, 0, 1) if k == legs else 1)
            R += d * (k * s * own)[:, None]
    return R


def _noise(V, r, size):
    k = r.normal(0, 1, (24, 3)); k *= (2 * math.pi / size / np.linalg.norm(k, axis=1))[:, None]; ph = r.uniform(0, 2 * math.pi, 24)
    return np.sin(V @ k.T + ph).sum(1) / math.sqrt(12)


def _out(ob, sub=0):
    import bpy
    if sub:
        s = ob.modifiers.new("d", "SUBSURF"); s.levels = s.render_levels = sub
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); F = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", F)
    return V.reshape(-1, 3), F.reshape(-1, 4)


def bake(frames=52, voxel=.0175, bend=2.2):
    """Run the cloth simulation in the current (empty) scene. -> vertices, faces, part of every face."""
    import bpy
    J = joints(); sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, frames; caps = _capsules(J)
    body = _remesh(_mesh(caps, False), .014, 5); body.name = "body"
    suit = _remesh(_mesh([c for c in caps if c[5] == 0], True), voxel, 4); suit.name = "suit"
    n = len(suit.data.vertices); V = np.empty(n * 3); suit.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3); pin = np.zeros(n)
    for i in (0, 1):
        w, e, k, an = (np.array(J[q][i], float) for q in ("wr", "el", "kn", "an")); d = (w - e) / np.linalg.norm(w - e)
        pin[((V - w) @ d > -.030) & (np.linalg.norm(V - w, axis=1) < .10)] = 1                                  # cuffs
        d = (an - k) / np.linalg.norm(an - k); L = np.linalg.norm(an - k); u = (V - k) @ d
        pin[(u > (SHANK - .10) * L) & (np.linalg.norm(V - k - u[:, None] * d, axis=1) < .13)] = 1               # trouser ends
    nk, ax = np.array(J["neck"]), T @ [0, 0, 1.0]; pin[((V - nk) @ ax > -.030) & (np.linalg.norm(V - nk, axis=1) < .14)] = 1      # collar
    g = suit.vertex_groups.new(name="pin"); g.add(np.where(pin > 0)[0].tolist(), 1.0, "REPLACE")
    ws = np.array(J["waist"]); belt = (np.abs((V - ws) @ ax + .02) < .016) & (np.linalg.norm(V - ws, axis=1) < .20); g.add(np.where(belt & (pin == 0))[0].tolist(), .12, "REPLACE")
    r = np.random.default_rng(6); C = _cut(V, J)
    suit.shape_key_add(name="Basis"); sk = suit.shape_key_add(name="cut"); sk.data.foreach_set("co", C.astype(np.float32).ravel()); sk.value = 0
    me = suit.data; N = np.empty(n * 3); me.vertices.foreach_get("normal", N); N = N.reshape(-1, 3)
    S = V + ((pin == 0) * .005 * _noise(V * [1, 1, 1.5], r, .17))[:, None] * N; me.shape_keys.key_blocks[0].data.foreach_set("co", S.astype(np.float32).ravel()); me.vertices.foreach_set("co", S.astype(np.float32).ravel())
    body.modifiers.new("Collision", "COLLISION"); body.collision.thickness_outer = .006; body.collision.cloth_friction = 14
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -.004)); fl = bpy.context.object; fl.modifiers.new("Collision", "COLLISION"); fl.collision.thickness_outer = .004
    c = suit.modifiers.new("Cloth", "CLOTH"); s = c.settings
    s.quality = 8; s.mass = .17; s.tension_stiffness = 30; s.compression_stiffness = 22; s.shear_stiffness = 10; s.bending_model = "ANGULAR"; s.bending_stiffness = bend; s.air_damping = 1.2
    s.tension_damping = s.compression_damping = 5; s.shear_damping = 5; s.bending_damping = .4
    s.vertex_group_mass = "pin"; s.pin_stiffness = 1.0; s.rest_shape_key = sk
    c.collision_settings.use_collision = True; c.collision_settings.distance_min = .006; c.collision_settings.collision_quality = 3
    c.collision_settings.use_self_collision = True; c.collision_settings.self_distance_min = .006
    c.point_cache.frame_start, c.point_cache.frame_end = 1, frames
    for f in range(1, frames + 1):
        sc.frame_set(f)
    ob = bpy.data.objects.new("out", bpy.data.meshes.new_from_object(suit.evaluated_get(bpy.context.evaluated_depsgraph_get()))); sc.collection.objects.link(ob)
    Vs, Fs, M = [], [], []; k = 0
    for part, (v, f) in [(0, _out(ob, 1))] + [(q, _out(_remesh(_mesh([c for c in caps if c[5] == q], True), (.007, .009, .009)[q - 1], 4))) for q in (1, 2, 3)]:
        Vs.append(v); Fs.append(f + k); M.append(np.full(len(f), part, np.int8)); k += len(v)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(M)


def _key():
    return hashlib.md5((repr(joints()) + "".join(inspect.getsource(f) for f in (bake, _capsules, _mesh, _cut, _look, _noise, _out))).encode()).hexdigest()[:10]


def load():
    p = CACHE / f"man_{_key()}.npz"
    if not p.exists():                                                  # a slightly older figure is better than none, and none is better than a render that stops
        old = sorted(CACHE.glob("man_*.npz"), key=lambda q: q.stat().st_mtime)
        print(f"[plenum] {p.name} is missing, run: .venv/bin/python -m shots.plenum_man", flush=True)
        if not old:
            return None
        p = old[-1]
    with np.load(p) as z:
        return z["V"].astype(float), z["F"], z["M"]


# ------------------------------------------------------------------------------------------------ in the scene
CELL, OPEN = (-2, 4), (-1, 4)                                           # he kneels on a blank panel, over the unit to the right of it
AT, FACE = (-2.270, 4.860, .1285), -108.0                                # where, and turned how far (0 = away from us)


def _turn():
    a = math.radians(FACE); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def _work(V, J):
    """A second later: he bends a little further, and the hand in the unit turns something."""
    st = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    Q = V.copy()

    def turn(w, pivot, axis, deg):
        a = np.radians(deg) * w; q = Q - pivot; k = np.asarray(axis, float) / np.linalg.norm(axis); c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        Q[:] = pivot + q * c + np.cross(k, q) * s + k * (q @ k)[:, None] * (1 - c)
    legs = np.minimum(_chain(V, [J["hip"][0], J["kn"][0], J["an"][0]])[0], _chain(V, [J["hip"][1], J["kn"][1], J["an"][1]])[0]); up = np.minimum(_chain(V, [J["waist"], J["chest"], J["neck"], J["head"]])[0], np.minimum(_chain(V, [J["sh"][0], J["el"][0], J["ha"][0]])[0], _chain(V, [J["sh"][1], J["el"][1], J["ha"][1]])[0]))
    e, w = np.array(J["el"][1]), np.array(J["wr"][1]); d = (w - e) / np.linalg.norm(w - e); t = (V - e) @ d; r = np.linalg.norm(V - e - t[:, None] * d, axis=1)
    turn(st(t, -.05, .08) * (1 - st(r, .09, .12)), e, [1.0, 0, 0], -7.0)
    n = np.array(J["neck"]); a = T @ [0, 0, 1.0]
    turn(st((V - n) @ a, -.02, .07) * (1 - st(np.linalg.norm(V - n, axis=1), .26, .32)), n, [0, 0, 1.0], 9.0)
    turn(st(legs - up, -.02, .10), HIP, [1.0, 0, 0], -3.0)
    return Q


def cloth(name, color, rough=.85):
    from shots import plenum_mats as pm
    m, nt, b = pm._new(name); b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = .25
    m["clay"] = color
    return m


def materials(M):
    from fab.mats import emitter
    M["suit"] = cloth("suit", (.70, .735, .77)); M["boot"] = cloth("boot", (.52, .60, .68), .6); M["glove"] = cloth("glove", (.22, .38, .56), .5); M["visor"] = cloth("visor", (.012, .014, .018), .12)
    M["inside"] = emitter("inside", LIGHT, .80); M["inside"].cycles.emission_sampling = "NONE"; M["inside"]["clay_emit"] = .80
    M["open"] = emitter("open", LIGHT, .95); M["open"].cycles.emission_sampling = "NONE"; M["open"]["clay_emit"] = 1.12
    return ("suit", "boot", "glove", "visor", "inside", "open")


LIGHT = (1.0, .975, .93)


def build(M):
    import bpy
    from fab.geo import Build
    opened(M)
    man = load()
    if man is None:
        return
    V, F, part = man; J = joints(); R = _turn(); put = lambda P: np.asarray(P, float) @ R.T + AT
    b = Build()
    def soup(V):
        fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); N = np.zeros_like(V)
        for k in range(4):
            np.add.at(N, F[:, k], fn)
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    W = put(V); N = soup(W)
    for q, k in enumerate(("suit", "glove", "boot", "suit")):
        f = F[part == q]; use = np.unique(f); lut = np.zeros(len(V), np.int64); lut[use] = np.arange(len(use))
        b.add(W[use], N[use], lut[f].ravel(), np.full(len(f), 4), M[k])
    ob = b.object("man")
    # goggles with their strap, mask
    b = Build(); h, L = np.array(J["head"]), _look(J); H = lambda P: put(h + np.asarray(P, float) @ L.T)
    th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    b.tube(H(np.c_[np.cos(th) * .1015, np.sin(th) * .1235 - .004, np.full(40, .014)]), .0105, M["rubber"], segs=8, closed=True)
    u = np.linspace(-1, 1, 15); v = np.linspace(-1, 1, 7); A, B = np.meshgrid(u, v)
    G = H(np.stack([.078 * np.sin(A * 1.25), -.006 + .128 * np.cos(A * 1.05), .010 + .034 * B], -1).reshape(-1, 3)).reshape(7, 15, 3); b.grid(G[..., 0], G[..., 1], G[..., 2], M["visor"])
    head = b.object("man_visor")
    # he works: a slow movement, as a shape key on the body and the same turn on the goggles
    ob.shape_key_add(name="Basis"); k = ob.shape_key_add(name="work"); me = ob.data; n = len(me.vertices)
    P = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    k.data.foreach_set("co", put(_work((P - AT) @ R, J)).astype(np.float32).ravel())
    n = len(head.data.vertices); P = np.empty(n * 3, np.float32); head.data.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    head.shape_key_add(name="Basis"); q = head.shape_key_add(name="work"); q.data.foreach_set("co", put(_work((P - AT) @ R, J)).astype(np.float32).ravel())
    for key in (k, q):
        for f, v in ((22, .0), (36, .55), (47, .35), (62, 1.0)):
            key.value = v; key.keyframe_insert("value", frame=f)


def opened(M):
    """The opened unit: filter frame, low walls, bare braces, light coming up. A tool box beside it."""
    from fab.geo import Build
    from shots.plenum_move import PITCH, Z_LEDGE
    b = Build(); x, y = OPEN[0] * PITCH, OPEN[1] * PITCH; h, z0, z1 = .556, Z_LEDGE, .285
    b.boxes([[x - h, y, (z0 + z1) / 2], [x + h, y, (z0 + z1) / 2]], [[.010, 2 * h, z1 - z0]], M["cowl"], .002); b.boxes([[x, y - h, (z0 + z1) / 2], [x, y + h, (z0 + z1) / 2]], [[2 * h, .010, z1 - z0]], M["cowl"], .002)
    i = h - .0055
    b.quads([[[x + i, y + i, z0], [x - i, y + i, z0], [x - i, y + i, z1 - .012], [x + i, y + i, z1 - .012]], [[x - i, y + i, z0], [x - i, y - i, z0], [x - i, y - i, z1 - .012], [x - i, y + i, z1 - .012]],
             [[x + i, y - i, z0], [x + i, y + i, z0], [x + i, y + i, z1 - .012], [x + i, y - i, z1 - .012]], [[x - i, y - i, z0], [x + i, y - i, z0], [x + i, y - i, z1 - .012], [x - i, y - i, z1 - .012]]], M["inside"])
    b.quads([[[x - i, y - i, z0 + .004], [x + i, y - i, z0 + .004], [x + i, y + i, z0 + .004], [x - i, y + i, z0 + .004]]], M["open"])
    b.boxes([[x + .02, y, z0 + .062], [x, y + .16, z0 + .050]], [[.075, 2 * i, .040], [2 * i, .060, .030]], M["zinc"], .002)                   # braces that carry the fan, now bare against the light
    b.lathe([(.150, z0 + .072), (.150, z0 + .088), (.090, z0 + .092), (.0, z0 + .094)], M["black"], segs=40, center=(x + .02, y, 0))             # the plate the motor sits on
    b.object("opened")
    b = Build(); x, y = -2.70, 4.42                                      # tool box
    b.boxes([[x, y, .128 + .085]], [[.40, .19, .165]], M["black"], .012); b.boxes([[x, y, .128 + .128]], [[.404, .194, .008]], M["zinc"], .002)
    b.tube([[x - .10, y, .298], [x - .10, y, .345], [x + .10, y, .345], [x + .10, y, .298]], .008, M["rubber"], segs=8, fillet=.02)
    b.object("tools")


def lamps(area, group):
    """The light that comes up through the open unit, and the gold field behind his back."""
    from shots.plenum_move import PITCH
    from shots.plenum_glow import GOLD
    near = group("near_man", ("man", "man_visor", "tools", "units", "blanks", "hoses", "pipes", "rails", "opened"))
    area("opened_unit", (OPEN[0] * PITCH, OPEN[1] * PITCH, .30), (1.04, 1.04), L_OPEN, LIGHT, only=near)
    o = area("man_rim", (-1.0, 13.5, 1.7), (14, 1.8), L_RIM, GOLD, only=group("man_only", ("man", "man_visor", "tools"))); o.rotation_euler = (-math.pi / 2, 0, 0)


L_OPEN, L_RIM = 1.30, .55


def sketch(P, N):
    """The same light for the CPU sketch, no shadows; and which points it is for."""
    from shots.plenum_move import PITCH
    from shots.plenum_glow import GOLD
    his = (np.abs(P[:, 0] + 2.2) < .85) & (np.abs(P[:, 1] - 4.84) < .52) & (P[:, 2] > .136) & (P[:, 2] < 1.32); e = np.zeros((len(P), 3))
    X, Y = np.meshgrid((-.35, 0, .35), (-.35, 0, .35))
    for x, y in zip(X.ravel(), Y.ravel()):
        q = np.array([OPEN[0] * PITCH + x, OPEN[1] * PITCH + y, .30]) - P; r = np.linalg.norm(q, axis=1); q /= r[:, None]
        e += (L_OPEN / math.pi * .12 * np.clip((q * N).sum(1), 0, 1) * np.clip(-q[:, 2], 0, 1) / (r * r + .02))[:, None] * np.array(LIGHT)
    e += (L_RIM * np.clip(N[:, 1] + .15, 0, 1) ** 1.5 * .8 * his)[:, None] * np.array(GOLD)
    return e * ((P[:, 2] < 1.4) & (np.abs(P[:, 0] + 1.2) < 2.6) & (np.abs(P[:, 1] - 4.8) < 2.6))[:, None], his


if __name__ == "__main__":
    import time
    from fab import core
    CACHE.mkdir(parents=True, exist_ok=True); core.reset(); t = time.time(); V, F, M = bake()
    print(len(V), "vertices, z", V[:, 2].min().round(3), V[:, 2].max().round(3), "y", V[:, 1].min().round(3), V[:, 1].max().round(3), f"{time.time() - t:.0f}s", flush=True)
    np.savez_compressed(CACHE / f"man_{_key()}.npz", V=V, F=F, M=M)
