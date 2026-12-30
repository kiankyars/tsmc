"""Shot 3 people in loose cleanroom suits. The body is a union of capsules. The coverall is cut wider and, above all, longer than the body and dropped
over it with a cloth simulation, so it stacks in real folds at elbows, knees and boot tops. Hood, gloves and overboots are the parts that stay put.
Baked once into work/assets/cleanroom. Person frame: feet on z = 0, facing +y. Metres."""
import hashlib, inspect, math, sys
from pathlib import Path
import numpy as np

CACHE = Path(__file__).resolve().parent.parent / "work" / "assets" / "cleanroom"
# joints of each pose; mirrored pairs are listed left (-x) and right (+x). look = how far the head is bent down and turned to the left, degrees
POSES = {
    # weight on the left leg, right knee loose, right hand at a screen, left arm hanging
    "stand": dict(pelvis=(-.030, .0, .945), waist=(-.018, .012, 1.095), chest=(0, .030, 1.290), neck=(.004, .062, 1.455), head=(.000, .118, 1.592), look=(24, 8), sh=[(-.182, .018, 1.385), (.184, .046, 1.412)], el=[(-.262, -.034, 1.128), (.232, .150, 1.165)],
                  wr=[(-.262, .062, .905), (.118, .352, 1.232)], ha=[(-.255, .098, .822), (.080, .425, 1.268)], hip=[(-.116, .0, .925), (.060, .010, .902)], kn=[(-.118, .020, .505), (.098, .098, .500)], an=[(-.112, -.030, .10), (.142, .040, .10)], toe=[(-.150, .150, .045), (.200, .222, .045)]),
    # weight on the right leg, both hands at a console, back slightly round
    "desk": dict(pelvis=(.030, -.010, .945), waist=(.020, .020, 1.092), chest=(.004, .062, 1.280), neck=(0, .112, 1.438), head=(.004, .182, 1.565), look=(32, -6), sh=[(-.180, .082, 1.392), (.182, .060, 1.372)], el=[(-.250, .125, 1.128), (.245, .080, 1.112)],
                 wr=[(-.172, .372, 1.112), (.150, .335, 1.085)], ha=[(-.140, .455, 1.108), (.112, .420, 1.078)], hip=[(-.060, -.002, .902), (.116, -.010, .925)], kn=[(-.108, .092, .498), (.118, .008, .505)], an=[(-.150, .010, .10), (.112, -.045, .10)], toe=[(-.212, .188, .045), (.150, .135, .045)]),
}
BOOT = .300                                                             # top of the overboots


def _look(J):
    """Rotation of the head: bent forward, then turned."""
    p, w = (math.radians(v) for v in J["look"]); c, s, d, e = math.cos(p), math.sin(p), math.cos(w), math.sin(w)
    return np.array([[d, -e, 0], [e, d, 0], [0, 0, 1.0]]) @ np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])


def _capsules(J):
    """List of (p0, p1, r0, r1, slack, part): slack = how far the cloth stands off the body there; part = coverall 0, gloves 1, overboots 2, hood 3."""
    V = np.array; c = [(J["pelvis"], J["waist"], .136, .120, .034, 0), (J["waist"], J["chest"], .120, .130, .038, 0)]
    n, h = V(J["neck"]), V(J["head"]); R = _look(J)
    for x in (-.045, .045):                                             # rib cage is wider than deep
        c.append((V(J["waist"]) + [x, 0, .02], V(J["chest"]) + [x * 1.35, 0, .02], .105, .108, .034, 0))
    c.append((V(J["chest"]) + [0, .0, .05], n, .110, .060, .018, 0))
    # hood: narrow skull, longer than wide, cloth close to it, falling to the shoulders at the back
    H = lambda a: h + R @ V(a, float)
    c += [(n - [0, 0, .03], H([0, -.02, -.05]), .066, .066, .016, 3), (H([0, -.022, .040]), H([0, .018, .036]), .083, .080, .010, 3), (H([0, -.020, .000]), H([0, .024, -.030]), .079, .070, .010, 3), (H([0, .030, -.070]), H([0, .036, -.040]), .050, .058, .008, 3),
          (H([0, -.034, -.050]), n + [0, -.036, -.045], .062, .088, .016, 3)]
    for i in (0, 1):
        s, e, w, a = (V(J[k][i], float) for k in ("sh", "el", "wr", "ha")); o = (-1, 1)[i]
        m = V(J["chest"]) + [o * .07, 0, .055]
        q0, q1 = n + [o * .020, -.012, -.040], s + [-o * .022, 0, -.014]                   # slope from the neck to the shoulder
        c += [(m, s + [-o * .012, 0, -.030], .090, .050, .018, 0), (q0, q1, .064, .052, .014, 0), (s + [0, 0, -.020], e, .050, .042, .032, 0), (e, w, .041, .029, .028, 0)]
        d = (a - w) / np.linalg.norm(a - w); side = np.cross(d, [0, 0, 1.0]); side = side / max(np.linalg.norm(side), 1e-6) if np.linalg.norm(side) > .3 else V([0, 1.0, 0])
        for q in (-.024, -.008, .008, .024):                            # four fingers and a thumb, slightly curled
            c.append((w + d * .035 + side * q * .8, w + d * .088 + side * q, .0115, .0095, .0020, 1)); c.append((w + d * .088 + side * q, w + d * .128 + side * q * .9 + [0, 0, -.018], .0095, .0080, .0020, 1))
        c.append((w + d * .02, w + d * .075, .026, .024, .003, 1)); c.append((w + d * .030, w + d * .078 - side * o * .045 + [0, 0, -.006], .0125, .0095, .0020, 1)); c.append((w - (w - e) / np.linalg.norm(w - e) * .050, w + d * .02, .034, .029, .006, 1))
        p, k, an, t = (V(J[q][i], float) for q in ("hip", "kn", "an", "toe")); u = (k[2] - BOOT) / (k[2] - an[2]); top = k + (an - k) * u
        c += [(V(J["pelvis"]) + [o * .045, 0, -.01], p, .120, .102, .030, 0), (p, k, .088, .060, .038, 0), (k, top - [0, 0, .03], .058, .052, .040, 0), (top - [0, 0, .035], an, .056, .044, .012, 2), (an + [0, -.034, -.040], t, .043, .034, .012, 2)]
    return c


def _mesh(caps, suit):
    from .cleanroom_kit import B
    import bpy
    m = bpy.data.materials.get("tmp") or bpy.data.materials.new("tmp")
    b = B(); segs, rows = 24, 7
    for p0, p1, r0, r1, slack, _ in caps:
        grow = slack if suit else 0.0
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; l = np.linalg.norm(d); d /= l
        a = np.cross([0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0], d); a /= np.linalg.norm(a); q = np.cross(d, a)
        th = np.linspace(0, 2 * math.pi, segs, endpoint=False); ph = np.linspace(-math.pi / 2, 0, rows)
        ring = lambda c, r: c + r * (a[None] * np.cos(th)[:, None] + q[None] * np.sin(th)[:, None])
        R = [ring(p0 + d * (r0 + grow) * math.sin(f), (r0 + grow) * max(math.cos(f), .02)) for f in ph] + [ring(p1 + d * (r1 + grow) * math.sin(-f), (r1 + grow) * max(math.cos(f), .02)) for f in ph[::-1]]
        b.loft(np.array(R), m, 60, True, True, True)
    return b.object("caps")


def _remesh(ob, voxel, smooth):
    import bpy
    r = ob.modifiers.new("r", "REMESH"); r.mode = "VOXEL"; r.voxel_size = voxel
    s = ob.modifiers.new("s", "SMOOTH"); s.factor = .5; s.iterations = smooth
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear(); ob.data = me
    return ob


def _chain(V, pts):
    """Distance of every vertex to a chain of joints, how far along the chain it sits, and the direction there."""
    best, along, dirs, s0 = np.full(len(V), 9.0), np.zeros(len(V)), np.zeros((len(V), 3)), 0.0
    for p, q in zip(pts, pts[1:]):
        p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; l = np.linalg.norm(d); t = np.clip((V - p) @ d / l ** 2, 0, 1); r = np.linalg.norm(V - p - t[:, None] * d, axis=1)
        m = r < best; best[m], along[m], dirs[m] = r[m], s0 + t[m] * l, d / l; s0 += l
    return best, along, dirs


def _cut(V, J, legs=.135, arms=.150, girth=.055, body=.050):
    """The shape the garment was sewn in: longer in the legs, sleeves and back than the pose leaves room for."""
    R = V.copy(); z0 = J["pelvis"][2]; ax = np.array([np.interp(V[:, 2], [z0, J["waist"][2], J["chest"][2]], [J[k][q] for k in ("pelvis", "waist", "chest")]) for q in (0, 1)]).T
    up = np.clip((V[:, 2] - z0) / .1, 0, 1); R[:, 2] += body * np.maximum(V[:, 2] - z0, 0); R[:, :2] += (V[:, :2] - ax) * girth * up[:, None]
    for i in (0, 1):
        for names, k, lim in ((("hip", "kn", "an"), legs, .17), (("sh", "el", "wr"), arms, .115)):
            r, s, d = _chain(V, [J[n][i] for n in names]); own = np.clip((lim - r) / .03, 0, 1) * (np.clip((z0 - .02 - V[:, 2]) / .08, 0, 1) * (V[:, 0] * (-1, 1)[i] > J["pelvis"][0] * (-1, 1)[i]) if k == legs else 1)
            R += d * (k * s * own)[:, None]
    return R


def _noise(V, r, size):
    """Smooth unevenness of about 1 with bumps of the given size."""
    k = r.normal(0, 1, (24, 3)); k *= (2 * math.pi / size / np.linalg.norm(k, axis=1))[:, None]; ph = r.uniform(0, 2 * math.pi, 24)
    return np.sin(V @ k.T + ph).sum(1) / math.sqrt(12)


def _out(ob, smooth, sub):
    import bpy
    if smooth:
        sm = ob.modifiers.new("s", "SMOOTH"); sm.factor, sm.iterations = smooth
    if sub:
        sb = ob.modifiers.new("d", "SUBSURF"); sb.levels = sb.render_levels = sub
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); F = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", F)
    return V.reshape(-1, 3), F.reshape(-1, 4)


def bake(pose, frames=56, voxel=.0175, bend=2.2):
    """Run the cloth simulation in the current (empty) scene. -> vertices, faces, part of every face (coverall 0, gloves 1, overboots 2, hood 3)."""
    import bpy
    J = POSES[pose]; sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, frames; caps = _capsules(J)
    body = _remesh(_mesh(caps, False), .014, 5); body.name = "body"
    suit = _remesh(_mesh([c for c in caps if c[5] == 0], True), voxel, 4); suit.name = "suit"
    n = len(suit.data.vertices); V = np.empty(n * 3); suit.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3); pin = np.zeros(n)
    for i in (0, 1):
        w, e, k = np.array(J["wr"][i], float), np.array(J["el"][i], float), np.array(J["kn"][i], float); d = (w - e) / np.linalg.norm(w - e)
        pin[((V - w) @ d > -.030) & (np.linalg.norm(V - w, axis=1) < .10)] = 1                                  # cuffs, held by the gloves
    pin[V[:, 2] < BOOT - .025] = 1                                                                              # trouser ends, held by the overboots
    pin[(V[:, 2] > J["neck"][2] - .030) & (np.linalg.norm(V[:, :2] - np.array(J["neck"])[:2], axis=1) < .13)] = 1      # collar, held by the hood
    g = suit.vertex_groups.new(name="pin"); g.add(np.where(pin > 0)[0].tolist(), 1.0, "REPLACE")
    ws = J["waist"]; belt = (np.abs(V[:, 2] - ws[2] + .02) < .016) & (np.abs(V[:, 0] - ws[0]) < .19); g.add(np.where(belt & (pin == 0))[0].tolist(), .12, "REPLACE")
    # sewn shape as a shape key; a trace of unevenness decides where it begins to buckle
    r = np.random.default_rng(len(pose)); C = _cut(V, J); c0 = V.mean(0)
    suit.shape_key_add(name="Basis"); sk = suit.shape_key_add(name="cut"); sk.data.foreach_set("co", C.astype(np.float32).ravel()); sk.value = 0
    me = suit.data; N = np.empty(n * 3); me.vertices.foreach_get("normal", N); N = N.reshape(-1, 3)
    S = V + ((pin == 0) * .005 * _noise(V * [1, 1, 1.5], r, .17))[:, None] * N; me.shape_keys.key_blocks[0].data.foreach_set("co", S.astype(np.float32).ravel()); me.vertices.foreach_set("co", S.astype(np.float32).ravel())
    bpy.context.view_layer.objects.active = body
    body.modifiers.new("Collision", "COLLISION"); body.collision.thickness_outer = .006; body.collision.cloth_friction = 14
    c = suit.modifiers.new("Cloth", "CLOTH"); s = c.settings
    s.quality = 8; s.mass = .17; s.tension_stiffness = 30; s.compression_stiffness = 22; s.shear_stiffness = 10; s.bending_model = "ANGULAR"; s.bending_stiffness = bend; s.air_damping = 1.2
    s.tension_damping = s.compression_damping = 5; s.shear_damping = 5; s.bending_damping = .4
    s.vertex_group_mass = "pin"; s.pin_stiffness = 1.0; s.rest_shape_key = sk
    c.collision_settings.use_collision = True; c.collision_settings.distance_min = .006; c.collision_settings.collision_quality = 3
    c.collision_settings.use_self_collision = True; c.collision_settings.self_distance_min = .006
    c.point_cache.frame_start, c.point_cache.frame_end = 1, frames
    for f in range(1, frames + 1):
        sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); ob = bpy.data.objects.new("out", bpy.data.meshes.new_from_object(suit.evaluated_get(dg))); sc.collection.objects.link(ob)
    Vs, Fs, M = [], [], []; k = 0
    for part, (v, f) in [(0, _out(ob, None, 2))] + [(q, _out(_remesh(_mesh([c for c in caps if c[5] == q], True), (.0055, .0085, .0085)[q - 1], 5), None, 0)) for q in (1, 2, 3)]:
        Vs.append(v); Fs.append(f + k); M.append(np.full(len(f), part, np.int8)); k += len(v)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(M)


def _key():
    return hashlib.md5((repr(POSES) + "".join(inspect.getsource(f) for f in (bake, _capsules, _mesh, _cut, _look, _noise, _out))).encode()).hexdigest()[:10]


def load():
    p = CACHE / f"people_{_key()}.npz"
    if not p.exists():
        raise FileNotFoundError(f"run: .venv/bin/python -m shots.cleanroom_people ({p.name} is missing)")
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def move(V, pose, arm=13.0, head=(-7.0, 13.0), sway=.55):
    """The same person a second later: one forearm lifted to the screen, the head turned, the weight shifted a little. For a shape key."""
    J = POSES[pose]; V = V.astype(float).copy(); st = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

    def turn(w, pivot, axis, deg):
        a = np.radians(deg) * w; q = V - pivot; k = np.asarray(axis, float) / np.linalg.norm(axis); c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        V[:] = pivot + q * c + np.cross(k, q) * s + k * (q @ k)[:, None] * (1 - c)
    e, w = np.array(J["el"][1], float), np.array(J["wr"][1], float); d = (w - e) / np.linalg.norm(w - e); t = (V - e) @ d; r = np.linalg.norm(V - e - t[:, None] * d, axis=1)
    turn(st(t, -.05, .07) * (1 - st(r, .078, .098)), e, np.cross(d, [0, 0, 1.0]), arm)
    n = np.array(J["neck"], float); k = st(V[:, 2], n[2] - .01, n[2] + .07) * (1 - st(np.linalg.norm(V[:, :2] - n[:2], axis=1) * (V[:, 2] < n[2] + .06), .13, .18))
    turn(k, n, [0, 0, 1.0], head[1]); turn(k, n, [1.0, 0, 0], -head[0])
    turn(np.ones(len(V)), np.zeros(3), [.6, 1.0, 0], sway)
    return V


def person(b, d, pose, suit, glove, boot):
    """Coverall with soft normals, hood with a shoulder cape, gloves, overboots, goggles with a strap and a mask in the hood opening."""
    from .cleanroom_kit import LIB as L, rrect
    J = POSES[pose]; V, F, m = d[pose + "_V"].astype(float), d[pose + "_F"], d[pose + "_M"]
    hood = L.get("hood", suit)
    for q, mat in ((0, suit), (1, glove), (2, boot), (3, hood)):
        b.soup(V, F[m == q], mat, 70)
    # cape of the hood: a second layer of cloth over the shoulders, a finger's breadth off the coverall, with a hem
    N = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(4):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    n, ch = np.array(J["neck"]), np.array(J["chest"]); c = V[F].mean(1); r = np.hypot((c[:, 0] - n[0]) / 1.22, c[:, 1] - n[1] + .02); lo = n[2] - .105 - .030 * np.cos(np.arctan2(c[:, 1] - n[1], c[:, 0]) * 2)
    cape = (m == 0) & (c[:, 2] > lo) & (r < .152) & (c[:, 2] < n[2] + .075)
    Q = V.copy(); W = np.zeros_like(V); G = np.zeros(len(V))                # smooth the layer, it is stiffer than what lies under it
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); E = np.concatenate([E, E[:, ::-1]])
    np.add.at(G, E[:, 0], 1)
    for _ in range(7):
        W[:] = 0; np.add.at(W, E[:, 0], Q[E[:, 1]]); Q = .4 * Q + .6 * W / np.maximum(G, 1)[:, None]
    b.soup(Q + N * .0125, F[cape], hood, 70)
    h, R = np.array(J["head"]), _look(J)
    with b.at(h[0], h[1], h[2], R=R):
        # goggles: soft frame, dark clear lens, elastic strap around the hood; below them the mask
        b.body(rrect(.150, .066, .030, 6, 0, .070), [(-.030, .006), (-.027, .001), (-.023, 0), (.030, 0), (.034, .001), (.037, .006)], L["hoseb"] if "hoseb" in L else L["lgrey"])
        b.body(rrect(.134, .064, .028, 6, 0, .078), [(-.021, .003), (-.018, 0), (.025, 0), (.028, .003)], L["glass2"])
        th = np.linspace(math.radians(158), math.radians(382), 40); rx, ry = .0955, .1160
        P = np.c_[np.cos(th) * rx, np.sin(th) * ry - .004, np.full(40, .010) + .010 * np.sin(-th)]; O = np.c_[np.cos(th) * (rx + .003), np.sin(th) * (ry + .003) - .004, P[:, 2]]
        for k in range(39):
            b.quads([[O[k] - [0, 0, .010], O[k + 1] - [0, 0, .010], O[k + 1] + [0, 0, .010], O[k] + [0, 0, .010]]], L["rubber"])
        b.body(rrect(.112, .066, .030, 6, 0, .066), [(-.104, .024), (-.076, .006), (-.050, 0), (-.030, .004)], L["mask"] if "mask" in L else L["white3"])
    for i in (0, 1):                                                       # soles and the ankle strap of the overboots
        k, t = np.array(J["an"][i], float), np.array(J["toe"][i], float); u = t - k; an = math.degrees(math.atan2(-u[0], u[1])); mid = (k + t) / 2
        with b.at(mid[0], mid[1], 0, r=an):
            b.body(rrect(.094, .292, .042, 6), [(0, .004), (.003, 0), (.016, 0), (.020, .004)], L["lgrey"])
        with b.at(k[0], k[1], k[2] + .022):
            b.lathe([[.0600, -.011], [.0625, -.009], [.0625, .009], [.0600, .011]], L["lgrey"], 36)


if __name__ == "__main__":
    import time
    from fab import core
    CACHE.mkdir(parents=True, exist_ok=True); out = {}
    for k in POSES:
        core.reset(); t = time.time(); V, F, M = bake(k); out[k + "_V"], out[k + "_F"], out[k + "_M"] = V, F, M
        print(k, len(V), "vertices", "z", V[:, 2].min().round(3), V[:, 2].max().round(3), f"{time.time() - t:.0f}s", flush=True)
    for old in CACHE.glob("people_*.npz"):
        old.unlink()
    np.savez_compressed(CACHE / f"people_{_key()}.npz", **out)
