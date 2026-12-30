"""Cooling-tower vapour: a looping sequence of density grids. Every puff is a core with a crown of smaller lobes that roll outwards while it rises; it leaves
the fan dense and white, leans over with the wind, is torn open and has gone after some forty metres."""
import math
from pathlib import Path
import numpy as np
import bpy
from .exterior_nodes import material

VER, LOOP, VOX = 8, 288, 0.62                                       # frames in the loop, voxel in metres
DIR = Path(__file__).resolve().parent.parent / "work" / "assets" / "exterior" / f"steam{VER}"
LO, N = np.array([-6.5, -14.9, -0.9]), (118, 48, 58)
R0, W0, U, LIFE = 3.75, 8.8, 3.6, 10.5                               # source radius, exit speed, wind speed (m/s), seconds until a puff is gone


def path(t):
    """Centre line: straight up for a stack width or two, then over with the wind."""
    return U * (t - 1.5 * (1 - np.exp(-t / 1.5))) + .16 * t * t, 8.8 * 2.25 * (1 - np.exp(-t / 2.25)) + .30 * t          # stronger wind higher up: it leans more and more


def _noise(n, seed, slope):
    from numpy.fft import rfftn, irfftn, fftfreq, rfftfreq
    r = np.random.default_rng(seed); k = np.sqrt(sum(x ** 2 for x in np.meshgrid(fftfreq(n), fftfreq(n), rfftfreq(n), indexing="ij"))); k[0, 0, 0] = 1
    f = rfftn(r.standard_normal((n, n, n))) * k ** slope; f[0, 0, 0] = 0; o = irfftn(f, s=(n, n, n)); return (o / o.std()).astype(np.float32)


def puffs():
    """One period of the source: cores that fill the mouth, each with its lobes. Same seed, same loop."""
    r = np.random.default_rng(11); P_ = LOOP / 24.0; n = 66; out = []
    for i in range(n):
        q, a = math.sqrt(r.random()) * .62, r.uniform(0, 2 * math.pi) + i * 2.4; m = int(r.integers(9, 14)); th = np.arccos(1 - 1.75 * (np.arange(m) + r.uniform(.2, .8, m)) / m); ph = np.arange(m) * 2.4 + r.uniform(0, 6.28)
        out.append(dict(e=(i + r.uniform(-.3, .3)) * P_ / n, off=(q * math.cos(a), q * math.sin(a)), r=r.uniform(.50, .74), k=r.uniform(.62, 1.38), life=r.uniform(.72, 1.08), th=th, ph=ph, lr=r.uniform(.34, .62, m), ld=r.uniform(.62, .88, m), spin=r.uniform(.22, .55), nz=r.uniform(0, 64, 3), up=r.uniform(-.5, .5)))
    return out


def frame(sec, PF, tex):
    """Density of one moment, 0..1."""
    H, S, W = np.zeros(N, np.float32), np.zeros(N, np.float32), np.full(N, .30, np.float32); P_ = LOOP / 24.0
    def ball(c, rad, s, er, nz, lg=1.0, tilt=0.0):
        q_ = rad * 1.25 * np.array([lg, 1.0, 1.0 + tilt * lg]); a = np.maximum(np.floor((c - q_ - LO) / VOX).astype(int), 0); e = np.minimum(np.ceil((c + q_ - LO) / VOX).astype(int) + 1, N)
        if (e <= a).any(): return
        ax = [(np.arange(a[i], e[i]) * VOX + LO[i] - c[i]).astype(np.float32) for i in range(3)]; X, Y, Z = np.meshgrid(*ax, indexing="ij", sparse=True); d2 = (X * X / (lg * lg) + Y * Y + (Z - tilt * X) ** 2) / (rad * rad)
        # the texture rides with the puff
        j = [((ax[i] / (1.05 * (lg if i == 0 else 1.0)) + nz[i]) % 64) for i in range(3)]; j0 = [q.astype(int) for q in j]; f = [q - p for q, p in zip(j, j0)]; j1 = [(q + 1) % 64 for q in j0]; t = 0
        for bx in (0, 1):
            for by in (0, 1):
                for bz in (0, 1): t = t + tex[np.ix_(j1[0] if bx else j0[0], j1[1] if by else j0[1], j1[2] if bz else j0[2])] * (f[0] if bx else 1 - f[0])[:, None, None] * (f[1] if by else 1 - f[1])[None, :, None] * (f[2] if bz else 1 - f[2])[None, None, :]
        h = 1 - d2 + t * (.10 + 1.55 * er) - 1.45 * er; sl = tuple(slice(a[i], e[i]) for i in range(3)); w = h > H[sl]; H[sl] = np.where(w, h, H[sl]); S[sl] = np.where(w, s, S[sl]); W[sl] = np.where(w, .30 + .75 * er, W[sl])
    for p in PF:
        t = (sec - p["e"]) % P_; life = LIFE * p["life"]
        if t > life: continue
        x, z = path(np.array(t)); s = math.hypot(x, z); R = R0 + .125 * s; g = t / life; sm = lambda a, b: float(np.clip((s - a) / (b - a), 0, 1)) ** 2 * (3 - 2 * float(np.clip((s - a) / (b - a), 0, 1)))
        er = .62 * sm(7, 26) + .42 * sm(22, 52) + .12 * g; st = p["k"]; lg, tl = 1 + 1.2 * sm(9, 40), .14 * sm(6, 20)          # dense for some twelve metres, then torn, stretched along the wind and thin enough to see through
        c = np.array([x + p["off"][0] * R, p["off"][1] * R, z + p["up"] * R * .5 * min(t, 1.0) - .8]); rad = p["r"] * R; ball(c, rad, st, er, p["nz"], lg, tl)
        th = p["th"] + p["spin"] * t * .8
        for a, b, lr, ld in zip(th, p["ph"], p["lr"], p["ld"]): ball(c + rad * ld * np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)]), rad * lr * (1 + .10 * t), st * .95, er, p["nz"] + a * 9, lg, tl)
    from scipy.ndimage import gaussian_filter
    k = np.clip(H / gaussian_filter(W, 2.0), 0, 1); return np.maximum(k * k * (3 - 2 * k) * thinning(gaussian_filter(np.where(S > 0, S, 1.0), 1.8)), veil(sec))


_WAY = []


def way():
    """For every voxel: metres along the centre line, and how far it lies above or below it."""
    if not _WAY:
        from scipy.spatial import cKDTree
        t = np.linspace(0, LIFE * 1.35, 600); x, z = path(t); s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]; X, Z = np.meshgrid(np.arange(N[0]) * VOX + LO[0], np.arange(N[2]) * VOX + LO[2], indexing="ij"); i = cKDTree(np.c_[x, z]).query(np.c_[X.ravel(), Z.ravel()])[1]
        dx, dz = np.gradient(x), np.gradient(z); L = np.hypot(dx, dz); n = ((Z.ravel() - z[i]) * dx[i] - (X.ravel() - x[i]) * dz[i]) / L[i]; _WAY.extend([s[i].reshape(X.shape).astype(np.float32)[:, None, :], n.reshape(X.shape).astype(np.float32)[:, None, :], _noise(64, 21, -1.30), _noise(64, 22, -1.10)])
    return _WAY


def thinning(k):
    """How dense the puffs may still be at every place: full for a dozen metres along the centre line, then quickly gone, the veil takes over. A matter of place,
    smoothly varied by the puff (k, about 1) that is passing, so a dense puff never ends in a cut edge."""
    q = way()[0] - 15 * (k - 1); a = np.clip((q - 7) / 19, 0, 1); return R0 / (R0 + .15 * np.maximum(q, 0)) * (1 - a * a * (3 - 2 * a)) ** 1.5


def veil(sec):
    """What is left after the first metres: thin vapour carried along by the wind, stretched into streaks and torn open more and more."""
    from scipy.ndimage import map_coordinates
    q, n, A, B = way(); y = (np.arange(N[1]) * VOX + LO[1]).astype(np.float32)[None, :, None]; T = LOOP / 24.0; R = R0 * .92 + .105 * q; e = 1 - (y * y + n * n) / (R * R); on = (e > -.55) & (q > 5) & (q < 64); f = np.zeros(N, np.float32)
    Q, Y, M = [np.broadcast_to(v, N)[on] for v in (q, y, n)]; r = R0 / np.broadcast_to(R, N)[on]                                                                  # the texture widens with the plume
    w = lambda tex, sx, sy, k, o: map_coordinates(tex, [(Q / sx - k * 64 * sec / T + o) % 64, (Y * r / sy + o) % 64, (M * r / sy + 2 * o) % 64], order=1, mode="grid-wrap")            # whole tiles per loop: it closes
    g = .74 * w(A, 1.10, .42, 1, 0) + .46 * w(B, .80, .22, 1, 17); u = np.clip((Q - 12) / 44, 0, 1); h = e[np.broadcast_to(np.ones(N, bool), N)].reshape(N)[on] if e.shape == tuple(N) else np.broadcast_to(e, N)[on]
    k = np.clip((h * .85 + g * (.30 + .42 * u) - .05 - .60 * u) / .95, 0, 1); lead = np.clip((Q - 6) / 12, 0, 1); f[on] = k * k * (3 - 2 * k) * lead * (.17 * (1 - u) ** 1.6 + .012) * np.clip((64 - Q) / 16, 0, 1); return f


DENS = 1.7
GLOW = (-.42, .90, .16)                                             # towards the afterglow, seen from a plume (its x axis runs with the wind)


def depth(v, d):
    """Metres of cloud between every voxel and the open air in direction d: slice by slice, each looks into the one in front of it."""
    from scipy.ndimage import shift
    d = np.asarray(d, float); d = d / np.linalg.norm(d); ax = int(np.argmax(np.abs(d))); o = [i for i in range(3) if i != ax]; A = np.moveaxis(v, ax, 0); sl, st = [-d[i] / abs(d[ax]) for i in o], VOX / abs(d[ax]); T = np.zeros_like(A); n = len(A); s = 1 if d[ax] > 0 else -1; acc = np.zeros_like(A[0])
    for i in (range(n - 2, -1, -1) if s > 0 else range(1, n)): acc = shift(acc + A[i + s] * st, sl, order=1, mode="constant", prefilter=False); T[i] = acc + .5 * st * A[i]
    return np.moveaxis(T, 0, ax)


def shade(v):
    """What a white cloud owes its shape: how much of the dome and how much of the afterglow reaches each spot through the cloud itself. Light wanders far
    inside vapour, so it fades more slowly than a straight ray."""
    k = -DENS * .46; sky = sum(w * np.exp(k * depth(v, d)) for w, d in ((.44, (0, 0, 1)), (.18, (-.75, .1, .66)), (.14, (.05, -.75, .66)), (.10, (.75, 0, .66)), (.14, (0, .75, .66)))); return sky.astype(np.float32), np.exp(k * depth(v, GLOW)).astype(np.float32)


def build():
    """Write the loop once. A few minutes of CPU, cached on disk."""
    tag = DIR / "done"
    if tag.exists(): return
    DIR.mkdir(parents=True, exist_ok=True); bpy.utils.expose_bundled_modules(); import openvdb as vdb
    PF, tex = puffs(), np.clip(_noise(64, 5, -1.55), -2.2, 2.2); z = np.arange(N[2]) * VOX + LO[2]; mouth = np.clip((z + .5) / .7, 0, 1).astype(np.float32)[None, None]
    e = np.ones(N, np.float32)
    for i in range(3): q = np.arange(N[i]); s = np.clip(np.minimum(q if i != 2 else q + 9, N[i] - 1 - q) / 5, 0, 1).astype(np.float32); e *= s.reshape([-1 if j == i else 1 for j in range(3)])            # nothing may be cut off by the box
    for f in range(LOOP):
        p = DIR / f"steam_{f + 1:04d}.vdb"
        if p.exists(): continue
        v = frame(f / 24.0, PF, tex) * mouth * e; v[v < .004] = 0; a, b = shade(v); GS = []
        for nm, w in (("density", v), ("sky", v * a), ("glow", v * b)): G = vdb.FloatGrid(); G.copyFromArray(w, tolerance=2e-3); G.name = nm; G.saveFloatAsHalf = True; G.transform = vdb.createLinearTransform(voxelSize=VOX); GS.append(G)          # light times density: thin edges keep their colour
        q = p.with_suffix(".tmp.vdb"); vdb.write(str(q), grids=GS); q.rename(p)
    tag.touch()


def plumes(T, sources, wind=0.0):
    """sources: (x, y, z, phase 0..1, scale). wind = drift direction in radians, +x = 0."""
    build(); m, g, _ = material("steam"); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    # the light in the cloud is worked out beforehand (shade) and only read back here: no scattering to sample, so it costs little, never sparkles, and has light and dark sides
    _, _, z = g.xyz(g.obj()); lamp = g.m("EXPONENT", g.mul(g.max(g.add(z, LO[2]), 0.0), -.20)); d, s, w = g.attr("density"), g.attr("sky"), g.attr("glow"); c = g.v("ADD", g.v("ADD", g.vscale(SKY, s), g.vscale(AFTER, w)), g.vscale(DEEP, d)); c = g.v("ADD", c, g.vscale(LAMP, g.mul(d, lamp)))
    ab = nt.nodes.new("ShaderNodeVolumeAbsorption"); ab.inputs["Color"].default_value = (0, 0, 0, 1); g.put(g.mul(d, DENS), ab.inputs["Density"]); em = nt.nodes.new("ShaderNodeEmission"); g.put(c, em.inputs[0]); em.inputs[1].default_value = DENS; su = nt.nodes.new("ShaderNodeAddShader"); nt.links.new(ab.outputs[0], su.inputs[0]); nt.links.new(em.outputs[0], su.inputs[1]); nt.links.new(su.outputs[0], out.inputs["Volume"]); m["nohaze"] = True
    c = bpy.context.scene.cycles; c.volume_bounces, c.volume_biased, c.volume_step_rate = 0, True, 1.0                  # nothing scatters any more: plain steps of one voxel through the cloud, no noise
    rng = np.random.default_rng(6)
    for k, (x, y, z, ph, sc) in enumerate(sources):                          # phase goes into the start frame: an offset is added after the wrap and runs off the end
        V = bpy.data.volumes.new(f"steam{k}"); V.filepath = str(DIR / "steam_0001.vdb"); V.is_sequence = True; V.frame_duration = LOOP; V.frame_start = 1 - int(ph * LOOP); V.frame_offset = 0; V.sequence_mode = "REPEAT"; V.materials.append(m)
        o = bpy.data.objects.new(V.name, V); a = wind + rng.normal(0, .10); ca, sa = math.cos(a), math.sin(a); o.rotation_euler = (0, 0, a); o.scale = (sc, sc, sc); L = LO * sc; o.location = (x + L[0] * ca - L[1] * sa, y + L[0] * sa + L[1] * ca, z + L[2]); bpy.context.scene.collection.objects.link(o); o.visible_diffuse = o.visible_shadow = False


SKY, AFTER, DEEP, LAMP = (.080, .086, .106), (.092, .060, .051), (.019, .023, .033), (.060, .050, .038)          # radiance of a spot that sees all of the dome, all of the afterglow, nothing, a deck lamp
