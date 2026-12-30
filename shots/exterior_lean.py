"""Lean geometry for everything the camera only passes. From a hundred metres a bevel of two centimetres is a fifth of a pixel, but it turns the 12 triangles of a box into 44; a pipe needs
only as many sides as keep its outline within a centimetre of round. Saves about a third of all triangles of the shot. The roof of the dive and the hatch keep every bevel."""
import math
import numpy as np
from fab.geo import Build, _arr

_F = []
for _ax in range(3):
    _u, _v = (_ax + 1) % 3, (_ax + 2) % 3
    for _s in (-1, 1):
        for _p, _q in (((-1, -1), (1, -1), (1, 1), (-1, 1)) if _s > 0 else ((-1, -1), (-1, 1), (1, 1), (1, -1))): _k = [0, 0, 0]; _k[_ax] = _s; _k[_u] = _p; _k[_v] = _q; _F.append((_k, _ax, _s))
_S, _AX = np.array([q[0] for q in _F], float), np.array([q[1] for q in _F]); _N = np.zeros((24, 3)); _N[np.arange(24), _AX] = [q[2] for q in _F]
TOL = .012                                                             # metres the outline of a pipe may differ from a true circle


def sides(segs, r):
    r = float(np.max(r)); return min(segs, max(8, 2 * math.ceil(math.pi / math.acos(max(1 - TOL / max(r, .02), 0.0)) / 2)))


class Lean(Build):
    BEVEL = .075

    def boxes(self, centers, sizes, mat, chamfer=0.004, rotz=0.0, rot=None):
        if np.max(chamfer) > self.BEVEL: return Build.boxes(self, centers, sizes, mat, chamfer, rotz, rot)
        c = _arr(centers); n = len(c); h = _arr(sizes, n) / 2; loc = _S[None] * h[:, None]; v, nn = loc, np.broadcast_to(_N, (n, 24, 3))
        if rot is not None:
            R = np.broadcast_to(np.asarray(rot, float).reshape(-1, 3, 3), (n, 3, 3)); v, nn = np.einsum("nij,nkj->nki", R, v), np.einsum("nij,nkj->nki", R, nn)
        elif np.any(np.asarray(rotz) != 0):
            a = np.broadcast_to(np.asarray(rotz, float), (n,)); co, si = np.cos(a)[:, None], np.sin(a)[:, None]; v, nn = (np.stack([q[..., 0] * co - q[..., 1] * si, q[..., 0] * si + q[..., 1] * co, q[..., 2]], -1) for q in (v, nn))
        uv = np.stack([np.where(_AX[None] == 0, loc[..., 1], loc[..., 0]), np.where(_AX[None] == 2, loc[..., 1], loc[..., 2])], -1)                       # the same box-projected coordinates as the bevelled box
        self.add((v + c[:, None]).reshape(-1, 3), nn.reshape(-1, 3), np.arange(24 * n), np.full(6 * n, 4), mat, uv.reshape(-1, 2)); return self

    def cyls(self, p0, p1, r, mat, segs=16, caps=True, r1=None):
        return Build.cyls(self, p0, p1, r, mat, sides(segs, r if r1 is None else np.maximum(np.max(r), np.max(r1))), caps, r1)

    def tube(self, pts, r, mat, segs=12, fillet=0.0, caps=True, closed=False): return Build.tube(self, pts, r, mat, sides(segs, r), fillet, caps, closed)

    def lathe(self, profile, mat, segs=64, center=(0, 0, 0), axis="z", sharp=30.0, arc=2 * math.pi):
        return Build.lathe(self, profile, mat, sides(segs, max(q[0] for q in profile)) if abs(arc - 2 * math.pi) < 1e-6 else segs, center, axis, sharp, arc)


def lean(b):
    """Makes a collector lean from here on."""
    if type(b) is Build: b.__class__ = Lean
    return b
