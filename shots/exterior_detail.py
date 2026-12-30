"""What gives the campus its scale: the gate, the roof of the glass office in the foreground, short ducts between scrubbers and headers, parking inside the fence."""
import math
import numpy as np
from . import exterior_plan as P

# parking inside the fence: x0, x1, y0, y1
PARKS = [(148.2, 157.2, -34, 46), (148.2, 157.2, -204, -82), (148.2, 157.2, 124, 178), (-204.6, -187.6, -194, 52)]


# ------------------------------------------------------------------------------------------------ roofs: every scrubber group gets its branch from the big header
def connect(plans):
    """Looks at each exhaust farm of a roof plan: is there a tee from a main header that really meets its manifold? If not, move the nearest one or add one."""
    far = plans.get("B", {}).get("farm", [])
    if (196, 30, 1, (2, 2)) in far and "cross" not in plans["B"]:                                                  # the two groups on the far side of the deck: a duct on goalposts bridges the open field between the others
        far[far.index((196, 30, 1, (2, 2)))] = (196, 61, 1, (2, 2)); plans["B"]["fill"] = [q if q[:4] != (196, 218, 62, 106) else (196, 218, 14, 54, 1) for q in plans["B"]["fill"]]; plans["B"]["cross"] = [(137.2, 191.7, 72.5, .92), (137.2, 191.7, 126.0, .92)]
    for nm, pl in plans.items():
        if nm == "H": continue
        for u, v0, dr, n in pl["farm"]:
            mx = u - dr * 4.3; L = (n[0] + n[1]) * 5.3 + 2.6; best = None
            for bk in pl["bank"]:
                for k, h in enumerate(bk[0]):
                    d = abs(h - mx)
                    if 2.2 < d < 15 and (best is None or d < best[0]): best = (d, bk[3], k, h)
            if best is None: continue
            _, taps, k, h = best; ok = [t for t in taps if abs(t[2] - mx) < 1.6 and v0 + 1.5 < t[0] < v0 + L - 1.5]
            if ok: continue
            off = [i for i, t in enumerate(taps) if abs(t[2] - mx) < 1.6 and v0 - 9 < t[0] < v0 + L + 9 and not any(abs((u2 - d2 * 4.3) - t[2]) < 1.6 and w0 + 1.5 < t[0] < w0 + (m[0] + m[1]) * 5.3 + 1.1 for u2, w0, d2, m in pl["farm"])]
            v = v0 + L * (.40 if len(taps) % 2 else .62)
            if off: taps[off[0]] = (v, *taps[off[0]][1:])
            else: taps.append((v, 1 if mx > h else -1, round(mx + (.3 if h > mx else -.3), 2), 1.12, k))


# five kinds of exhaust treatment for the roofs we only pass; the roof of the dive keeps its own
def _boxes_farm(b, T, place, lamps, rng, u, v0, dr, L):
    """Horizontal packed beds: pale green tanks on steel frames, each with its fan and a white stack in one line."""
    from .exterior_roof import duct, handrail, pump
    m = int(L // 6.1); p = L / m; vs = v0 + (np.arange(m) + .5) * p; O = np.ones(m); mt = T["frpgreen"]
    duct(b, T, [(u - dr * 4.3, v0 - .8, .1), (u - dr * 4.3, v0 - .8, 1.7), (u - dr * 4.3, v0 + L - 1.0, 1.7)], .95, ring=1.9, fillet=1.5)
    for v in vs:
        duct(b, T, [(u - dr * 4.3, v, 1.8), (u - dr * 2.2, v, 1.8), (u - dr * 2.2, v, 2.9), (u - dr * 1.0, v, 2.9)], .62, ring=0, segs=18, fillet=.8)
        b.boxes([[u + dr * 3.6, v, 2.75]], [[9.2, 3.0, 3.3]], mt, .12); b.boxes([[u + dr * 3.6, v, .98]], [[8.8, 2.7, .3]], T["mgrey"], .03); k = np.arange(-4, 4.1, 1.33); b.boxes(np.c_[u + dr * 3.6 + k, 0 * k + v, 0 * k + 2.75], [[.12, 3.14, 3.44]], T["ctstack"], .01)
        b.boxes([[u + dr * 3.6 + a, v + c, .45] for a in (-4, -1.3, 1.3, 4) for c in (-1.2, 1.2)], [[.2, .2, .9]], T["rack"], 0); b.boxes([[u + dr * (3.6 + a), v, 4.48] for a in (-2.4, .8)], [[1.3, 1.3, .16]], T["wsteel"], .02)
        duct(b, T, [(u + dr * 8.2, v, 3.0), (u + dr * 10.2, v, 3.0), (u + dr * 10.2, v, 1.4), (u + dr * 13.2, v, 1.4)], .66, ring=0, segs=20, fillet=.9); b.cyls([[u + dr * 11.6, v - .55, 1.4]], [[u + dr * 11.6, v + .55, 1.4]], 1.15, T["grey"], 24); b.boxes([[u + dr * 11.6, v + 1.3, .8]], [[1.0, 1.0, .9]], T["blue"], .06); pump(b, T, u + dr * .4, v + 2.35, rng)
    h = 8.6 + rng.uniform(-.6, 1.2)                                               # one height for the whole row
    b.cyls(np.c_[O * (u + dr * 13.6), vs, O * .2], np.c_[O * (u + dr * 13.6), vs, O * h], .62, T["tank"], 26, False); b.cyls(np.c_[O * (u + dr * 13.6), vs, O * (h - .02)], np.c_[O * (u + dr * 13.6), vs, O * h], .50, T["black"], 20); [b.cyls(np.c_[O * (u + dr * 13.6), vs, O * z], np.c_[O * (u + dr * 13.6), vs, O * (z + .1)], .70, T["tank"], 26) for z in (3.2, 6.0, h - .14)]
    for s in (-1.0, 1.0): b.boxes([[u + dr * 13.6 + s, v0 + L / 2, 5.4]], [[.16, L, .22]], T["rack"], 0); b.boxes(np.c_[O * (u + dr * 13.6 + s), vs + p / 2 - .3, O * 2.7], [[.18, .18, 5.4]], T["rack"], 0)
    b.boxes([[u + dr * 6.2, v0 + L / 2, 4.62]], [[1.0, L, .06]], T["grate"], 0); handrail(b, T, [(u + dr * 6.75, v0, 4.62), (u + dr * 6.75, v0 + L, 4.62)], mat="cream")
    b.tube([(u - dr * 1.8, v0, .7), (u - dr * 1.8, v0 + L, .7)], .14, T["wsteel"], 10); b.tube([(u - dr * 1.4, v0, .7), (u - dr * 1.4, v0 + L, .7)], .09, T["galv"], 8)
    for q in (.22, .76): lamps.append((u + dr * 9.6, v0 + L * q, 4.7, -dr, 0, "flood"))


def _burner_farm(b, T, place, lamps, rng, u, v0, dr, L):
    """Solvent exhaust: rotor housing, thermal oxidiser with its round chambers, overhead ducts, one lattice stack."""
    from .exterior_roof import duct, handrail
    c = u + dr * 3.8; duct(b, T, [(u - dr * 4.3, v0 - .8, .1), (u - dr * 4.3, v0 - .8, 1.7), (u - dr * 4.3, v0 + L * .62, 1.7)], .95, ring=1.9, fillet=1.5)
    y0, y1 = v0 + .5, v0 + L * .46; b.box(c - 2.9, c + 2.9, y0, y1, .5, 4.9, T["galvs"], .05); k = np.arange(y0 + .6, y1, 1.35); b.boxes(np.c_[0 * k + c, k, 0 * k + 2.7], [[5.96, .12, 4.5]], T["rack"], 0); b.box(c - 3.1, c + 3.1, y0 - .2, y1 + .2, 4.9, 5.05, T["wsteel"], .02); handrail(b, T, [(c - 3, y0, 5.05), (c + 3, y0, 5.05), (c + 3, y1, 5.05), (c - 3, y1, 5.05), (c - 3, y0, 5.05)], mat="cream")
    for v in np.linspace(y0 + 2.2, y1 - 2.2, 3): duct(b, T, [(u - dr * 4.3, v, 1.8), (c - dr * 2.7, v, 1.8)], .7, ring=0, segs=18); b.cyls([[c, v, 5.05]], [[c, v, 5.7]], .8, T["grey"], 22)
    for j in range(3): v = y1 + 3.3 + j * 4.7; b.lathe([(1.95, .6), (1.95, 4.6), (1.55, 5.3), (.8, 5.8), (0, 5.9)], T["wsteel"], 32, center=(c, v, 0)); b.cyls([[c, v, 0]], [[c, v, .6]], 1.5, T["rack"], 20); [b.cyls([[c, v, z]], [[c, v, z + .1]], 2.03, T["galvb"], 32, False) for z in (1.6, 3.0, 4.4)]
    v1 = y1 + 3.3 + 2 * 4.7; duct(b, T, [(c, y0 + 3, 5.6), (c, y0 + 3, 7.4), (c, v1, 7.4), (c, v1, 5.7)], .62, ring=2.2, segs=22, fillet=1.0); duct(b, T, [(c + dr * 1.8, y1 + 3.3, 1.6), (c + dr * 4.6, y1 + 3.3, 1.6), (c + dr * 4.6, v1 + 4.2, 1.6), (u + dr * 13.0, v1 + 4.2, 1.6)], .75, ring=1.9, segs=22, fillet=1.1)
    place.append(("lattice", u + dr * 14.4, v1 + 4.2, 0, 0 if dr > 0 else math.pi, .92)); b.boxes([[c + dr * 7.6, y0 + 3.5 + i * 3.1, 1.25] for i in range(3)], [[1.4, 2.6, 2.3]], T["lgrey"], .04)
    b.boxes([[c + dr * 7.6, y1 + 5.5, 1.5]], [[2.4, 6.0, 2.8]], T["wsteel"], .05); lamps.append((c + dr * 5.6, y0 + 5, 4.6, -dr, 0, "flood")); lamps.append((c + dr * 5.6, v1, 4.6, -dr, 0, "flood"))


def _half_farm(old, b, T, place, lamps, rng, u, v0, dr, n):
    """Half a group at work, the other half still being set up: bare plinths, a scaffold, sheeted parts."""
    L = (n[0] + n[1]) * 5.3 + 2.6; k = (max(1, n[0] - 1), 1); old(b, T, place, lamps, rng, u, v0, dr, k); y = v0 + sum(k) * 5.3 + 7.5
    while y < v0 + L - 2:
        for q in (0, 8.8): b.cyls([[u + dr * q, y, 0]], [[u + dr * q, y, .5]], 2.75, T["concrete"], 36)
        x0, x1 = u - 2.6, u + 2.6; g = np.array([(x, w) for x in (x0, u, x1) for w in (y - 2.5, y + 2.5)]); b.cyls(np.c_[g, 0 * g[:, :1]], np.c_[g, 0 * g[:, :1] + 6.4], .05, T["galvb"], 6)
        for z in (2.1, 4.2, 6.3): b.cyls([[x0, w, z] for w in (y - 2.5, y + 2.5)], [[x1, w, z] for w in (y - 2.5, y + 2.5)], .045, T["galvb"], 6); b.cyls([[x, y - 2.5, z] for x in (x0, u, x1)], [[x, y + 2.5, z] for x in (x0, u, x1)], .045, T["galvb"], 6); b.boxes([[x0 + .4, y, z + .05]], [[.75, 5.0, .06]], T["pallet"], 0)
        b.boxes([[u + dr * 13.4, y, .8]], [[3.6, 2.2, 1.5]], T["net"], .2); y += 5.6


def vary(roof):
    """Wraps the two builders of the roof kits. Whatever belongs to the plan of the dive roof goes through untouched."""
    if getattr(roof.farm, "varied", False): return
    farm0, fill0 = roof.farm, roof.fill; hf, hl = {(q[0], q[1]) for q in roof.PLANS["H"]["farm"]}, {tuple(q[:4]) for q in roof.PLANS["H"]["fill"]}
    kind = {(60.4, 82): "b", (179.6, 78): "r", (179.6, 122): "b", (94, 74): "r", (148.6, 24): "b", (196, 61): "h"}                  # the other groups keep the look their plan gives them

    kit0 = roof.kit

    def kit(T, name, plan, seed, hero=False):
        """The roofs that stay more than 130 m away are built without bevels."""
        if hero: return kit0(T, name, plan, seed, hero)
        from .exterior_lean import Lean
        keep, roof.Build = roof.Build, Lean
        try: return kit0(T, name, plan, seed, hero)
        finally: roof.Build = keep
    roof.kit = kit

    def farm(b, T, place, lamps, rng, u, v0, dr, n=(3, 3), *a, **k):
        q = "o" if (u, v0) in hf else kind.get((u, v0), "o"); L = (n[0] + n[1]) * 5.3 + 2.6
        if q == "b": return _boxes_farm(b, T, place, lamps, rng, u, v0, dr, L)
        if q == "r": return _burner_farm(b, T, place, lamps, rng, u, v0, dr, L)
        if q == "h": return _half_farm(farm0, b, T, place, lamps, rng, u, v0, dr, n)
        return farm0(b, T, place, lamps, rng, u, v0, dr, n, *a, **k)

    def fill(b, T, place, lamps, rng, u0, u1, v0, v1, dens=1.0):
        """Machines in rows: a pipe rack runs down the strip, the same unit four or five times beside it on steel frames, each with its branch, then a gap, then another kind."""
        if (u0, u1, v0, v1) in hl: return fill0(b, T, place, lamps, rng, u0, u1, v0, v1, dens)
        c, w = (u0 + u1) / 2, u1 - u0; s = 1 if rng.random() < .5 else -1; r = c + s * min(w / 2 - 1.4, 4.6); a, e = v0 + 1.0, v1 - 1.0; q = np.arange(a + .6, e, 4.8); O = np.ones(len(q))
        for o in (-.8, .8): b.boxes(np.c_[O * (r + o), q, O * 1.15], [[.12, .12, 2.3]], T["rack"], 0); b.boxes([[r + o, (a + e) / 2, 2.3]], [[.10, e - a, .14]], T["rack"], 0)
        b.boxes(np.c_[O * r, q, O * 2.2], [[1.7, .10, .12]], T["rack"], 0)
        for o, rad, mt in ((-.55, .19, "galvs"), (-.12, .15, "wsteel"), (.22, .11, "galv"), (.52, .15, "galvb")): b.cyls([[r + o, a + rng.uniform(0, 2), 2.38 + rad]], [[r + o, e - rng.uniform(0, 2), 2.38 + rad]], rad, T[mt], 10); k = np.arange(a + 3, e - 2, 6.1); b.cyls(np.c_[0 * k + r + o, k, 0 * k + 2.38 + rad], np.c_[0 * k + r + o, k + .07, 0 * k + 2.38 + rad], rad + .05, T["rack"], 10)
        x = r - s * 4.4; v = v0 + 2.5; last = None
        while v < v1 - 6 and w > 7:
            kd = rng.choice([z for z in ("ahu", "cool", "tank", "cowl") if z != last]); last = kd; m, p = dict(ahu=(3, 7.4), cool=(4, 4.1), tank=(3, 4.2), cowl=(5, 2.6))[kd]
            for i in range(m):
                y = v + (i + .5) * p
                if y > v1 - 2: break
                if kd == "ahu": b.boxes([[x, y, .35]], [[4.6, 5.6, .16]], T["rack"], 0); b.boxes([[x + j, y + l, .15] for j in (-2, 2) for l in (-2.4, 2.4)], [[.22, .22, .3]], T["concrete"], 0); b.boxes([[x, y, 1.75]], [[2.7, 5.4, 2.6]], T["wsteel"], .05); b.boxes([[x - s * 1.37, y + l, 1.75] for l in (-1.75, 0, 1.75)], [[.04, 1.5, 2.2]], T["screen"], 0); b.boxes([[x, y - 1.2, 3.12]], [[1.5, 1.5, .16]], T["dgrey"], .02); g = 1.0
                elif kd == "cool": b.boxes([[x, y, .35]], [[3.2, 3.1, .16]], T["rack"], 0); b.boxes([[x, y, 1.45]], [[2.7, 2.6, 2.0]], T["lgrey"], .05); b.cyls([[x + j, y, 2.46] for j in (-.64, .64)], [[x + j, y, 2.70] for j in (-.64, .64)], .56, T["wsteel"], 20, False); b.cyls([[x + j, y, 2.47] for j in (-.64, .64)], [[x + j, y, 2.52] for j in (-.64, .64)], .54, T["black"], 20); g = .8
                elif kd == "tank": b.lathe([(1.15, .3), (1.15, 2.9), (.7, 3.25), (0, 3.35)], T["frp" if i % 2 else "tank"], 28, center=(x, y, 0)); b.cyls([[x, y, 0]], [[x, y, .3]], 1.35, T["concrete"], 28); g = 1.2
                else: place.append(("cowl", x, y, 0, 0, 1.0)); continue
                b.tube([(x + s * 1.2, y, g), (x + s * 2.6, y, g), (x + s * 2.6, y, 2.55), (r - .5 * s, y, 2.55)], .10, T["galvs"], 8, .3)
            if kd == "tank": b.box(x - 1.9, x + 1.9, v - .2, v, 0, .28, T["concrete"], 0); b.box(x - 1.9, x + 1.9, min(v + m * p, v1 - .4), min(v + m * p, v1 - .4) + .2, 0, .28, T["concrete"], 0)
            v += m * p + rng.choice([3.0, 6.0, 12.0])
    farm.varied = True; roof.farm, roof.fill = farm, fill


# ------------------------------------------------------------------------------------------------ gate
def gate(b, T, lamps):
    """White roof over the lanes: half a metre thick at the edge, standing ribs on top, light underneath, a booth on the island and one at the side, four booms."""
    cx, cy, A, W = -107.0, P.CROSS1_Y, 17.4, 6.5; n, m = 61, 17; y = A * np.sin(np.linspace(-math.pi / 2, math.pi / 2, n)); w = W * np.clip(1 - np.abs(y / A) ** 5, 0, 1) ** .2; w[[0, -1]] = 0
    lo = 6.05 + 1.05 * (1 - (y / A) ** 2); V = np.sin(np.linspace(-math.pi / 2, math.pi / 2, m)); X, Y = cx + V[None] * w[:, None], np.broadcast_to(cy + y[:, None], (n, m)); hi = lo[:, None] + .56 + .20 * (1 - np.abs(V[None]) ** 6)
    b.grid(X, Y, hi, T["tank"]); b.grid(X[:, ::-1], Y[:, ::-1], np.broadcast_to(lo[:, None], (n, m)), T["tank"])
    for s in (1, -1):
        c = np.c_[cx + s * w, cy + y]; q = np.stack([np.c_[c[:-1], lo[:-1]], np.c_[c[1:], lo[1:]], np.c_[c[1:], lo[1:] + .56], np.c_[c[:-1], lo[:-1] + .56]], 1); b.quads(q if s > 0 else q[:, ::-1], T["wsteel"])
        c = np.c_[cx + s * (w + .03), cy + y]; q = np.stack([np.c_[c[:-1], lo[:-1] + .02], np.c_[c[1:], lo[1:] + .02], np.c_[c[1:], lo[1:] + .10], np.c_[c[:-1], lo[:-1] + .10]], 1); b.quads(q if s > 0 else q[:, ::-1], T["dgrey"])
    yr = np.arange(-15.6, 15.7, 1.95); wr, zr = np.interp(yr, y, w), np.interp(yr, y, lo); b.boxes(np.c_[np.full(len(yr), cx), cy + yr, zr + .80], np.c_[2 * wr - .5, np.full(len(yr), .13), np.full(len(yr), .20)], T["wsteel"], .02)          # ribs
    b.boxes(np.c_[np.full(len(yr), cx), cy + yr + .30, zr + .757], np.c_[2 * wr - .7, np.full(len(yr), .24), np.full(len(yr), .012)], T["mgrey"], 0)                                                                                          # gutter beside each rib
    ys = yr[1:-1:2] + .97; ws, zs = np.interp(ys, y, w), np.interp(ys, y, lo); b.boxes(np.c_[np.full(len(ys), cx), cy + ys, zs - .03], np.c_[1.55 * ws, np.full(len(ys), .20), np.full(len(ys), .06)], T["ledsoft"], .01)
    for i, q in enumerate(ys): lamps.append((cx + (2.6 if i % 2 else -2.6), cy + q, float(np.interp(q, y, lo)) - .25, 0, 0, "gate"))
    # islands, forked columns, booths
    for q, L in ((-8.7, 7.2), (0.0, 12.0), (8.7, 7.2)):
        b.box(cx - L / 2, cx + L / 2, cy + q - .85, cy + q + .85, 0, .20, T["kerb"], .06)
        for s in (-1, 1): e = cx + s * (L / 2 - .8); h = float(np.interp(q, y, lo)); b.cyls([[e, cy + q, .2]], [[e, cy + q, h - 1.9]], .17, T["wsteel"], 18, False); b.cyls([[e, cy + q, h - 1.95]] * 2, [[e + s * .1, cy + q + k * 1.7, h + .02] for k in (-1, 1)], .11, T["wsteel"], 12)
    for q, x in ((0.0, cx), (10.9, cx - 1.0)):
        b.box(cx - 1.75 if q == 0 else x - 1.75, cx + 1.75 if q == 0 else x + 1.75, cy + q - .74, cy + q + .74, .2, 1.05, T["mgrey"], .03); b.box(x - 1.95, x + 1.95, cy + q - 1.0, cy + q + 1.0, 2.72, 2.90, T["wsteel"], .03); b.boxes([[x + i * 1.70, cy + q + j * .69, 1.9] for i in (-1, 1) for j in (-1, 1)], [[.09, .09, 1.7]], T["char"], .01)
        for s in (-1, 1):
            a = [(x - 1.68, cy + q + s * .70, 1.05), (x + 1.68, cy + q + s * .70, 1.05), (x + 1.68, cy + q + s * .70, 2.72), (x - 1.68, cy + q + s * .70, 2.72)]; b.quads([a if s < 0 else a[::-1]], T["room"], np.array([[(.42, .3), (.42, .3), (.75, .3), (.75, .3)]]))
            a = [(x + s * 1.70, cy + q - .66, 1.05), (x + s * 1.70, cy + q + .66, 1.05), (x + s * 1.70, cy + q + .66, 2.72), (x + s * 1.70, cy + q - .66, 2.72)]; b.quads([a if s > 0 else a[::-1]], T["room"], np.array([[(.42, .3), (.42, .3), (.75, .3), (.75, .3)]]))
    for x, y0, d in ((cx - 4.3, -.95, -1), (cx + 4.3, .95, 1)):                         # booms: red and white, one of them up
        b.boxes([[x, cy + y0, .75]], [[.34, .30, 1.1]], T["cryel"], .03); k = np.arange(10)
        up = d > 0; c = np.array([[x, cy + y0 + d * ((.3 + (i + .5) * .52) * (.26 if up else 1)), 1.05 + ((i + .5) * .52 * .965 if up else 0)] for i in k]); r = math.radians(75) * d if up else 0.0; R = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        for j, mt in ((0, "red"), (1, "wsteel")): b.boxes(c[j::2], [[.05, .52, .11]], T[mt], .005, rot=R)
    # signs on the fascia side and height bar before the entrance
    for x in (cx - 13.0, ): b.cyls([[x, cy - 7.4, 0], [x, cy - .6, 0]], [[x, cy - 7.4, 5.1], [x, cy - .6, 5.1]], .08, T["yellow"], 10); b.cyls([[x, cy - 7.4, 5.0]], [[x, cy - .6, 5.0]], .09, T["yellow"], 10)


# ------------------------------------------------------------------------------------------------ roof of the glass office in the foreground
def slab_top(b, bi, T, out, north, z, dy):
    """Parapet with coping, solar panels on a raised frame, a louvred plant room with coolers and pipes, lift house, slab paths, a garden along the pond side."""
    from .exterior_bld import wall_quads, ac_unit
    from .exterior_roof import duct, handrail, ladder, ahu
    if "timber" not in T: from .exterior_terrace import timber; T["timber"] = timber()
    rng = np.random.default_rng(17); (x0, x1), (y0, _) = P.SLAB["x"], P.SLAB["y"]; zr = z + .15; N = len(out)
    d = np.roll(out, -1, 0) - out; d /= np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]; nn = np.c_[-d[:, 1], d[:, 0]]; mi = nn + np.roll(nn, 1, 0); mi /= np.maximum((mi * nn).sum(1), .35)[:, None]            # mitred offsets, inwards positive
    ring = lambda o: out + mi * o
    a, c, e, f = ring(-.09), ring(0.0), ring(.40), ring(.52); r1 = lambda q: np.roll(q, -1, 0); H = lambda q, h: np.c_[q, np.full(N, h)]
    wall_quads(b, c, r1(c), z, z + 1.4, T["dark"]); wall_quads(b, r1(e), e, z, z + 1.4, T["silver"])
    b.quads(np.stack([H(a, z + 1.52), H(r1(a), z + 1.52), H(r1(f), z + 1.52), H(f, z + 1.52)], 1), T["wsteel"]); wall_quads(b, a, r1(a), z + 1.36, z + 1.52, T["wsteel"]); wall_quads(b, r1(f), f, z + 1.36, z + 1.52, T["wsteel"])
    b.add(np.c_[out, np.full(N, zr)], np.tile([0, 0, 1.0], (N, 1)), np.arange(N), [N], T["deck"])
    # window-cleaning gantry on two rails
    for o in (1.5, 3.1):
        g = ring(o); keep = np.linalg.norm(r1(g) - g, axis=1) > .3; b.cyls(H(g, zr + .24)[keep], H(r1(g), zr + .24)[keep], .055, T["galvb"], 6)
    for s in np.arange(x0 + 4, x1 - 3, 2.4): b.boxes([[s, y0 + 1.5, zr + .1], [s, y0 + 3.1, zr + .1]], [[.3, .3, .2]], T["concrete"], .02)
    gx, gy = x0 + 40, y0 + 2.3; b.boxes([[gx, gy, zr + .62]], [[3.0, 1.9, .5]], T["rack"], .04); b.boxes([[gx, gy, zr + 1.55]], [[1.7, 1.5, 1.4]], T["cryel"], .08); b.tube([(gx, gy, zr + 2.2), (gx, gy, zr + 3.3), (gx + 2.6, gy - 3.4, zr + 3.9)], .13, T["cryel"], 8, .5); b.cyls([[gx + 2.6, gy - 3.4, zr + 3.85]], [[gx + 2.6, gy - 3.4, zr + 1.0]], .02, T["black"], 5)
    # solar panels on a steel frame a storey above the deck: shade and equipment below
    from .exterior_roof import pump
    def frame(xa, xb, ya, yb, hh=2.7, tilt=.045):
        dep = 4.15; m = int((yb - ya + .55) // (dep + .55)); zz = lambda yy: zr + hh + (yy - ya) * tilt
        for i in range(m):
            v0 = ya + i * (dep + .55); v1 = v0 + dep; k = max(1, int(round((xb - xa) / 9.2)))
            for j in range(k):
                u0, u1 = xa + (xb - xa) * j / k + (.35 if j else 0), xa + (xb - xa) * (j + 1) / k
                b.quads([[(u0, v0, zz(v0)), (u1, v0, zz(v0)), (u1, v1, zz(v1)), (u0, v1, zz(v1))]], T["pv"], np.array([[(0, 0), (u1 - u0, 0), (u1 - u0, dep), (0, dep)]])); b.quads([[(u0, v1, zz(v1) - .05), (u1, v1, zz(v1) - .05), (u1, v0, zz(v0) - .05), (u0, v0, zz(v0) - .05)]], T["grey"])
                b.boxes([[(u0 + u1) / 2, v0 - .03, zz(v0) - .02], [(u0 + u1) / 2, v1 + .03, zz(v1) - .02]], [[u1 - u0 + .06, .06, .09]], T["galvs"], 0); b.boxes([[u0 - .03, (v0 + v1) / 2, zz((v0 + v1) / 2) - .02], [u1 + .03, (v0 + v1) / 2, zz((v0 + v1) / 2) - .02]], [[.06, dep, .09]], T["galvs"], 0)
        ps = np.linspace(xa + .3, xb - .3, max(2, int(round((xb - xa) / 6.7))) + 1); pv = np.linspace(ya + .4, ya + m * (dep + .55) - .9, max(2, int(round((yb - ya) / 7))) + 1); U, V = np.meshgrid(ps, pv, indexing="ij"); U, V = U.ravel(), V.ravel()
        b.boxes(np.c_[U, V, (zr + zz(V)) / 2 - .12], np.c_[np.full(len(U), .18), np.full(len(U), .18), zz(V) - zr - .24], T["galvb"], .01); b.boxes(np.c_[U, V, np.full(len(U), zr + .12)], [[.6, .6, .24]], T["concrete"], .02)
        for v in pv: b.boxes([[(xa + xb) / 2, v, zz(v) - .20]], [[xb - xa, .16, .26]], T["galvb"], .01)
        for u in ps: b.boxes([[u, (pv[0] + pv[-1]) / 2, zz((pv[0] + pv[-1]) / 2) - .42]], [[.14, pv[-1] - pv[0], .2]], T["galvb"], .01)
    ny = lambda x: float(np.interp(x, north[:, 0], north[:, 1])); PH = (-31.0, 43.0, -195.0, -176.5)
    frame(-62.6, -35.6, -201.8, ny(-62.6) - 12.5); frame(48.6, 68.6, -201.8, ny(48.6) - 6.5); frame(-27.0, 6.0, -203.0 + .4, -196.6 + .4, 1.0, .10)
    for x, y in ((-56, -188), (-46, -192), (-52, -178), (55, -186), (62, -194), (58, -176)): b.boxes([[x, y, zr + 1.0]], [[3.4, 2.2, 1.7]], T["wsteel"], .05); b.cyls([[x + 1.0, y, zr + 1.0]], [[x + 6.0, y, zr + 1.0]], .24, T["galvb"], 14)
    # plant room behind louvres, coolers on top, lift house at the end
    xa, xb, ya, yb = PH; h = 4.3; b.box(xa, xb, ya, yb, zr, zr + h, T["mgrey"], .03)
    for x_ in np.arange(xa + .25, xb, .55): b.boxes([[x_, ya - .16, zr + 2.4], [x_, yb + .16, zr + 2.4]], [[.10, .26, h + .7]], T["silver"], 0)
    for y_ in np.arange(ya + .25, yb, .55): b.boxes([[xa - .16, y_, zr + 2.4], [xb + .16, y_, zr + 2.4]], [[.26, .10, h + .7]], T["silver"], 0)
    for h_ in (.55, h + .52): b.boxes([[(xa + xb) / 2, ya - .16, zr + h_], [(xa + xb) / 2, yb + .16, zr + h_]], [[xb - xa + .6, .30, .12]], T["wsteel"], 0); b.boxes([[xa - .16, (ya + yb) / 2, zr + h_], [xb + .16, (ya + yb) / 2, zr + h_]], [[.30, yb - ya, .12]], T["wsteel"], 0)
    t = zr + h + .02; b.quads([[(xa, ya, t), (xb, ya, t), (xb, yb, t), (xa, yb, t)]], T["deck"])
    for i, x in enumerate((-26.5, -21.5, -16.5, -11.5, -4.0, 1.0, 6.0)): ac_unit(b, T, x, ya + 4.6, t, 1.45); ac_unit(b, T, x + (.4 if i % 3 else 0), ya + 10.4, t, 1.45 if i != 4 else 1.1, math.pi)
    for y_, r in ((ya + 7.2, .30), (ya + 7.95, .30), (ya + 13.4, .20)):
        b.cyls([[-28.5, y_, t + .8]], [[14.0, y_, t + .8]], r, T["galvs"], 16); q = np.arange(-27, 14, 3.4); b.boxes(np.c_[q, np.full(len(q), y_), np.full(len(q), t + .3)], [[.12, r * 2.2, .6]], T["rack"], 0); b.cyls(np.c_[q, np.full(len(q), y_), np.full(len(q), t + .8)] - [.05, 0, 0], np.c_[q, np.full(len(q), y_), np.full(len(q), t + .8)] + [.05, 0, 0], r + .05, T["rack"], 14)
    for x in (-26.5, -21.5, -16.5, -11.5, -4.0, 1.0, 6.0): b.tube([(x, ya + 5.9, t + .7), (x, ya + 7.0, t + .7)], .12, T["galvb"], 8, .1); b.tube([(x + .5, ya + 9.1, t + .7), (x + .5, ya + 8.2, t + .7)], .12, T["galvb"], 8, .1)
    duct(b, T, [(12.0, yb - 3.0, t + 1.3), (26.0, yb - 3.0, t + 1.3), (26.0, ya + 4.0, t + 1.3), (26.0, ya + 4.0, t - .4)], .75, ring=1.6); b.boxes([[14.5, yb - 3.0, t + 1.35]], [[6.0, 2.8, 2.7]], T["wsteel"], .05); b.boxes([[14.5, yb - 3.0, t + 2.76]], [[4.4, 2.0, .12]], T["dgrey"], .02)
    b.box(29.5, 41.5, ya + 1.5, yb - 4.0, t, t + 3.9, T["lgrey"], .03); b.box(29.1, 41.9, ya + 1.1, yb - 3.6, t + 3.9, t + 4.12, T["wsteel"], .03); b.boxes([[29.44, ya + 6.0, t + 1.1]], [[.06, 1.1, 2.2]], T["dgrey"], .01); b.boxes([[33.5, ya + 6, t + 4.4], [37.8, ya + 9, t + 4.4]], [[1.6, 1.6, .5]], T["wsteel"], .04); ladder(b, T, 33.0, ya + 1.4, t, t + 4.0, cage=False)
    for j in range(3): b.cyls([[21.0 + j * 1.5, ya + 3.6, t]], [[21.0 + j * 1.5, ya + 3.6, t + 3.0]], .26, T["galvs"], 16); b.cyls([[21.0 + j * 1.5, ya + 3.6, t + 3.1]], [[21.0 + j * 1.5, ya + 3.6, t + 3.2]], .42, T["galvb"], 16)
    # paths of concrete slabs
    def slabs(p, q, wd=1.25):
        p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); e_ = (q - p) / L; k = np.arange(.31, L, .62); c = p + e_ * k[:, None]; s = np.array([-e_[1], e_[0]]); j = rng.random(len(c)) > .02
        for o in (-.31, .31): b.boxes(np.c_[c + s * o, np.full(len(c), zr + .03)][j], [[.59, .59, .06]], T["concrete"], 0)
    slabs((x0 + 5, -194.9 - 1.2), (x1 - 4, -196.1)); slabs((-33.4, -196), (-33.4, ny(-33.4) - 4)); slabs((45.8, -196), (45.8, ny(45.8) - 4))
    # garden along the pond side: beds, a timber walk, a rail
    xs = np.linspace(-30, 43, 47); yy = np.array([ny(v) for v in xs]); S0 = lambda o, h_: np.c_[xs, yy - o, np.full(len(xs), h_)]
    strip = lambda o0, o1, h_, mt: b.quads(np.stack([S0(o1, h_)[:-1], S0(o1, h_)[1:], S0(o0, h_)[1:], S0(o0, h_)[:-1]], 1), T[mt], np.stack([np.c_[xs[:-1], 0 * xs[1:]], np.c_[xs[1:], 0 * xs[1:]], np.c_[xs[1:], 0 * xs[1:] + o1 - o0], np.c_[xs[:-1], 0 * xs[1:] + o1 - o0]], 1))
    strip(2.9, 4.4, zr + .10, "timber"); strip(.75, 2.8, zr + .42, "soil"); wall_quads(b, S0(2.8, 0)[:-1, :2], S0(2.8, 0)[1:, :2], zr, zr + .5, T["wsteel"])


def slab_greens(F):
    x = np.random.default_rng(5).uniform(-29.5, 42.5, 150); zz = .4 + 6 * 4.2 + .15 + .4; R = 171.0; r = np.random.default_rng(6); y = -np.sqrt(R * R - x * x) - r.uniform(1.1, 2.5, len(x)); k = r.random(len(x))
    F.add("shrub", x[k < .5], y[k < .5], zz, (.40, .75)); F.add("grass", x[k >= .5], y[k >= .5], zz, (.8, 1.4), .12); q = np.array([-27, -20.5, -12.6, -3.4, 5.8, 11.0, 19.3, 27.7, 36.5, 41.0]); F.add(["oval", "tier"], q, -np.sqrt(R * R - q * q) - 1.8, zz - .05, (.30, .46), .04)


# ------------------------------------------------------------------------------------------------ roof of the curved office
def office_top(b, bi, T, zA, lamps):
    """What the lens crosses on its way to the fab: seams, lit roof lanterns, ducts between the plant rooms, a pipe run, coolers, a slab path with low lamps, the lift house on the dark end block."""
    from .exterior_bld import pol, ac_unit, wall_quads
    from .exterior_roof import duct
    arc = lambda r, a0, a1, z, n=40: np.c_[pol(r, np.linspace(a0, a1, n)), np.full(n, z)]
    for r in (126.0, 129.0, 132.0, 144.4, 147.4): q = arc(r, 66.6, 113.4, zA + .012, 90); b.quads(np.stack([q[:-1] * [1, 1, 1], q[1:], q[1:] * [1 + .10 / r, 1 + .10 / r, 1], q[:-1] * [1 + .10 / r, 1 + .10 / r, 1]], 1)[:, ::-1], T["mgrey"])                    # welded seams of the membrane
    for a in np.arange(68.6, 112.5, 5.5):                                                                                       # lanterns over the atrium: aluminium frames, light from the floors below
        c, d, u = pol(147.9, a), pol(1.0, a + 90), pol(1.0, a); an = math.radians(a + 90); b.boxes([[*c, zA + .28]], [[5.0, 1.9, .56]], T["wsteel"], .03, rotz=an)
        for s in (-1, 1): e = [np.r_[c + d * q * 2.4 + u * s * .85, zA + .57] for q in (-1, 1)]; f = [np.r_[c + d * q * 2.4, zA + 1.05] for q in (1, -1)]; k = np.array([e[0], e[1], f[0], f[1]]); b.quads([k if s < 0 else k[::-1]], T["room"], np.array([[(.34, .45), (.34, .45), (.52, .45), (.52, .45)]]))
        for q in np.linspace(-2.4, 2.4, 6): b.cyls([np.r_[c + d * q + u * s * .85, zA + .58] for s in (-1, 1)], [np.r_[c + d * q, zA + 1.07]] * 2, .035, T["wsteel"], 6)
    for r, z, rad in ((133.2, 1.0, .30), (132.5, 1.0, .22), (143.3, .9, .26)): b.tube(arc(r, 69, 110, zA + z), rad, T["galvs"], 14); q = np.arange(69.5, 110, 2.1); b.boxes(np.c_[pol(r, q), np.full(len(q), zA + z / 2)], [[.9 * rad * 2, .12, z]], T["rack"], 0, rotz=np.radians(q))
    for r in (136.2, 140.4): duct(b, T, [np.r_[pol(r, 87.4), zA + 2.2], np.r_[pol(r, 92.6), zA + 2.2]], .55, "galvb", ring=1.5, caps=False)
    for a in (88.9, 91.1): c = pol(138.3, a); b.boxes([[*c, zA + 1.25]], [[3.0, 5.4, 2.4]], T["wsteel"], .06, rotz=math.radians(a)); b.cyls([[*pol(q, a), zA + 2.45] for q in (137.4, 139.2)], [[*pol(q, a), zA + 2.62] for q in (137.4, 139.2)], .62, T["black"], 22); b.cyls([[*pol(q, a), zA + 2.45] for q in (137.4, 139.2)], [[*pol(q, a), zA + 2.72] for q in (137.4, 139.2)], .70, T["wsteel"], 22, False)
    A = np.arange(67.2, 113, .29); b.boxes(np.c_[pol(124.7, A), np.full(len(A), zA + .03)], [[1.15, .58, .06]], T["concrete"], 0, rotz=np.radians(A))
    for a in np.arange(68.4, 113, 4.4): c = pol(124.0, a); b.cyls([[*c, zA]], [[*c, zA + .72]], .05, T["grey"], 8); b.cyls([[*c, zA + .72]], [[*c, zA + .80]], .06, T["ledrim"], 10); lamps.append((c[0], c[1], zA + .95, 0, 0, "bollard"))
    # the dark end block: coping, lift house, two coolers, a short mast
    z = 38.6; o = np.concatenate([pol(121.6, np.linspace(126, 113, 14)), pol(152.4, np.linspace(113, 126, 14))]); i = np.concatenate([pol(122.05, np.linspace(125.83, 113.17, 14)), pol(151.95, np.linspace(113.13, 125.87, 14))]); n1 = lambda q: np.roll(q, -1, 0); h = lambda q, zz: np.c_[q, np.full(len(q), zz)]
    wall_quads(b, o, n1(o), z, z + 1.0, T["dgrey"]); wall_quads(b, n1(i), i, z, z + 1.0, T["mgrey"]); b.quads(np.stack([h(o, z + 1.0), h(n1(o), z + 1.0), h(n1(i), z + 1.0), h(i, z + 1.0)], 1), T["wsteel"])
    c = pol(143.0, 119.6); an = math.radians(119.6); b.boxes([[*c, z + 1.9]], [[9.0, 7.0, 3.8]], T["lgrey"], .04, rotz=an); b.boxes([[*c, z + 3.9]], [[9.6, 7.6, .22]], T["wsteel"], .03, rotz=an); c2 = pol(138.4, 119.6); b.boxes([[*c2, z + 1.1]], [[.08, 1.1, 2.1]], T["dgrey"], .01, rotz=an); lamps.append((*pol(137.6, 119.6), z + 2.7, *(-pol(1.0, 119.6)), "door"))
    for a in (116.2, 118.8, 121.4): c = pol(129.0, a); ac_unit(b, T, c[0], c[1], z + .02, 1.15, math.radians(a))
    c = pol(148.6, 116.2); b.cyls([[*c, z]], [[*c, z + 9.0]], .09, T["wsteel"], 8, r1=.05)


# ------------------------------------------------------------------------------------------------ parking inside the fence
def parking(b, T):
    q = lambda x0, x1, y0, y1, z, m: b.quads([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]], T[m])
    for x0, x1, y0, y1 in PARKS:
        q(x0 - .2, x1 + .2, y0 - .4, y1 + .4, .055, "asphalt2"); s = np.arange(y0 + 1.0, y1 - .5, 2.6); xa = x0 + (2.0 if x1 - x0 < 12 else 9.8); w = 5.0
        b.quads(np.stack([np.c_[0 * s + xa, s - .05, 0 * s + .062], np.c_[0 * s + xa + w, s - .05, 0 * s + .062], np.c_[0 * s + xa + w, s + .05, 0 * s + .062], np.c_[0 * s + xa, s + .05, 0 * s + .062]], 1), T["pw"])
        if x1 - x0 > 12: q(x0 + .3, x0 + 5.4, y0 + 4, y1 - 4, .060, "pavers"); [q(x0 + o, x0 + o + .10, y0 + 4, y1 - 4, .066, "pw") for o in (.4, 2.75, 5.2)]


def park_lamps(S):
    for x0, x1, y0, y1 in PARKS:
        for y in np.arange(y0 + 5.2, y1 - 2, 13.0): S.lamps.append((x0 + (1.2 if x1 - x0 < 12 else 8.9), float(y), 0.0, 4.6, "park"))


def parked(row):
    """row(p, d, n, i0, gap, a, fill, pool, off) from the traffic builder."""
    for x0, x1, y0, y1 in PARKS:
        n = int((y1 - y0 - 1.5) // 2.6); xa = x0 + (2.0 if x1 - x0 < 12 else 9.8); row((xa + 2.5, y0 + 2.3), (0, 1), n, 0, 2.6, 0.0, .92)
        if x1 - x0 > 12:
            for o in (1.55, 4.0): row((x0 + o, y0 + 5), (0, 1), int((y1 - y0 - 10) / .74), 0, .74, math.pi if o < 2 else 0.0, .94, 5, 8)
