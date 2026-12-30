"""Development turntable for the parts of shot 3. Not part of the film. CR_VIEW picks the subject."""
import os, math
import numpy as np, bpy
from fab.core import *
from fab.mats import emitter
from .cleanroom_kit import B, library, LIB, place
META = dict(name="cleanroom_t", frames=(1, 40), spp=64, mblur=False, grade=dict(exposure=float(os.environ.get("CR_EV", 0.6)), look="AgX - High Contrast", bloom=0.04))
W = os.environ.get("CR_VIEW", "veh")


def build():
    L = library(); views = {}
    y = os.environ.get("CR_YELLOW")
    g = emitter("tube", (1, .67, .02) if y else (.955, 1, .985), 78)
    b = B(); b.box(-14, 14, -14, 14, -.2, 0, L["white2"], 0); b.box(-14, 14, 9, 9.2, 0, 7.2, L["white2"], 0); b.box(-14, 14, -9.2, -9, 0, 7.2, L["white2"], 0); b.box(-14, 14, -9, 9, 7.2, 7.3, L["white2"], 0); b.object("room")
    b = B()
    for x in (-4.2, -1.8, 1.8, 4.2):
        b.box(x - .022, x + .022, -9, 9, 7.13, 7.16, g, 0)
    b.object("tubes")
    if W == "veh":
        from . import cleanroom_vehicle as V
        me = V.meshes()
        for i, k in enumerate(("loaded0", "empty", "loaded1")):
            place(me[k], f"v{i}", (i * 1.5, 0, 4.8), 0.0, props={"vid": 17 + 40 * i, "vdisp": 3 + i})
        views = {1: ((-2.7, -2.6, 3.72), (0, 0, 4.3), 45), 2: ((-1.5, .1, 4.15), (0, 0, 4.12), 40), 3: ((.2, -2.4, 4.5), (0, 0, 4.4), 40), 4: ((-1.3, -1.6, 6.6), (0.2, 0, 4.7), 35), 5: ((-.9, -.9, 3.3), (0, 0, 4.0), 32), 6: ((-1.0, -.35, 4.22), (0, 0, 4.10), 60)}
    elif W == "foup":
        from .cleanroom_foup import foup, hand
        from . import cleanroom_tools as TL
        b, info = TL.track(0, hero=(1, 0, 0, 0, 1)); place(b.mesh("t"), "t", (-1.71, 0, 0), props={"tid": 57})
        b = B(); foup(b, 0); hand(b); m = b.mesh("f"); place(m, "f", (0, TL.YF, .900)); place(m, "f2", (-1.01, TL.YF, .900)); b = B(); foup(b, 1, "black"); place(b.mesh("f3"), "f3", (1.01, TL.YF, .900))
        views = {1: ((-.55, -1.6, 1.62), (.02, -.25, 1.10), 40), 2: ((-.2, -.95, 1.16), (0, -.3, 1.07), 45), 3: ((-1.3, -2.6, 1.9), (0, 0, 1.2), 28), 4: ((.35, -.75, 1.75), (0, -.25, 1.2), 40), 5: ((-.35, -1.1, .72), (0, -.25, 1.0), 40)}
    elif W == "people":
        from . import cleanroom_people as PP
        d = PP.load()
        for i, k in enumerate(("desk", "walk", "stand")):
            b = B(); PP.person(b, d, k, L["suit"], L["glove"], L["boot"]); place(b.mesh(k), k, (i * 1.2, 0, 0), math.radians(20 * i))
        views = {1: ((1.2, -5.2, 1.9), (1.2, 0, .95), 40), 2: ((4.5, 3.6, 1.7), (1.2, 0, .95), 40), 3: ((-1.6, 2.2, 1.7), (0, 0, 1.2), 50)}
    elif W == "rails":
        from . import cleanroom_rails as RL
        RL.build()
        views = {1: ((0, 2.6, 3.6), (1.0, 6.9, 5.0), 24), 2: ((.2, 4.6, 3.9), (.9, 7.2, 4.9), 24), 3: ((0.4, 8.4, 5.9), (2.2, 9.8, 4.8), 28), 4: ((2.4, 8.0, 4.3), (3.4, 10.4, 4.9), 30), 5: ((3.0, 28.5, 4.6), (3.8, 30.5, 4.85), 40)}
    else:
        from . import cleanroom_tools as TL
        k, v = (W.split(":") + ["0"])[:2]
        b, info = TL.scanner() if k == "scanner" else TL.TYPES[k](int(v)); w, h = info["w"], info["h"]; place(b.mesh("t"), "t", (-w / 2, 0, 0), props={"tid": 5})
        from .cleanroom_foup import foup
        b = B(); foup(b, 2); m = b.mesh("f")
        for i, (x, yy, z) in enumerate(info["foups"]):
            place(m, f"f{i}", (x - w / 2, yy, z))
        views = {1: ((-1.6, -4.6, 3.3), (0, 0, 1.5), 24), 2: ((0, -2.6, 1.6), (0, 0, 1.45), 24), 3: ((-w / 2 - 2.6, -2.6, 3.7), (0, 1.0, 1.8), 24)}
    n = len(views)
    bake_camera(lambda f: dict(loc=views[min(max(int(f), 1), n)][0], look=views[min(max(int(f), 1), n)][1], lens=views[min(max(int(f), 1), n)][2]), 1, n)
