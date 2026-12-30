"""Look-dev bench for single exterior assets. EXT_LAB=trees|roof|cars|... picks the set."""
import os, math
import numpy as np
from fab.core import *
from fab.geo import Build, instances
from . import exterior_sky as sky, exterior_mats as mats, exterior_trees as trees
META = dict(name="exterior_lab", frames=(1, 240), spp=48, grade=dict(exposure=1.0, bloom=.03))


def spot(name, loc, power, color=(1, .95, .88), size=.15, angle=150, blend=.7):
    l = bpy.data.lights.new(name, "SPOT"); l.energy = power; l.color = color; l.shadow_soft_size = size; l.spot_size = math.radians(angle); l.spot_blend = blend
    o = bpy.data.objects.new(name, l); o.location = loc; bpy.context.scene.collection.objects.link(o); return o


def build():
    what = os.environ.get("EXT_LAB", "trees")
    sky.world(); T = mats.make()
    b = Build(); b.quads([[[-400, -400, 0], [400, -400, 0], [400, 400, 0], [-400, 400, 0]]], T["lawn"]); b.object("g")
    globals()["lab_" + what](T)
    sky.haze()


def lab_trees(T):
    x = 0; L = {"banyan": "leafA", "wood": "leafA", "tier": "leafB", "oval": "leafB", "scrub": "leafC", "shrub": "leafB", "hedge": "leafA", "grass": "leafC"}
    src, pos = [], []
    row = 0
    for k, ss in trees.LIB.items():
        for i, s in enumerate(ss):
            d = trees.data(k, s); o = trees.mesh_object(f"{k}{s}", d, T[L[k]], T["bark"]); o.location = (-28 + i * 13 + (52 if row % 2 else 0), row // 2 * 16, 0)
        row += 1
    for x in (-20, 10, 40): spot("l", (x, 24, 9), 2200)
    h = float(os.environ.get("EXT_H", 30))
    bake_camera(lambda f: dict(loc=(14, -34 - h * .6, h), look=(14, 18, 3), lens=30), 1, 240)
