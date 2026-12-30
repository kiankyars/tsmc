import math, numpy as np, bpy
from fab.core import *
from fab.geo import Build, instances, spheres, rrect
from fab.mats import pbr, emitter, image_mat
META = dict(name="_test", frames=(1, 48), grade=dict(exposure=0.0, bloom=0.05))
def build():
    white, metal, copper = pbr("white", "#e6e8ea", .35), pbr("steel", "#b9bcc0", .22, 1.0), pbr("copper", "#c87446", .28, 1.0)
    fl = pbr("floor", "#6b7076", .18); glow = emitter("glow", (1, .95, .88), 18)
    b = Build(); b.box(-20, 20, -20, 40, -.2, 0, fl, 0); b.object("floor")
    b = Build()
    b.boxes([[-2, 0, .5], [0, 0, .5], [2, 0, .5]], [[1, 1, 1]], white, chamfer=[.01, .05, .15])
    b.boxes([[0, 2.4, .5]], [[1, 1, 1]], metal, chamfer=.06, rotz=.5)
    b.cyls([[-3.4, 0, 0]], [[-3.4, 0, 1.4]], .35, metal, segs=48)
    b.tube([[3.2, -1, .1], [3.2, -1, 1.5], [3.2, 1.2, 1.5], [4.6, 1.2, 1.5], [4.6, 1.2, 0]], .1, copper, segs=20, fillet=.35)
    b.lathe([[0, 0], [.5, 0], [.55, .1], [.3, .5], [.32, 1.1], [.18, 1.25], [0, 1.25]], copper, center=(-2, 2.6, 0))
    b.prism(rrect(1.4, .8, .2, cx=2.4, cy=2.6), 0, .4, white, chamfer=.03)
    b.object("things")
    b = Build(); b.box(-.05, .05, -.05, .05, -.05, .05, copper, .01); src = b.object("src")
    r = np.random.default_rng(0); n = 60000
    p = np.c_[r.uniform(-9, 9, n), r.uniform(4, 30, n), np.abs(r.normal(0, .25, n))]
    instances("scatter", src, p, rot=r.uniform(0, 6.28, (n, 3)), scale=r.uniform(.3, 1.6, n))
    spheres("balls", np.c_[r.uniform(-3, 3, 4000), r.uniform(-2.2, -1.2, 4000), r.uniform(.02, .3, 4000)], r.uniform(.01, .03, 4000), metal)
    b = Build(); b.quads([[[-3, -1, 4], [-3, 2, 4], [3, 2, 4], [3, -1, 4]]], glow); b.object("lamp")
    world_bg().inputs[0].default_value = (.05, .08, .14, 1); world_bg().inputs[1].default_value = 1
    path = spline({1: (-3, -7, 1.6), 24: (0, -6.5, 1.9), 48: (3, -7, 2.2)})
    bake_camera(lambda f: dict(loc=path(f), look=(0, .6, .6), lens=32, fstop=2.8, focus=7), 1, 48)
