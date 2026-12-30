"""Part of the light source's vessel behind the service window: taken over from the next shot (source_time.py), so that both sides of the join show the same thing.

Written by a script; only what cleanroom_vessel.py needs."""
import math
import numpy as np

A, B = 826.0, 548.0
C = math.sqrt(A * A - B * B)
Z_IF = 2 * C                                # intermediate focus
R_RIM, R_HOLE = 330.0, 54.0

def ell_z(r):
    return C - A * np.sqrt(1 - (np.asarray(r, float) / B) ** 2)

Z_RIM = float(ell_z(R_RIM))

def cone(z):
    """Radius of the light cone from the bowl rim to the intermediate focus."""
    return R_RIM * (Z_IF - np.asarray(z, float)) / (Z_IF - Z_RIM)

HALO = [(.045, .34, (.62, .56, 1.0)), (.085, .17, (.55, .42, 1.0)), (.15, .075, (.60, .33, 1.0)), (.25, .030, (.74, .31, .95)), (.40, .0100, (.78, .26, .86)), (.60, .0030, (.62, .20, .90))]      # one smooth fall-off, no steps and no spokes
