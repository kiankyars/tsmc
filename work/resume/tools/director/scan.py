"""Checks finished frames: python scan.py ROOT [SHOT ...] -> broken pixels, black or repeated frames, sudden steps in brightness"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fab.look import read_exr
root = Path(sys.argv[1]); shots = sys.argv[2:] or sorted(p.name for p in (root / 'work/stable').iterdir() if p.is_dir())
def one(p):
    a = read_exr(p)['rgb']; bad = int((~np.isfinite(a)).any(-1).sum()); a = np.nan_to_num(a, nan=0, posinf=0, neginf=0)
    return int(p.stem), bad, float(a.mean()), a[::8, ::8].astype(np.float32), int((a < -1e-3).any(-1).sum()), float(a.max())
for s in shots:
    fs = sorted((root / 'work/stable' / s).glob('[-0-9]*.exr'), key=lambda p: int(p.stem))
    with ThreadPoolExecutor(6) as ex: r = list(ex.map(one, fs))
    n = [x[0] for x in r]; gaps = [f for f in range(n[0], n[-1] + 1) if f not in set(n)] if n else []
    bad = [(x[0], x[1]) for x in r if x[1]]; neg = [(x[0], x[4]) for x in r if x[4]]
    same = [b[0] for a, b in zip(r, r[1:]) if np.abs(a[3] - b[3]).max() < 1e-6 and b[2] > 1e-4]
    print(f"{s:11s} {len(n)} frames {n[0] if n else ''}..{n[-1] if n else ''} missing {gaps[:8]} broken {bad} negative {neg[:6]} repeated {same}")
