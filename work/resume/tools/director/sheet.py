"""sheet.py FILM OUT.png FIRST LAST STEP COLUMNS WIDTH : a sheet of film frames (counted from 1), each with its number"""
import sys, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont
film, out = sys.argv[1:3]; a, b, st, cols, w = map(int, sys.argv[3:8])
q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", film], capture_output=True, text=True).stdout.strip().split(",")
h = int(round(w * int(q[1]) / int(q[0]) / 2)) * 2
r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0, a - 1) / 24:.5f}", "-i", film, "-vf", f"select='not(mod(n,{st}))',scale={w}:{h}:flags=area", "-fps_mode", "passthrough", "-frames:v", str((b - a) // st + 1), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
f = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3); n = len(f); rows = -(-n // cols); im = Image.new("RGB", (cols * (w + 4), rows * (h + 4))); d = ImageDraw.Draw(im); ft = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", max(10, w // 22))
for i in range(n):
    y, x = divmod(i, cols); x *= w + 4; y *= h + 4; im.paste(Image.fromarray(f[i]), (x, y)); d.text((x + 5, y + 3), str(a + i * st), fill="white", stroke_width=2, stroke_fill="black", font=ft)
im.save(out); print(out, im.size, "film frames", a, "to", a + (n - 1) * st)
