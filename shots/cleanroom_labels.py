"""Shot 3 print: vehicle numbers, displays, warning labels, notices, tool screens. Drawn once into work/assets/cleanroom."""
import hashlib, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parent.parent / "work" / "assets" / "cleanroom"
SS = 2                                                      # supersampling while drawing
FD = "/System/Library/Fonts/"
FONT = dict(sans=(FD + "HelveticaNeue.ttc", 0), bold=(FD + "HelveticaNeue.ttc", 1), med=(FD + "HelveticaNeue.ttc", 10), cond=(FD + "Supplemental/DIN Condensed Bold.ttf", 0),
            din=(FD + "Supplemental/DIN Alternate Bold.ttf", 0), mono=(FD + "Menlo.ttc", 0), narrow=(FD + "Supplemental/Arial Narrow.ttf", 0), narrowb=(FD + "Supplemental/Arial Narrow Bold.ttf", 0))
_cache = {}


def font(k, px):
    key = (k, int(round(px)))
    if key not in _cache:
        p, i = FONT[k]; _cache[key] = ImageFont.truetype(p, key[1], index=i)
    return _cache[key]


class Pad:
    """Drawing surface in final pixels, supersampled."""

    def __init__(self, w, h, bg=(255, 255, 255, 255)):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * SS, h * SS), bg); self.d = ImageDraw.Draw(self.im)

    def rect(self, x0, y0, x1, y1, c, r=0, outline=None, width=1):
        b = [v * SS for v in (x0, y0, x1, y1)]; b[2] -= 1; b[3] -= 1
        if b[2] < b[0] or b[3] < b[1]:
            return
        if r:
            self.d.rounded_rectangle(b, r * SS, fill=c, outline=outline, width=int(width * SS))
        else:
            self.d.rectangle(b, fill=c, outline=outline, width=int(width * SS))

    def line(self, pts, c, w=1):
        self.d.line([(x * SS, y * SS) for x, y in pts], fill=c, width=max(1, int(w * SS)), joint="curve")

    def poly(self, pts, c):
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=c)

    def disc(self, x, y, r, c, outline=None, width=1):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=c, outline=outline, width=int(width * SS))

    def text(self, x, y, s, k, px, c=(0, 0, 0), a="la"):
        self.d.text((x * SS, y * SS), s, font=font(k, px * SS), fill=c, anchor=a)

    def fit(self, x0, x1, y, s, k, px, c=(0, 0, 0), a="m"):
        while px > 4 and self.d.textlength(s, font=font(k, px * SS)) > (x1 - x0) * SS:
            px *= 0.95
        self.text((x0 + x1) / 2 if a == "m" else x0, y, s, k, px, c, "mm" if a == "m" else "lm")

    def done(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


# ----------------------------------------------------------------------------------------- dot matrix letters
_F = {"A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E", "D": "1E11111111111E", "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E11101711110F", "H": "1111111F111111",
      "I": "0E04040404040E", "K": "11121418141211", "L": "1010101010101F", "M": "111B1515111111", "N": "11191513111111", "O": "0E11111111110E", "P": "1E11111E101010", "R": "1E11111E141211",
      "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E", "V": "11111111110A04", "W": "11111115151B11", "X": "11110A040A1111", "Y": "11110A04040404", "Z": "1F01020408101F",
      "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F", "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808",
      "8": "0E11110E11110E", "9": "0E11110F01020C", ":": "000C0C000C0C00", "-": "0000001F000000", ".": "00000000000C0C", " ": "00000000000000", ">": "08040201020408", "/": "00010204081000"}


def dots(p, x, y, s, step, c, off=None):
    for ch in s:
        g = _F.get(ch, _F[" "])
        for r in range(7):
            v = int(g[2 * r:2 * r + 2], 16)
            for k in range(5):
                on = v >> (4 - k) & 1
                if on or off:
                    p.disc(x + k * step, y + r * step, step * 0.40, c if on else off)
        x += 6 * step


# --------------------------------------------------------------------------------------------------- atlases
def vehicle_ids():
    """16 x 16 cells of 256 x 96: black number on clear."""
    im = Image.new("RGBA", (16 * 256, 16 * 96), (20, 20, 20, 0))
    r = np.random.default_rng(4)
    nums = r.permutation(np.arange(101, 988))[:256]
    for i, n in enumerate(nums):
        p = Pad(256, 96, (20, 20, 20, 0)); p.fit(8, 248, 50, f"V{n}", "din", 88, (18, 18, 20, 255))
        im.paste(p.done(), ((i % 16) * 256, (i // 16) * 96))
    return im


def displays():
    """4 x 8 cells of 192 x 128: the small two-colour display on each vehicle."""
    im = Image.new("RGBA", (4 * 192, 8 * 128))
    r = np.random.default_rng(5)
    up = ["CYCLE:OK", "RUN 5.0", "RUN 4.8", "MOVE", "AUTO", "LOAD", "CARRY", "ROUTE"]
    for i in range(32):
        p = Pad(192, 128, (6, 6, 8, 255))
        red, grn, yel = (255, 46, 30), (60, 255, 80), (255, 210, 40)
        a = up[i % 8]
        p.rect(8, 8, 184, 54, (52, 6, 6) if i % 3 else (6, 40, 10), 3)
        st = 3.5 if len(a) > 7 else 4.0
        dots(p, 16, 17, a, st, red if i % 3 else grn)
        dots(p, 16, 72, f"{'EFGHKL'[r.integers(6)]}{r.integers(1, 30):02d}-{r.integers(100, 999)}", 3.6, grn if i % 4 else yel)
        p.rect(8, 106, 8 + int(r.uniform(60, 176)), 112, (40, 160, 60))
        im.paste(p.done(), ((i % 4) * 192, (i // 4) * 128))
    return im


TOOL_KINDS = ["ETX", "CVD", "WET", "FUR", "CMP", "MET", "IMP", "TRK", "PVD", "ALD", "RTP", "INS"]


def tool_ids():
    """8 x 12 cells of 320 x 96: tool plates. Row = kind of tool."""
    im = Image.new("RGBA", (8 * 320, 12 * 96))
    r = np.random.default_rng(6)
    for i in range(96):
        k = i // 8
        dark = k in (1, 4, 7, 10)
        bg, fg = ((22, 40, 78, 255), (245, 246, 248)) if dark else ((246, 246, 243, 255), (16, 18, 22))
        p = Pad(320, 96, bg)
        p.rect(3, 3, 317, 93, None, 6, (150, 152, 156) if not dark else (200, 205, 215), 2)
        p.fit(14, 306, 42, f"{TOOL_KINDS[k]}-{r.integers(1, 9)}{r.integers(1, 40):02d}", "din", 62, fg)
        p.fit(14, 306, 80, f"BAY {'ABCDEFGHJK'[r.integers(10)]}{r.integers(1, 30):02d}   ASSET {r.integers(100000, 999999)}", "med", 14, fg)
        im.paste(p.done(), ((i % 8) * 320, (i // 8) * 96))
    return im


def barcode(p, x0, y0, x1, y1, seed, c=(0, 0, 0)):
    r = np.random.default_rng(seed); x = x0
    while x < x1 - 1:
        w = r.choice([1, 1, 1.5, 2.2, 3]); p.rect(x, y0, min(x + w, x1), y1, c); x += w + r.choice([1, 1.4, 2.2])


def tri(p, cx, cy, s, mark="!"):
    h = s * 0.866
    p.poly([(cx, cy - h * 0.62), (cx + s / 2, cy + h * 0.38), (cx - s / 2, cy + h * 0.38)], (0, 0, 0))
    k = 0.80; p.poly([(cx, cy - h * 0.62 + s * 0.09), (cx + s / 2 * k + 0.4, cy + h * 0.38 - s * 0.055), (cx - s / 2 * k - 0.4, cy + h * 0.38 - s * 0.055)], (250, 222, 20))
    if mark == "!":
        p.text(cx, cy + h * 0.10, "!", "bold", s * 0.52, (0, 0, 0), "mm")
    elif mark == "z":
        p.poly([(cx + s * .05, cy - h * .30), (cx - s * .10, cy + h * .06), (cx, cy + h * .04), (cx - s * .05, cy + h * .30), (cx + s * .11, cy - h * .04), (cx + s * .01, cy - h * .02)], (0, 0, 0))
    elif mark == "*":
        for a in range(0, 360, 30):
            q = math.radians(a); p.line([(cx, cy + h * .08), (cx + math.cos(q) * s * .19, cy + h * .08 + math.sin(q) * s * .19)], (0, 0, 0), s * .016)
        p.disc(cx, cy + h * .08, s * .06, (0, 0, 0))


def warn(w, h, head, hc, lines, mark="!"):
    p = Pad(w, h, (252, 252, 250, 255))
    hh = h * 0.27
    p.rect(0, 0, w, hh, hc); p.fit(w * .04, w * .96, hh * .54, head, "bold", hh * .74, (255, 255, 255) if hc != (250, 218, 16) else (0, 0, 0))
    tri(p, h * .42, h * .66, h * .56, mark)
    n = len(lines)
    for i, s in enumerate(lines):
        p.fit(h * .82, w * .97, hh + (h - hh) * (i + .7) / (n + .4), s, "narrowb" if i == 0 else "narrow", (h - hh) / (n + .8) * (1.0 if i == 0 else .86), (10, 10, 10), "l")
    p.rect(0, 0, w, h, None, 0, (40, 40, 40), 1.2)
    return p.done()


def notice(w, h, title, col, seed, table=True):
    r = np.random.default_rng(seed); p = Pad(w, h, (250, 250, 247, 255))
    p.rect(0, 0, w, h * .10, col); p.fit(w * .05, w * .95, h * .052, title, "bold", h * .062, (255, 255, 255))
    y = h * .14
    for _ in range(3):
        p.rect(w * .07, y, w * r.uniform(.55, .92), y + h * .011, (70, 70, 74)); y += h * .026
    if table:
        y0, y1, rows, cols = h * .24, h * .80, 9, 4
        for i in range(rows + 1):
            yy = y0 + (y1 - y0) * i / rows; p.line([(w * .07, yy), (w * .93, yy)], (90, 90, 92), 1)
            if i < rows:
                for c in range(cols):
                    x = w * .07 + w * .86 * c / cols + w * .015
                    p.rect(x, yy + h * .022, x + w * r.uniform(.05, .16), yy + h * .036, (40, 60, 150) if c and i and r.random() < .6 else (60, 60, 62))
        for c in range(cols + 1):
            xx = w * .07 + w * .86 * c / cols; p.line([(xx, y0), (xx, y1)], (90, 90, 92), 1)
    else:
        p.rect(w * .10, h * .25, w * .90, h * .60, (222, 228, 236)); p.line([(w * .15, h * .55), (w * .35, h * .42), (w * .5, h * .47), (w * .7, h * .32), (w * .86, h * .30)], (200, 40, 40), 3)
    y = h * .85
    for _ in range(3):
        p.rect(w * .07, y, w * r.uniform(.4, .9), y + h * .010, (90, 90, 94)); y += h * .026
    return p.done()


def plate(w, h, s, fg=(255, 255, 255), bg=(16, 17, 19, 255), k="din", sub=None, frac=.72, border=None):
    p = Pad(w, h, bg)
    if border:
        p.rect(2, 2, w - 2, h - 2, None, 4, border, 2)
    p.fit(w * .06, w * .94, h * (.52 if not sub else .40), s, k, h * frac * (1 if not sub else .74), fg)
    if sub:
        p.fit(w * .06, w * .94, h * .80, sub, "med", h * .19, fg)
    return p.done()


def route(w, h, s, sub, fg=(18, 20, 24), bg=(244, 244, 241, 255)):
    """Sign with an arrow to the left."""
    p = Pad(w, h, bg); p.rect(2, 2, w - 2, h - 2, None, 4, (90, 92, 96), 2)
    x, y, a = w * .055, h * .40, h * .20
    p.poly([(x, y), (x + a * 1.15, y - a), (x + a * 1.15, y - a * .36), (x + a * 2.5, y - a * .36), (x + a * 2.5, y + a * .36), (x + a * 1.15, y + a * .36), (x + a * 1.15, y + a)], fg)
    p.fit(w * .24, w * .94, h * .40, s, "din", h * .50, fg); p.fit(w * .06, w * .94, h * .80, sub, "med", h * .17, fg)
    return p.done()


def pipe(w, h, s, c, fg=(255, 255, 255)):
    p = Pad(w, h, (*c, 255)); p.fit(w * .04, w * .72, h * .53, s, "bold", h * .60, fg)
    x = w * .78; p.poly([(x, h * .36), (x + w * .10, h * .36), (x + w * .10, h * .16), (x + w * .19, h * .5), (x + w * .10, h * .84), (x + w * .10, h * .64), (x, h * .64)], fg)
    return p.done()


def foup_tag(seed):
    p = Pad(200, 90, (250, 250, 248, 255)); r = np.random.default_rng(seed)
    p.text(10, 8, f"FP-{r.integers(10000, 99999)}", "din", 30); barcode(p, 10, 46, 190, 82, seed); return p.done()


def leds_strip():
    p = Pad(640, 26, (232, 232, 228, 255))
    for i, s in enumerate(["PRESENT", "PLACED", "LOAD", "UNLOAD", "AUTO", "MANUAL", "RESERVED", "ALARM"]):
        p.fit(i * 80 + 6, i * 80 + 74, 14, s, "narrowb", 15, (30, 30, 32))
    return p.done()


def keyboard():
    p = Pad(420, 150, (28, 29, 31, 255))
    for r in range(5):
        for c in range(17):
            if r == 4 and 4 <= c <= 8:
                if c == 4:
                    p.rect(8 + c * 24, 8 + r * 27, 8 + 9 * 24 - 4, 30 + r * 27, (54, 56, 59), 3)
                continue
            p.rect(8 + c * 24, 8 + r * 27, 28 + c * 24, 30 + r * 27, (54, 56, 59), 3)
    return p.done()


def label_set():
    org, red, blu, grn, yel = (232, 110, 20), (168, 14, 20), (24, 72, 150), (16, 120, 70), (250, 218, 16)
    L = {
        "warn_pinch": warn(300, 130, "WARNING", org, ["PINCH POINT", "Moving parts inside.", "Keep hands clear."]),
        "warn_hoist": warn(300, 130, "CAUTION", yel, ["OVERHEAD HOIST", "Carrier may lower", "at any time."]),
        "warn_laser": warn(560, 245, "WARNING", org, ["LASER RADIATION", "Class 1 product when closed.", "Do not defeat interlock."], "*"),
        "danger_hv": warn(300, 130, "DANGER", red, ["HIGH VOLTAGE", "Lock out before service.", "480 V 3 ph"], "z"),
        "caut_hot": warn(260, 120, "CAUTION", yel, ["HOT SURFACE", "Allow to cool."]),
        "caut_mag": warn(280, 120, "CAUTION", yel, ["STRONG MAGNET", "No pacemakers."]),
        "caut_chem": warn(300, 130, "DANGER", red, ["CORROSIVE", "HF in use. Face shield", "and apron required."]),
        "note_pm": notice(300, 420, "PM SCHEDULE", blu, 1), "note_loto": notice(300, 420, "LOCKOUT CHECKLIST", red, 2), "note_own": notice(300, 420, "TOOL STATUS", grn, 3, False),
        "note_spc": notice(420, 300, "SPC CHART", blu, 4, False), "note_esc": notice(300, 420, "ESCALATION", (90, 60, 130), 5),
        "col_a": plate(260, 84, "C-07"), "col_b": plate(260, 84, "C-08"), "col_c": plate(260, 84, "C-09"), "col_d": plate(260, 84, "C-10"), "col_e": plate(260, 84, "C-11"), "col_f": plate(260, 84, "C-12"),
        "bay_1": plate(520, 180, "BAY E04", (20, 22, 26), (246, 246, 243, 255), sub="DIFFUSION / CLEAN", border=(60, 62, 66)),
        "bay_2": plate(520, 180, "BAY E05", (20, 22, 26), (246, 246, 243, 255), sub="DRY ETCH", border=(60, 62, 66)),
        "bay_3": plate(520, 180, "BAY L01", (20, 22, 26), (246, 246, 243, 255), sub="LITHOGRAPHY", border=(60, 62, 66)),
        "bay_4": plate(520, 180, "BAY L02", (20, 22, 26), (246, 246, 243, 255), sub="LITHOGRAPHY", border=(60, 62, 66)),
        "emo": plate(150, 60, "EMO", (0, 0, 0), (248, 226, 30, 255), "bold"),
        "scn_id": plate(840, 260, "SCN-07", (18, 20, 24), (244, 244, 241, 255), sub="13.5 nm EXPOSURE", border=(90, 92, 96)),
        "scn_src": route(420, 130, "EUV SOURCE", "SERVICE ACCESS - AUTHORIZED ONLY"),
        "zone": plate(1120, 300, "YELLOW LIGHT AREA", (18, 20, 24), (250, 218, 16, 255), "din", sub="LITHOGRAPHY   NO WHITE LIGHT BEYOND THIS POINT", border=(18, 20, 24)),
        "win_name": plate(1008, 180, "EUV SOURCE", (238, 239, 242), (31, 39, 72, 255), "din", frac=.86), "win_sub": plate(896, 96, "SERVICE WINDOW  S-07", (214, 218, 228), (31, 39, 72, 255), "med", frac=.80),
        "win_note": plate(896, 154, "KEEP COVER CLOSED", (20, 22, 26), (244, 244, 241, 255), "bold", sub="Exposure light on. Do not remove screws.", border=(90, 92, 96)),
        "win_od": plate(896, 70, "LASER SAFETY GLASS   10.6 um   OD 7+", (16, 18, 22), (240, 240, 236, 255), "med", frac=.70),
        "crane": plate(520, 150, "3.2 t", (18, 20, 24), (244, 244, 241, 255), "din", frac=.86, border=(150, 152, 156)),
        "scn_a": plate(120, 60, "A3", (30, 32, 36), (236, 236, 232, 255), "med"), "scn_b": plate(120, 60, "A4", (30, 32, 36), (236, 236, 232, 255), "med"), "scn_c": plate(120, 60, "A5", (30, 32, 36), (236, 236, 232, 255), "med"),
        "trk_id": plate(840, 260, "TRK-07", (245, 246, 248), (22, 40, 78, 255), sub="COAT / DEVELOP", border=(200, 205, 215)),
        "pipe_n2": pipe(260, 60, "N2", (120, 120, 124)), "pipe_ex": pipe(360, 60, "HEAT EXHAUST", grn), "pipe_ac": pipe(360, 60, "ACID EXHAUST", (235, 150, 20), (0, 0, 0)), "pipe_pcw": pipe(300, 60, "PCW SUPPLY", (20, 90, 160)),
        "led_text": leds_strip(), "keys": keyboard(), "esd": plate(180, 60, "ESD PROTECTED", (0, 0, 0), (250, 200, 10, 255), "narrowb"),
        "fire": plate(120, 120, "FE", (255, 255, 255), (200, 24, 30, 255), "bold"),
        "stk": plate(420, 130, "STK-02", (18, 20, 24), (244, 244, 241, 255), sub="CARRIER STOCKER", border=(90, 92, 96)),
    }
    for i in range(1, 7):
        L[f"lp_{i}"] = plate(80, 80, str(i), (24, 26, 30), (236, 236, 232, 255), "med")
    for i in range(8):
        L[f"foup_{i}"] = foup_tag(40 + i)
    for i in range(4):
        p = Pad(180, 70, (250, 250, 248, 255)); barcode(p, 8, 8, 172, 46, 70 + i); p.text(90, 58, f"{np.random.default_rng(i).integers(10**7, 10**8)}", "mono", 13, (0, 0, 0), "mm"); L[f"code_{i}"] = p.done()
    return L


def pack(L, W=2048):
    """Shelf packing -> image, {name: (u0, v0, u1, v1, aspect)} with v up."""
    order = sorted(L, key=lambda k: -L[k].height)
    x = y = sh = 0; pos = {}
    for k in order:
        w, h = L[k].size
        if x + w + 4 > W:
            x = 0; y += sh + 4; sh = 0
        pos[k] = (x + 2, y + 2); x += w + 4; sh = max(sh, h)
    H = y + sh + 4
    im = Image.new("RGBA", (W, H), (240, 240, 238, 255)); uv = {}
    for k, (a, b) in pos.items():
        im.paste(L[k], (a, b)); w, h = L[k].size
        uv[k] = ((a + .5) / W, 1 - (b + h - .5) / H, (a + w - .5) / W, 1 - (b + .5) / H, w / h)
    return im, uv


# ------------------------------------------------------------------------------------------------- tool screens
SW, SH = 640, 480
CY, BG, PN, GR, TX = (60, 210, 235), (10, 26, 44), (20, 46, 72), (60, 220, 120), (225, 238, 245)


def _bar(p, title, right, bg=(16, 60, 100)):
    p.rect(0, 0, SW, 34, bg); p.text(12, 17, title, "bold", 18, TX, "lm"); p.text(SW - 12, 17, right, "mono", 14, TX, "rm")
    p.rect(0, SH - 30, SW, SH, (14, 40, 66))
    for i, s in enumerate(["OVERVIEW", "RECIPE", "TRENDS", "ALARMS", "SERVICE"]):
        p.rect(8 + i * 126, SH - 26, 126 + i * 126, SH - 4, (30, 78, 120) if i else (40, 140, 190), 3); p.text(67 + i * 126, SH - 15, s, "med", 12, TX, "mm")


def scr_cluster(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (*BG, 255)); _bar(p, "CLUSTER OVERVIEW", "14:32:07")
    cx, cy = 250, 235
    p.poly([(cx + 82 * math.cos(math.radians(a)), cy + 82 * math.sin(math.radians(a))) for a in range(30, 390, 60)], PN)
    for i, a in enumerate((-150, -90, -30, 30, 150)):
        x, y = cx + 142 * math.cos(math.radians(a)), cy + 128 * math.sin(math.radians(a))
        c = [GR, CY, (240, 190, 40), GR, CY][i]; p.rect(x - 46, y - 38, x + 46, y + 38, PN, 6, c, 2.5); p.disc(x, y + 4, 22, (150, 190, 215) if i != 2 else (40, 70, 96)); p.text(x, y - 27, f"PM{i + 1}", "bold", 13, TX, "mm")
    p.line([(cx, cy), (cx + 60, cy - 38)], (220, 226, 232), 7); p.disc(cx, cy, 13, (220, 226, 232))
    for i in range(3):
        p.rect(150 + i * 70, 392, 208 + i * 70, 436, PN, 4, GR if i < 2 else (120, 130, 140), 2); p.text(179 + i * 70, 414, f"LP{i + 1}", "bold", 14, TX, "mm")
    for i in range(9):
        y = 58 + i * 40; p.rect(452, y, 628, y + 34, PN, 3); p.text(460, y + 17, ["Pressure", "RF source", "RF bias", "He flow", "ESC temp", "Ar", "CF4", "O2", "Endpoint"][i], "sans", 13, (170, 196, 214), "lm")
        p.text(620, y + 17, f"{r.uniform(1, 90):.1f}", "mono", 15, GR if i != 3 else (250, 200, 60), "rm")
    return p.done()


def scr_trend(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (*BG, 255)); _bar(p, "PROCESS TRENDS", "LOT K7281.04")
    for k in range(3):
        y0 = 48 + k * 132; p.rect(14, y0, SW - 14, y0 + 122, (6, 16, 28), 3, (40, 80, 110), 1)
        for g in range(1, 6):
            p.line([(14 + g * 102, y0), (14 + g * 102, y0 + 122)], (24, 48, 68), 1); p.line([(14, y0 + g * 20), (SW - 14, y0 + g * 20)], (18, 38, 56), 1)
        for c, col in zip(range(2), [(GR), (CY), (250, 190, 60)][k % 2:]):
            v = np.cumsum(r.normal(0, 1, 120)); v = (v - v.min()) / (np.ptp(v) + 1e-6); s = np.clip((np.arange(120) - 14) / 10, 0, 1) * np.clip((104 - np.arange(120)) / 6, 0, 1)
            q = y0 + 108 - (s * (52 + c * 24) + v * 12); p.line(list(zip(np.linspace(18, SW - 18, 120), q)), col, 2)
        p.text(22, y0 + 12, ["Chamber pressure [mTorr]", "Forward power [W]", "Wafer temperature [C]"][k], "med", 12, TX, "lm")
    return p.done()


def scr_map(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (232, 238, 243, 255)); _bar(p, "WAFER MAP", "SLOT 12 / 25", (24, 84, 130))
    cx, cy, R = 230, 240, 186; p.disc(cx, cy, R + 5, (120, 132, 142)); p.disc(cx, cy, R, (205, 214, 221))
    a, b = r.uniform(-1, 1, 2)
    for i in range(-9, 10):
        for j in range(-11, 12):
            x, y = cx + i * 21, cy + j * 17
            if max(math.hypot(x - cx + sx * 10, y - cy + sy * 8) for sx in (-1, 1) for sy in (-1, 1)) < R - 5:
                q = .5 + .35 * math.sin((x * a + y * b) / 60) + r.normal(0, .10) - .35 * (math.hypot(x - cx, y - cy) / R) ** 4
                q = min(max(q, 0), 1); c = (int(40 + 200 * max(0, 1 - 2 * q)), int(90 + 130 * (1 - abs(2 * q - 1))), int(60 + 180 * max(0, 2 * q - 1))); p.rect(x - 9.5, y - 7.5, x + 9.5, y + 7.5, c)
    for i, s in enumerate(["Mean 41.82 nm", "3 sigma 0.61", "Range 1.14", "Sites 441", "Edge 3 mm"]):
        p.text(448, 78 + i * 28, s, "sans", 17, (30, 40, 50), "lm")
    p.rect(448, 240, 622, 428, (250, 251, 252), 3, (150, 160, 170), 1); h = np.histogram(r.normal(0, 1, 900), 16)[0]
    for i, v in enumerate(h):
        p.rect(456 + i * 10, 420 - v * 1.0, 464 + i * 10, 420, (36, 110, 180))
    return p.done()


def scr_sem(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (18, 20, 22, 255)); _bar(p, "CD-SEM", "x150k  500 V", (44, 50, 56))
    x = np.arange(440)[None]; y = np.arange(396)[:, None]
    edge = np.cumsum(r.normal(0, .5, (396, 20)), 0); edge -= np.linspace(0, 1, 396)[:, None] * edge[-1]
    im = np.full((396, 440), 70.0)
    for k in range(20):
        c = 10 + k * 23 + edge[:, k:k + 1]; im += 120 * np.exp(-((x - c) / 2.2) ** 2) + (36 if k % 2 else 0) * ((x > c) & (x < c + 23))
    im = np.clip(im + r.normal(0, 14, im.shape), 0, 255).astype(np.uint8)
    p.im.paste(Image.fromarray(im).resize((440 * SS, 396 * SS)).convert("RGBA"), (10 * SS, 44 * SS))
    p.rect(330, 408, 436, 412, (255, 255, 255)); p.text(383, 398, "50 nm", "bold", 14, (255, 255, 255), "mm")
    for i, s in enumerate(["CD  13.92", "LER  1.41", "LWR  1.88", "PITCH 28.0", "SITE 07/21"]):
        p.rect(462, 50 + i * 44, 630, 88 + i * 44, (40, 46, 52), 3); p.text(472, 69 + i * 44, s, "mono", 16, (130, 240, 170), "lm")
    p.rect(462, 280, 630, 440, (8, 10, 12), 3, (80, 90, 98), 1); v = 360 - 50 * np.abs(np.sin(np.arange(160) / 13)) ** 6 * 1.2; p.line(list(zip(466 + np.arange(160), v)), (250, 210, 60), 2)
    return p.done()


def scr_track(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (*BG, 255)); _bar(p, "TRACK / SCANNER LINK", "WPH 187")
    names = ["ADH", "BCT", "COT", "PAB", "CHL", "IF", "PEB", "DEV", "PDB", "BUF"]
    for i in range(50):
        x, y = 14 + (i % 10) * 61.4, 46 + (i // 10) * 62; q = r.random(); c = (24, 110, 80) if q < .62 else ((26, 90, 140) if q < .9 else (150, 110, 20))
        p.rect(x, y, x + 57, y + 56, c, 4, (90, 150, 180), 1); p.text(x + 28, y + 14, names[(i // 10 * 3 + i) % 10], "bold", 12, TX, "mm"); p.text(x + 28, y + 38, f"{r.integers(1, 26):02d}" if q < .9 else "--", "mono", 18, TX, "mm")
    p.rect(14, 362, 626, 442, (6, 16, 28), 4, (40, 80, 110), 1); p.text(24, 378, "Dose 33.4 mJ/cm2    Focus -12 nm    Overlay 1.3 / 1.1 nm", "mono", 14, GR, "lm")
    p.rect(24, 400, 616, 412, (24, 48, 68), 5); p.rect(24, 400, 24 + 592 * .63, 412, CY, 5); p.text(24, 428, "LOT K7281   13 / 25 WAFERS", "med", 14, TX, "lm")
    return p.done()


def scr_table(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (238, 242, 245, 255)); _bar(p, "RECIPE EDITOR", "R-4471 v12", (24, 84, 130))
    cols = ["Step", "Time", "Press", "Temp", "Power", "Gas A", "Gas B"]
    for c, s in enumerate(cols):
        p.rect(12 + c * 88, 46, 98 + c * 88, 72, (60, 96, 130)); p.text(55 + c * 88, 59, s, "bold", 13, TX, "mm")
    for i in range(12):
        y = 76 + i * 30; hot = i == 5
        for c in range(7):
            p.rect(12 + c * 88, y, 98 + c * 88, y + 27, (255, 236, 150) if hot else ((255, 255, 255) if i % 2 else (246, 249, 251))); p.text(55 + c * 88, y + 14, str(i + 1) if c == 0 else f"{r.uniform(1, 900):.0f}", "mono", 14, (30, 40, 50), "mm")
    return p.done()


def scr_status(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (*BG, 255)); _bar(p, "LOAD PORT STATUS", "AUTO  ONLINE")
    for i in range(4):
        x = 16 + i * 155; p.rect(x, 50, x + 145, 290, PN, 6, GR if i != 2 else (120, 130, 140), 2); p.text(x + 72, 70, f"LP {i + 1}", "bold", 17, TX, "mm")
        for k in range(25):
            on = i != 2 and r.random() < .96; p.rect(x + 28, 92 + k * 7.4, x + 117, 96 + k * 7.4, CY if on else (34, 58, 80))
    for i, (s, c) in enumerate((("RUNNING", (20, 130, 70)), ("NEXT LOT 00:14:20", (24, 84, 130)), ("NO ALARMS", (20, 60, 84)))):
        p.rect(16 + i * 205, 306, 212 + i * 205, 360, c, 6); p.fit(24 + i * 205, 204 + i * 205, 333, s, "bold", 19, TX)
    p.line(list(zip(np.linspace(20, 620, 90), 405 + np.cumsum(r.normal(0, 2, 90)) * .6)), GR, 2)
    return p.done()


def scr_gas(seed):
    r = np.random.default_rng(seed); p = Pad(SW, SH, (222, 228, 232, 255)); _bar(p, "GAS PANEL", "INTERLOCK OK", (70, 76, 84))
    for i in range(7):
        y = 66 + i * 52; c = [(30, 140, 70), (30, 100, 180), (200, 120, 20)][i % 3]; p.line([(20, y), (560, y)], c, 4)
        for k, x in enumerate((90, 190, 330, 450)):
            p.poly([(x - 14, y - 11), (x + 14, y + 11), (x + 14, y - 11), (x - 14, y + 11)], c if (i + k) % 4 else (150, 156, 160))
        p.rect(236, y - 14, 292, y + 14, (255, 255, 255), 3, (90, 96, 100), 1); p.text(264, y, f"{r.uniform(0, 500):.0f}", "mono", 14, (20, 30, 40), "mm"); p.text(24, y - 14, ["N2", "Ar", "O2", "NF3", "SiH4", "NH3", "He"][i], "bold", 13, (30, 40, 50), "lm")
    p.line([(560, 66), (560, 378)], (60, 66, 70), 6); p.rect(540, 390, 620, 440, (255, 255, 255), 5, (60, 66, 70), 2); p.text(580, 415, "PM", "bold", 18, (30, 40, 50), "mm")
    return p.done()


def screens():
    f = [scr_cluster, scr_trend, scr_map, scr_sem, scr_track, scr_table, scr_status, scr_gas]
    im = Image.new("RGBA", (4 * SW, 3 * SH))
    for i in range(12):
        im.paste(f[i % 8](i + 1), ((i % 4) * SW, (i // 4) * SH))
    return im


def make():
    """Draw everything that is missing. -> dict(paths, uv)"""
    ASSETS.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:10]
    names = ["ids", "disp", "toolid", "labels", "screens"]
    paths = {n: ASSETS / f"{n}_{key}.png" for n in names}; meta = ASSETS / f"labels_{key}.json"
    if not (meta.exists() and all(p.exists() for p in paths.values())):
        for n in names:
            for old in ASSETS.glob(f"{n}_*.png"):
                old.unlink()
        for old in ASSETS.glob("labels_*.json"):
            old.unlink()
        vehicle_ids().save(paths["ids"]); displays().save(paths["disp"]); tool_ids().save(paths["toolid"]); screens().save(paths["screens"])
        im, uv = pack(label_set()); im.save(paths["labels"]); meta.write_text(json.dumps(uv))
    return paths, json.loads(meta.read_text())


if __name__ == "__main__":
    print(make()[0])
