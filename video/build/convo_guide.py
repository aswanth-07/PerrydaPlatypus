"""How to film the one-take conversation: setup, the script beat by beat (with the signer's signs shown from the
app's real-signer data), and take tips. ~42 s at 1080p.

Usage: convo_guide.py <out.mp4> [--preview t1,t2,...]
"""
import math
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = sys.argv[1]
W, H, FPS = 1920, 1080, 30
TOTAL = 42.0
BLACK = (0, 0, 0)
CREAM = (255, 246, 236)
AMBER = (255, 178, 64)
ORANGE = (255, 128, 56)
TEAL = (110, 220, 230)
MUTED = (170, 160, 150)
DIM = (90, 84, 78)
BODY = (58, 60, 72)
BODY_L = (84, 86, 100)
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
REPO = _os.path.dirname(_os.path.dirname(HERE))
FONT = _os.path.join(REPO, "android/app/src/main/res/font/manrope_variable.ttf")
DEMOS = _os.path.join(REPO, "android/models/demos.bin")
_F = {}


def fz(size, weight="Bold"):
    k = (size, weight)
    if k not in _F:
        f = ImageFont.truetype(FONT, size)
        try:
            f.set_variation_by_name(weight)
        except Exception:
            pass
        _F[k] = f
    return _F[k]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def kfade(t, t0, t1, fin=0.4, fout=0.3):
    return out3((t - t0) / fin) * (1 - ease((t - (t1 - fout)) / fout))


def text(d, xy, s, size, color=CREAM, weight="Bold", anchor="la", k=1.0):
    d.text(xy, s, font=fz(size, weight), fill=tuple(int(v * k) for v in color), anchor=anchor)


def ftext(img, xy, s, size, t, t0, t1, color=CREAM, weight="Bold", anchor="la"):
    k = kfade(t, t0, t1)
    if k > 0:
        text(ImageDraw.Draw(img), (xy[0], xy[1] + (1 - k) * 14), s, size, color, weight, anchor, k)


# ---------------------------------------------------------------- real signers' keypoints (the app's demos.bin)

def load_demos(path):
    b = open(path, "rb").read()
    n, T, P = struct.unpack("<HBB", b[4:8])
    o, out = 8, {}
    for _ in range(n):
        L = b[o]; o += 1
        name = b[o:o + L].decode(); o += L
        ms = struct.unpack("<H", b[o:o + 2])[0]; o += 2
        a = np.frombuffer(b[o:o + T * P * 2], np.uint8).reshape(T, P, 2).astype(np.float32); o += T * P * 2
        a[a == 255] = np.nan
        a = a / 254.0
        for _ in range(2):   # smooth in time
            pr = np.concatenate([a[:1], a[:-1]]); nx = np.concatenate([a[1:], a[-1:]])
            sm = 0.25 * pr + 0.5 * a + 0.25 * nx
            a = np.where(np.isfinite(sm), sm, a)
        out[name] = (a, ms / 1000.0)
    return out


D = load_demos(DEMOS)
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def pose(word, u):
    a, _ = D[word]
    f = min(max(u, 0), 1) * (len(a) - 1)
    i = int(f); j = min(i + 1, len(a) - 1); w = f - i
    return a[i] * (1 - w) + a[j] * w


def signer(img, pts, cx, cy, scale, alpha=1.0):
    """Filled body, arms and head, with the hands drawn joint by joint so the handshape reads."""
    S = 2
    pad = scale * 0.55
    x0, y0 = int(cx - pad), int(cy - pad * 0.62)
    w, h = int(pad * 2), int(pad * 1.5)
    L = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    a = int(255 * alpha)

    def P(k):
        x, y = pts[k]
        if np.isnan(x):
            return None
        return ((cx + (x - 0.5) * scale - x0) * S, (cy + (y - 0.45) * scale - y0) * S)

    sh_l, sh_r, hip_l, hip_r = P(1), P(2), P(7), P(8)
    if sh_l and sh_r:
        hl = hip_l or (sh_l[0] - 8 * S, sh_l[1] + scale * 0.36 * S)
        hr = hip_r or (sh_r[0] + 8 * S, sh_r[1] + scale * 0.36 * S)
        d.rounded_rectangle([min(sh_r[0], hr[0]) - 10 * S, min(sh_l[1], sh_r[1]) - 6 * S,
                             max(sh_l[0], hl[0]) + 10 * S, max(hl[1], hr[1]) + 40 * S], int(26 * S), fill=BODY + (a,))
    nose = P(0)
    if nose and sh_l and sh_r:
        r = scale * 0.06 * S
        mid = ((sh_l[0] + sh_r[0]) / 2, (sh_l[1] + sh_r[1]) / 2)
        d.line([mid, (nose[0], nose[1] + r * 0.6)], fill=BODY_L + (a,), width=int(scale * 0.05 * S))
        d.ellipse([nose[0] - r, nose[1] - r * 1.25, nose[0] + r, nose[1] + r * 1.0], fill=BODY_L + (a,))
    for s_, e_, w_ in ((1, 3, 1), (3, 5, 1), (2, 4, 1), (4, 6, 1)):
        p, q = P(s_), P(e_)
        if p and q:
            d.line([p, q], fill=BODY_L + (a,), width=int(scale * 0.045 * S))
            r = scale * 0.0225 * S
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=BODY_L + (a,))
    hands = Image.new("RGBA", L.size, (0, 0, 0, 0))
    hd = ImageDraw.Draw(hands)
    for base, col in ((9, TEAL), (30, AMBER)):
        for e in HAND_EDGES:
            p, q = P(base + e[0]), P(base + e[1])
            if p and q:
                hd.line([p, q], fill=col + (a,), width=int(scale * 0.009 * S) + 2)
        for k in range(21):
            p = P(base + k)
            if p:
                r = scale * (0.0075 if k in (4, 8, 12, 16, 20) else 0.006) * S
                hd.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 250, 240, a))
    g = hands.filter(ImageFilter.GaussianBlur(scale * 0.012 * S))
    L.alpha_composite(g)
    L.alpha_composite(hands)
    small = L.resize((w, h), Image.LANCZOS)
    img.paste(small, (x0, y0), small)


# ---------------------------------------------------------------- setup diagram (top-down)

def setup(img, t):
    d = ImageDraw.Draw(img)
    text(d, (120, 110), "THE SETUP", 26, AMBER)
    cx, cy = 560, 560
    k = out3((t - 3.2) / 0.6)
    # table
    d.rounded_rectangle([cx - 260, cy - 150, cx + 260, cy + 150], 40, fill=tuple(int(v * k) for v in (46, 38, 32)), outline=tuple(int(v * k) for v in (110, 88, 70)), width=3)
    # people
    for (px, label, col, t0) in ((cx - 380, "SIGNER", AMBER, 3.5), (cx + 380, "LISTENER", TEAL, 3.7)):
        kk = out3((t - t0) / 0.5)
        if kk > 0:
            d.ellipse([px - 70, cy - 70, px + 70, cy + 70], fill=tuple(int(v * kk) for v in BODY_L))
            d.ellipse([px - 34, cy - 34, px + 34, cy + 34], fill=tuple(int(v * kk) for v in (110, 112, 128)))
            text(d, (px, cy + 110), label, 26, col, anchor="mm", k=kk)
    # app phone on a stand: camera faces the signer, screen faces the listener
    kk = out3((t - 4.2) / 0.5)
    if kk > 0:
        d.rounded_rectangle([cx - 20, cy - 60, cx + 20, cy + 60], 10, fill=tuple(int(v * kk) for v in (30, 120, 170)), outline=tuple(int(v * kk) for v in CREAM), width=3)
        for i in range(4):   # camera "sees" the signer
            a = int(140 * kk * (1 - i / 4))
            d.line([(cx - 24 - i * 50, cy), (cx - 74 - i * 50, cy)], fill=(a, int(a * 0.7), int(a * 0.25)), width=6)
        text(d, (cx, cy - 100), "APP PHONE on a stand", 24, CREAM, anchor="mm", k=kk)
        text(d, (cx, cy - 72), "camera → signer · screen → listener", 20, MUTED, "Regular", anchor="mm", k=kk)
    # tripod phone at the side
    kk = out3((t - 4.8) / 0.5)
    if kk > 0:
        tx, ty = cx, cy + 300
        d.rounded_rectangle([tx - 60, ty - 22, tx + 60, ty + 22], 10, fill=tuple(int(v * kk) for v in (70, 70, 80)), outline=tuple(int(v * kk) for v in CREAM), width=3)
        d.polygon([(tx - 50, ty - 24), (cx - 420, cy - 40), (cx + 420, cy - 40), (tx + 50, ty - 24)], fill=None, outline=tuple(int(v * kk * 0.5) for v in AMBER))
        text(d, (tx, ty + 56), "WIDE CAMERA on a tripod · landscape", 24, CREAM, anchor="mm", k=kk)
    steps = [("App phone: airplane mode ON, Speak ON", 5.4), ("Offline speech pack downloaded first", 5.8),
             ("Screen-record the app phone, internal sound ON", 6.3), ("Start the tripod camera (4K or 1080p, 30 fps)", 6.8),
             ("Clap once where both can see and hear", 7.3), ("Then start the conversation", 7.8)]
    for i, (s, t0) in enumerate(steps):
        k2 = kfade(t, t0, 11.0)
        if k2 > 0:
            y = 300 + i * 78
            d.ellipse([1180, y - 14, 1208, y + 14], outline=tuple(int(v * k2) for v in AMBER), width=3)
            text(d, (1194, y), str(i + 1), 18, AMBER, anchor="mm", k=k2)
            text(d, (1232, y), s, 30, CREAM, "Regular", anchor="lm", k=k2)


# ---------------------------------------------------------------- the script

BEATS = [  # start, end, who, the line, signs to show (signer) or the phone's signed reply (listener), what the phone does
    (11.0, 15.0, "SIGNER", "signs HOW · YOU", ["HOW", "YOU"], "says: \"how… you\""),
    (15.0, 19.5, "LISTENER", "taps Reply, says \"I'm fine! How are you?\"", ["FINE", "HOW", "YOU"], "signs back: FINE · HOW · YOU"),
    (19.5, 25.0, "SIGNER", "signs GOOD · WANT · COFFEE", ["GOOD", "WANT", "COFFEE"], "says: \"good… want… coffee\""),
    (25.0, 29.0, "LISTENER", "taps Reply, says \"Yes! Let's go.\"", ["YES", "GO"], "signs back: YES · GO"),
    (29.0, 31.0, "BOTH", "high five, a real reaction · hold 2 s", [], ""),
]


def script(img, t):
    d = ImageDraw.Draw(img)
    text(d, (120, 110), "THE SCRIPT · ONE TAKE, ABOUT 25 s", 26, AMBER)
    # left: the running list of beats
    for i, (a, b, who, line, signs, phone) in enumerate(BEATS):
        y = 220 + i * 120
        on = a <= t < b
        done = t >= b
        k = out3((t - 11.0 - i * 0.12) / 0.5)
        col = AMBER if who == "SIGNER" else (TEAL if who == "LISTENER" else CREAM)
        bright = 1.0 if on else (0.55 if done else 0.35)
        if on:
            d.rounded_rectangle([96, y - 46, 1000, y + 64], 20, fill=(28, 22, 18), outline=(110, 80, 50), width=2)
        text(d, (130, y - 20), f"{i + 1}  {who}", 22, col, anchor="lm", k=k * bright)
        text(d, (130, y + 16), line, 30, CREAM, "Regular" if not on else "Bold", anchor="lm", k=k * bright)
        if phone:
            text(d, (130, y + 44), "phone " + phone, 20, MUTED, "Regular", anchor="lm", k=k * bright * 0.9)
    # right: the current beat, shown
    for a, b, who, line, signs, phone in BEATS:
        if not (a <= t < b):
            continue
        cx, cy = 1460, 470
        k = kfade(t, a, b, 0.3, 0.25)
        if who == "SIGNER" or (who == "LISTENER" and t >= a + 1.6):
            n = len(signs)
            span = (b - a - (0.2 if who == "SIGNER" else 1.8)) / max(n, 1)
            t_rel = t - (a + (0.2 if who == "SIGNER" else 1.8))
            i = min(int(max(t_rel, 0) // span), n - 1)
            u = (t_rel - i * span) / span
            word = signs[i]
            box = Image.new("RGB", (620, 620), (16, 14, 12))
            signer(box, pose(word, 0.05 + 0.9 * ease(min(max(u * 1.15, 0), 1))), 310, 230, 1150)
            m = Image.new("L", box.size, 0)
            ImageDraw.Draw(m).rounded_rectangle([0, 0, 619, 619], 36, fill=int(255 * k))
            img.paste(box, (cx - 310, cy - 330), m)
            label = "THE SIGNER SIGNS" if who == "SIGNER" else "THE PHONE SIGNS BACK"
            text(d, (cx, cy - 365), label, 22, AMBER if who == "SIGNER" else TEAL, anchor="mm", k=k)
            xs = cx - (len(signs) - 1) * 90
            for j, s_ in enumerate(signs):
                on = j == i
                tw = d.textlength(s_.lower(), font=fz(28))
                x = xs + j * 180
                d.rounded_rectangle([x - tw / 2 - 18, cy + 312, x + tw / 2 + 18, cy + 362], 25,
                                    fill=(AMBER if (on and who == "SIGNER") else TEAL if on else (40, 36, 32)))
                text(d, (x, cy + 337), s_.lower(), 28, (20, 14, 10) if on else CREAM, anchor="mm", k=max(k, 0.01))
        elif who == "LISTENER":
            said = line.split("says ")[1]
            text(d, (cx, cy - 40), "THE LISTENER SAYS", 22, TEAL, anchor="mm", k=k)
            d.rounded_rectangle([cx - 330, cy, cx + 330, cy + 120], 40, fill=tuple(int(v * k) for v in (20, 60, 70)))
            text(d, (cx, cy + 60), said, 40, CREAM, anchor="mm", k=k)
        else:
            text(d, (cx, cy), "Real reaction.", 56, CREAM, anchor="mm", k=k)
            text(d, (cx, cy + 70), "Hold 2 seconds, then stop.", 32, MUTED, "Regular", anchor="mm", k=k)


def tips(img, t):
    d = ImageDraw.Draw(img)
    text(d, (120, 110), "TAKE TIPS", 26, AMBER)
    rows = [("Practise HOW, YOU, GOOD, WANT, COFFEE in Learn → Practise any sign", 31.2),
            ("One sign at a time, clearly, keep your hands up between signs", 31.7),
            ("Listener: speak clearly toward the phone", 32.2),
            ("Never touch the tripod during a take", 32.7),
            ("At least 6 full takes; we keep the one where every caption is right on its own", 33.2),
            ("Send the original files (not WhatsApp copies)", 33.7)]
    for i, (s, t0) in enumerate(rows):
        k = kfade(t, t0, 39.0)
        if k > 0:
            y = 260 + i * 100
            d.ellipse([140, y - 12, 164, y + 12], fill=tuple(int(v * k) for v in AMBER))
            text(d, (196, y + (1 - k) * 10), s, 36, CREAM, "Regular", anchor="lm", k=k)


def scene(t):
    img = Image.new("RGB", (W, H), BLACK)
    if t < 3.0:
        ftext(img, (W / 2, 420), "Filming the conversation", 44, t, 0.2, 3.0, MUTED, "Regular", "mm")
        ftext(img, (W / 2, 510), "\"How are you?\"", 92, t, 0.45, 3.0, AMBER, "Bold", "mm")
        ftext(img, (W / 2, 610), "one continuous take · about 25 seconds · no cuts", 30, t, 0.8, 3.0, CREAM, "Regular", "mm")
        return img
    if t < 11.0:
        setup(img, t)
        return img
    if t < 31.0:
        script(img, t)
        return img
    if t < 39.0:
        tips(img, t)
        return img
    ftext(img, (W / 2, 460), "Send me the wide video + the app phone's screen recording.", 44, t, 39.1, 42.0, CREAM, "Bold", "mm")
    ftext(img, (W / 2, 540), "I cut the best take in, as one shot.", 34, t, 39.4, 42.0, AMBER, "Regular", "mm")
    return img


def main():
    if "--preview" in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index("--preview") + 1].split(",")]
        ims = [scene(t).resize((640, 360), Image.LANCZOS) for t in ts]
        sheet = Image.new("RGB", (640 * 3, 360 * ((len(ims) + 2) // 3)), (40, 40, 40))
        for i, im in enumerate(ims):
            ImageDraw.Draw(im).text((8, 336), f"{ts[i]:.1f}s", font=fz(16), fill=(255, 255, 0))
            sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
        sheet.save(OUT)
        return
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", OUT], stdin=subprocess.PIPE)
    for i in range(int(TOTAL * FPS)):
        p.stdin.write(scene(i / FPS).tobytes())
    p.stdin.close()
    p.wait()
    print("guide", OUT)


if __name__ == "__main__":
    main()
