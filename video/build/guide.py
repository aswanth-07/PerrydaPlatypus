"""How to sign and film the 'EchoGesture' name sign: a ~32 s illustrated guide at 1080p.

Usage: guide.py <out.mp4> [--preview t1,t2,...]
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = sys.argv[1]
W, H, FPS = 1920, 1080, 30
TOTAL = 33.0
BLACK = (0, 0, 0)
CREAM = (255, 246, 236)
AMBER = (255, 178, 64)
ORANGE = (255, 128, 56)
MUTED = (170, 160, 150)
SKIN = (236, 196, 164)
SKIN_D = (196, 150, 118)
LINE = (120, 78, 58)
BODY = (58, 60, 72)
BODY_L = (84, 86, 100)
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
REPO = _os.path.dirname(_os.path.dirname(HERE))
FONT = _os.path.join(REPO, "android/app/src/main/res/font/manrope_variable.ttf")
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


def text(d, xy, s, size, color=CREAM, weight="Bold", anchor="la", k=1.0):
    c = tuple(int(v * k) for v in color)
    d.text(xy, s, font=fz(size, weight), fill=c, anchor=anchor)


def fade_text(img, xy, s, size, t, t0, t1, color=CREAM, weight="Bold", anchor="la"):
    k = out3((t - t0) / 0.4) * (1 - ease((t - (t1 - 0.3)) / 0.3))
    if k <= 0:
        return
    x, y = xy
    text(ImageDraw.Draw(img), (x, y + (1 - k) * 14), s, size, color, weight, anchor, k)


# ---------------------------------------------------------------- the hand (front view, right hand, palm to camera)

FINGERS = [  # name, base offset x (palm units), lengths of the 3 segments, spread angle when open (deg)
    ("pinky", -0.36, (0.30, 0.20, 0.17), -16),
    ("ring", -0.12, (0.38, 0.25, 0.20), -6),
    ("middle", 0.12, (0.42, 0.27, 0.21), 3),
    ("index", 0.36, (0.38, 0.24, 0.20), 12),
]


def hand_shape(open_k):
    """Polylines for each finger and the thumb, in palm units (palm 1.0 wide, wrist at y=+0.55, knuckles at y=-0.5).
    open_k 0 = the letter E (fingertips curled down onto the thumb), 1 = a flat open 5 hand."""
    fingers = []
    for name, bx, (l1, l2, l3), spread in FINGERS:
        a0 = math.radians(spread * open_k)            # the whole finger leans out as it opens
        bend = (1 - open_k) * math.radians(150)       # E: the middle and end joints fold down
        p = [(bx, -0.5)]
        ang = -math.pi / 2 + a0                         # straight up
        x, y = bx, -0.5
        l1e = l1 * (0.55 + 0.45 * open_k)               # folded fingers look shorter from the front
        x += l1e * math.cos(ang); y += l1e * math.sin(ang); p.append((x, y))
        for L in (l2, l3):
            ang += bend * (1 if bx < 0 else -1) * 0.0 + bend * 0.5 * 2 / 2 * (1 if True else 1)
            dx, dy = math.cos(ang), math.sin(ang)
            # fold toward the viewer: the segment turns downward on screen
            dxx = dx * (1 - (1 - open_k)) + 0.0
            x += L * math.cos(-math.pi / 2 + a0 + (math.pi - 0.25) * (1 - open_k)) * (0.75 + 0.25 * open_k)
            y += L * math.sin(-math.pi / 2 + a0 + (math.pi - 0.25) * (1 - open_k)) * (0.75 + 0.25 * open_k)
            p.append((x, y))
        fingers.append(p)
    # thumb: E = tucked across the palm under the fingertips; 5 = out to the side
    if True:
        base = (0.48, 0.25)
        a_open, a_e = math.radians(-35), math.radians(185)
        ang = a_e + (a_open - a_e) * open_k
        L1, L2 = 0.34, 0.30
        x1 = base[0] + L1 * math.cos(ang); y1 = base[1] + L1 * math.sin(ang)
        ang2 = ang + (math.radians(10) if open_k > 0.5 else math.radians(-5))
        x2 = x1 + L2 * math.cos(ang2); y2 = y1 + L2 * math.sin(ang2)
        thumb = [base, (x1, y1), (x2, y2)]
    return fingers, thumb


def draw_hand(img, cx, cy, size, open_k, alpha=1.0, rot=0.0):
    """A filled, outlined hand: size = palm width in px. rot rotates the whole hand (radians)."""
    S = 2
    pad = size * 1.6
    w = int(pad * 2)
    layer = Image.new("RGBA", (w * S, w * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cr, sr = math.cos(rot), math.sin(rot)

    def P(u, v):
        x, y = u * size, v * size
        return ((pad + x * cr - y * sr) * S, (pad + x * sr + y * cr) * S)

    fingers, thumb = hand_shape(open_k)
    fw = size * 0.2 * S
    a = int(255 * alpha)

    def capsule(pts, width, fill):
        for i in range(len(pts) - 1):
            d.line([P(*pts[i]), P(*pts[i + 1])], fill=LINE + (a,), width=int(width + 6 * S))
        for q in pts:
            x, y = P(*q)
            r = (width + 6 * S) / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=LINE + (a,))
        for i in range(len(pts) - 1):
            d.line([P(*pts[i]), P(*pts[i + 1])], fill=fill + (a,), width=int(width))
        for q in pts:
            x, y = P(*q)
            r = width / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=fill + (a,))

    # wrist and palm
    palm = [P(-0.5, -0.45), P(0.5, -0.45), P(0.55, 0.3), P(0.32, 0.62), P(-0.32, 0.62), P(-0.52, 0.3)]
    d.polygon(palm, fill=SKIN + (a,), outline=LINE + (a,), width=3 * S)
    d.line([P(-0.25, 0.62), P(-0.28, 1.0)], fill=LINE + (a,), width=3 * S)
    d.line([P(0.25, 0.62), P(0.28, 1.0)], fill=LINE + (a,), width=3 * S)
    d.polygon([P(-0.32, 0.6), P(0.32, 0.6), P(0.28, 1.05), P(-0.28, 1.05)], fill=SKIN + (a,))
    # E: thumb lies under the fingertips, so it is drawn before them; open: after
    if open_k < 0.5:
        capsule(thumb, fw * 1.1, SKIN_D)
    for p in fingers:
        capsule(p, fw, SKIN if open_k > 0.4 else SKIN_D)
    if open_k >= 0.5:
        capsule(thumb, fw * 1.1, SKIN)
    small = layer.resize((w, w), Image.LANCZOS)
    img.paste(small, (int(cx - pad), int(cy - pad)), small)


# ---------------------------------------------------------------- people

def person_front(img, cx, top, scale, hand=None, k_alpha=1.0):
    """A soft, filled head-and-torso silhouette facing the camera. hand = (dx, dy, size, open_k) relative to the mouth."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a = int(255 * k_alpha)
    hr = 0.13 * scale
    hx, hy = cx, top + hr
    d.rounded_rectangle([cx - 0.42 * scale, top + 0.36 * scale, cx + 0.42 * scale, top + 1.1 * scale], int(0.16 * scale), fill=BODY + (a,))
    d.rectangle([cx - 0.05 * scale, top + 0.22 * scale, cx + 0.05 * scale, top + 0.38 * scale], fill=BODY_L + (a,))
    d.ellipse([hx - hr, hy - hr * 1.15, hx + hr, hy + hr * 1.15], fill=BODY_L + (a,))
    mouth = (hx, hy + hr * 0.55)
    d.line([(mouth[0] - hr * 0.3, mouth[1]), (mouth[0] + hr * 0.3, mouth[1])], fill=(40, 40, 48, a), width=max(2, int(scale * 0.008)))
    if hand is not None:
        dx, dy, size, ok = hand
        # right arm: shoulder on the viewer's left, up to the hand
        sh = (cx - 0.33 * scale, top + 0.46 * scale)
        hxp, hyp = mouth[0] + dx, mouth[1] + dy
        el = (cx - 0.36 * scale, top + 0.86 * scale)
        d.line([sh, el], fill=BODY_L + (a,), width=int(0.08 * scale))
        d.line([el, (hxp, hyp + size * 0.9)], fill=BODY_L + (a,), width=int(0.07 * scale))
    rim = layer.filter(ImageFilter.GaussianBlur(scale * 0.02))
    img.paste(AMBER, (0, 0), rim.split()[3].point(lambda v: int(v * 0.18)))
    img.paste(layer, (0, 0), layer)
    if hand is not None:
        dx, dy, size, ok = hand
        draw_hand(img, mouth[0] + dx, mouth[1] + dy, size, ok, k_alpha)
    return mouth


def head_side(img, cx, cy, r, alpha=1.0):
    """Head in profile, facing right, with the mouth marked."""
    d = ImageDraw.Draw(img)
    c = tuple(int(v * alpha) for v in BODY_L)
    d.ellipse([cx - r, cy - r * 1.1, cx + r, cy + r * 1.1], fill=c)
    d.polygon([(cx + r * 0.9, cy - r * 0.15), (cx + r * 1.25, cy + r * 0.2), (cx + r * 0.92, cy + r * 0.3)], fill=c)
    d.rectangle([cx - r * 0.45, cy + r * 0.9, cx + r * 0.3, cy + r * 1.9], fill=c)
    d.rounded_rectangle([cx - r * 1.2, cy + r * 1.7, cx + r * 0.9, cy + r * 3.4], int(r * 0.5), fill=tuple(int(v * alpha) for v in BODY))
    mx, my = cx + r * 0.95, cy + r * 0.55
    d.line([(mx - r * 0.18, my), (mx + r * 0.02, my)], fill=(40, 40, 48), width=4)
    return mx, my


def hand_side(img, x, y, size, open_k, alpha=1.0):
    """The hand from the side: E is a compact curled shape; open, it is a long flat hand pointing up and forward."""
    S = 2
    w = int(size * 3)
    layer = Image.new("RGBA", (w * S, w * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a = int(255 * alpha)
    c = (w / 2 * S, w / 2 * S)
    L = size * (0.55 + 0.75 * open_k) * S
    th = size * (0.42 - 0.12 * open_k) * S
    ang = math.radians(-70 + 25 * open_k)
    tip = (c[0] + L * math.cos(ang), c[1] + L * math.sin(ang))
    d.line([c, tip], fill=LINE + (a,), width=int(th + 6 * S))
    for q in (c, tip):
        rr = (th + 6 * S) / 2
        d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr], fill=LINE + (a,))
    d.line([c, tip], fill=SKIN + (a,), width=int(th))
    for q in (c, tip):
        rr = th / 2
        d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr], fill=SKIN + (a,))
    d.line([c, (c[0] - size * 0.2 * S, c[1] + size * 0.9 * S)], fill=SKIN_D + (a,), width=int(size * 0.32 * S))
    small = layer.resize((w, w), Image.LANCZOS)
    img.paste(small, (int(x - w / 2), int(y - w / 2)), small)


# ---------------------------------------------------------------- the sign's timing

def sign_state(u):
    """u in [0, 1] over one full EchoGesture: (forward 0..1 of the first reach, open 0..1).
    0.00-0.12 E at the mouth; 0.12-0.42 out and open; 0.42-0.55 back, closing; 0.55-0.80 out again, smaller;
    0.80-1.00 hold open."""
    if u < 0.12:
        return 0.0, 0.0
    if u < 0.42:
        k = ease((u - 0.12) / 0.30)
        return k, k
    if u < 0.55:
        k = ease((u - 0.42) / 0.13)
        return 1 - k, 1 - k
    if u < 0.80:
        k = ease((u - 0.55) / 0.25)
        return 0.62 * k, k
    return 0.62, 1.0


# ---------------------------------------------------------------- scenes

def scene(t):
    img = Image.new("RGB", (W, H), BLACK)
    d = ImageDraw.Draw(img)

    if t < 3.0:   # title
        fade_text(img, (W / 2, 430), "How to sign", 44, t, 0.2, 3.0, MUTED, "Regular", "mm")
        fade_text(img, (W / 2, 520), "\"EchoGesture\"", 96, t, 0.45, 3.0, AMBER, "Bold", "mm")
        fade_text(img, (W / 2, 620), "our app's name sign · one hand · about 1 second", 30, t, 0.8, 3.0, CREAM, "Regular", "mm")
        return img

    if t < 6.5:   # handshape E
        k = ease((t - 3.4) / 0.9)
        draw_hand(img, 720, 520, 230, 1 - k)
        text(d, (1120, 300), "STEP 1", 26, AMBER)
        fade_text(img, (1120, 360), "Make the letter E", 58, t, 3.1, 6.5)
        fade_text(img, (1120, 450), "Curl your fingertips down", 34, t, 3.5, 6.5, MUTED, "Regular")
        fade_text(img, (1120, 498), "so they rest on your thumb.", 34, t, 3.6, 6.5, MUTED, "Regular")
        fade_text(img, (1120, 580), "Palm faces the camera.", 34, t, 3.9, 6.5, CREAM, "Regular")
        return img

    if t < 9.5:   # handshape 5
        k = ease((t - 6.8) / 0.9)
        draw_hand(img, 720, 520, 230, k)
        text(d, (1120, 300), "STEP 2", 26, AMBER)
        fade_text(img, (1120, 360), "It opens into a 5", 58, t, 6.6, 9.5)
        fade_text(img, (1120, 450), "A flat hand, fingers spread,", 34, t, 7.0, 9.5, MUTED, "Regular")
        fade_text(img, (1120, 498), "like sound leaving your mouth.", 34, t, 7.1, 9.5, MUTED, "Regular")
        return img

    if t < 21.5:   # the full sign, front and side, slow twice then real speed
        # slow: 9.5-13.5 and 13.5-17.5 (4 s each), real speed 17.7-18.9 and 19.6-20.8
        if t < 17.5:
            u = ((t - 9.5) % 4.0) / 4.0
            speed = "SLOW MOTION"
        else:
            tt = t - 17.7
            u = min(max(tt / 1.2, 0), 1) if tt < 1.6 else min(max((tt - 1.9) / 1.2, 0), 1)
            speed = "REAL SPEED"
        fwd, ok = sign_state(u)
        # front view (what the camera sees): the hand comes toward the lens, so it grows a little and drops
        text(d, (560, 120), "WHAT YOUR CAMERA SEES", 22, MUTED, anchor="mm")
        person_front(img, 560, 230, 620, hand=(55 + 60 * fwd, 6 + 60 * fwd, 64 * (1 + 0.35 * fwd), ok))
        # side view: the hand moves forward, away from the mouth
        text(d, (1380, 120), "FROM THE SIDE", 22, MUTED, anchor="mm")
        mx, my = head_side(img, 1240, 400, 110)
        # dotted path of the movement
        for i in range(12):
            x = mx + 30 + i * 22
            d.ellipse([x - 3, my - 3, x + 3, my + 3], fill=(90, 70, 50))
        hand_side(img, mx + 40 + 240 * fwd, my + 10 - 30 * fwd, 90, ok)
        # step captions in sync with the motion
        steps = [("E at the mouth", u < 0.12 or 0.42 <= u < 0.55), ("Push forward, open to 5", 0.12 <= u < 0.42),
                 ("Again, smaller: the echo", 0.55 <= u)]
        for i, (s, on) in enumerate(steps):
            y = 870 + i * 56
            d.ellipse([1040, y - 10, 1060, y + 10], fill=AMBER if on else (70, 60, 50))
            text(d, (1080, y), s, 34, CREAM if on else (110, 104, 98), anchor="lm")
        d.rounded_rectangle([60, 40, 300, 92], 26, outline=AMBER, width=2)
        text(d, (180, 66), speed, 22, AMBER, anchor="mm")
        return img

    if t < 30.0:   # how to film it
        text(d, (120, 120), "HOW TO FILM IT", 26, AMBER)
        # the phone, vertical, with the framing
        px, py, pw, ph = 200, 200, 400, 780
        d.rounded_rectangle([px, py, px + pw, py + ph], 46, outline=(120, 110, 100), width=6)
        inner = Image.new("RGB", (pw - 30, ph - 30), (40, 38, 36))
        # the sign plays inside the phone in the take rhythm below
        cyc = (t - 21.5) % 3.4
        u = 0 if cyc < 0.8 else (min((cyc - 0.8) / 1.2, 1) if cyc < 2.4 else 1.0)
        fwd, ok = sign_state(u) if 0.8 <= cyc < 2.0 else (0.0, 0.0)
        down = cyc < 0.8 or cyc >= 2.0
        mouth = person_front(inner, inner.width / 2, 120, 330, hand=None if down else (28 + 30 * fwd, 4 + 30 * fwd, 34 * (1 + 0.3 * fwd), ok))
        dd = ImageDraw.Draw(inner)
        dd.rectangle([18, 60, inner.width - 18, 120 + 330 * 1.0], outline=AMBER, width=3)
        text(dd, (inner.width / 2, 40), "head to waist", 22, AMBER, anchor="mm")
        img.paste(inner, (px + 15, py + 15))
        # the take rhythm
        lines = [("Phone vertical, on a stand", 22.0), ("1080p · 30 fps", 22.5), ("Plain wall · light on your face", 23.0),
                 ("Head to waist, both hands in view", 23.5)]
        for i, (s, ts) in enumerate(lines):
            fade_text(img, (760, 240 + i * 64), "✓  " + s if False else s, 38, t, ts, 30.0)
            k = out3((t - ts) / 0.4)
            if k > 0:
                d.ellipse([720, 250 + i * 64 - 2, 740, 270 + i * 64 - 2], fill=tuple(int(v * k) for v in AMBER))
        fade_text(img, (760, 560), "Each take:", 38, t, 24.3, 30.0, AMBER)
        segs = [("hands down", 0.8, (80, 76, 70)), ("sign it", 1.2, AMBER), ("down", 0.4, (80, 76, 70)), ("pause 1 s", 1.0, (50, 48, 46))]
        x = 760
        k = out3((t - 24.6) / 0.5)
        if k > 0:
            for s, dur, col in segs:
                w = dur * 300
                d.rounded_rectangle([x, 620, x + w - 8, 680], 14, fill=tuple(int(v * k) for v in col))
                text(d, (x + (w - 8) / 2, 650), s, 24, (20, 16, 12) if col == AMBER else CREAM, anchor="mm", k=k)
                x += w
            # playhead in sync with the phone
            ph_x = 760 + min(cyc, 3.4) * 300
            d.line([(ph_x, 606), (ph_x, 694)], fill=CREAM, width=4)
        fade_text(img, (760, 760), "5 takes, a little different each time:", 34, t, 25.6, 30.0, CREAM, "Regular")
        fade_text(img, (760, 810), "nearer · further · a bit faster", 34, t, 25.9, 30.0, MUTED, "Regular")
        fade_text(img, (760, 890), "then 1 more take after a pause: the \"try it\"", 34, t, 26.6, 30.0, AMBER, "Regular")
        return img

    # end checklist
    fade_text(img, (W / 2, 380), "One video · 5 takes + 1 extra", 56, t, 30.1, 33.0, CREAM, "Bold", "mm")
    fade_text(img, (W / 2, 470), "Send the original file (not a WhatsApp copy)", 34, t, 30.4, 33.0, MUTED, "Regular", "mm")
    fade_text(img, (W / 2, 560), "I'll put it in the app's Teach screen and check it with the real model.", 30, t, 30.7, 33.0, AMBER, "Regular", "mm")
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
