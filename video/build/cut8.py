"""EchoGesture demo video, cut 4: fast, pure black, real signers in the real app. ~63 s.

Footage: the real app on a Galaxy S26 (earlier demo recording), fed held-out WLASL and INCLUDE dataset clips.
Usage: cut4.py <vid_dir> <old_demo.mp4> <out.mp4> [--preview t1,t2,...]
"""
import io
import json
import math
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import fx

VID, OLD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS = 1280, 720, 25   # layout space
S = 1.5
RW, RH = 1920, 1080          # rendered natively at 1080p
TOTAL = 63.0
BLACK = (0, 0, 0)
CREAM = (255, 246, 236)
AMBER = (255, 178, 64)
ORANGE = (255, 128, 56)
CORAL = (255, 98, 92)
MUTED = (176, 164, 152)
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
REPO = _os.path.dirname(_os.path.dirname(HERE))
FONT = _os.path.join(REPO, "android/app/src/main/res/font/manrope_variable.ttf")
DECK = _os.path.join(REPO, "presentation/VIT_Vellore_PerrydaPlatypus_DemoRound.pptx")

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


def ramp(t, a, b):
    return ease((t - a) / max(b - a, 1e-6))


# ---------------------------------------------------------------- footage

def seg(start, dur, crop, size, speed=1.0):
    x, y, w, h = crop
    vf = f"crop={w}:{h}:{x}:{y},scale={int(size[0] * S)}:{int(size[1] * S)}:flags=lanczos,unsharp=5:5:0.5:5:5:0.0,setpts=PTS/{speed},fps={FPS}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", OLD, "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    sz = (int(size[0] * S), int(size[1] * S))
    n = len(raw) // (sz[0] * sz[1] * 3)
    return [Image.frombuffer("RGB", sz, raw[i * sz[0] * sz[1] * 3:(i + 1) * sz[0] * sz[1] * 3]) for i in range(n)]


EMU = _os.path.join(HERE, "inputs/emulator") + "/"


def clip(path, start, dur, size, crop=None, speed=1.0):
    vf = (f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else "") + f"scale={int(size[0] * S)}:{int(size[1] * S)}:flags=lanczos,setpts=PTS/{speed},fps={FPS}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path, "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    sz = (int(size[0] * S), int(size[1] * S))
    n = len(raw) // (sz[0] * sz[1] * 3)
    return [Image.frombuffer("RGB", sz, raw[i * sz[0] * sz[1] * 3:(i + 1) * sz[0] * sz[1] * 3]) for i in range(n)]


def still(path, size):
    return [Image.open(path).convert("RGB").resize((int(size[0] * S), int(size[1] * S)), Image.LANCZOS)]


def gif_frames(name, size, crop_top=40):
    b = zipfile.ZipFile(DECK).read("ppt/media/" + name)
    im = Image.open(io.BytesIO(b))
    out = []
    for i in range(im.n_frames):
        im.seek(i)
        f = im.convert("RGB")
        w = f.width
        hh = int(w * size[1] / size[0])
        out.append(f.crop((0, crop_top, w, crop_top + hh)).resize(size, Image.LANCZOS))
    return out


PH = (312, 600)
PHONE_CROP = (330, 30, 520, 1000)
print("loading footage", flush=True)
REC1 = _os.path.join(HERE, "inputs/recording1_friday_surgery_hospital_when_arrive.mp4")
REC2 = _os.path.join(HERE, "inputs/recording2_tomorrow_meet_noon.mp4")
RECS = (276, 600)

SCR = (270, 600)   # a phone screen, 1080 x 2400, in layout units
REPLY = clip(EMU + "reply.mp4", 4.7, 4.9, SCR)
TALK1 = clip(REC1, 5.8, 13.5, RECS)   # the full statement: friday surgery hospital when arrive
TALK2 = clip(REC2, 8.6, 8.0, RECS)
TEACH = seg(105.0, 12.0, PHONE_CROP, PH, 1.6)
ISL = seg(118.2, 3.2, PHONE_CROP, PH)
MP = (254, 540)
MS = (243, 540)
MORE = [still(EMU + "learn.png", MS), clip(EMU + "dict2.mp4", 3.2, 7.6, MS),
        seg(137.2, 2.2, (1332, 128, 296, 654), MS)]
SEES = seg(55.1, 3.6, (246, 144, 537, 732), (396, 540), 0.9)
SIG = (330, 450)
SIGNERS = [
    seg(32.6, 3.0, (459, 245, 253, 345), SIG),          # WLASL signer
    seg(42.6, 3.0, (464, 225, 253, 345), SIG),          # WLASL signer
    seg(119.8, 1.6, (464, 215, 253, 345), SIG),         # INCLUDE signer (Indian Sign Language), in the app
    seg(55.1, 1.8, (246, 144, 537, 732), SIG),          # WLASL signer, full frame
    seg(46.0, 3.0, (464, 225, 253, 345), SIG),          # WLASL signer, another sign
    seg(37.5, 3.0, (459, 245, 253, 345), SIG),          # WLASL signer, another sign
]
print("footage loaded", flush=True)


def at(frames, t, t0, loop=True):
    if not frames:
        return None
    i = int((t - t0) * FPS)
    if loop:
        n = len(frames)
        i = i % (2 * n - 2) if n > 1 else 0
        i = i if i < n else 2 * n - 2 - i   # ping-pong: no jump at the loop point
    return frames[min(max(i, 0), len(frames) - 1)]


# ---------------------------------------------------------------- drawing helpers

def canvas():
    return Image.new("RGB", (RW, RH), BLACK)


def zoom(img, z, cx=W / 2, cy=H / 2):
    if abs(z - 1) < 1e-4:
        return img
    cx, cy = cx * S, cy * S
    return img.transform((RW, RH), Image.AFFINE, (1 / z, 0, cx - cx / z, 0, 1 / z, cy - cy / z), resample=Image.BICUBIC,
                         fillcolor=BLACK)


def rounded(frame, r):
    m = Image.new("L", frame.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, frame.width - 1, frame.height - 1], r, fill=255)
    return m


def card(img, frame, x, y, r=26, alpha=1.0, glow=AMBER, glow_k=0.35, inset=0, bezel=False, yaw=0.0, pitch=0.0):
    """Footage on black: rounded corners, optional slim phone bezel, turned in 3D by yaw/pitch, with a warm halo."""
    if frame is None or alpha <= 0:
        return
    x, y, r, inset = x * S, y * S, r * S, int(inset * S)
    if inset:
        frame = frame.crop((inset, inset, frame.width - inset, frame.height - inset))
        x, y = x + inset, y + inset
    b = int(9 * S) if bezel else 0
    pad = 40
    cw, ch = frame.width + 2 * (b + pad), frame.height + 2 * (b + pad)
    rgba = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(rgba)
    if bezel:
        d.rounded_rectangle([pad, pad, cw - pad, ch - pad], r + b, fill=(22, 22, 26, 255), outline=(78, 72, 68, 255), width=3)
    m = rounded(frame, r)
    rgba.paste(frame, (pad + b, pad + b), m)
    if abs(yaw) > 0.05 or abs(pitch) > 0.05:
        rgba = fx.tilt(rgba, yaw, pitch)
    al = rgba.split()[3]
    if alpha < 1:
        al = al.point(lambda v: int(v * alpha))
    X, Y = int(x - b - pad), int(y - b - pad)
    if glow_k > 0:
        P = 70
        halo = Image.new("L", (cw + 2 * P, ch + 2 * P), 0)
        halo.paste(al.point(lambda v: int(v * glow_k)), (P, P))
        halo = halo.filter(ImageFilter.GaussianBlur(42))
        img.paste(glow, (X - P, Y - P), halo)
    img.paste(rgba.convert("RGB"), (X, Y), al)


def swing(t, t0, side=1.0):
    """Yaw for a phone entering: swings in from 26 degrees and settles with a small overshoot, then floats."""
    k = (t - t0) / 0.9
    yaw = side * 26 * (1 - fx.out_back(k, 1.6)) if k < 1 else 0.0
    return yaw + 2.2 * math.sin((t - t0) * 0.7) * min(1.0, max(0.0, k))


TYPE = fx.Type(fz)
_TX = {}


def text_img(s, size, color, weight="Bold"):
    k = (s, size, color, weight)
    if k not in _TX:
        f = fz(size, weight)
        d = ImageDraw.Draw(Image.new("L", (1, 1)))
        l, t_, r, b = d.textbbox((0, 0), s, font=f)
        im = Image.new("RGBA", (r - l + 40, b - t_ + 40), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((20 - l, 20 - t_), s, font=f, fill=color + (255,))
        _TX[k] = im
    return _TX[k]


def pop(img, s, x, y, size, t, t0, t1=None, color=CREAM, weight="Bold", anchor="l", glow=None, rise=18, scale_from=1.0,
        sweep=False):
    """Letter-by-letter entrance; small text runs faster."""
    st = 0.028 if size >= 30 else 0.012
    TYPE.draw(img, s, x * S, y * S, int(size * S), t, t0, t1, color=color, weight=weight, anchor=anchor,
              stagger=st, dur=0.55 if size >= 30 else 0.4, glow=glow, sweep=sweep)


def fly(img, s, src, dst, size0, size1, t, t0, t1, color, glow):
    """A spoken word leaves the app's caption and flies into the big column, with a soft trail."""
    if t < t0:
        return
    k_out = 1.0 if t1 is None else 1 - ease((t - (t1 - 0.3)) / 0.3)
    if k_out <= 0.003:
        return
    for j, lag in enumerate((0.07, 0.035, 0.0)):
        u = fx.out3((t - t0 - lag) / 0.55)
        if u <= 0:
            continue
        x = src[0] + (dst[0] - src[0]) * u
        y = src[1] + (dst[1] - src[1]) * u - math.sin(math.pi * u) * 40
        size = size0 + (size1 - size0) * u
        im = text_img(s, int(size1 * S), color)
        sc = size / size1
        g = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        a = g.split()[3].point(lambda v, f=(0.10, 0.22, 1.0)[j] * min(1.0, u * 2) * k_out: int(v * f))
        if j == 2 and glow:
            gl = Image.new("L", (g.width + 60, g.height + 60), 0)
            gl.paste(a, (30, 30))
            img.paste(glow, (int(x * S - 20 * sc) - 30, int(y * S - g.height / 2) - 30), gl.filter(ImageFilter.GaussianBlur(size * S * 0.35)).point(lambda v: int(v * 0.6)))
        img.paste(color, (int(x * S - 20 * sc), int(y * S - g.height / 2)), a)


def label(img, s, x, y, t, t0, t1=None, color=AMBER):
    """Small spaced-out label above a headline."""
    if t < t0:
        return
    k = out3((t - t0) / 0.4) * (1 if t1 is None else 1 - ease((t - (t1 - 0.3)) / 0.3))
    d = ImageDraw.Draw(img)
    f = fz(int(15 * S))
    x, y = x * S, y * S
    xx = x
    c = tuple(int(v * k) for v in color)
    for ch in s:
        d.text((xx, y), ch, font=f, fill=c, anchor="ls")
        xx += d.textlength(ch, font=f) + 3 * S
    d.line([(x, y + 10 * S), (x + (xx - x) * k, y + 10 * S)], fill=c, width=3)


def spoken(img, word, x, y, t, t0, t1):
    """The word the phone just said, big and warm."""
    pop(img, word, x, y, 64, t, t0, t1, color=AMBER, glow=ORANGE, scale_from=1.12, rise=10)


# ---------------------------------------------------------------- scenes

def signer_reel(img, t, t0, order, x, y, step=1.0):
    """One signer at a time, cut on the beat with a quick dissolve; the card breathes in slowly."""
    k = int((t - t0) // step)
    k = max(0, min(k, len(order) - 1))
    local = t - (t0 + k * step)
    cur = SIGNERS[order[k]]
    fr = at(cur, t, t0 + k * step)
    if local < 0.22 and k > 0:
        prev = at(SIGNERS[order[k - 1]], t, t0 + (k - 1) * step)
        fr = Image.blend(prev, fr, ease(local / 0.22))
    z = 1.0 + 0.04 * ease(local / step)
    if z > 1:
        w, h = fr.size
        fr = fr.transform(fr.size, Image.AFFINE, (1 / z, 0, w / 2 - w / 2 / z, 0, 1 / z, h / 2 - h / 2 / z), resample=Image.BICUBIC)
    e = out3((t - t0) / 0.5)
    card(img, fr, x, y + (1 - e) * 24, r=28, alpha=e, glow_k=0.35)


def sc_open(t):
    img = canvas()
    signer_reel(img, t, 0.0, [0, 2, 1, 3, 4, 5], 820, 135)
    pop(img, "Millions of people", 110, 300, 54, t, 0.3, 2.9)
    pop(img, "speak with their hands.", 110, 372, 54, t, 1.0, 2.9, color=AMBER, glow=ORANGE, sweep=True)
    pop(img, "Most of the world", 110, 300, 54, t, 3.1, 5.8)
    pop(img, "can't understand them.", 110, 372, 54, t, 3.8, 5.8, color=CORAL, glow=CORAL)
    return zoom(img, 1.0 + 0.04 * ease(t / 5.6) + 0.45 * ease((t - 5.5) / 0.5) ** 2, cx=985, cy=360)


def sc_logo(t):
    img = canvas()
    k = out3((t - 6.0) / 0.5)
    # a warm ring bursting out on the drop
    rr = 60 + 520 * out3((t - 6.0) / 1.2)
    ra = 1 - ramp(t, 6.2, 7.2)
    if ra > 0:
        g = Image.new("L", (RW, RH), 0)
        rr *= S
        ImageDraw.Draw(g).ellipse([RW / 2 - rr, 330 * S - rr, RW / 2 + rr, 330 * S + rr], outline=int(200 * ra), width=15)
        g = g.filter(ImageFilter.GaussianBlur(18))
        img.paste(ORANGE, (0, 0), g)
    pop(img, "EchoGesture", W / 2, 330, 96, t, 6.0, None, anchor="m", glow=ORANGE, sweep=True)
    pop(img, "Sign in.  Speech out.", W / 2, 420, 30, t, 6.45, None, color=AMBER, weight="Regular", anchor="m")
    return zoom(img, 1.0 + 0.03 * ease((t - 6.0) / 2.0))


PX, PY = 210, 60   # phone position in the feature scenes


def feature(t, t0, t1, frames, head, sub=None, chip=None, words=(), loop=False, speed=1.0, phone_frames_t0=None, tag=None, bezel=False):
    img = canvas()
    e = out3((t - t0) / 0.6)
    fr = at(frames, t, t0 if phone_frames_t0 is None else phone_frames_t0, loop=loop)
    card(img, fr, PX + (20 if bezel else 0), PY + (1 - e) * 30, r=40, alpha=min(1.0, e * 1.5), glow_k=0.3, inset=0 if bezel else 8, bezel=bezel,
         yaw=swing(t, t0, 1.0))
    tx = 600
    if chip:
        label(img, chip, tx, 120, t, t0 + 0.1, t1)
    for i, ln in enumerate(head):
        pop(img, ln, tx, 170 + i * 56, 46, t, t0 + 0.2 + i * 0.15, t1)
    yy = 170 + len(head) * 56
    if sub:
        for i, ln in enumerate(sub):
            pop(img, ln, tx, yy + 10 + i * 32, 22, t, t0 + 0.5 + i * 0.12, t1, color=MUTED, weight="Regular")
        yy += 20 + len(sub) * 32
    # the words the phone says, stacking up
    for i, (w, ts) in enumerate(words):
        nxt = words[i + 1][1] if i + 1 < len(words) else t1
        y = yy + 50 + i * (70 if len(words) < 5 else 58)
        fly(img, w, (PX + 60, PY + 500), (tx, y), 22, 60, t, ts, t1, AMBER if t < nxt else CREAM, ORANGE if t < nxt else None)
    if tag:
        pop(img, tag, tx, 650, 16, t, t0 + 0.6, t1, color=MUTED, weight="Regular")
    return zoom(img, 1.0 + 0.02 * ease((t - t0) / (t1 - t0)), cx=W * 0.4)


T1_WORDS = [("friday", 10.2), ("surgery", 12.95), ("hospital", 15.45), ("when", 17.7), ("arrive", 19.7)]
T2_WORDS = [("tomorrow", 17.65), ("meet", 20.4), ("noon", 23.15)]


def sc_talk1(t):
    return feature(t, 8.0, 21.5, TALK1, ["Sign it.", "It speaks it."], chip="LIVE CAPTIONS", words=T1_WORDS,
                   tag="Recorded on our phone · runs fully on the device", bezel=True)


def sc_talk2(t):
    return feature(t, 16.5, 24.5, TALK2, ["Any signer."], chip="LIVE CAPTIONS", words=T2_WORDS, bezel=True)


def sc_reply(t):
    return feature(t, 24.5, 29.3, REPLY, ["Answer by voice", "or text."], ["It signs the reply back,", "from real signers."], chip="TWO-WAY",
                   bezel=True)


def sc_teach(t):
    return feature(t, 29.3, 36.8, TEACH, ["Teach it", "new signs."], ["Three examples.", "No retraining. Nothing uploaded."], chip="TEACH A SIGN")


def sc_isl(t):
    img = feature(t, 36.8, 40.0, ISL, ["Even Indian", "Sign Language."], chip="TEACH A SIGN", words=[("good morning", 38.35)])
    return img


def sc_more(t):
    img = canvas()
    pop(img, "Learn it.  Look it up.  Name any video.", W / 2, 52, 34, t, 40.1, 47.0, anchor="m")
    names = [("Learn it", "300 signs, lessons that check you"), ("Look it up", "type English, watch it signed"),
             ("Name any video", "a saved clip, named on the phone")]
    gap = 70
    x0 = (W - (3 * MS[0] + 2 * gap)) / 2
    for i, frames in enumerate(MORE):
        ti = 40.0 + i * 0.35
        e = out3((t - ti) / 0.6)
        if e <= 0:
            continue
        fr = at(frames, t, ti, loop=True)
        x = x0 + i * (MS[0] + gap)
        card(img, fr, x, 96 + (1 - e) * 30, r=30, alpha=e, glow_k=0.25, bezel=True, yaw=swing(t, ti, (-1, 0.6, 1)[i]))
        pop(img, names[i][0], x + MS[0] / 2, 666, 22, t, ti + 0.3, 47.0, anchor="m", color=AMBER)
        pop(img, names[i][1], x + MS[0] / 2, 694, 15, t, ti + 0.45, 47.0, anchor="m", color=MUTED, weight="Regular")
    return zoom(img, 1.0 + 0.02 * ease((t - 40) / 7))


def sc_sees(t):
    img = canvas()
    e = out3((t - 47.0) / 0.6)
    fr = at(SEES, t, 47.0, loop=False)
    card(img, fr, 170, 90 + (1 - e) * 24, r=30, glow_k=0.3, yaw=swing(t, 47.0, 1.0))
    label(img, "PRIVATE BY DESIGN", 640, 220, t, 47.1, 51.0)
    pop(img, "It reads points,", 640, 280, 46, t, 47.3, 51.0)
    pop(img, "not faces.", 640, 336, 46, t, 47.45, 51.0, color=AMBER, glow=ORANGE, sweep=True)
    pop(img, "No video saved. No internet permission.", 640, 400, 22, t, 47.9, 51.0, color=MUTED, weight="Regular")
    return zoom(img, 1.0 + 0.025 * ease((t - 47) / 4))


def sc_who(t):
    img = canvas()
    signer_reel(img, t, 51.0, [2, 3, 1, 0, 4, 2], 130, 135)
    pop(img, "For everyone who", 560, 290, 50, t, 51.4, 56.8)
    pop(img, "speaks with their hands,", 560, 356, 50, t, 51.9, 56.8)
    pop(img, "and everyone who wants to listen.", 560, 440, 30, t, 53.6, 56.8, color=AMBER, glow=ORANGE)
    return img


def sc_outro(t):
    img = canvas()
    rr = 60 + 520 * out3((t - 57.0) / 1.2)
    ra = 1 - ramp(t, 57.2, 58.2)
    if ra > 0:
        g = Image.new("L", (RW, RH), 0)
        rr *= S
        ImageDraw.Draw(g).ellipse([RW / 2 - rr, 250 * S - rr, RW / 2 + rr, 250 * S + rr], outline=int(200 * ra), width=15)
        img.paste(ORANGE, (0, 0), g.filter(ImageFilter.GaussianBlur(18)))
    pop(img, "EchoGesture", W / 2, 250, 88, t, 57.0, None, anchor="m", glow=ORANGE, sweep=True)
    pop(img, "Sign in, speech out.  Speech in, sign out.", W / 2, 336, 28, t, 57.6, None, color=AMBER, weight="Regular", anchor="m")
    pop(img, "PerrydaPlatypus  ·  A Aswanth Raj  ·  V. Nikhil  ·  VIT Vellore", W / 2, 450, 22, t, 58.6, None, color=MUTED, weight="Regular", anchor="m")
    pop(img, "github.com/aswanth-07/PerrydaPlatypus", W / 2, 488, 22, t, 58.9, None, color=CREAM, anchor="m")
    k = ramp(t, 62.2, 63.0)
    if k > 0:
        img = Image.blend(img, canvas(), k)
    return img


SCENES = [
    (0.0, 6.0, sc_open, None),
    (6.0, 8.0, sc_logo, "through"),
    (8.0, 16.5, sc_talk1, "dz"),
    (16.5, 24.5, sc_talk2, "dz"),
    (24.5, 29.3, sc_reply, "dz"),
    (29.3, 36.8, sc_teach, "dz"),
    (36.8, 40.0, sc_isl, "dz"),
    (40.0, 47.0, sc_more, "dz"),
    (47.0, 51.0, sc_sees, "dz"),
    (51.0, 57.0, sc_who, "dz"),
    (57.0, 63.0, sc_outro, "through"),
]
TR = 0.5


def frame_old(t):
    for i, (a, b, fn, tr) in enumerate(SCENES):
        if not (a <= t < b):
            continue
        img = fn(t)
        if tr and i > 0 and t - a < TR:
            prev = SCENES[i - 1][2](min(t, a - 1e-3))
            img = fx.transition(prev, img, (t - a) / TR, RW, RH)
        return img
    return canvas()


SHIFT = 5.0          # the opening clip grew by 5 s (10 beats); everything after it moves with it
TOTAL = 68.0


def frame(T):
    if T < 8.0:
        return frame_old(T)
    if T < 21.5:
        img = sc_talk1(T)
        if T - 8.0 < TR:
            img = fx.transition(sc_logo(8.0 - 1e-3), img, (T - 8.0) / TR, RW, RH)
        return img
    if T < 21.5 + TR:
        return fx.transition(sc_talk1(21.5 - 1e-3), sc_talk2(T - SHIFT), (T - 21.5) / TR, RW, RH)
    return frame_old(T - SHIFT)


def cues():
    phone = [("p_friday.wav", 10.2), ("p_surgery.wav", 12.95), ("p_hospital.wav", 15.45), ("p_when.wav", 17.7),
             ("p_arrive.wav", 19.7), ("p_tomorrow.wav", 22.65), ("p_meet.wav", 25.4), ("p_noon.wav", 28.15),
             ("p_goodmorning.wav", 43.35)]
    return dict(total=TOTAL, voice=[[f, t, "phone"] for f, t in phone], taps=[],
                whoosh=[8.0, 21.5, 29.5, 34.3, 41.8, 45.0, 52.0, 56.0],
                pops=[t for _, t in phone])


def main():
    if "--preview" in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index("--preview") + 1].split(",")]
        ims = [frame(t).resize((640, 360), Image.LANCZOS) for t in ts]
        sheet = Image.new("RGB", (640 * 3, 360 * ((len(ims) + 2) // 3)), (40, 40, 40))
        for i, im in enumerate(ims):
            ImageDraw.Draw(im).text((8, 336), f"{ts[i]:.1f}s", font=fz(16), fill=(255, 255, 0))
            sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
        sheet.save(OUT)
        print("preview", OUT)
        return
    json.dump(cues(), open(f"{VID}/cues8.json", "w"), indent=1)
    n = int(TOTAL * FPS)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{RW}x{RH}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film",
                          "-pix_fmt", "yuv420p", OUT], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(frame(i / FPS).tobytes())
        if i % 250 == 0:
            print(f"{i}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    print("video", OUT)


if __name__ == "__main__":
    main()
