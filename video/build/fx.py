"""Motion layer for the EchoGesture cut: 3D phone tilts, letter-by-letter titles with a light sweep, words that fly
out of the app's caption, and motion-blurred zoom transitions with a warm light flash. Works at 1080p (RW x RH)."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def out_back(x, s=1.4):
    """Ease out with a small overshoot: settles like a real object."""
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + x * x * ((s + 1) * x + s)


# ---------------------------------------------------------------- 3D tilt

def _persp_coeffs(src, dst):
    """Coefficients for Image.PERSPECTIVE mapping output points dst -> input points src."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def tilt(im, yaw_deg, pitch_deg=0.0, depth=0.42):
    """The image as a card turned about its vertical (yaw) and horizontal (pitch) axes. Returns RGBA, same size, centred."""
    if abs(yaw_deg) < 0.05 and abs(pitch_deg) < 0.05:
        return im.convert("RGBA")
    w, h = im.size
    a, p = math.radians(yaw_deg), math.radians(pitch_deg)
    hx = w / 2 * math.cos(a)
    ky = math.sin(a) * depth          # near side taller, far side shorter
    kp = math.sin(p) * depth
    vy = h / 2 * math.cos(p)
    cx, cy = w / 2, h / 2
    dst = [(cx - hx * (1 - kp), cy - vy * (1 + ky)), (cx + hx * (1 - kp), cy - vy * (1 - ky)),
           (cx + hx * (1 + kp), cy + vy * (1 - ky)), (cx - hx * (1 + kp), cy + vy * (1 + ky))]
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    rgba = im.convert("RGBA")
    return rgba.transform((w, h), Image.PERSPECTIVE, _persp_coeffs(src, dst), resample=Image.BICUBIC)


# ---------------------------------------------------------------- letters

class Type:
    """Renders text glyph by glyph so each letter can animate on its own."""

    def __init__(self, font_fn):
        self.font_fn = font_fn
        self.cache = {}

    def glyphs(self, s, size, weight="Bold"):
        k = (s, size, weight)
        if k in self.cache:
            return self.cache[k]
        f = self.font_fn(size, weight)
        d = ImageDraw.Draw(Image.new("L", (1, 1)))
        asc, desc = f.getmetrics()
        out, x = [], 0.0
        for i, ch in enumerate(s):
            adv = d.textlength(s[:i + 1], font=f) - d.textlength(s[:i], font=f)
            if ch.strip():
                m = Image.new("L", (int(adv + size), asc + desc + size // 2), 0)
                ImageDraw.Draw(m).text((size // 4, size // 4), ch, font=f, fill=255)
                out.append((x, m))
            x += adv
        self.cache[k] = (out, x, asc + desc)
        return self.cache[k]

    def width(self, s, size, weight="Bold"):
        return self.glyphs(s, size, weight)[1]

    def draw(self, img, s, x, y, size, t, t0, t1=None, color=(255, 255, 255), weight="Bold", anchor="l",
             stagger=0.028, dur=0.55, rise=0.42, glow=None, sweep=False, out_dur=0.3):
        """Letters rise, unfold and fade in one after another; the line fades out together at t1.
        sweep: a bright band runs across the line once it is in. (x, y) is the left/centre of the line's middle."""
        if t < t0:
            return
        glyphs, total_w, line_h = self.glyphs(s, size, weight)
        k_out = 1.0 if t1 is None else 1 - ease((t - (t1 - out_dur)) / out_dur)
        if k_out <= 0.003:
            return
        ox = x - (total_w / 2 if anchor == "m" else total_w if anchor == "r" else 0)
        oy = y - line_h / 2 - size // 4
        mask = Image.new("L", (int(total_w + size * 2), line_h + size), 0)
        for i, (gx, m) in enumerate(glyphs):
            k = (t - t0 - i * stagger) / dur
            if k <= 0:
                continue
            kk = out_back(k, 1.2) if k < 1 else 1.0
            a = min(1.0, k * 1.6) * k_out
            dy = (1 - kk) * size * rise
            sc = 0.86 + 0.14 * min(kk, 1.0)
            g = m if abs(sc - 1) < 1e-3 else m.resize((max(1, int(m.width * sc)), max(1, int(m.height * sc))), Image.BICUBIC)
            if a < 1:
                g = g.point(lambda v, a=a: int(v * a))
            px = int(gx + (m.width - g.width) / 2)
            py = int(dy + (m.height - g.height) / 2 + size * 0.5)
            mask.paste(g, (px, py), g)
        X, Y = int(ox), int(oy - size * 0.5)
        if glow:
            gl = mask.filter(ImageFilter.GaussianBlur(size * 0.38)).point(lambda v: int(v * 0.6))
            img.paste(glow, (X, Y), gl)
        img.paste(color, (X, Y), mask)
        if sweep:
            # one bright band crossing the settled line
            ts = t0 + len(glyphs) * stagger + dur
            u = (t - ts) / 0.9
            if 0 < u < 1:
                arr = np.zeros((mask.height, mask.width), np.float32)
                xs = np.arange(mask.width)[None, :]
                ys = np.arange(mask.height)[:, None]
                c = -0.3 * mask.width + u * 1.6 * mask.width
                band = np.exp(-(((xs - c) + 0.35 * ys) / (size * 0.9)) ** 2)
                arr = (band * (np.asarray(mask, np.float32) / 255.0) * 200).clip(0, 255).astype(np.uint8)
                img.paste((255, 250, 235), (X, Y), Image.fromarray(arr))


# ---------------------------------------------------------------- transitions

def zoom_blur(img, z0, z1, W, H, cx=None, cy=None, n=5):
    """Average of n zoomed copies between z0 and z1: a fast push with motion blur."""
    cx = W / 2 if cx is None else cx
    cy = H / 2 if cy is None else cy
    acc = None
    for i in range(n):
        z = z0 + (z1 - z0) * i / max(n - 1, 1)
        im = img if abs(z - 1) < 1e-4 else img.transform((W, H), Image.AFFINE, (1 / z, 0, cx - cx / z, 0, 1 / z, cy - cy / z),
                                                         resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        a = np.asarray(im, np.float32)
        acc = a if acc is None else acc + a
    return Image.fromarray((acc / n).clip(0, 255).astype(np.uint8))


_LEAK = {}


def light_leak(W, H, color=(255, 140, 60)):
    k = (W, H, color)
    if k not in _LEAK:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        g = np.exp(-(((x - W * 0.72) / (W * 0.45)) ** 2 + ((y - H * 0.35) / (H * 0.55)) ** 2))
        g += 0.6 * np.exp(-(((x - W * 0.2) / (W * 0.3)) ** 2 + ((y - H * 0.8) / (H * 0.4)) ** 2))
        _LEAK[k] = (np.clip(g, 0, 1)[..., None] * np.array(color, np.float32)[None, None]).astype(np.float32)
    return _LEAK[k]


def transition(prev, cur, k, W, H):
    """Out: the old shot pushes forward with motion blur. In: the new one settles from slightly closer.
    A warm light flash peaks in the middle, so the cut reads as one movement."""
    e = ease(k)
    a = zoom_blur(prev, 1.0 + 0.10 * e, 1.0 + 0.22 * e, W, H, n=4 if e > 0.05 else 1)
    b = zoom_blur(cur, 1.08 - 0.08 * e, 1.0 + 0.0 * e, W, H, n=3 if e < 0.95 else 1)
    out = np.asarray(a, np.float32) * (1 - e) + np.asarray(b, np.float32) * e
    flash = math.sin(math.pi * min(max(k, 0), 1)) ** 2 * 0.28
    out = out + light_leak(W, H) * flash
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))
