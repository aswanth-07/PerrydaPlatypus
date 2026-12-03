"""Original song + mix for the EchoGesture demo video.

104 bpm, C major, I-V-vi-IV. Piano intro, beat drops on the logo at 12.0 s, groove through the demo, lifts on every
feature card, warm half-time section for "who it's for", final hit on the outro logo, resolves and rings out.
The music ducks under every voice line. Also mixes UI taps, whooshes on cards and soft caption pops.

Usage: song.py <vid_dir> <cues.json> <out.wav>
"""
import json
import sys
import wave

import numpy as np

SR = 48000
BPM = 120
BEAT = 60 / BPM
BAR = 4 * BEAT
DROP = 6.0
rng = np.random.default_rng(7)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def lp(a, cutoff):
    """One-pole low-pass, vectorised enough for our lengths."""
    k = np.exp(-2 * np.pi * cutoff / SR)
    f = np.fft.rfft(a)
    fr = np.fft.rfftfreq(len(a), 1 / SR)
    return np.fft.irfft(f / (1 + (fr / cutoff) ** 2) ** 0.5, len(a)).astype(np.float32) if k else a


def band(a, lo, hi):
    f = np.fft.rfft(a)
    fr = np.fft.rfftfreq(len(a), 1 / SR)
    g = np.clip((fr - lo * 0.6) / (lo * 0.4 + 1e-9), 0, 1) * np.clip((hi * 1.4 - fr) / (hi * 0.4), 0, 1)
    return np.fft.irfft(f * g, len(a)).astype(np.float32)


def env_adsr(n, a, d, s, r):
    t = np.arange(n) / SR
    dur = n / SR
    e = np.where(t < a, t / max(a, 1e-4), np.maximum(s, 1 - (1 - s) * (t - a) / max(d, 1e-4)))
    e = np.where(t > dur - r, e * np.clip((dur - t) / max(r, 1e-4), 0, 1), e)
    return e.astype(np.float32)


def piano(freq, dur, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 2.5)
         + 0.25 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 4) + 0.1 * np.sin(2 * np.pi * 4.01 * freq * t) * np.exp(-t * 6))
    e = np.exp(-t * (1.6 + freq / 900)) * np.minimum(1, t / 0.003)
    return (s * e * amp * 0.5).astype(np.float32)


def pad(freq, dur, amp=1.0, bright=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.zeros(n, np.float32)
    for det, ph in ((1.0, 0), (1.004, 1.3), (0.996, 2.1), (2.0, 0.7), (0.5, 0.2)):
        w = 0.5 if det == 2.0 else (0.6 if det == 0.5 else 1.0)
        s += w * np.sin(2 * np.pi * freq * det * t + ph) * (bright if det == 2.0 else 1)
    return (s * env_adsr(n, min(0.6, dur / 3), 0.3, 0.85, min(0.9, dur / 2)) * amp * 0.18).astype(np.float32)


def lead(freq, dur, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    ph = 2 * np.pi * freq * np.cumsum(vib) / SR
    s = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
    return (s * env_adsr(n, 0.02, 0.15, 0.7, 0.12) * amp * 0.22).astype(np.float32)


def bass(freq, dur, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t) + 0.1 * np.sin(2 * np.pi * 3 * freq * t)
    return (s * env_adsr(n, 0.008, 0.12, 0.6, 0.05) * amp * 0.45).astype(np.float32)


def kick(amp=1.0):
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 45 + 95 * np.exp(-t * 28)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7.5)
    s += 0.25 * np.exp(-t * 150) * rng.standard_normal(n)
    return (s * amp * 0.9).astype(np.float32)


def clap(amp=1.0):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 900, 5000)
    e = np.exp(-t * 22) * (1 + 0.6 * (np.sin(2 * np.pi * 90 * t) > 0) * (t < 0.03))
    s2 = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.4
    return ((s * e + s2) * amp * 0.45).astype(np.float32)


def hat(amp=1.0, open_=False):
    n = int((0.22 if open_ else 0.05) * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 7000, 16000)
    return (s * np.exp(-t * (14 if open_ else 80)) * amp * 0.22).astype(np.float32)


def crash(amp=1.0):
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 4000, 15000)
    return (s * np.exp(-t * 2.2) * amp * 0.2).astype(np.float32)


def riser(dur, amp=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 1500, 9000)
    tone = np.sin(2 * np.pi * np.cumsum(200 + 900 * (t / dur) ** 2) / SR) * 0.3
    return ((s + tone) * (t / dur) ** 2.2 * amp * 0.35).astype(np.float32)


def whoosh(amp=1.0):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 400, 5000)
    e = np.sin(np.pi * np.clip(t / 0.5, 0, 1)) ** 2
    return (s * e * amp * 0.3).astype(np.float32)


def impact(amp=1.0):
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-t * 10)) / SR) * np.exp(-t * 3)
    return (s * amp * 0.9).astype(np.float32) + crash(0.8)[:n]


def tap():
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    s = band(rng.standard_normal(n).astype(np.float32), 1500, 6000) * np.exp(-t * 120) * 0.25
    return (s + np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 90) * 0.08).astype(np.float32)


def pop():
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (880 + 400 * np.exp(-t * 40)) * t) * np.exp(-t * 35) * 0.08).astype(np.float32)


PROG = [  # (bass root, chord tones) D A Bm G
    (38, [62, 66, 69, 74]), (45, [61, 64, 69, 73]), (47, [62, 66, 71, 74]), (43, [62, 67, 71, 74])]
HOOK = [  # (beat offset in the 4-bar phrase, midi, beats)
    (0, 76, 1), (1, 79, 1), (2, 76, 0.5), (2.5, 74, 0.5), (3, 72, 1),
    (4, 74, 1), (5, 71, 0.5), (5.5, 74, 0.5), (6, 79, 2),
    (8, 72, 0.5), (8.5, 76, 0.5), (9, 81, 1), (10, 79, 1), (11, 76, 1),
    (12, 77, 1), (13, 76, 1), (14, 72, 1), (15, 74, 1)]


def build_song(total):
    out = np.zeros(int((total + 3) * SR), np.float32)

    def add(sig, t, g=1.0):
        if t < 0:
            sig = sig[int(-t * SR):]
            t = 0
        i = int(t * SR)
        j = min(len(out), i + len(sig))
        if j > i:
            out[i:j] += sig[: j - i] * g

    # bar grid aligned so a bar starts exactly on the drop
    first = DROP - 3 * BAR
    bars = int((total - first) / BAR) + 1
    for b in range(bars):
        t0 = first + b * BAR
        if t0 >= total:
            break
        root, chord = PROG[b % 4]
        sec = ("intro" if t0 < DROP - 1e-6 else "groove" if t0 < 28 - 1e-6 else "lift" if t0 < 52 - 1e-6
               else "warm" if t0 < 61.9 else "final")
        ending = t0 >= 65.9
        if ending:
            root, chord = PROG[0]
        # intro: piano arpeggios, pad sneaks in
        if sec == "intro":
            if t0 >= 0:
                for k, m in enumerate([chord[0], chord[1], chord[2], chord[3], chord[2], chord[1], chord[2], chord[3]]):
                    add(piano(midi(m), 1.6, 0.55), t0 + k * BEAT / 2)
                if t0 >= 2:
                    for m in chord[:3]:
                        add(pad(midi(m), BAR + 0.4, 0.5 * min(1, (t0 - 2) / 3)), t0)
            continue
        # chords
        pad_amp = {"groove": 0.7, "lift": 0.85, "warm": 1.0, "final": 1.0}[sec]
        for m in chord[:3]:
            add(pad(midi(m), (4.5 if ending else BAR + 0.3), pad_amp, 1.3 if sec == "lift" else 1.0), t0)
        # piano comp
        if sec in ("groove", "lift", "warm") or (sec == "final" and not ending):
            for k in range(8):
                if sec == "warm" and k % 2:
                    continue
                m = chord[(0, 2, 1, 3, 2, 1, 3, 2)[k]]
                add(piano(midi(m), 1.2, 0.35 if sec != "warm" else 0.5), t0 + k * BEAT / 2)
        if ending:
            for m in chord + [chord[0] + 12]:
                add(piano(midi(m), 4.5, 0.6), t0)
            add(bass(midi(root), 4.0, 0.8), t0)
            continue
        # bass
        if sec in ("groove", "lift", "final"):
            for k in range(8):
                add(bass(midi(root), BEAT / 2 * 0.9, 0.75 if k % 2 == 0 else 0.5), t0 + k * BEAT / 2)
        else:
            add(bass(midi(root), BAR * 0.95, 0.6), t0)
        # drums
        if sec in ("groove", "lift", "final"):
            for k in range(4):
                add(kick(1.0), t0 + k * BEAT)
                if k in (1, 3):
                    add(clap(1.0 if sec != "groove" else 0.85), t0 + k * BEAT)
            for k in range(8):
                add(hat(0.8 if k % 2 else 0.5), t0 + k * BEAT / 2)
                if sec == "lift" and k % 2 == 1:
                    add(hat(0.5, open_=True), t0 + k * BEAT / 2)
        elif sec == "warm":
            add(kick(0.8), t0)
            add(kick(0.6), t0 + 2.5 * BEAT)
            add(clap(0.5), t0 + 2 * BEAT)
        # hook melody: in the lift and the final section, once per 4-bar phrase
        if sec in ("lift", "final", "warm") and b % 4 == 0:
            g = 1.0 if sec != "warm" else 0.75
            for off, m, beats in HOOK:
                tt = t0 + off * BEAT
                if tt < (52 if sec == "lift" else total - 4):
                    add(lead(midi(m + 2), beats * BEAT * 0.95, g), tt)
    # transitions
    add(riser(2.0, 1.0), DROP - 2.0)
    add(impact(1.0), DROP)
    add(riser(1.4, 0.6), 28 - 1.4)
    add(crash(0.9), 28)
    add(crash(0.7), 45)
    add(impact(0.9), 62.0)
    add(riser(1.8, 0.7), 62.0 - 1.8)
    # gentle reverb
    wet = np.zeros_like(out)
    for d, g in ((0.029, 0.3), (0.061, 0.24), (0.107, 0.18), (0.163, 0.13), (0.251, 0.09), (0.37, 0.06)):
        s = int(d * SR)
        wet[s:] += out[:-s] * g
    out = out + wet
    t = np.arange(len(out)) / SR
    out *= np.clip((total + 0.3 - t) / 3.5, 0, 1)
    return out[: int(total * SR)]


def read_wav(path):
    with wave.open(path, "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        sr = w.getframerate()
    if sr != SR:
        x = np.linspace(0, len(a) - 1, int(len(a) * SR / sr))
        a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
    env = np.abs(a) > 0.01
    if env.any():
        a = a[max(np.argmax(env) - int(0.01 * SR), 0): len(a) - np.argmax(env[::-1]) + int(0.04 * SR)]
    return a


def main():
    vid, cues_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    cues = json.load(open(cues_path))
    total = cues["total"]
    n = int(total * SR)
    music = build_song(total)
    voice = np.zeros(n, np.float32)
    fx = np.zeros(n, np.float32)

    def add(buf, sig, t, g=1.0):
        i = int(t * SR)
        j = min(n, i + len(sig))
        if j > i:
            buf[i:j] += sig[: j - i] * g

    duck = np.ones(n, np.float32)
    for f, t, kind in cues["voice"]:
        a = read_wav(f"{vid}/{f}")
        if kind == "phone":
            a = band(a, 320, 7500) * 1.5
        add(voice, a, t, 0.62)
        i0, i1 = int((t - 0.12) * SR), int((t + len(a) / SR + 0.25) * SR)
        duck[max(i0, 0):min(i1, n)] = 0.32
    # smooth the ducking
    k = int(0.12 * SR)
    duck = np.convolve(duck, np.ones(k) / k, mode="same").astype(np.float32)
    for t in cues.get("taps", []):
        add(fx, tap(), t)
    for t in cues.get("whoosh", []):
        add(fx, whoosh(0.8), t - 0.25)
    for t in cues.get("pops", []):
        add(fx, pop(), t)
    m = music * duck
    m = m / max(np.abs(m).max(), 1e-6) * 0.62
    mix = m + voice + fx
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    mix = mix / max(np.abs(mix).max(), 1e-6) * 0.93
    st = np.stack([mix, mix], 1)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(st, -1, 1) * 32767).astype(np.int16).tobytes())
    print("song + mix", out_path, round(n / SR, 2), "s")


if __name__ == "__main__":
    main()
