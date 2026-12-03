"""Voice the demo video's spoken words with Qwen3-TTS (the same voice as the narrator of the first demo video).

Each line in lines.json becomes one WAV in ../build/voices_qwen/ (48 kHz, mono, 16-bit, silence trimmed),
named exactly as the video's audio mix expects (p_friday.wav, p_surgery.wav, ...).

Two ways to plug in your Qwen3-TTS setup; use whichever matches how you ran it for the first video:

  1. A command you already use. {text} and {out} are filled in for every line:
       python generate_voices.py --cmd "python my_qwen_tts.py --text \"{text}\" --out \"{out}\""

  2. Python: fill in synthesize() below with the same model, voice/speaker and settings you used, then run
       python generate_voices.py

Then rebuild the video's audio:  python rebuild_audio.py
Needs: Python 3.11+, ffmpeg on PATH.
"""
import argparse
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "build" / "voices_qwen"


def synthesize(text: str, out_path: pathlib.Path) -> None:
    """Write `text` spoken by Qwen3-TTS to `out_path` (any WAV format; it is converted afterwards).

    Fill this in with the code you used for the first demo video's narrator: load the same Qwen3-TTS model,
    select the same voice/speaker, and save the waveform to out_path. Keep the voice neutral and clear: these
    are single caption words spoken by the phone, so no emotion or emphasis prompt is needed.
    """
    raise NotImplementedError(
        "Fill in synthesize() with your Qwen3-TTS call, or run with --cmd \"<your command with {text} and {out}>\"")


def run_cmd(template: str, text: str, out_path: pathlib.Path) -> None:
    cmd = template.format(text=text, out=str(out_path))
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0 or not out_path.exists():
        sys.exit(f"the TTS command failed for {text!r}:\n  {cmd}")


def clean(src: pathlib.Path, dst: pathlib.Path) -> None:
    """48 kHz mono 16-bit, leading/trailing silence trimmed, peak-normalised: the format the mix expects."""
    af = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02,"
          "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse,"
          "dynaudnorm=f=150:g=15")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, "-ar", "48000", "-ac", "1",
                    "-c:a", "pcm_s16le", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", help='your TTS command, with {text} and {out} placeholders')
    a = ap.parse_args()
    lines = json.loads((HERE / "lines.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for ln in lines:
            raw = pathlib.Path(tmp) / ("raw_" + ln["file"])
            if a.cmd:
                run_cmd(a.cmd, ln["text"], raw)
            else:
                synthesize(ln["text"], raw)
            clean(raw, OUT_DIR / ln["file"])
            print(f"{ln['file']:22s} \"{ln['text']}\"  (heard at {ln['at_seconds']:.2f} s)")
    print(f"\n{len(lines)} voice clips in {OUT_DIR}\nNext: python rebuild_audio.py")


if __name__ == "__main__":
    main()
