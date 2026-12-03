"""Put the Qwen3-TTS voice into the final demo video: rebuilds only the audio (song + voice + effects) and swaps it
into ../EchoGesture_demo_final.mp4. The picture is copied as it is, so nothing is re-rendered.

  python rebuild_audio.py                    # voices from ../build/voices_qwen/  -> ../EchoGesture_demo_final_qwen.mp4
  python rebuild_audio.py --voices DIR       # another folder of p_*.wav files
  python rebuild_audio.py --no-phone-filter  # keep the voice full-range instead of the phone-speaker sound

Needs: Python 3.11+, numpy, ffmpeg on PATH.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
BUILD = HERE.parent / "build"
VIDEO = HERE.parent / "EchoGesture_demo_final.mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default=str(BUILD / "voices_qwen"))
    ap.add_argument("--out", default=str(HERE.parent / "EchoGesture_demo_final_qwen.mp4"))
    ap.add_argument("--no-phone-filter", action="store_true")
    a = ap.parse_args()
    voices = pathlib.Path(a.voices)
    cues = json.loads((BUILD / "cues8.json").read_text(encoding="utf-8"))
    missing = [f for f, _, _ in cues["voice"] if not (voices / f).exists()]
    if missing:
        sys.exit(f"missing voice clips in {voices}: {missing}\nRun generate_voices.py first.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f, _, _ in cues["voice"]:
            shutil.copy(voices / f, tmp / f)
        if a.no_phone_filter:
            cues["voice"] = [[f, t, "room"] for f, t, _ in cues["voice"]]
        (tmp / "cues.json").write_text(json.dumps(cues), encoding="utf-8")
        wav = tmp / "audio.wav"
        subprocess.run([sys.executable, str(BUILD / "song8.py"), str(tmp), str(tmp / "cues.json"), str(wav)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(VIDEO), "-i", str(wav), "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", a.out], check=True)
    print("done:", a.out)


if __name__ == "__main__":
    main()
