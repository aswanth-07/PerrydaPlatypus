# Re-voicing the demo video with Qwen3-TTS

The final demo video ([`../EchoGesture_demo_final.mp4`](../EchoGesture_demo_final.mp4)) speaks 9 caption words aloud, the
way the phone does. Right now they use a stand-in voice (Windows "Zira"), because Qwen3-TTS is not installed on the
laptop the video was cut on. This kit puts the **same Qwen3-TTS voice as the narrator of the first demo video** in
their place. Only the audio is rebuilt; the picture is not re-rendered.

## What to voice

[`lines.json`](lines.json): one clip per line, single words, neutral and clear, like a phone reading a caption.

| File | Text | Heard at |
|---|---|---|
| `p_friday.wav` | friday | 0:10.2 |
| `p_surgery.wav` | surgery | 0:13.0 |
| `p_hospital.wav` | hospital | 0:15.5 |
| `p_when.wav` | when | 0:17.7 |
| `p_arrive.wav` | arrive | 0:19.7 |
| `p_tomorrow.wav` | tomorrow | 0:22.7 |
| `p_meet.wav` | meet | 0:25.4 |
| `p_noon.wav` | noon | 0:28.2 |
| `p_goodmorning.wav` | good morning | 0:43.4 |

## Steps

Needs Python 3.11+, `numpy`, and `ffmpeg` on PATH, plus your Qwen3-TTS setup.

1. **Generate the clips.** Either point the script at the command you already use (`{text}` and `{out}` are filled
   in for each line):
   ```bash
   python generate_voices.py --cmd "python my_qwen_tts.py --text \"{text}\" --out \"{out}\""
   ```
   or fill in `synthesize()` in [`generate_voices.py`](generate_voices.py) with the same model, voice/speaker and
   settings you used for the first video, and run `python generate_voices.py`.
   Clips land in `../build/voices_qwen/`, converted to 48 kHz mono and trimmed.

   You can also make the 9 files any way you like (same names) and drop them in `../build/voices_qwen/`.

2. **Rebuild the audio and the video:**
   ```bash
   python rebuild_audio.py
   ```
   Output: `../EchoGesture_demo_final_qwen.mp4`, the same picture with the Qwen3 voice.
   By default the voice gets a light phone-speaker sound (it is the phone talking). For the full-range voice:
   `python rebuild_audio.py --no-phone-filter`.

3. Check it, then replace `../EchoGesture_demo_final.mp4` with it if it sounds right.

## How the audio is built

[`../build/song8.py`](../build/song8.py) composes the music (120 bpm, D major, drop on the logo at 0:06), places each
voice clip at its time from [`../build/cues8.json`](../build/cues8.json), ducks the music under every word, and adds the
transition whooshes. `rebuild_audio.py` runs it with your clips and swaps the result into the video.
