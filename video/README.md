# EchoGesture demo video

**[`EchoGesture_demo_final.mp4`](EchoGesture_demo_final.mp4)**: the final demo video, 1:08, 1920 × 1080, 25 fps.

| Time | Scene | Footage |
|---|---|---|
| 0:00 | "Millions of people speak with their hands." | WLASL and INCLUDE dataset signers, one at a time |
| 0:06 | EchoGesture logo, on the music's drop | |
| 0:08 | Live captions: friday · surgery · hospital · when · arrive | our own screen recording of the app |
| 0:21 | "Any signer.": tomorrow · meet · noon | our own screen recording of the app |
| 0:29 | Two-way: a reply signed back from real signers | the app on an emulator (latest build) |
| 0:34 | Teach a sign: "Good Morning" in Indian Sign Language | the app on a Galaxy S26 (earlier recording) |
| 0:45 | Learn it · Look it up · Name any video | the app (emulator and S26) |
| 0:52 | Private by design: "It reads points, not faces." | WLASL signer with the app's keypoints |
| 0:56 | "For everyone who speaks with their hands, and everyone who wants to listen." | dataset signers |
| 1:02 | Logo, team, repository | |

The spoken caption words currently use a stand-in voice; [`qwen_tts/`](qwen_tts/) re-voices them with Qwen3-TTS
(same voice as the first demo's narrator) and rebuilds the audio in one command.

## What else is here

- [`guides/EchoGesture_conversation_guide.mp4`](guides/EchoGesture_conversation_guide.mp4): how to film the one-take
  "How are you?" conversation (setup, script, signs, take tips).
- [`guides/EchoGesture_sign_guide.mp4`](guides/EchoGesture_sign_guide.mp4): how to sign and film the "EchoGesture"
  name sign for the Teach scene.
- [`RECORDING_BRIEF.md`](RECORDING_BRIEF.md): the same, written out.
- [`qwen_tts/`](qwen_tts/): the Qwen3-TTS kit (lines to voice, generator, audio rebuild).
- [`build/`](build/): everything the video is made from.

## Rebuilding the video

Needs Python 3.11+ with `numpy` and `pillow`, and `ffmpeg` on PATH. Run from `video/build/`:

```bash
# 1. picture: renders every frame natively at 1080p (about 10-15 min on a laptop CPU)
python cut8.py . <VIT_Vellore_PerrydaPlatypus_Demo.mp4> video_noaudio.mp4

# 2. sound: music, voice clips (voices/ or voices_qwen/) and effects, from cues8.json
python song8.py voices cues8.json audio.wav

# 3. together
ffmpeg -i video_noaudio.mp4 -i audio.wav -c:v copy -c:a aac -b:a 256k -shortest EchoGesture_demo_final.mp4
```

`<VIT_Vellore_PerrydaPlatypus_Demo.mp4>` is the first demo video (the 2:32 release copy). The dataset signers,
the Teach "Good Morning" clip and the Videos screen are taken from it.

| File | What it does |
|---|---|
| `cut8.py` | the edit: scenes, timings, layout, and where each clip comes from |
| `fx.py` | the motion: letter-by-letter titles with a light sweep, 3D phone tilt, motion-blurred transitions |
| `song8.py` | the original music (120 bpm, D major) and the mix; ducks the music under every spoken word |
| `cues8.json` | when each voice clip and sound effect plays |
| `guide.py`, `convo_guide.py` | the two how-to videos in `guides/` |
| `inputs/` | our two screen recordings and the emulator recordings of the latest app |
| `voices/` | the stand-in voice clips the current final uses |

## Notes

- The two caption recordings were not made in airplane mode, so the video says "Recorded on our phone · runs fully
  on the device" under them rather than claiming airplane mode.
- Dataset footage: WLASL (C-UDA, research use) and INCLUDE (CC BY 4.0), as in the main README's licence notes.
