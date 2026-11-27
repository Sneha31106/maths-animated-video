# What Does a Derivative Mean?

Editable source for a 16:9 animated explainer using the original voice-over.
The renderer produces 1920×1080 H.264 video, preserves the source AAC audio,
and creates `captions.srt` from the timestamped transcript.

## Rebuild

Requires Python 3.13+, FFmpeg with `libx264`, and the macOS Arial system font.

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python transcribe.py /path/to/final-maths-vid.m4a
.venv/bin/python render.py --audio /path/to/final-maths-vid.m4a
```

The transcription runs locally with `Systran/faster-whisper-small.en`; the
first run downloads its model if it is not already cached. `transcript.json`
contains word-level start and end times. The renderer applies a small set of
documented recognition corrections for the presenter's name, math vocabulary,
and a few clearly garbled words. Review the transcript and captions against
the recording before changing or redistributing them.

## Files

- `transcribe.py` — local transcription and word-level timing.
- `transcript.json` — corrected transcript and word-level timestamps.
- `render.py` — procedural graphics, animation, captions, and MP4 export.
- `captions.srt` — timed caption sidecar.
- `project_credits.txt` — asset and AI disclosure details.
- `final-maths-derivative.mp4` — final video.
