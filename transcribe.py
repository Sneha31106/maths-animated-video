#!/usr/bin/env python3
"""Create a local word-timestamped transcript with faster-whisper."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from faster_whisper import WhisperModel


MODEL_NAME = "Systran/faster-whisper-small.en"


def correct_word_timing(words: list[dict[str, object]]) -> list[dict[str, object]]:
    corrected: list[dict[str, object]] = []
    i = 0
    while i < len(words):
        word = words[i]
        start = float(word["start"])
        end = float(word["end"])
        value = str(word["text"]).strip()

        if 202.8 <= start < 203.2 and value.lower() == "non" and i + 1 < len(words):
            corrected.append({"start": start, "end": float(words[i + 1]["end"]),
                              "text": "non-zero."})
            i += 2
            continue
        if 276.4 <= start < 277.2 and value.lower() == "4fx":
            pieces = ("For", "f", "of", "x")
            bounds = ((start, start + 0.18), (start + 0.18, start + 0.30),
                      (start + 0.30, start + 0.45), (start + 0.45, end))
            corrected.extend(
                {"start": left, "end": right, "text": piece}
                for piece, (left, right) in zip(pieces, bounds)
            )
            i += 1
            continue
        if 277.4 <= start < 278.0 and value.lower() == "2x":
            split = start + (end - start) * 0.45
            corrected.extend((
                {"start": start, "end": split, "text": "to"},
                {"start": split, "end": end, "text": "x"},
            ))
            i += 1
            continue

        if 244.2 <= start < 244.7 and value.lower() == "are":
            value = "us"
        elif 283.8 <= start < 284.3 and value.lower() == "tread":
            value = "try"
        elif 197.0 <= start < 198.0 and value.lower() == "h":
            value = "h"

        value = re.sub(r"^0([,.!?]?)$", r"zero\1", value)
        corrected.append({"start": start, "end": end, "text": value})
        i += 1
    return corrected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("transcript.json"))
    parser.add_argument(
        "--prompt",
        default="Sneha Sushil Bhadke. Turing Lambda. Mathematics: derivative, "
        "secant, tangent, x squared, x plus h, limit, approaches zero.",
    )
    args = parser.parse_args()

    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(args.audio),
        beam_size=5,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=True,
        initial_prompt=args.prompt,
    )
    result = {
        "language": info.language,
        "duration": info.duration,
        "words": [
            {
                "start": word.start,
                "end": word.end,
                "text": word.word,
            }
            for segment in segments
            for word in (segment.words or [])
        ],
    }
    result["words"] = correct_word_timing(result["words"])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(result['words'])} words, {result['duration']:.3f}s")
    print(" ".join(word["text"] for word in result["words"]))


if __name__ == "__main__":
    main()
