#!/usr/bin/env python3
"""Generate unfiltered Kokoro voice comparisons for VoxType."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline


def synthesize(pipeline: KPipeline, text: str, voice: str) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=1.0):
        chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        raise RuntimeError(f"Kokoro não produziu áudio para {voice}")
    return np.concatenate(chunks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument(
        "--voice",
        action="append",
        help="comparação no formato ARQUIVO.wav=VOICE (pode ser repetida)",
    )
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.threads < 1:
        parser.error("--threads deve ser positivo")
    torch.set_num_threads(args.threads)
    pipeline = KPipeline(
        lang_code="p",
        repo_id="hexgrad/Kokoro-82M",
        device="cpu",
    )

    comparisons = {
        "kokoro-dora-pt.wav": "pf_dora",
        "kokoro-alpha-jp-pt.wav": "jf_alpha",
    }
    if args.voice:
        comparisons = {}
        for value in args.voice:
            filename, separator, voice = value.partition("=")
            if not separator or not filename.endswith(".wav") or not voice:
                parser.error(f"voz inválida: {value}")
            comparisons[filename] = voice
    for filename, voice in comparisons.items():
        audio = synthesize(pipeline, args.text, voice)
        output_path = args.output_dir / filename
        sf.write(output_path, audio, 24_000, subtype="PCM_16")
        print(output_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
