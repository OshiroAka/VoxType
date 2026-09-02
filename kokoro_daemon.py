#!/usr/bin/env python3
"""Private Unix-socket server that keeps the selected Kokoro voice in memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import sys
from time import perf_counter, process_time

MAX_REQUEST_BYTES = 1_048_576
PROSODY_MODES = ("off", "natural", "expressive")


def normalize_prosody_text(text: str) -> str:
    """Keep expressive punctuation while removing layout-only whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r" *\n+ *", "\n", normalized)
    return normalized.strip()


def terminal_mark(text: str) -> str:
    match = re.search(r"([?!])(?:[\"'\u2019\u201d)\]}]*)$", text.rstrip())
    return match.group(1) if match else ""


def is_abbreviation_period(buffer: list[str]) -> bool:
    prefix = "".join(buffer)
    match = re.search(r"([A-Za-zÀ-ÿ]+)$", prefix)
    if not match:
        return False
    token = match.group(1).lower()
    return len(token) == 1 or token in {
        "av",
        "dr",
        "dra",
        "etc",
        "ex",
        "pág",
        "prof",
        "profa",
        "sr",
        "sra",
        "srta",
    }


def split_long_breath_group(
    text: str,
    mark: str,
    pause_ms: int,
    speed: float,
) -> list[tuple[str, str, int, float]]:
    """Give long unpunctuated stretches a subtle, deterministic breath."""
    words = text.split()
    if len(words) <= 15:
        return [(text, mark, pause_ms, speed)]

    groups: list[tuple[str, str, int, float]] = []
    conjunctions = {
        "agora",
        "aí",
        "então",
        "enquanto",
        "mas",
        "porque",
        "porém",
        "quando",
        "só",
    }
    breath_index = 0
    while len(words) > 15:
        candidates = range(8, min(13, len(words)))
        split_at = next(
            (
                candidate
                for candidate in candidates
                if re.sub(r"[^\wá-úç]", "", words[candidate].lower())
                in conjunctions
            ),
            min(11, len(words) - 1),
        )
        groups.append(
            (
                " ".join(words[:split_at]),
                "",
                75,
                1.03 if breath_index % 2 == 0 else 0.97,
            )
        )
        words = words[split_at:]
        breath_index += 1
    groups.append((" ".join(words), mark, pause_ms, speed))
    return groups


def split_prosody_segments(text: str) -> list[tuple[str, str, int, float]]:
    """Create punctuation-aware breath groups with mild speaking-rate changes."""
    normalized = normalize_prosody_text(text)
    if not normalized:
        return []

    segments: list[tuple[str, str, int, float]] = []
    buffer: list[str] = []
    index = 0
    closing_marks = "\"'\u2019\u201d)]}"

    def finish(
        mark: str,
        pause_ms: int,
        speed: float,
        line_break: bool = False,
    ) -> None:
        segment = "".join(buffer).strip()
        buffer.clear()
        if not segment:
            return
        if line_break and segment[-1] not in ".,;:?!\u2026" + closing_marks:
            segment += "."
        segments.extend(
            split_long_breath_group(
                segment,
                mark or terminal_mark(segment),
                pause_ms,
                speed,
            )
        )

    while index < len(normalized):
        character = normalized[index]
        if character == "\n":
            finish("", 240, 0.92, line_break=True)
            index += 1
            continue
        if normalized.startswith("...", index):
            buffer.extend("...")
            index += 3
            while index < len(normalized) and normalized[index] == ".":
                buffer.append(".")
                index += 1
            finish("", 310, 0.86)
            continue
        if character == "\u2026":
            buffer.append(character)
            index += 1
            while index < len(normalized) and normalized[index] == "\u2026":
                buffer.append(normalized[index])
                index += 1
            finish("", 310, 0.86)
            continue
        if character in "?!":
            marks = [character]
            buffer.append(character)
            index += 1
            while index < len(normalized) and normalized[index] in "?!":
                marks.append(normalized[index])
                buffer.append(normalized[index])
                index += 1
            while index < len(normalized) and normalized[index] in closing_marks:
                buffer.append(normalized[index])
                index += 1
            mark = marks[-1]
            finish(mark, 190 if mark == "?" else 155, 0.93 if mark == "?" else 1.06)
            continue
        if character in ",;:":
            if (
                character in ",:"
                and index > 0
                and index + 1 < len(normalized)
                and normalized[index - 1].isdigit()
                and normalized[index + 1].isdigit()
            ):
                buffer.append(character)
                index += 1
                continue
            buffer.append(character)
            index += 1
            pause_ms, speed = {
                ",": (90, 1.04),
                ";": (145, 0.94),
                ":": (120, 0.96),
            }[character]
            finish("", pause_ms, speed)
            continue
        if character == ".":
            if (
                index > 0
                and index + 1 < len(normalized)
                and normalized[index - 1].isdigit()
                and normalized[index + 1].isdigit()
            ):
                buffer.append(character)
                index += 1
                continue
            if is_abbreviation_period(buffer):
                buffer.append(character)
                index += 1
                continue
            buffer.append(character)
            index += 1
            while index < len(normalized) and normalized[index] in closing_marks:
                buffer.append(normalized[index])
                index += 1
            finish("", 190, 0.92)
            continue
        buffer.append(character)
        index += 1

    finish("", 0, 1.0)
    return segments


def apply_terminal_contour(
    audio: object, sample_rate: int, mark: str
) -> object:
    """Apply a continuous PSOLA contour without cutting or overlapping audio."""
    if mark not in ("?", "!"):
        return audio

    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    if samples.size < int(sample_rate * 0.20):
        return audio

    sound = parselmouth.Sound(samples, sampling_frequency=sample_rate)
    manipulation = call(sound, "To Manipulation", 0.01, 75, 600)
    pitch_tier = call(manipulation, "Extract pitch tier")
    point_count = int(call(pitch_tier, "Get number of points"))
    if point_count < 4:
        return audio

    points = [
        (
            float(call(pitch_tier, "Get time from index", point_index)),
            float(call(pitch_tier, "Get value at index", point_index)),
        )
        for point_index in range(1, point_count + 1)
    ]
    voiced_end = points[-1][0]
    cluster_start = voiced_end
    for previous, current in zip(reversed(points[:-1]), reversed(points[1:])):
        if current[0] - previous[0] > 0.11:
            break
        cluster_start = previous[0]

    contour_length = 0.42 if mark == "?" else 0.36
    contour_start = max(cluster_start, voiced_end - contour_length)
    active_count = sum(time >= contour_start for time, _frequency in points)
    if active_count < 4 or voiced_end <= contour_start:
        return audio

    active_frequencies = [
        frequency for time, frequency in points if time >= contour_start
    ]
    anchor_count = max(2, min(4, active_count // 3))
    question_anchor = float(np.median(active_frequencies[:anchor_count]))

    adjusted: list[tuple[float, float]] = []
    for time, frequency in points:
        if time < contour_start:
            adjusted.append((time, frequency))
            continue
        progress = min(1.0, max(0.0, (time - contour_start) / (voiced_end - contour_start)))
        if mark == "?":
            smooth_progress = progress * progress * (3.0 - 2.0 * progress)
            target = question_anchor * (1.0 + 0.12 * smooth_progress)
            frequency = frequency * (1.0 - smooth_progress) + target * smooth_progress
        else:
            semitones = 0.55 * (4.0 * progress * (1.0 - progress))
            frequency *= 2.0 ** (semitones / 12.0)
        adjusted.append((time, frequency))

    call(pitch_tier, "Remove points between", 0.0, sound.duration)
    for time, frequency in adjusted:
        call(pitch_tier, "Add point", time, frequency)
    call([pitch_tier, manipulation], "Replace pitch tier")
    resynthesized = np.asarray(
        call(manipulation, "Get resynthesis (overlap-add)").values[0],
        dtype=np.float64,
    )
    if resynthesized.size < samples.size:
        resynthesized = np.pad(resynthesized, (0, samples.size - resynthesized.size))
    elif resynthesized.size > samples.size:
        resynthesized = resynthesized[: samples.size]

    if mark == "!":
        start_sample = max(0, int(contour_start * sample_rate))
        end_sample = min(samples.size, int((voiced_end + 0.02) * sample_rate))
        if end_sample > start_sample:
            progress = np.linspace(0.0, 1.0, end_sample - start_sample, endpoint=True)
            envelope = 1.0 + 0.08 * progress * progress * (3.0 - 2.0 * progress)
            resynthesized[start_sample:end_sample] *= envelope

    return np.clip(resynthesized, -1.0, 1.0).astype(np.float32)


def find_breath_cuts(
    audio: object,
    sample_rate: int,
    segments: list[tuple[str, str, int, float]],
) -> list[int]:
    """Map textual boundaries to nearby low-energy points in one utterance."""
    import numpy as np

    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(segments) <= 1 or samples.size < sample_rate // 2:
        return []

    weights = [
        max(1, len(re.sub(r"[^\wÀ-ÿ]", "", segment_text)))
        for segment_text, _mark, _pause_ms, _speed in segments
    ]
    total_weight = sum(weights)
    window = max(3, round(sample_rate * 0.018))
    smooth_energy = np.convolve(
        np.abs(samples), np.ones(window, dtype=np.float64) / window, mode="same"
    )
    search_radius = round(sample_rate * 0.42)
    minimum_spacing = round(sample_rate * 0.16)
    cuts: list[int] = []
    accumulated_weight = 0

    for weight in weights[:-1]:
        accumulated_weight += weight
        estimate = round(samples.size * accumulated_weight / total_weight)
        lower = max(cuts[-1] + minimum_spacing if cuts else minimum_spacing, estimate - search_radius)
        upper = min(samples.size - minimum_spacing, estimate + search_radius)
        if upper <= lower:
            continue
        candidate = lower + int(np.argmin(smooth_energy[lower:upper]))
        zero_radius = max(1, round(sample_rate * 0.002))
        zero_lower = max(lower, candidate - zero_radius)
        zero_upper = min(upper, candidate + zero_radius)
        if zero_upper > zero_lower:
            candidate = zero_lower + int(np.argmin(np.abs(samples[zero_lower:zero_upper])))
        cuts.append(candidate)
    return cuts


def apply_speed_contour(audio: object, sample_rate: int, speed: float) -> object:
    """Ease into a phrase-final rate change while preserving pitch and formants."""
    if abs(speed - 1.0) < 0.005:
        return audio

    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    if samples.size < round(sample_rate * 0.30):
        return audio
    sound = parselmouth.Sound(samples, sampling_frequency=sample_rate)
    manipulation = call(sound, "To Manipulation", 0.01, 75, 600)
    duration_tier = call(
        "Create DurationTier", "VoxType cadence", 0.0, sound.duration
    )
    target_factor = 1.0 / speed
    call(duration_tier, "Add point", 0.0, 1.0)
    call(duration_tier, "Add point", sound.duration * 0.55, 1.0)
    call(duration_tier, "Add point", sound.duration * 0.88, target_factor)
    call(duration_tier, "Add point", sound.duration, target_factor)
    call([duration_tier, manipulation], "Replace duration tier")
    result = np.asarray(
        call(manipulation, "Get resynthesis (overlap-add)").values[0],
        dtype=np.float32,
    )
    return np.clip(result, -1.0, 1.0)


def verify_sha256(path: Path, expected: str, label: str) -> Path:
    resolved = path.resolve(strict=True)
    digest = hashlib.sha256()
    with resolved.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"hash SHA-256 inesperado para {label}")
    return resolved


def send_json(connection: socket.socket, payload: dict[str, object]) -> None:
    connection.sendall(json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n")


def receive_json(connection: socket.socket) -> dict[str, object]:
    chunks = bytearray()
    while b"\n" not in chunks:
        chunk = connection.recv(65_536)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > MAX_REQUEST_BYTES:
            raise ValueError("requisição grande demais")
    if not chunks:
        raise ValueError("requisição vazia")
    return json.loads(bytes(chunks).split(b"\n", 1)[0].decode("utf-8"))


def serve(
    socket_path: Path,
    repo: str,
    voice: str,
    threads: int,
    backend: str,
    model_path: Path | None,
    voices_path: Path | None,
    model_sha256: str | None,
    voices_sha256: str | None,
    support_voice: str,
) -> int:
    import numpy as np
    import soundfile as sf

    if socket_path.exists() or socket_path.is_socket():
        if socket_path.is_socket():
            socket_path.unlink()
        else:
            raise RuntimeError(f"o caminho do socket não é removível: {socket_path}")

    if backend == "onnx":
        if model_path is None or voices_path is None:
            raise RuntimeError("backend ONNX requer modelo e vozes")
        if not model_sha256 or not voices_sha256:
            raise RuntimeError("backend ONNX requer hashes fixados")
        model_path = verify_sha256(model_path, model_sha256, "modelo Kokoro ONNX")
        voices_path = verify_sha256(voices_path, voices_sha256, "vozes Kokoro ONNX")
        import kokoro_onnx

        session_options = kokoro_onnx.rt.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = kokoro_onnx.rt.ExecutionMode.ORT_SEQUENTIAL
        original_inference_session = kokoro_onnx.rt.InferenceSession

        def configured_inference_session(*args: object, **kwargs: object) -> object:
            kwargs["sess_options"] = session_options
            return original_inference_session(*args, **kwargs)

        kokoro_onnx.rt.InferenceSession = configured_inference_session

        onnx_engine = kokoro_onnx.Kokoro(str(model_path), str(voices_path))
        available_voices = set(onnx_engine.get_voices())
        if voice not in available_voices:
            raise RuntimeError(f"voz Kokoro desconhecida: {voice}")
        if support_voice not in available_voices:
            raise RuntimeError(f"voz Kokoro de apoio desconhecida: {support_voice}")
        base_voice_style = onnx_engine.get_voice_style(voice)
        support_voice_style = onnx_engine.get_voice_style(support_voice)

        def synthesize_once(
            text: str, speed: float = 1.0, blend_weight: float = 0.0
        ) -> tuple[np.ndarray, int]:
            selected_voice: str | np.ndarray
            if blend_weight:
                selected_voice = (
                    base_voice_style * (1.0 - blend_weight)
                    + support_voice_style * blend_weight
                )
            else:
                selected_voice = voice
            audio, sample_rate = onnx_engine.create(
                text, voice=selected_voice, speed=speed, lang="pt-br"
            )
            return np.asarray(audio, dtype=np.float32), sample_rate

    elif backend == "torch":
        import torch
        from kokoro import KPipeline

        torch.set_num_threads(threads)
        pipeline = KPipeline(lang_code="p", repo_id=repo, device="cpu")

        def synthesize_once(
            text: str, speed: float = 1.0, blend_weight: float = 0.0
        ) -> tuple[np.ndarray, int]:
            if blend_weight:
                raise RuntimeError("mistura de vozes requer o backend ONNX")
            chunks: list[np.ndarray] = []
            for _graphemes, _phonemes, audio in pipeline(
                text, voice=voice, speed=speed
            ):
                chunks.append(np.asarray(audio, dtype=np.float32))
            if not chunks:
                raise RuntimeError("Kokoro não produziu áudio")
            return np.concatenate(chunks), 24_000

    else:
        raise RuntimeError(f"backend Kokoro inválido: {backend}")

    def synthesize(
        text: str, prosody: str, blend_weight: float
    ) -> tuple[np.ndarray, int]:
        if prosody == "off":
            return synthesize_once(text, blend_weight=blend_weight)
        if prosody not in ("natural", "expressive"):
            raise ValueError(f"prosódia inválida: {prosody}")

        segments = split_prosody_segments(text)
        if not segments:
            raise ValueError("texto vazio")
        if len(segments) > 32:
            raise ValueError("texto possui segmentos expressivos demais")

        normalized_text = normalize_prosody_text(text).replace("\n", " ")
        base_audio, sample_rate = synthesize_once(
            normalized_text, blend_weight=blend_weight
        )
        cuts = find_breath_cuts(base_audio, sample_rate, segments)
        audio_groups = np.split(np.asarray(base_audio, dtype=np.float32), cuts)
        if len(audio_groups) != len(segments):
            return base_audio, sample_rate

        rendered: list[np.ndarray] = []
        for position, (audio_group, segment) in enumerate(zip(audio_groups, segments)):
            _segment_text, mark, pause_ms, speed = segment
            if prosody == "expressive":
                audio_group = np.asarray(
                    apply_speed_contour(audio_group, sample_rate, speed),
                    dtype=np.float32,
                )
                audio_group = np.asarray(
                    apply_terminal_contour(audio_group, sample_rate, mark),
                    dtype=np.float32,
                )
            rendered.append(audio_group)
            if position < len(segments) - 1 and pause_ms:
                rendered.append(
                    np.zeros(round(sample_rate * pause_ms / 1000), dtype=np.float32)
                )
        return np.concatenate(rendered), sample_rate

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    os.chmod(socket_path, 0o600)
    server.listen(8)
    running = True

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False
        server.close()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    try:
        while running:
            try:
                connection, _ = server.accept()
            except OSError:
                if not running:
                    break
                raise

            with connection:
                try:
                    request = receive_json(connection)
                    action = request.get("action")
                    if action == "ping":
                        send_json(connection, {"ok": True})
                    elif action == "stop":
                        send_json(connection, {"ok": True})
                        running = False
                    elif action == "synthesize":
                        text = request.get("text")
                        output_value = request.get("output")
                        prosody = request.get("prosody", "off")
                        blend_weight = request.get("blend_weight", 0.0)
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("texto vazio")
                        if not isinstance(output_value, str) or not output_value:
                            raise ValueError("saída inválida")
                        if prosody not in PROSODY_MODES:
                            raise ValueError("prosódia inválida")
                        if (
                            isinstance(blend_weight, bool)
                            or not isinstance(blend_weight, (int, float))
                            or not 0.0 <= float(blend_weight) <= 0.4
                        ):
                            raise ValueError("mistura de voz deve ficar entre 0 e 0,4")

                        started_at = perf_counter()
                        cpu_started_at = process_time()
                        usage_started = resource.getrusage(resource.RUSAGE_SELF)
                        audio, sample_rate = synthesize(
                            text, str(prosody), float(blend_weight)
                        )
                        synthesized_at = perf_counter()

                        output_path = Path(output_value)
                        temporary_path = output_path.with_name(
                            f".{output_path.name}.tmp-{os.getpid()}.wav"
                        )
                        try:
                            sf.write(
                                temporary_path,
                                audio,
                                sample_rate,
                                subtype="PCM_16",
                            )
                            os.replace(temporary_path, output_path)
                        finally:
                            temporary_path.unlink(missing_ok=True)
                        usage_finished = resource.getrusage(resource.RUSAGE_SELF)
                        send_json(
                            connection,
                            {
                                "ok": True,
                                "output": str(output_path),
                                "timings": {
                                    "prosody": str(prosody),
                                    "blend_weight": float(blend_weight),
                                    "synthesis": synthesized_at - started_at,
                                    "write": perf_counter() - synthesized_at,
                                    "wall": perf_counter() - started_at,
                                    "cpu": process_time() - cpu_started_at,
                                    "nivcsw": usage_finished.ru_nivcsw
                                    - usage_started.ru_nivcsw,
                                    "majflt": usage_finished.ru_majflt
                                    - usage_started.ru_majflt,
                                },
                            },
                        )
                    else:
                        raise ValueError("ação desconhecida")
                except Exception as error:  # keep the resident model alive
                    send_json(connection, {"ok": False, "error": str(error)})
    finally:
        server.close()
        socket_path.unlink(missing_ok=True)
    return 0


def client_request(socket_path: Path, payload: dict[str, object]) -> int:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(180)
    connection.connect(str(socket_path))
    with connection:
        send_json(connection, payload)
        response = receive_json(connection)
    if not response.get("ok"):
        print(
            f"Erro do motor Kokoro: {response.get('error', 'falha desconhecida')}",
            file=sys.stderr,
        )
        return 1
    if os.environ.get("VOXTYPE_TIMINGS") == "1" and response.get("timings"):
        print(
            "kokoro_timings="
            + json.dumps(response["timings"], ensure_ascii=False, sort_keys=True),
            file=sys.stderr,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--socket", required=True, type=Path)
    serve_parser.add_argument("--repo", required=True)
    serve_parser.add_argument("--voice", required=True)
    serve_parser.add_argument("--threads", required=True, type=int)
    serve_parser.add_argument("--backend", choices=("torch", "onnx"), default="torch")
    serve_parser.add_argument("--model", type=Path)
    serve_parser.add_argument("--voices", type=Path)
    serve_parser.add_argument("--model-sha256")
    serve_parser.add_argument("--voices-sha256")
    serve_parser.add_argument("--support-voice", default="pf_dora")

    for command in ("ping", "stop"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--socket", required=True, type=Path)

    synthesize_parser = subparsers.add_parser("synthesize")
    synthesize_parser.add_argument("--socket", required=True, type=Path)
    synthesize_parser.add_argument("--output", required=True)
    synthesize_parser.add_argument("--prosody", choices=PROSODY_MODES, default="off")
    synthesize_parser.add_argument("--blend-weight", type=float, default=0.0)

    args = parser.parse_args()
    if args.command == "serve":
        return serve(
            args.socket,
            args.repo,
            args.voice,
            args.threads,
            args.backend,
            args.model,
            args.voices,
            args.model_sha256,
            args.voices_sha256,
            args.support_voice,
        )
    if args.command == "synthesize":
        return client_request(
            args.socket,
            {
                "action": "synthesize",
                "text": sys.stdin.read(),
                "output": args.output,
                "prosody": args.prosody,
                "blend_weight": args.blend_weight,
            },
        )
    return client_request(args.socket, {"action": args.command})


if __name__ == "__main__":
    raise SystemExit(main())
