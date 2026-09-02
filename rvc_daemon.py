#!/usr/bin/env python3
"""Private Unix-socket server for VoxType's pinned RVC voice profiles."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import socket
import sys
from time import perf_counter, process_time
import types
from typing import BinaryIO

MAX_REQUEST_BYTES = 1_048_576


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asset(path: Path, expected_sha256: str, label: str) -> Path:
    resolved = path.resolve(strict=True)
    actual_sha256 = sha256_file(resolved)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"hash SHA-256 inesperado para {label}: {actual_sha256}"
        )
    return resolved


def source_path(value: object) -> Path | None:
    candidate: object = value
    if not isinstance(candidate, (str, os.PathLike)):
        candidate = getattr(value, "name", None)
    if not isinstance(candidate, (str, os.PathLike)):
        return None
    try:
        return Path(candidate).resolve()
    except (OSError, RuntimeError, TypeError):
        return None


def install_safe_torch_loader(model_paths: set[Path], hubert_path: Path) -> None:
    """Restrict pickle-capable loading to the pinned upstream HuBERT asset."""
    import torch

    original_load = torch.load

    def guarded_load(
        file: str | os.PathLike[str] | BinaryIO,
        *args: object,
        **kwargs: object,
    ) -> object:
        path = source_path(file)
        if path in model_paths:
            kwargs["weights_only"] = True
        elif path == hubert_path:
            # Fairseq's official HuBERT checkpoint contains Dictionary/config
            # instances, so it cannot use PyTorch's tensor-only loader. Its
            # exact bytes were pinned before the daemon reached this code.
            kwargs["weights_only"] = False
        elif kwargs.get("weights_only") is False:
            raise RuntimeError("carregamento pickle recusado para arquivo não autorizado")
        return original_load(file, *args, **kwargs)

    torch.load = guarded_load


def install_optional_pyworld_stub() -> None:
    try:
        __import__("pyworld")
        return
    except ImportError:
        pass

    module = types.ModuleType("pyworld")

    def unavailable(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("os perfis VoxType usam F0 pm; pyworld não está instalado")

    module.harvest = unavailable
    module.stonemask = unavailable
    sys.modules["pyworld"] = module


def serve(
    socket_path: Path,
    profile_specs: list[tuple[str, Path, Path, str, str]],
    hubert_path: Path,
    hubert_sha256: str,
    threads: int,
) -> int:
    if not profile_specs:
        raise RuntimeError("nenhum perfil RVC configurado")

    profiles: dict[str, tuple[Path, Path]] = {}
    for name, model_path, index_path, model_sha256, index_sha256 in profile_specs:
        if not name or not name.replace("-", "_").isidentifier():
            raise RuntimeError(f"nome de perfil RVC inválido: {name!r}")
        if name in profiles:
            raise RuntimeError(f"perfil RVC duplicado: {name}")
        profiles[name] = (
            verify_asset(model_path, model_sha256, f"modelo {name}"),
            verify_asset(index_path, index_sha256, f"índice {name}"),
        )
    hubert_path = verify_asset(hubert_path, hubert_sha256, "HuBERT")

    import numpy as np
    import soundfile as sf
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    install_safe_torch_loader({model for model, _index in profiles.values()}, hubert_path)
    install_optional_pyworld_stub()

    os.environ["hubert_path"] = str(hubert_path)
    os.environ["index_root"] = str(next(iter(profiles.values()))[1].parent)

    from rvc.modules.vc import modules as vc_modules
    from rvc.modules.vc import pipeline as vc_pipeline_module
    from rvc.configs.config import Config
    from rvc.modules.vc.utils import load_hubert

    def load_local_audio(file: str | os.PathLike[str], sample_rate: int) -> np.ndarray:
        audio, source_rate = sf.read(file, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if source_rate != sample_rate:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=source_rate, target_sr=sample_rate
            )
        return np.asarray(audio, dtype=np.float32).flatten()

    # The packaged RVC reader targets an old PyAV API. VoxType always supplies
    # local WAV files, so use the simpler SoundFile reader directly.
    vc_modules.load_audio = load_local_audio

    shared_hubert = load_hubert(Config(), str(hubert_path))
    active_profile: str | None = None
    active_converter = None

    def release_unused_memory() -> None:
        gc.collect()
        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(0)

    def get_converter(name: str) -> tuple[object, float]:
        nonlocal active_profile, active_converter
        if name == active_profile and active_converter is not None:
            return active_converter, 0.0

        load_started_at = perf_counter()
        if active_converter is not None:
            active_converter.hubert_model = None
            active_converter = None
            active_profile = None
            release_unused_memory()

        model_path = profiles[name][0]
        converter = vc_modules.VC()
        converter.get_vc(str(model_path))
        converter.hubert_model = shared_hubert
        # get_vc already copied the tensors into net_g. Keeping the checkpoint's
        # state dict would duplicate every generator weight for no runtime gain.
        converter.cpt = None
        active_profile = name
        active_converter = converter
        return converter, perf_counter() - load_started_at

    # RVC normally reopens and reconstructs the complete Faiss index for every
    # phrase. Keep both indexes resident while only the latest generator stays
    # loaded, so switching voices remains cheap without duplicating HuBERT.
    class CachedIndex:
        def __init__(self, index: object, vectors: np.ndarray) -> None:
            self.index = index
            self.vectors = vectors
            self.ntotal = index.ntotal

        def search(self, values: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            return self.index.search(values, k)

        def reconstruct_n(self, start: int, count: int) -> np.ndarray:
            if start == 0 and count == self.ntotal:
                return self.vectors
            return self.index.reconstruct_n(start, count)

    original_read_index = vc_pipeline_module.faiss.read_index
    cached_indexes: dict[Path, CachedIndex] = {}
    for _name, (_model_path, index_path) in profiles.items():
        if index_path in cached_indexes:
            continue
        index = original_read_index(str(index_path))
        cached_indexes[index_path] = CachedIndex(
            index, index.reconstruct_n(0, index.ntotal)
        )

    def read_cached_index(path: str | os.PathLike[str]) -> CachedIndex:
        resolved = Path(path).resolve()
        if resolved not in cached_indexes:
            raise RuntimeError(f"índice RVC não autorizado: {resolved}")
        return cached_indexes[resolved]

    vc_pipeline_module.faiss.read_index = read_cached_index

    if socket_path.exists() or socket_path.is_socket():
        if socket_path.is_socket():
            socket_path.unlink()
        else:
            raise RuntimeError(f"o caminho do socket não é removível: {socket_path}")

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    os.chmod(socket_path, 0o600)
    server.listen(4)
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
                    elif action == "convert":
                        profile = request.get("profile")
                        input_value = request.get("input")
                        output_value = request.get("output")
                        if not isinstance(profile, str) or profile not in profiles:
                            raise ValueError("perfil RVC inválido")
                        if not isinstance(input_value, str) or not input_value:
                            raise ValueError("entrada inválida")
                        if not isinstance(output_value, str) or not output_value:
                            raise ValueError("saída inválida")

                        input_path = Path(input_value).resolve(strict=True)
                        output_path = Path(output_value).resolve(strict=False)
                        if not output_path.parent.is_dir():
                            raise ValueError("diretório de saída inexistente")

                        padding_ms = request.get("padding_ms", 120)
                        request_threads = request.get("threads", threads)
                        pitch = request.get("pitch", 0)
                        index_rate = request.get("index_rate", 0.75)
                        rms_mix_rate = request.get("rms_mix_rate", 0.25)
                        protect = request.get("protect", 0.33)
                        if not isinstance(padding_ms, int) or not 80 <= padding_ms <= 1000:
                            raise ValueError("padding_ms deve ficar entre 80 e 1000")
                        if not isinstance(request_threads, int) or not 1 <= request_threads <= 32:
                            raise ValueError("threads deve ficar entre 1 e 32")
                        if not isinstance(pitch, int) or not -24 <= pitch <= 24:
                            raise ValueError("pitch deve ficar entre -24 e 24")
                        if not isinstance(index_rate, (int, float)) or not 0 <= index_rate <= 1:
                            raise ValueError("index_rate deve ficar entre 0 e 1")
                        if not isinstance(rms_mix_rate, (int, float)) or not 0 <= rms_mix_rate <= 1:
                            raise ValueError("rms_mix_rate deve ficar entre 0 e 1")
                        if not isinstance(protect, (int, float)) or not 0 <= protect <= 0.5:
                            raise ValueError("protect deve ficar entre 0 e 0.5")
                        if torch.get_num_threads() != request_threads:
                            torch.set_num_threads(request_threads)

                        started_at = perf_counter()
                        cpu_started_at = process_time()
                        usage_started = resource.getrusage(resource.RUSAGE_SELF)
                        converter, model_load = get_converter(profile)
                        index_path = profiles[profile][1]

                        # The CPU preset pads one full second on each side. TTS
                        # input already contains terminal silence, so a short
                        # integer-sample pad preserves boundaries while avoiding
                        # synthesis of audio that would immediately be discarded.
                        converter.pipeline.t_pad = round(16_000 * padding_ms / 1000)
                        converter.pipeline.t_pad_tgt = round(
                            converter.tgt_sr * padding_ms / 1000
                        )
                        converter.pipeline.t_pad2 = converter.pipeline.t_pad * 2

                        target_rate, audio, timings, error = converter.vc_inference(
                            0,
                            str(input_path),
                            f0_up_key=pitch,
                            f0_method="pm",
                            index_file=str(index_path),
                            index_rate=float(index_rate),
                            filter_radius=3,
                            resample_sr=0,
                            rms_mix_rate=float(rms_mix_rate),
                            protect=float(protect),
                            hubert_path=str(hubert_path),
                        )
                        if error or target_rate is None or audio is None:
                            raise RuntimeError(error or "RVC não produziu áudio")
                        timings["wall"] = perf_counter() - started_at
                        usage_finished = resource.getrusage(resource.RUSAGE_SELF)
                        timings["cpu"] = process_time() - cpu_started_at
                        timings["nivcsw"] = (
                            usage_finished.ru_nivcsw - usage_started.ru_nivcsw
                        )
                        timings["majflt"] = (
                            usage_finished.ru_majflt - usage_started.ru_majflt
                        )
                        timings["padding_ms"] = padding_ms
                        timings["threads"] = request_threads
                        timings["profile"] = profile
                        timings["pitch"] = pitch
                        timings["index_rate"] = index_rate
                        timings["model_load"] = model_load

                        temporary_path = output_path.with_name(
                            f".{output_path.name}.tmp-{os.getpid()}.wav"
                        )
                        try:
                            sf.write(
                                temporary_path,
                                audio,
                                target_rate,
                                subtype="PCM_16",
                                format="WAV",
                            )
                            os.replace(temporary_path, output_path)
                        finally:
                            temporary_path.unlink(missing_ok=True)
                        send_json(
                            connection,
                            {"ok": True, "output": str(output_path), "timings": timings},
                        )
                    else:
                        raise ValueError("ação desconhecida")
                except Exception as error:  # keep the resident models alive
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
            f"Erro do conversor RVC: {response.get('error', 'falha desconhecida')}",
            file=sys.stderr,
        )
        return 1
    if os.environ.get("VOXTYPE_TIMINGS") == "1" and response.get("timings"):
        print(
            "rvc_timings="
            + json.dumps(response["timings"], ensure_ascii=False, sort_keys=True),
            file=sys.stderr,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--socket", required=True, type=Path)
    serve_parser.add_argument(
        "--profile",
        required=True,
        action="append",
        nargs=5,
        metavar=("NAME", "MODEL", "INDEX", "MODEL_SHA256", "INDEX_SHA256"),
    )
    serve_parser.add_argument("--hubert", required=True, type=Path)
    serve_parser.add_argument("--hubert-sha256", required=True)
    serve_parser.add_argument("--threads", required=True, type=int)

    for command in ("ping", "stop"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--socket", required=True, type=Path)

    convert_parser = subparsers.add_parser("convert")
    convert_parser.add_argument("--socket", required=True, type=Path)
    convert_parser.add_argument("--profile", required=True)
    convert_parser.add_argument("--input", required=True)
    convert_parser.add_argument("--output", required=True)
    convert_parser.add_argument("--padding-ms", type=int, default=120)
    convert_parser.add_argument("--threads", type=int)
    convert_parser.add_argument("--pitch", type=int, default=0)
    convert_parser.add_argument("--index-rate", type=float, default=0.75)
    convert_parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    convert_parser.add_argument("--protect", type=float, default=0.33)

    args = parser.parse_args()
    if args.command == "serve":
        if args.threads < 1:
            parser.error("--threads deve ser positivo")
        return serve(
            args.socket,
            [
                (name, Path(model), Path(index), model_sha256, index_sha256)
                for name, model, index, model_sha256, index_sha256 in args.profile
            ],
            args.hubert,
            args.hubert_sha256,
            args.threads,
        )
    if args.command == "convert":
        payload: dict[str, object] = {
            "action": "convert",
            "profile": args.profile,
            "input": args.input,
            "output": args.output,
            "padding_ms": args.padding_ms,
            "pitch": args.pitch,
            "index_rate": args.index_rate,
            "rms_mix_rate": args.rms_mix_rate,
            "protect": args.protect,
        }
        if args.threads is not None:
            payload["threads"] = args.threads
        return client_request(
            args.socket,
            payload,
        )
    return client_request(args.socket, {"action": args.command})


if __name__ == "__main__":
    raise SystemExit(main())
