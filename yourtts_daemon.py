#!/usr/bin/env python3
"""Private Unix-socket server for the VoxType Chinese-meme voice profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys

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


def verify_sha256(path: Path, expected: str, label: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 inesperado para {label}: {actual}")


def serve(
    socket_path: Path,
    model_dir: Path,
    reference: Path,
    model_sha256: str,
    config_sha256: str,
    encoder_sha256: str,
    encoder_config_sha256: str,
    speakers_sha256: str,
    language_ids_sha256: str,
    reference_sha256: str,
    threads: int,
) -> int:
    model_path = model_dir / "model_file.pth"
    config_path = model_dir / "config.json"
    encoder_path = model_dir / "model_se.pth"
    encoder_config_path = model_dir / "config_se.json"
    speakers_path = model_dir / "speakers.json"
    language_ids_path = model_dir / "language_ids.json"
    for path, label in (
        (model_path, "modelo YourTTS"),
        (config_path, "configuração YourTTS"),
        (encoder_path, "encoder YourTTS"),
        (encoder_config_path, "configuração do encoder YourTTS"),
        (speakers_path, "embeddings de falantes YourTTS"),
        (language_ids_path, "idiomas YourTTS"),
        (reference, "referência chines"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} não encontrado: {path}")

    verify_sha256(model_path, model_sha256, "modelo YourTTS")
    verify_sha256(config_path, config_sha256, "configuração YourTTS")
    verify_sha256(encoder_path, encoder_sha256, "encoder YourTTS")
    verify_sha256(
        encoder_config_path,
        encoder_config_sha256,
        "configuração do encoder YourTTS",
    )
    verify_sha256(speakers_path, speakers_sha256, "embeddings de falantes YourTTS")
    verify_sha256(language_ids_path, language_ids_sha256, "idiomas YourTTS")
    verify_sha256(reference, reference_sha256, "referência chines")

    import torch
    from TTS.api import TTS

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    synthesizer = TTS(
        model_path=str(model_path),
        config_path=str(config_path),
        progress_bar=False,
        gpu=False,
    ).to("cpu")

    if socket_path.exists() or socket_path.is_socket():
        if socket_path.is_socket():
            socket_path.unlink()
        else:
            raise RuntimeError(f"o caminho do socket não é removível: {socket_path}")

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
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("texto vazio")
                        if not isinstance(output_value, str) or not output_value:
                            raise ValueError("saída inválida")
                        output_path = Path(output_value)
                        temporary_path = output_path.with_name(
                            f".{output_path.name}.tmp-{os.getpid()}.wav"
                        )
                        try:
                            synthesizer.tts_to_file(
                                text=text,
                                speaker_wav=str(reference),
                                language="pt-br",
                                file_path=str(temporary_path),
                                split_sentences=True,
                            )
                            os.replace(temporary_path, output_path)
                        finally:
                            temporary_path.unlink(missing_ok=True)
                        send_json(connection, {"ok": True, "output": str(output_path)})
                    else:
                        raise ValueError("ação desconhecida")
                except Exception as error:  # keep the resident voice alive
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
            f"Erro do motor YourTTS: {response.get('error', 'falha desconhecida')}",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--socket", required=True, type=Path)
    serve_parser.add_argument("--model-dir", required=True, type=Path)
    serve_parser.add_argument("--reference", required=True, type=Path)
    serve_parser.add_argument("--model-sha256", required=True)
    serve_parser.add_argument("--config-sha256", required=True)
    serve_parser.add_argument("--encoder-sha256", required=True)
    serve_parser.add_argument("--encoder-config-sha256", required=True)
    serve_parser.add_argument("--speakers-sha256", required=True)
    serve_parser.add_argument("--language-ids-sha256", required=True)
    serve_parser.add_argument("--reference-sha256", required=True)
    serve_parser.add_argument("--threads", required=True, type=int)

    for command in ("ping", "stop"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--socket", required=True, type=Path)

    synthesize_parser = subparsers.add_parser("synthesize")
    synthesize_parser.add_argument("--socket", required=True, type=Path)
    synthesize_parser.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "serve":
        return serve(
            args.socket,
            args.model_dir,
            args.reference,
            args.model_sha256,
            args.config_sha256,
            args.encoder_sha256,
            args.encoder_config_sha256,
            args.speakers_sha256,
            args.language_ids_sha256,
            args.reference_sha256,
            args.threads,
        )
    if args.command == "synthesize":
        return client_request(
            args.socket,
            {"action": "synthesize", "text": sys.stdin.read(), "output": args.output},
        )
    return client_request(args.socket, {"action": args.command})


if __name__ == "__main__":
    raise SystemExit(main())
