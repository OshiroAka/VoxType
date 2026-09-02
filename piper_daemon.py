#!/usr/bin/env python3
"""Small private Unix-socket server that keeps one Piper voice in memory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import sys
import wave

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


def serve(socket_path: Path, model_path: Path) -> int:
    from piper import PiperVoice

    if socket_path.exists() or socket_path.is_socket():
        if socket_path.is_socket():
            socket_path.unlink()
        else:
            raise RuntimeError(f"o caminho do socket não é removível: {socket_path}")

    voice = PiperVoice.load(model_path)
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
                            f".{output_path.name}.tmp-{os.getpid()}"
                        )
                        try:
                            with wave.open(str(temporary_path), "wb") as wav_file:
                                voice.synthesize_wav(text, wav_file)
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
    connection.settimeout(30)
    connection.connect(str(socket_path))
    with connection:
        send_json(connection, payload)
        response = receive_json(connection)
    if not response.get("ok"):
        print(f"Erro do motor neural: {response.get('error', 'falha desconhecida')}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--socket", required=True, type=Path)
    serve_parser.add_argument("--model", required=True, type=Path)

    for command in ("ping", "stop"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--socket", required=True, type=Path)

    synthesize_parser = subparsers.add_parser("synthesize")
    synthesize_parser.add_argument("--socket", required=True, type=Path)
    synthesize_parser.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "serve":
        return serve(args.socket, args.model)
    if args.command == "synthesize":
        return client_request(
            args.socket,
            {"action": "synthesize", "text": sys.stdin.read(), "output": args.output},
        )
    return client_request(args.socket, {"action": args.command})


if __name__ == "__main__":
    raise SystemExit(main())
