"""Loopback-only scripted Chat Completions server for the optional Inspect demo."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from evalledger.serialization import (
    JSONValue,
    parse_json,
    require_list,
    require_object,
)


class FaultMode(StrEnum):
    CLEAN = "clean"
    TRANSIENT = "transient"
    EXHAUSTION = "exhaustion"


@dataclass(frozen=True, slots=True)
class FaultEndpoint:
    base_url: str


@contextmanager
def fault_server(mode: FaultMode, trace_path: Path) -> Iterator[FaultEndpoint]:
    """Serve ten synthetic prompts, preserving accepted requests before replying.

    s1..s6 return A; s7..s10 return B. Transient mode returns one HTTP 503
    before B; exhaustion returns 503 forever for those four samples. The trace
    records server-selected responses, not proof of client receipt. No headers
    (including authorization) are persisted.
    """
    if not isinstance(mode, FaultMode):
        raise TypeError("mode must be a FaultMode")
    attempts: dict[str, int] = {}
    failures: list[Exception] = []
    lock = Lock()

    with trace_path.open("x", encoding="utf-8") as trace:

        class Handler(BaseHTTPRequestHandler):
            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(5)

            def log_message(self, format: str, *args: object) -> None:
                # Accepted requests are recorded in the JSONL trace instead.
                pass

            def respond(self, status: int, payload: JSONValue) -> None:
                body = json.dumps(payload, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if status == 503:
                    self.send_header("Retry-After", "0.01")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.respond(200, {"status": "ok"})
                else:
                    self.respond(404, {"error": "unknown route"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.respond(404, {"error": "unknown route"})
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 65536:
                        raise ValueError("expected a body of 1..65536 bytes")
                    request = require_object(
                        parse_json(
                            self.rfile.read(size).decode("utf-8"), source="request"
                        ),
                        source="request",
                    )
                    if request.get("stream") not in (None, False):
                        raise ValueError("streaming is not supported")
                    if request.get("model") != "fault-model":
                        raise ValueError("expected model fault-model")
                    messages = require_list(request.get("messages"), source="messages")
                    if len(messages) != 1:
                        raise ValueError("expected one synthetic user message")
                    message = require_object(messages[0], source="message")
                    content = message.get("content")
                    prompts = {f"evalledger sample s{i}": f"s{i}" for i in range(1, 11)}
                    if message.get("role") != "user" or not isinstance(content, str):
                        raise ValueError("expected a synthetic user prompt")
                    if content not in prompts:
                        raise ValueError("unknown synthetic prompt")
                    sample_id = prompts[content]
                except (ValueError, UnicodeError) as exc:
                    self.respond(400, {"error": str(exc)})
                    return

                with lock:
                    attempt = attempts.get(sample_id, 0) + 1
                    attempts[sample_id] = attempt
                    incorrect = int(sample_id[1:]) > 6
                    failed = incorrect and (
                        mode is FaultMode.EXHAUSTION
                        or (mode is FaultMode.TRANSIENT and attempt == 1)
                    )
                    status = 503 if failed else 200
                    response: dict[str, JSONValue]
                    if failed:
                        response = {
                            "error": {
                                "message": "scripted local service failure",
                                "type": "server_error",
                                "code": "scripted_failure",
                            }
                        }
                    else:
                        response = {
                            "id": f"local-{sample_id}-{attempt}",
                            "object": "chat.completion",
                            "created": 0,
                            "model": "fault-model",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "B" if incorrect else "A",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 1,
                                "completion_tokens": 1,
                                "total_tokens": 2,
                            },
                        }
                    record = {
                        "sample_id": sample_id,
                        "attempt": attempt,
                        "status": status,
                        "request": request,
                        "response": response,
                    }
                    try:
                        trace.write(json.dumps(record, allow_nan=False) + "\n")
                        trace.flush()
                    except OSError as exc:
                        failures.append(exc)
                        raise
                try:
                    self.respond(status, response)
                except OSError as exc:
                    with lock:
                        failures.append(exc)
                    raise

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = False
        thread = Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="evalledger-fault-server",
        )
        try:
            thread.start()
            yield FaultEndpoint(f"http://127.0.0.1:{server.server_port}/v1")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)
        if thread.is_alive():
            raise RuntimeError("fault server thread did not terminate")
        if failures:
            raise RuntimeError(
                "fault server could not preserve/deliver evidence"
            ) from (failures[0])
