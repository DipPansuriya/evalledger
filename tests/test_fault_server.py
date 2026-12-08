import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from evalledger.fault_server import FaultMode, fault_server


def post(url: str, sample: str) -> tuple[int, str]:
    request = Request(
        url + "/chat/completions",
        json.dumps(
            {
                "model": "fault-model",
                "messages": [
                    {"role": "user", "content": f"evalledger sample {sample}"}
                ],
            }
        ).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer do-not-log"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
            return response.status, response.read().decode()
    except HTTPError as exc:
        with exc:
            return exc.code, exc.read().decode()


@pytest.mark.parametrize(
    ("mode", "statuses"),
    [
        (FaultMode.CLEAN, [200, 200, 200]),
        (FaultMode.TRANSIENT, [503, 200, 200]),
        (FaultMode.EXHAUSTION, [503, 503, 503]),
    ],
)
def test_real_http_faults_and_durable_attempt_evidence(
    tmp_path: Path, mode: FaultMode, statuses: list[int]
) -> None:
    trace = tmp_path / "http.jsonl"
    with fault_server(mode, trace) as server:
        assert server.base_url.startswith("http://127.0.0.1:")
        status, body = post(server.base_url, "s1")
        assert status == 200
        assert json.loads(body)["choices"][0]["message"]["content"] == "A"
        responses = [post(server.base_url, "s7") for _ in statuses]
        assert [status for status, _ in responses] == statuses
        for status, body in responses:
            if status == 200:
                assert json.loads(body)["choices"][0]["message"]["content"] == "B"
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [row["attempt"] for row in rows] == [1, 1, 2, 3]
        assert [row["status"] for row in rows] == [200, *statuses]
        assert [row["sample_id"] for row in rows] == ["s1", "s7", "s7", "s7"]
        assert rows[-1]["response"] == json.loads(responses[-1][1])
        assert "do-not-log" not in trace.read_text()
    with pytest.raises(URLError):
        build_opener(ProxyHandler({})).open(server.base_url, timeout=1)


def test_rejects_unknown_samples_without_contaminating_oracle(tmp_path: Path) -> None:
    trace = tmp_path / "http.jsonl"
    with fault_server(FaultMode.CLEAN, trace) as server:
        status, body = post(server.base_url, "s11")
        assert status == 400
        assert "unknown synthetic prompt" in body
        assert post(server.base_url, "s1")[0] == 200
    assert len(trace.read_text().splitlines()) == 1


def test_preserves_existing_evidence_and_cleans_up_on_error(tmp_path: Path) -> None:
    trace = tmp_path / "http.jsonl"
    with pytest.raises(RuntimeError, match="harness stopped"):
        with fault_server(FaultMode.CLEAN, trace) as server:
            post(server.base_url, "s1")
            raise RuntimeError("harness stopped")
    with pytest.raises(URLError):
        build_opener(ProxyHandler({})).open(server.base_url, timeout=1)
    original = trace.read_bytes()
    with pytest.raises(FileExistsError):
        with fault_server(FaultMode.CLEAN, trace):
            pytest.fail("must not overwrite the trace")
    assert trace.read_bytes() == original
