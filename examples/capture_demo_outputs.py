"""Execute the release smoke commands and save their verbatim terminal output."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts", type=Path, default=Path("demo-artifacts/release-smoke")
    )
    parser.add_argument("--output", type=Path, default=Path("docs/demo_outputs.txt"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        parser.error("run from the evalledger repository root")
    if args.artifacts.exists() or args.output.exists():
        parser.error(
            "choose new artifact and output paths; existing files are preserved"
        )
    try:
        python = str(Path(sys.executable).relative_to(root))
    except ValueError:
        python = sys.executable
    commands = [
        [python, "-m", "evalledger", "corpus", "--run-all"],
        [
            python,
            "examples/adapter_smoke.py",
            "--adapter",
            "inspect",
            "--output",
            str(args.artifacts / "inspect"),
        ],
        [
            python,
            "-m",
            "evalledger",
            "reconcile",
            "--adapter",
            "inspect",
            "--manifest",
            str(args.artifacts / "inspect" / "manifest.json"),
            "--logs",
            str(args.artifacts / "inspect" / "inspect-smoke.eval"),
            "--metric",
            "match",
        ],
        [
            python,
            "examples/adapter_smoke.py",
            "--adapter",
            "lm-eval",
            "--output",
            str(args.artifacts / "lm-eval"),
        ],
    ]
    for filter_name in ("none", "uppercase"):
        commands.append(
            [
                python,
                "-m",
                "evalledger",
                "reconcile",
                "--adapter",
                "lm-eval",
                "--manifest",
                str(args.artifacts / "lm-eval" / "manifest.json"),
                "--logs",
                str(
                    args.artifacts
                    / "lm-eval"
                    / "samples_four_sample_2026-12-07T00-00-00.jsonl"
                ),
                "--metric",
                "exact_match",
                "--filter",
                filter_name,
            ]
        )
    text = [
        "evalledger v0.1.0 release smoke outputs\n"
        "Run commands from the repository root with .[dev,demo] installed.\n"
        "corpus includes export_loss and resume; these are synthetic fixtures.\n"
        "Inspect output comes from a real mockllm/model .eval archive.\n"
        "lm-eval output uses the source-verified schema-fixture alternative,\n"
        "NOT an lm-eval model execution. See each artifact's provenance.json.\n"
        "Generation commands require new output folders.\n"
    ]
    for command in commands:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"Command failed ({result.returncode}): {shlex.join(command)}\n"
                + result.stdout
            )
        text.append(f"$ {shlex.join(command)}\n{result.stdout}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write("\n".join(text))
    print(f"Captured {len(commands)} successful commands in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
