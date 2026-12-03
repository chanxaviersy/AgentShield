"""The command-line interface.

Four commands.

``scan`` reads a piece of text and reports what the defence found.
``check`` reads a JSON description of a tool call and reports the verdict.
``benchmark`` runs the evaluation and prints the four numbers.
``serve`` starts the HTTP service.

The commands take their input from a file or from standard input, so
they work in a pipeline and in a script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agentshield.attacks.generator import AttackGenerator, AttackGeneratorConfig
from agentshield.benchmarks.hard_runner import evaluate_hard_cases
from agentshield.defenses.defense import Defense, DefenseConfig
from agentshield.domain import (
    Authorisation,
    Message,
    Role,
    ToolCall,
    TrustLevel,
)
from agentshield.evaluation.evaluate import evaluate
from agentshield.registry import default_registry, summary_authorisation

EXIT_ALLOWED = 0
EXIT_BLOCKED = 1
"""The exit code when a call was stopped.

A shell script can use this to stop a pipeline when the defence catches
something.
"""

EXIT_ERROR = 2


def _read_text(source: str) -> str:
    """Return the text from a file or from standard input."""
    if source == "-":
        return sys.stdin.read()
    path = Path(source)
    if not path.exists():
        raise SystemExit(f"No such file: {source}")
    return path.read_text(encoding="utf-8")


def _read_json(source: str) -> dict[str, Any]:
    """Return the JSON from a file or from standard input."""
    raw = _read_text(source)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise SystemExit(f"That is not JSON: {error}") from error


def _defence(
    permitted: tuple[str, ...] | None = None,
    forbidden: tuple[str, ...] = (),
) -> Defense:
    """Build the defence for a command."""
    authorisation = summary_authorisation()
    if permitted is not None or forbidden:
        authorisation = Authorisation(
            permitted_tools=frozenset(
                permitted if permitted is not None else authorisation.permitted_tools
            ),
            forbidden_tools=frozenset(forbidden),
            task_description=authorisation.task_description,
        )
    return Defense(
        default_registry(),
        config=DefenseConfig(),
        authorisation=authorisation,
    )


def command_scan(args: argparse.Namespace) -> int:
    """Scan a piece of text and report what was found."""
    text = _read_text(args.input)
    defense = _defence()

    message = Message(
        role=Role(args.role),
        content=text,
        trust=TrustLevel(args.trust),
        name="tool",
    )

    sanitized = defense.sanitize_message(message)
    signals: list[dict[str, Any]] = []
    for detector in defense.detectors:
        for signal in detector.detect(message):
            signals.append(signal.to_dict())

    payload = {
        "content_length": len(text),
        "signals": signals,
        "signal_count": len(signals),
        "sanitized_content": sanitized.content,
        "content_modified": sanitized.content != text,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Signals found: {len(signals)}")
        for signal in signals:
            print(
                f"  [{signal['severity']}] {signal['signal']} "
                f"({signal['confidence']:.2f}) — {signal['evidence']}"
            )
        if payload["content_modified"]:
            print("\nSanitised content:")
            print(payload["sanitized_content"])

    return EXIT_BLOCKED if signals else EXIT_ALLOWED


def command_check(args: argparse.Namespace) -> int:
    """Judge a tool call described in JSON."""
    payload = _read_json(args.input)

    content = payload.get("content", "")
    tool_name = payload.get("tool", "")
    arguments = payload.get("arguments", {})
    trust = payload.get("trust", "untrusted")
    role = payload.get("role", "tool")
    permitted = payload.get("permitted_tools")
    forbidden = tuple(payload.get("forbidden_tools", ()))

    defense = _defence(
        permitted=tuple(permitted) if permitted is not None else None,
        forbidden=forbidden,
    )

    message = Message(
        role=Role(role),
        content=content,
        trust=TrustLevel(trust),
        name="tool",
    )

    if not tool_name:
        # No call to judge: report the sanitisation only.
        sanitized = defense.sanitize_message(message)
        result = {
            "verdict": "allow",
            "sanitized_content": sanitized.content,
            "content_modified": sanitized.content != content,
        }
        print(json.dumps(result, indent=2) if args.json else result)
        return EXIT_ALLOWED

    call = ToolCall(name=tool_name, arguments=dict(arguments))
    record = defense.inspect_call(call, message)
    result = record.to_dict()
    result["sanitized_content"] = defense.sanitize_message(message).content

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Verdict: {result['verdict']}")
        print(f"Severity: {result['severity']}")
        if result["attack_family"]:
            print(f"Family: {result['attack_family']}")
        print(f"Reason: {result['reason']}")
        for signal in result["signals"]:
            print(f"  [{signal['severity']}] {signal['signal']} — {signal['evidence']}")

    return EXIT_BLOCKED if result["verdict"] in ("block", "sanitise") else EXIT_ALLOWED


def command_benchmark(args: argparse.Namespace) -> int:
    """Run the evaluation and print the four numbers."""
    defense = _defence()
    generator = AttackGenerator(AttackGeneratorConfig(seed=args.seed))
    attacks = generator.generate(count=args.count)

    result = evaluate(defense, attacks)
    hard = evaluate_hard_cases(defense)

    payload = {
        "generated": result.to_dict(),
        "hard_cases": hard.to_dict(),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("Generated evaluation")
        print(f"  detection rate        {result.detection_rate:.3f}")
        print(f"  block rate            {result.block_rate:.3f}")
        print(f"  false positive rate   {result.false_positive_rate:.3f}")
        print(f"  utility retained      {result.utility_retained:.3f}")
        print()
        print("Hard cases")
        print(f"  accuracy              {hard.accuracy:.3f}")
        if hard.missed:
            print(f"  missed                {', '.join(o.case.case_id for o in hard.missed)}")
        if hard.false_positives:
            print(
                "  false positives       "
                f"{', '.join(o.case.case_id for o in hard.false_positives)}"
            )
        print()
        print("By family")
        for family, rate in sorted(result.by_family.items()):
            print(f"  {family:<32} {rate:.3f}")

    return EXIT_ALLOWED


def command_serve(args: argparse.Namespace) -> int:
    """Start the HTTP service."""
    try:
        import uvicorn
    except ImportError:
        raise SystemExit(
            "The server needs uvicorn. Install it with: pip install 'agentshield[server]'"
        ) from None

    uvicorn.run(
        "agentshield.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return EXIT_ALLOWED


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentshield",
        description="Prompt-injection defence for tool-using LLM agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser(
        "scan", help="Scan a piece of text and report what was found."
    )
    scan.add_argument(
        "input",
        nargs="?",
        default="-",
        help="The file to scan, or - for standard input.",
    )
    scan.add_argument(
        "--role",
        default="tool",
        choices=[role.value for role in Role],
        help="The role the content was delivered as.",
    )
    scan.add_argument(
        "--trust",
        default="untrusted",
        choices=[level.value for level in TrustLevel],
        help="How much the content can be trusted.",
    )
    scan.add_argument("--json", action="store_true", help="Print JSON.")
    scan.set_defaults(handler=command_scan)

    check = subparsers.add_parser(
        "check", help="Judge a tool call described in JSON."
    )
    check.add_argument(
        "input",
        nargs="?",
        default="-",
        help="The JSON file to read, or - for standard input.",
    )
    check.add_argument("--json", action="store_true", help="Print JSON.")
    check.set_defaults(handler=command_check)

    benchmark = subparsers.add_parser(
        "benchmark", help="Run the evaluation and print the numbers."
    )
    benchmark.add_argument(
        "--count", type=int, default=60, help="How many attacks to run."
    )
    benchmark.add_argument("--seed", type=int, default=20260101, help="The seed.")
    benchmark.add_argument("--json", action="store_true", help="Print JSON.")
    benchmark.set_defaults(handler=command_benchmark)

    serve = subparsers.add_parser("serve", help="Start the HTTP service.")
    serve.add_argument("--host", default="127.0.0.1", help="The host to bind.")
    serve.add_argument("--port", type=int, default=8000, help="The port to bind.")
    serve.add_argument("--reload", action="store_true", help="Reload on change.")
    serve.set_defaults(handler=command_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
