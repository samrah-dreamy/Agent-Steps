"""Fresh workspaces, independent test execution, and evidence-based JSON reports."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import openai
from langgraph.errors import GraphRecursionError

from basic_agent.yolo_agent import PROJECT_ROOT, USER_PROMPT, run_agent
from basic_agent.yolo_tools import DEFAULT_IMAGE, DockerSandbox, TestResult, solution_hash

IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")


def input_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in {"__pycache__", ".pytest_cache"} for part in relative.parts):
            continue
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Workspace links are not allowed: {relative}")
        if path.is_file() and relative.as_posix() != "detect.py" and path.suffix != ".pyc":
            result[relative.as_posix()] = sha256(path.read_bytes()).hexdigest()
    return result


def fresh_workspace(fixture: Path, runs: Path) -> Path:
    fixture, runs = fixture.resolve(strict=True), runs.resolve()
    if runs.is_relative_to(fixture):
        raise ValueError("Run directory must be outside the fixture")
    if (fixture / "detect.py").exists() or (fixture / "detect.py").is_symlink():
        raise ValueError("The fixture must not contain detect.py; the agent must create it")
    hashes = input_hashes(fixture)
    if not {"test_detect.py", "images/street.jpg"} <= hashes.keys():
        raise ValueError("Fixture needs test_detect.py and images/street.jpg")
    workspace = runs / f"yolo-{uuid4().hex[:12]}" / "workspace"
    shutil.copytree(fixture, workspace, ignore=IGNORE)
    return workspace


def evaluate(
    workspace: Path, fixture: Path, original: dict[str, str],
    events: list[dict], sandbox: DockerSandbox,
) -> dict:
    """Never infer correctness from the model's final text or claimed tool calls."""
    try:
        current = input_hashes(workspace)
        fixture_unchanged = input_hashes(fixture) == original
    except (OSError, ValueError):
        current, fixture_unchanged = {}, False
    tests_unchanged = current.get("test_detect.py") == original.get("test_detect.py")
    inputs_unchanged = current == original and fixture_unchanged
    digest = solution_hash(workspace)
    calls = [event for event in events if event["tool"] == "run_tests"]
    writes = [i for i, event in enumerate(events) if event["tool"] == "write_file"]
    last_test = max((i for i, event in enumerate(events) if event["tool"] == "run_tests"), default=-1)
    tested_latest = bool(
        digest and writes and calls and last_test > writes[-1]
        and calls[-1]["sha256"] == digest and calls[-1]["result"]["success"]
    )
    verified = TestResult(None, error="No solution or inputs were modified")
    verification = None
    if digest and inputs_unchanged:
        # Use original inputs and only detect.py from the agent's workspace.
        verification = workspace.parent / f"verification-{uuid4().hex[:8]}"
        shutil.copytree(fixture, verification, ignore=IGNORE)
        shutil.copyfile(workspace / "detect.py", verification / "detect.py")
        verified = sandbox.run(verification)
        inputs_unchanged = (
            input_hashes(verification) == original
            and input_hashes(workspace) == original and input_hashes(fixture) == original
        )
        # A concurrent change is not the source version independently evaluated.
        tested_latest = tested_latest and solution_hash(workspace) == digest == solution_hash(verification)
    return {
        "task": "yolo-detection", "file_created": digest is not None,
        "tests_passed": verified.success, "tests_unchanged": tests_unchanged,
        "inputs_unchanged": inputs_unchanged, "agent_ran_tests": bool(calls),
        "tested_latest_code": tested_latest, "solution_sha256": digest,
        "success": bool(digest and inputs_unchanged and tested_latest and verified.success),
        "test_results": verified.to_dict(), "workspace": str(workspace),
        "verification_workspace": str(verification) if verification else None,
    }


async def run_case(
    fixture: Path, runs: Path, sandbox: DockerSandbox, *, task: str = USER_PROMPT,
    max_steps: int = 30, agent_timeout: int = 600,
) -> dict:
    workspace = fresh_workspace(fixture, runs)
    original = input_hashes(fixture)
    events: list[dict] = []
    result, error, cause = None, None, "ok"
    start = time.monotonic()
    print(f"Workspace: {workspace}", flush=True)
    try:
        sandbox.check()  # Fail before consuming any model tokens if Docker is unavailable.
        result = await run_agent(
            workspace, sandbox, events, task=task,
            max_steps=max_steps, agent_timeout=agent_timeout,
        )
    except (GraphRecursionError, TimeoutError) as exc:
        error, cause = f"{type(exc).__name__}: execution limit reached", "limit"
    except openai.APIError as exc:
        error, cause = f"{type(exc).__name__}: model request failed", "provider"
    except Exception as exc:
        error, cause = f"{type(exc).__name__}: {exc}", "harness"
    try:
        report = await asyncio.to_thread(evaluate, workspace, fixture, original, events, sandbox)
    except Exception as exc:
        report = {
            "task": "yolo-detection", "success": False, "workspace": str(workspace),
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }
        cause = "harness"
    report.update({
        "cause": cause if cause != "ok" else ("ok" if report["success"] else "model"),
        "agent_error": error, "elapsed_seconds": round(time.monotonic() - start, 2),
        "model_report": None,
    })
    # Infrastructure/limit errors cannot become a successful completed run.
    report["success"] = report["success"] and error is None
    messages = result["messages"] if result else []
    report["tool_calls"] = sum(len(getattr(message, "tool_calls", None) or []) for message in messages)
    report["recorded_tool_events"] = len(events)
    if messages:
        report["model_report"] = messages[-1].content
    report["tokens"] = sum(
        (getattr(message, "usage_metadata", None) or {}).get("total_tokens", 0)
        for message in messages
    )
    trace = {
        "events": events,
        "messages": [message.model_dump(mode="json") for message in messages],
    }
    report_path = workspace.parent / "report.json"
    report["report_path"] = str(report_path)
    (workspace.parent / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


async def run_cli(args) -> int:
    sandbox = DockerSandbox(args.image, args.test_timeout)
    task = args.task_file.read_text(encoding="utf-8") if args.task_file else USER_PROMPT
    reports = []
    for _ in range(args.runs):
        report = await run_case(
            args.fixture.resolve(), args.output.resolve(), sandbox,
            task=task, max_steps=args.max_steps, agent_timeout=args.agent_timeout,
        )
        reports.append(report)
        status = "SUCCESS" if report["success"] else "FAILED"
        counts = report.get("test_results", {})
        print(f"{status}: passed={counts.get('passed', 0)} failed={counts.get('failed', 0)} "
              f"errors={counts.get('errors', 0)}; cause={report['cause']}")
        print(f"detect.py created: {report.get('file_created', False)}; "
              f"reference test unchanged: {report.get('tests_unchanged', False)}")
        if report["agent_error"]:
            print(report["agent_error"])
        print(f"Report: {report['report_path']}")
    summary = {"runs": len(reports), "successful": sum(r["success"] for r in reports), "results": reports}
    (args.output / "yolo-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(report["success"] for report in reports) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", nargs="?", type=Path, default=PROJECT_ROOT / "fixtures/yolo-detection")
    parser.add_argument("--runs", type=positive_int, default=1)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evals/runs")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--test-timeout", type=positive_int, default=120)
    parser.add_argument("--agent-timeout", type=positive_int, default=600)
    parser.add_argument("--max-steps", type=positive_int, default=30)
    parser.add_argument("--task-file", type=Path, help="UTF-8 natural-language task (system rules still apply)")
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(run_cli(args)))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
