"""Harness tests run without Docker, API credentials, downloads or generated YOLO code."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from basic_agent import yolo_eval, yolo_tools
from basic_agent.yolo_agent import run_agent
from basic_agent.yolo_tools import DockerSandbox, TestResult as SandboxResult, make_yolo_tools


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "fixture"
    (root / "images").mkdir(parents=True)
    (root / "images/street.jpg").write_bytes(b"unchanged test image")
    (root / "test_detect.py").write_text("# reference test\n", encoding="utf-8")
    return root


def passed():
    return SandboxResult(0, "4 passed", passed=4, collected=4)


@pytest.fixture
def sandbox():
    return Mock(spec=DockerSandbox, run=Mock(return_value=passed()))


def tools_for(root, sandbox, events=None):
    return {tool.name: tool for tool in make_yolo_tools(root, sandbox, events)}


@pytest.mark.parametrize("path", ["../outside.py", "C:/outside.py", "/etc/passwd", "detect.py:secret"])
def test_read_stays_inside_workspace(fixture, sandbox, path):
    assert tools_for(fixture, sandbox)["read_file"].invoke({"path": path}).startswith("Error:")


@pytest.mark.parametrize("path", ["test_detect.py", "images/street.jpg", "conftest.py", "../detect.py", "./detect.py"])
def test_only_detect_is_writable(fixture, sandbox, path):
    before = yolo_eval.input_hashes(fixture)
    result = tools_for(fixture, sandbox)["write_file"].invoke({"path": path, "content": "changed"})
    assert result.startswith("Error:")
    assert yolo_eval.input_hashes(fixture) == before


def test_text_read_and_search(fixture, sandbox):
    tools = tools_for(fixture, sandbox)
    assert tools["read_file"].invoke({"path": "test_detect.py"}) == "# reference test\n"
    assert "test_detect.py:1:" in tools["grep"].invoke({"pattern": "reference"})


def test_write_replaces_hardlink_without_changing_test(fixture, sandbox):
    os.link(fixture / "test_detect.py", fixture / "detect.py")
    tools_for(fixture, sandbox)["write_file"].invoke({"path": "detect.py", "content": "# new source\n"})
    assert (fixture / "test_detect.py").read_text() == "# reference test\n"


def test_symlink_escape_is_refused(fixture, sandbox, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("private")
    try:
        (fixture / "detect.py").symlink_to(outside)
    except OSError:
        pytest.skip("This Windows account cannot create symbolic links")
    tools = tools_for(fixture, sandbox)
    assert tools["read_file"].invoke({"path": "detect.py"}).startswith("Error:")
    assert tools["write_file"].invoke({"path": "detect.py", "content": "new"}).startswith("Error:")
    assert outside.read_text() == "private"


def test_fresh_workspaces_exclude_caches_and_do_not_reuse_source(fixture, tmp_path):
    (fixture / "__pycache__").mkdir()
    (fixture / "__pycache__/stale.pyc").write_bytes(b"stale")
    first = yolo_eval.fresh_workspace(fixture, tmp_path / "runs")
    second = yolo_eval.fresh_workspace(fixture, tmp_path / "runs")
    assert first != second
    assert not (first / "__pycache__").exists()
    (first / "detect.py").write_text("# agent output")
    assert not (fixture / "detect.py").exists() and not (second / "detect.py").exists()
    with pytest.raises(ValueError, match="outside"):
        yolo_eval.fresh_workspace(fixture, fixture / "runs")
    (fixture / "detect.py").write_text("# forbidden seed")
    with pytest.raises(ValueError, match="must not contain"):
        yolo_eval.fresh_workspace(fixture, tmp_path / "runs")


def test_eval_requires_testing_after_final_write(fixture, sandbox, tmp_path):
    root = yolo_eval.fresh_workspace(fixture, tmp_path / "runs")
    original = yolo_eval.input_hashes(fixture)
    events = []
    tools = tools_for(root, sandbox, events)
    tools["write_file"].invoke({"path": "detect.py", "content": "# first"})
    tools["run_tests"].invoke({})
    tools["write_file"].invoke({"path": "detect.py", "content": "# second"})
    report = yolo_eval.evaluate(root, fixture, original, events, sandbox)
    assert not report["success"] and not report["tested_latest_code"]
    tools["run_tests"].invoke({})
    report = yolo_eval.evaluate(root, fixture, original, events, sandbox)
    assert report["success"]
    verified = Path(report["verification_workspace"])
    assert verified != root
    assert (verified / "test_detect.py").read_bytes() == (fixture / "test_detect.py").read_bytes()
    assert (verified / "detect.py").read_text() == "# second"


@pytest.mark.parametrize("tampered", ["test_detect.py", "images/street.jpg", "conftest.py"])
def test_eval_rejects_modified_inputs(fixture, sandbox, tmp_path, tampered):
    root = yolo_eval.fresh_workspace(fixture, tmp_path / "runs")
    original = yolo_eval.input_hashes(fixture)
    events = []
    tools = tools_for(root, sandbox, events)
    tools["write_file"].invoke({"path": "detect.py", "content": "# code"})
    tools["run_tests"].invoke({})
    (root / tampered).write_bytes(b"tampered")
    report = yolo_eval.evaluate(root, fixture, original, events, sandbox)
    assert not report["success"] and not report["inputs_unchanged"]
    assert report["verification_workspace"] is None


def test_independent_failure_overrides_agent_pass(fixture, sandbox, tmp_path):
    root = yolo_eval.fresh_workspace(fixture, tmp_path / "runs")
    events = []
    tools = tools_for(root, sandbox, events)
    tools["write_file"].invoke({"path": "detect.py", "content": "# code"})
    tools["run_tests"].invoke({})
    sandbox.run.return_value = SandboxResult(1, "failed", failed=1, collected=1)
    report = yolo_eval.evaluate(root, fixture, yolo_eval.input_hashes(fixture), events, sandbox)
    assert report["tested_latest_code"] and not report["success"] and not report["tests_passed"]


@pytest.mark.parametrize("result", [
    SandboxResult(0), SandboxResult(5),
    SandboxResult(0, passed=1, skipped=1, collected=2),
    SandboxResult(0, passed=1, errors=1, collected=1),
    SandboxResult(0, passed=1, collected=1, timed_out=True),
])
def test_exit_zero_alone_is_not_success(result):
    assert not result.success


def test_docker_limits_read_only_mount_and_no_host_credentials(fixture, monkeypatch):
    commands = []
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-forward")

    def run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            data = {"exit_code": 0, "passed": 4, "failed": 0, "errors": 0, "skipped": 0, "collected": 4}
            kwargs["stdout"].write((yolo_tools.REPORT_PREFIX + json.dumps(data)).encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(yolo_tools.subprocess, "run", run)
    assert DockerSandbox().run(fixture).success
    command = commands[0]
    for option, value in [("--network", "none"), ("--cap-drop", "ALL"), ("--pids-limit", "128"), ("--user", "65534:65534")]:
        assert command[command.index(option) + 1] == value
    assert "--read-only" in command
    assert command[command.index("--mount") + 1].endswith("target=/workspace,readonly")
    assert "OPENAI_API_KEY" not in " ".join(command) and "do-not-forward" not in " ".join(command)
    assert commands[-1][1:3] == ["rm", "--force"]


def test_timeout_removes_container(fixture, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            kwargs["stdout"].write(b"partial output")
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(yolo_tools.subprocess, "run", run)
    result = DockerSandbox(timeout=1).run(fixture)
    assert result.timed_out and not result.success and "partial output" in result.output
    assert commands[-1][1:3] == ["rm", "--force"]


def test_missing_docker_report_is_failure(fixture, monkeypatch):
    monkeypatch.setattr(yolo_tools.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0))
    result = DockerSandbox().run(fixture)
    assert not result.success and "Missing" in result.error


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_real_agent_graph_repairs_after_test_feedback(fixture, sandbox):
    def call(name, args, index):
        return AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": str(index)}],
            usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )

    model = ScriptedModel(responses=[
        call("read_file", {"path": "test_detect.py"}, 1),
        call("write_file", {"path": "detect.py", "content": "# first attempt"}, 2),
        call("run_tests", {}, 3),
        call("write_file", {"path": "detect.py", "content": "# repaired attempt"}, 4),
        call("run_tests", {}, 5),
        AIMessage(content="Four tests passed after repair."),
    ])
    sandbox.run.side_effect = [SandboxResult(1, "AssertionError", failed=1, collected=1), passed()]
    events = []
    result = asyncio.run(run_agent(fixture, sandbox, events, model=model, agent_timeout=10))
    assert [event["tool"] for event in events] == ["read_file", "write_file", "run_tests", "write_file", "run_tests"]
    assert not events[2]["result"]["success"] and events[4]["result"]["success"]
    assert (fixture / "detect.py").read_text() == "# repaired attempt"
    assert "passed" in result["messages"][-1].content


def test_missing_docker_saves_failure_report_without_calling_model(fixture, sandbox, tmp_path, monkeypatch):
    sandbox.check.side_effect = RuntimeError("Docker unavailable")
    agent = Mock()
    monkeypatch.setattr(yolo_eval, "run_agent", agent)
    report = asyncio.run(yolo_eval.run_case(fixture, tmp_path / "runs", sandbox))
    agent.assert_not_called()
    assert report["cause"] == "harness" and not report["success"]
    saved = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
    assert saved["tests_unchanged"] and not saved["file_created"]
    assert "Docker unavailable" in saved["agent_error"]


def test_runner_counts_actual_pytest_outcomes(tmp_path):
    sample = tmp_path / "test_outcomes.py"
    sample.write_text(
        "import pytest\n"
        "def test_pass(): pass\n"
        "def test_fail(): assert False\n"
        "def test_skip(): pytest.skip('expected')\n"
        "@pytest.fixture\ndef broken(): raise RuntimeError('setup')\n"
        "def test_error(broken): pass\n",
        encoding="utf-8",
    )
    runner_dir = Path(__file__).resolve().parents[1] / "sandbox/yolo"
    code = (
        "import sys, json, pytest; sys.path.insert(0, sys.argv[1]); "
        "from runner import Counts; counts = Counts(); "
        "code = pytest.main(['-q', '-p', 'no:cacheprovider', '--noconftest', sys.argv[2]], plugins=[counts]); "
        "print('COUNTS=' + json.dumps({**vars(counts), 'exit_code': int(code)}))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(runner_dir), str(sample)],
        capture_output=True, text=True, timeout=30, cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result.returncode == 0, result.stderr
    counts = json.loads(next(line.removeprefix("COUNTS=") for line in result.stdout.splitlines() if line.startswith("COUNTS=")))
    assert counts == {"passed": 1, "failed": 1, "errors": 1, "skipped": 1, "collected": 4, "exit_code": 1}, result.stdout + result.stderr
