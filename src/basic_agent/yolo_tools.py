"""Restricted workspace tools and the Docker test runner used by both agent and eval."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import uuid4

from langchain_core.tools import tool

REPORT_PREFIX = "AGENT_STEPS_PYTEST_RESULT="
DEFAULT_IMAGE = "agent-steps-yolo:latest"
MAX_SOURCE_BYTES = 100_000


def solution_hash(root: Path) -> str | None:
    path = root / "detect.py"
    if path.is_symlink() or not path.is_file():
        return None
    return sha256(path.read_bytes()).hexdigest()


@dataclass
class TestResult:
    exit_code: int | None
    output: str = ""
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    collected: int = 0
    timed_out: bool = False
    error: str | None = None

    @property
    def success(self) -> bool:
        return (
            self.exit_code == 0 and not self.error and not self.timed_out
            and self.collected > 0 and self.passed == self.collected
            and self.failed == self.errors == self.skipped == 0
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "success": self.success}


class DockerSandbox:
    """Run each test invocation in a fresh, offline, read-only Linux container."""

    def __init__(self, image: str = DEFAULT_IMAGE, timeout: int = 120):
        if timeout <= 0:
            raise ValueError("Test timeout must be positive")
        self.image = image
        self.timeout = timeout

    def check(self) -> None:
        if not shutil.which("docker"):
            raise RuntimeError("Docker is unavailable. Install/start Docker Desktop with Linux containers.")
        try:
            result = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True, text=True, timeout=20,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Docker is not responding. Start Docker Desktop.") from exc
        if result.returncode:
            raise RuntimeError(
                f"Sandbox image {self.image!r} is unavailable. Start Docker and run "
                f"docker build -t {self.image} sandbox/yolo"
            )

    def run(self, root: Path) -> TestResult:
        root = root.resolve()
        # Docker's --mount CSV syntax cannot represent these paths unambiguously.
        if any(c in str(root) for c in ',\n\r"'):
            return TestResult(None, error="Workspace path contains unsupported Docker mount characters")
        name = f"agent-steps-yolo-{uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--name", name, "--pull", "never",
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--memory", "2g", "--memory-swap", "2g", "--cpus", "2",
            "--pids-limit", "128", "--log-driver", "none",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=256m,mode=1777",
            "--mount", f"type=bind,source={root},target=/workspace,readonly",
            "--workdir", "/workspace", "--env", "HOME=/tmp",
            "--env", "YOLO_CONFIG_DIR=/tmp/ultralytics",
            "--env", "MPLCONFIGDIR=/tmp/matplotlib",
            "--env", "YOLO_WEIGHTS=/opt/weights/yolov8n.pt",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2",
            "--entrypoint", "python", self.image, "-I", "/opt/runner.py",
        ]
        # Keep potentially noisy test output out of the parent process's memory.
        with tempfile.TemporaryFile() as output:
            try:
                completed = subprocess.run(
                    command, stdout=output, stderr=subprocess.STDOUT, timeout=self.timeout,
                )
            except subprocess.TimeoutExpired:
                return TestResult(None, self._tail(output), timed_out=True, error="Tests timed out")
            except OSError as exc:
                return TestResult(None, error=f"Cannot start Docker: {exc}")
            finally:
                # Killing the Docker CLI alone does not stop its container.
                try:
                    subprocess.run(
                        ["docker", "rm", "--force", name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            text = self._tail(output)
        report = None
        for line in text.splitlines():
            if line.startswith(REPORT_PREFIX):
                try:
                    candidate = json.loads(line[len(REPORT_PREFIX):])
                    fields = ("passed", "failed", "errors", "skipped", "collected", "exit_code")
                    if all(type(candidate.get(key)) is int and candidate[key] >= 0 for key in fields):
                        report = candidate
                except (ValueError, AttributeError):
                    pass
        if report is None or report["exit_code"] != completed.returncode:
            return TestResult(completed.returncode, text, error="Missing or inconsistent pytest report")
        return TestResult(
            completed.returncode, text,
            **{key: report[key] for key in ("passed", "failed", "errors", "skipped", "collected")},
        )

    @staticmethod
    def _tail(stream) -> str:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 12000))
        return stream.read().decode("utf-8", errors="replace")


def make_yolo_tools(root: Path, sandbox: DockerSandbox, events: list[dict] | None = None):
    """Bind tools to one workspace; keep the execution ledger outside generated code."""
    root = root.resolve(strict=True)
    events = events if events is not None else []
    lock = Lock()  # Serialize tool batches so writes cannot race test execution.

    def safe(path: str) -> Path:
        relative = Path(path)
        if relative.is_absolute() or ":" in path:
            raise ValueError("Use a relative workspace path")
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Path is outside the workspace")
        return resolved

    @tool
    def read_file(path: str) -> str:
        """Read a UTF-8 text file in the workspace; read test_detect.py before coding."""
        with lock:
            try:
                file = safe(path)
                if file.stat().st_size > MAX_SOURCE_BYTES:
                    return "Error: File is too large for this text tool"
                text = file.read_text(encoding="utf-8")
                events.append({"tool": "read_file", "path": file.relative_to(root).as_posix()})
                return text
            except (OSError, ValueError) as exc:
                return f"Error: {exc}"

    @tool
    def write_file(path: str, content: str) -> str:
        """Create or replace detect.py. Tests, images and every other path are read-only."""
        with lock:
            if path != "detect.py":
                return "Error: Only detect.py is writable"
            if len(content.encode("utf-8")) > MAX_SOURCE_BYTES:
                return "Error: Source exceeds 100 KB"
            destination = root / path
            if destination.is_symlink():
                return "Error: Symbolic links are not writable"
            temporary = None
            try:
                # Atomic replacement also avoids writing through an existing hard link.
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as file:
                    temporary = Path(file.name)
                    file.write(content)
                temporary.replace(destination)
                digest = solution_hash(root)
                events.append({"tool": "write_file", "sha256": digest})
                return "Written detect.py. Run the tests on this version before finishing."
            except OSError as exc:
                return f"Error: {exc}"
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    @tool
    def grep(pattern: str, path: str = ".") -> str:
        """Find literal text in workspace Python files; returns file:line: content."""
        with lock:
            try:
                target = safe(path)
                files = [target] if target.is_file() else sorted(target.rglob("*.py"))
                hits = []
                for file in files:
                    resolved = safe(str(file.relative_to(root)))
                    if resolved.stat().st_size > MAX_SOURCE_BYTES:
                        continue
                    for number, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), 1):
                        if pattern in line:
                            hits.append(f"{file.relative_to(root)}:{number}: {line[:200]}")
                            if len(hits) == 50:
                                return "\n".join(hits)
                return "\n".join(hits) or "No matches"
            except (OSError, ValueError) as exc:
                return f"Error: {exc}"

    @tool
    def run_tests() -> str:
        """Run reference and YOLO contract tests in Docker; return actual counts and errors."""
        with lock:
            digest = solution_hash(root)
            result = sandbox.run(root).to_dict()
            events.append({"tool": "run_tests", "sha256": digest, "result": result})
            return json.dumps(result, ensure_ascii=False)

    return [read_file, write_file, grep, run_tests]
