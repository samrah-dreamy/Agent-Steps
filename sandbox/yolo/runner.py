"""Trusted pytest entry point, installed read-only outside the agent workspace."""
import json
import sys

import pytest


class Counts:
    def __init__(self):
        self.passed = self.failed = self.errors = self.skipped = self.collected = 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors += 1

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped += 1
        elif report.failed:
            if report.when == "call":
                self.failed += 1
            else:
                self.errors += 1
        elif report.when == "call" and report.passed:
            self.passed += 1


if __name__ == "__main__":
    # -I avoids ambient PYTHONPATH/user site imports. Add the workspace only after
    # importing pytest, so generated code cannot shadow the test framework.
    sys.path.insert(0, "/workspace")
    counts = Counts()
    code = int(pytest.main([
        "-q", "-ra", "--tb=short", "-p", "no:cacheprovider", "--noconftest",
        "-c", "/dev/null", "--rootdir=/workspace", "--import-mode=importlib",
        "/workspace/test_detect.py", "/opt/test_contract.py",
    ], plugins=[counts]))
    print("\nAGENT_STEPS_PYTEST_RESULT=" + json.dumps({**vars(counts), "exit_code": code}), flush=True)
    sys.exit(code)
