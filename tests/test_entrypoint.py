"""Integration tests for the actual module entry point."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = "model_based_reflex_agent"


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_module_entrypoint(engine, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [MODULE, "--engine", engine, "--sample", "95", "98", "90"])
    with pytest.raises(SystemExit) as error:
        runpy.run_module(MODULE, run_name="__main__")
    assert error.value.code == 0
    output = capsys.readouterr()
    assert output.err == ""
    for metric in ("CPU", "MEMORY", "TEMPERATURE"):
        assert f"Action: {metric} CRITICAL_ALERT" in output.out


def test_module_is_safe_to_load_without_running_cli():
    namespace = runpy.run_module(f"{MODULE}.__main__", run_name="entrypoint_import")
    assert callable(namespace["main"])


def run_cli(*arguments, no_site_packages=False):
    options = ["-S"] if no_site_packages else []
    return subprocess.run(
        [sys.executable, *options, "-m", MODULE, *arguments],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


def test_subprocess_outputs_match_and_python_needs_no_dependencies():
    samples = (
        "--sample", "80", "90", "75",
        "--sample", "80", "90", "75",
        "--sample", "80", "90", "75",
        "--sample", "95", "98", "90",
        "--sample", "90", "95", "85",
        "--sample", "70", "80", "70",
    )
    pure = run_cli("--engine", "python", *samples, no_site_packages=True)
    graph = run_cli("--engine", "langgraph", *samples)
    assert pure.returncode == graph.returncode == 0
    assert pure.stdout == graph.stdout
    for metric in ("CPU", "MEMORY", "TEMPERATURE"):
        for action in ("WARNING_ALERT", "CRITICAL_ALERT", "DOWNGRADE", "RECOVERY"):
            assert graph.stdout.count(f"Action: {metric} {action}") == 1


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_subprocess_rejects_invalid_sequence_before_processing(engine):
    result = run_cli("--engine", engine, "--sample", "95", "50", "45", "--sample", "nan", "50", "45")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "cpu_usage" in result.stderr


def test_subprocess_invalid_engine():
    result = run_cli("--engine", "unknown", "--sample", "40", "50", "45")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "invalid choice" in result.stderr
