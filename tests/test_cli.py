import pytest

from model_based_reflex_agent.infrastructure.cli import main


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_cli_sequence(capsys, engine):
    result = main([
        "--engine", engine,
        "--sample", "85", "50", "45",
        "--sample", "88", "50", "45",
        "--sample", "90", "50", "45",
    ])
    output = capsys.readouterr().out
    assert result == 0
    assert output.count("Action: NO_ACTION") == 2
    assert output.count("Action: CPU WARNING_ALERT") == 1


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_cli_invalid_sequence_has_no_output(capsys, engine):
    result = main(["--engine", engine, "--sample", "95", "50", "45", "--sample", "105", "50", "45"])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "[ERROR]" in captured.err


@pytest.mark.parametrize("args", [[], ["--sample", "85", "50"], ["--sample", "x", "50", "45"]])
def test_cli_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_cli_unexpected_error(monkeypatch, capsys):
    from model_based_reflex_agent.infrastructure import cli

    def fail(self, percept):
        raise RuntimeError("Update failed")

    monkeypatch.setattr(cli.ModelBasedReflexAgent, "step", fail)
    assert main(["--engine", "python", "--sample", "85", "50", "45"]) == 1
    assert "[ERROR] Update failed" in capsys.readouterr().err



def test_cli_default_engine_is_langgraph(monkeypatch, capsys):
    from model_based_reflex_agent.infrastructure.langgraph_engine import LangGraphEngine

    def fail(self, percept):
        raise RuntimeError("Graph failed")

    monkeypatch.setattr(LangGraphEngine, "step", fail)
    assert main(["--sample", "85", "50", "45"]) == 1
    assert "[ERROR] Graph failed" in capsys.readouterr().err
