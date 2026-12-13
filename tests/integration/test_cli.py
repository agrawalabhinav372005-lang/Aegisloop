import json
import subprocess
import sys
from pathlib import Path

import pytest

from aegisloop.cli import FUTURE_COMMANDS, main


def test_smoke_writes_reproducible_samples_in_distinct_runs(tmp_path: Path) -> None:
    config = tmp_path / "smoke config.yaml"
    config.write_text("experiment: {seed: 7, output_dir: output}", encoding="utf-8")
    run_ids = []
    samples = []
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-m", "aegisloop", "smoke", "--config", str(config)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        events = [json.loads(line) for line in result.stdout.splitlines()]
        assert [event["event"] for event in events] == ["smoke_started", "smoke_passed"]
        run_dir = tmp_path / events[1]["run_dir"]
        assert run_dir.parent == tmp_path / "output"
        persisted = (run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert [json.loads(line) for line in persisted.splitlines()] == events
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["status"] == "passed"
        assert metadata["run_id"] == events[0]["run_id"] == events[1]["run_id"] == run_dir.name
        assert metadata["config"]["experiment"]["seed"] == 7
        assert metadata["versions"]["torch"]
        assert set(metadata["samples"]) == {"python", "numpy", "torch"}
        run_ids.append(metadata["run_id"])
        samples.append(metadata["samples"])

    assert len(set(run_ids)) == 2
    assert samples[0] == samples[1]


@pytest.mark.parametrize("command", FUTURE_COMMANDS)
def test_reserved_command_explicitly_fails(command: str, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as error:
        main([command])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert "is not implemented" in output.err
    assert output.out == ""


def test_invalid_config_fails_before_creating_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["smoke", "--config", "missing.yaml"])
    assert error.value.code == 2
    assert "could not read configuration" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_unwritable_output_is_execution_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    existing_file = tmp_path / "file"
    existing_file.touch()
    config = tmp_path / "smoke.yaml"
    config.write_text("experiment: {output_dir: file}", encoding="utf-8")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        assert main(["smoke", "--config", str(config)]) == 1
    assert "aegisloop smoke:" in capsys.readouterr().err
