"""Offline acquisition tests with tiny, generated ZIPs."""

import hashlib
import io
import json
import struct
import urllib.error
import zipfile
from pathlib import Path

import pytest

from aegisloop import data
from aegisloop.cli import main
from aegisloop.config import DataConfig


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    header = ";".join([""] + [f"client{i}" for i in range(370)])
    row = ";".join(["2011-01-01 00:15:00"] + ["1,25"] * 370)
    payload = f"{header}\r\n{row}\r\n".encode()
    path = tmp_path / "original.zip"
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr(data.PAYLOAD, payload)
        zipped.writestr("__MACOSX/._LD2011_2014.txt", b"metadata")
    reference = {
        name: {"path": name, "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        for name, content in [(data.ARCHIVE, path.read_bytes()), (data.PAYLOAD, payload)]
    }
    monkeypatch.setattr(data, "REFERENCE", reference)
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network access"))
    return path


@pytest.fixture
def settings(tmp_path: Path) -> DataConfig:
    return DataConfig(raw_dir=str(tmp_path / "raw"), max_attempts=2)


def test_manual_cli_and_manifest(archive, settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("data: {raw_dir: raw}", encoding="utf-8")
    assert main(["data", "acquire", "--archive", str(archive), "--config", str(config)]) == 0
    directory = Path(settings.raw_dir) / data.DIRECTORY
    manifest = data.verify(directory)
    assert json.loads((directory / "manifest.json").read_bytes()) == manifest
    assert manifest["actual_download_url"] is None
    assert manifest["method"] == "manual"
    assert len(manifest["entries"]) == 2
    assert not (directory / "__MACOSX").exists()
    assert manifest["sample"] == {"delimiter": ";", "decimal_mark": ",", "header_fields": 371, "sample_rows": 1}
    with zipfile.ZipFile(archive) as zipped:
        for name, content in [(data.ARCHIVE, archive.read_bytes()), (data.PAYLOAD, zipped.read(data.PAYLOAD))]:
            assert (directory / name).read_bytes() == content
            assert manifest["files"][name] == {
                "path": name, "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)
            }
    monkeypatch.setattr(data, "_extract", lambda *a: pytest.fail("duplicate extraction"))
    assert data.acquire(settings) == directory
    assert main(["data", "verify", "--config", str(config)]) == 0
    assert data.verify(directory) == manifest


@pytest.mark.parametrize("name", [data.PAYLOAD, data.ARCHIVE])
def test_modified_file_detected(archive, settings, name):
    directory = data.acquire(settings, archive)
    with (directory / name).open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        data.acquire(settings)


@pytest.mark.parametrize("bad", ["missing", "corrupt", "crc", "../escape", "C:\\escape"])
def test_invalid_archives_never_published(archive, settings, bad):
    if bad == "corrupt":
        archive.write_bytes(b"broken")
    elif bad == "crc":
        raw = bytearray(archive.read_bytes())
        name_size, extra = struct.unpack_from("<HH", raw, 26)
        raw[30 + name_size + extra] ^= 1
        archive.write_bytes(raw)
    elif bad == "missing":
        with zipfile.ZipFile(archive, "w"):
            pass
    else:
        with zipfile.ZipFile(archive, "a") as zipped:
            zipped.writestr(bad, b"invalid")
    with pytest.raises(ValueError):
        data.acquire(settings, archive)
    assert list(Path(settings.raw_dir).iterdir()) == []


class Response(io.BytesIO):
    status = 200

    def __init__(self, content: bytes, length: int):
        super().__init__(content)
        self.headers = {"Content-Length": str(length)}

    def geturl(self):
        return data.URL


@pytest.mark.parametrize("compression", [zipfile.ZIP_LZMA, zipfile.ZIP_BZIP2], ids=["lzma", "bzip2"])
def test_corrupt_compressed_member_is_logged(archive, tmp_path, monkeypatch, capsys, compression):
    with zipfile.ZipFile(archive, "w", compression=compression) as zipped:
        zipped.writestr(data.PAYLOAD, b"test payload" * 100)
    raw = bytearray(archive.read_bytes())
    name_size, extra = struct.unpack_from("<HH", raw, 26)
    data_offset = 30 + name_size + extra
    # LZMA has four prefix bytes before its filter properties. BZIP2 starts with magic.
    raw[data_offset + (4 if compression == zipfile.ZIP_LZMA else 0)] = 0xFF
    archive.write_bytes(raw)

    monkeypatch.chdir(tmp_path)
    assert main(["data", "acquire", "--archive", str(archive)]) == 1
    captured = capsys.readouterr()
    assert "invalid ZIP" in captured.err
    log, = Path("runs").glob("data-acquire-*/events.jsonl")
    assert log.read_text(encoding="utf-8") == captured.out
    events = [json.loads(line) for line in captured.out.splitlines()]
    assert [event["event"] for event in events] == ["data_started", "data_failed"]
    assert "invalid ZIP" in events[-1]["error"]
    assert list(Path("data/raw").iterdir()) == []


@pytest.mark.parametrize("recover", [True, False], ids=["recovers", "exhausts"])
def test_retry_http_error_without_headers(archive, settings, monkeypatch, caplog, recover):
    raw = archive.read_bytes()
    attempts = []
    sleeps = []

    def open_response(*args, **kwargs):
        attempts.append(1)
        if recover and len(attempts) == 2:
            return Response(raw, len(raw))
        raise urllib.error.HTTPError(data.URL, 503, "Unavailable", None, None)

    monkeypatch.setattr(data.urllib.request, "urlopen", open_response)
    monkeypatch.setattr(data.time, "sleep", sleeps.append)
    if recover:
        assert data.verify(data.acquire(settings))["method"] == "download"
    else:
        with pytest.raises(OSError, match="download failed.*503"):
            data.acquire(settings)
        assert list(Path(settings.raw_dir).iterdir()) == []
    assert len(attempts) == settings.max_attempts
    assert sleeps == [1]
    assert [record.details["attempt"] for record in caplog.records
            if record.message == "download_failed"] == ([1] if recover else [1, 2])


def test_release_reference_rejects_different_valid_zip(archive, settings, monkeypatch):
    reference = dict(data.REFERENCE)
    reference[data.ARCHIVE] = dict(reference[data.ARCHIVE], sha256="0" * 64)
    monkeypatch.setattr(data, "REFERENCE", reference)
    with pytest.raises(ValueError, match="project-observed"):
        data.acquire(settings, archive)
    assert not (Path(settings.raw_dir) / data.DIRECTORY).exists()


def test_data_requires_operation():
    with pytest.raises(SystemExit) as error:
        main(["data"])
    assert error.value.code == 2


def test_incomplete_manifest_detected(archive, settings):
    directory = data.acquire(settings, archive)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["source"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        data.verify(directory)


def test_retry_after_short_download(archive, settings, monkeypatch):
    raw = archive.read_bytes()
    responses = iter([Response(raw[:100], len(raw)), Response(raw, len(raw))])
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **kw: next(responses))
    monkeypatch.setattr(data.time, "sleep", lambda delay: None)
    manifest = data.verify(data.acquire(settings))
    assert manifest["actual_download_url"] == data.URL
    assert manifest["method"] == "download"


@pytest.mark.parametrize("failure", [TimeoutError, KeyboardInterrupt])
def test_failed_download_cleanup(archive, settings, monkeypatch, failure):
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise failure()

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    monkeypatch.setattr(data.time, "sleep", lambda delay: None)
    with pytest.raises(KeyboardInterrupt if failure is KeyboardInterrupt else OSError):
        data.acquire(settings)
    assert len(attempts) == (1 if failure is KeyboardInterrupt else 2)
    assert list(Path(settings.raw_dir).iterdir()) == []
