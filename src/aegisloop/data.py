"""Acquire, preserve, and verify the original UCI electricity load diagrams."""

import csv
import hashlib
import http.client
import json
import logging
import lzma
import os
import platform
import re
import shutil
import ssl
import stat
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from aegisloop.config import Config, DataConfig
from aegisloop.run_logging import create_run_dir, run_logger

PAGE = "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014"
URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
ARCHIVE = "electricityloaddiagrams20112014.zip"
PAYLOAD = "LD2011_2014.txt"
DIRECTORY = "uci-electricity-321"
CHUNK = 1024 * 1024
ARCHIVE_LIMIT = 350 * CHUNK
PAYLOAD_LIMIT = 850 * CHUNK
REFERENCE = json.loads(Path(__file__).with_name("uci_321_reference.json").read_text(encoding="utf-8"))
LOG = logging.getLogger(__name__)


def _copy(source: BinaryIO, target: BinaryIO | None, limit: int) -> tuple[int, str]:
    """Hash a bounded stream, optionally copying its exact bytes."""
    digest = hashlib.sha256()
    size = 0
    while True:
        try:
            block = source.read(CHUNK)
        except OSError as exc:
            # The BZIP2 decoder reports corrupt streams as OSError without an errno.
            if isinstance(source, zipfile.ZipExtFile) and exc.errno is None:
                raise ValueError(f"invalid ZIP: {exc}") from exc
            raise
        if not block:
            break
        size += len(block)
        if size > limit:
            raise ValueError("file exceeds acquisition size limit")
        digest.update(block)
        if target is not None:
            target.write(block)
    return size, digest.hexdigest()


def fingerprint(path: Path, limit: int) -> dict:
    """Measure the stored byte length and SHA-256 in one chunked pass."""
    with path.open("rb") as stream:
        size, digest = _copy(stream, None, limit)
    return {"path": path.name, "size_bytes": size, "sha256": digest}


def _browser_origin(archive: Path) -> str | None:
    """Recognize UCI's URL if Windows retained browser download metadata."""
    if os.name == "nt":
        try:
            with open(f"{archive}:Zone.Identifier", "rb") as stream:
                lines = stream.read(8192).rstrip(b"\0\r\n").splitlines()
            if f"HostUrl={URL}".encode() in lines:
                return URL
        except OSError:
            pass
    return None


def _download(path: Path, settings: DataConfig, logger: logging.Logger) -> str:
    for attempt in range(1, settings.max_attempts + 1):
        delay = min(2 ** (attempt - 1), 30)
        try:
            with urllib.request.urlopen(URL, timeout=settings.timeout_seconds) as response:
                if response.geturl() != URL or response.status != 200:
                    raise ValueError("unexpected download URL or response status")
                length = response.headers.get("Content-Length")
                with path.open("wb") as output:
                    size, _ = _copy(response, output, ARCHIVE_LIMIT)
                if length is not None and size != int(length):
                    raise ConnectionError("incomplete HTTP response")
                if not zipfile.is_zipfile(path):
                    raise ConnectionError("response lacks a complete ZIP directory")
                return response.geturl()
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            wait = exc.headers.get("Retry-After", "") if exc.headers is not None else ""
            if wait.isdecimal():
                delay = min(int(wait), 30)
            error = str(exc)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if isinstance(getattr(exc, "reason", None), ssl.SSLError):
                raise
            error = str(exc)
        logger.warning("download_failed", extra={"details": {"attempt": attempt, "error": error}})
        if attempt < settings.max_attempts:
            time.sleep(delay)
    raise OSError(f"download failed: {error}. Download {URL} and run aegisloop data acquire --archive PATH")


def _extract(archive: Path, destination: Path) -> tuple[list[dict], dict]:
    allowed = {PAYLOAD: PAYLOAD_LIMIT, "__MACOSX/": 0, f"__MACOSX/._{PAYLOAD}": CHUNK}
    entries = []
    seen = set()
    try:
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                name = info.orig_filename
                kind = stat.S_IFMT(info.external_attr >> 16)
                expected_kind = stat.S_IFDIR if name.endswith("/") else stat.S_IFREG
                if (name not in allowed or name in seen or kind not in (0, expected_kind)
                        or info.flag_bits & 1 or info.file_size > allowed[name]):
                    raise ValueError(f"unexpected or unsafe ZIP entry {name!r}")
                seen.add(name)
                entries.append({"name": name, "size_bytes": info.file_size, "crc32": f"{info.CRC:08x}"})
            if PAYLOAD not in seen:
                raise ValueError(f"missing expected ZIP entry {PAYLOAD}")
            if shutil.disk_usage(destination.parent).free < zipped.getinfo(PAYLOAD).file_size:
                raise OSError("insufficient space for extracted dataset")
            for info in zipped.infolist():
                with zipped.open(info) as member:
                    if info.filename == PAYLOAD:
                        with destination.open("xb") as output:
                            size, digest = _copy(member, output, allowed[info.filename])
                    else:
                        size, _ = _copy(member, None, allowed[info.filename])
                    if size != info.file_size:
                        raise ValueError(f"incomplete ZIP entry {info.filename}")
        stored = fingerprint(destination, PAYLOAD_LIMIT)
        if stored["sha256"] != digest:
            raise ValueError("extracted payload differs from ZIP member")
    except (zipfile.BadZipFile, EOFError, zlib.error, lzma.LZMAError, NotImplementedError) as exc:
        raise ValueError(f"invalid ZIP: {exc}") from exc
    return entries, stored


def _inspect(path: Path) -> dict:
    """Inspect only the header and first four available records."""
    with path.open("rb") as stream:
        lines = []
        for _ in range(5):
            line = stream.readline(65537)
            if not line:
                break
            if len(line) > 65536:
                raise ValueError("oversized sample record")
            lines.append(line.decode("utf-8-sig"))
    if len(lines) < 2:
        raise ValueError("missing header or initial sample")
    delimiter = csv.Sniffer().sniff(lines[0], delimiters=";\t,").delimiter
    header, *rows = csv.reader(lines, delimiter=delimiter, strict=True)
    if delimiter != ";" or len(header) != 371 or len(set(header[1:])) != 370:
        raise ValueError("unexpected UCI header")
    markers = set()
    for row in rows:
        if len(row) != len(header):
            raise ValueError("sample field count differs from header")
        for value in row[1:]:
            if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:[Ee][+-]?\d+)?", value):
                raise ValueError("invalid numeric field in initial sample")
            markers.update(set(value) & {",", "."})
    if len(markers) > 1:
        raise ValueError("inconsistent sample decimal conventions")
    return {"delimiter": delimiter, "decimal_mark": next(iter(markers), None),
            "header_fields": len(header), "sample_rows": len(rows)}


def verify(directory: Path) -> dict:
    """Verify both stored files against the acquisition manifest and release reference."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("invalid dataset manifest")
    source = manifest.get("source")
    if (not isinstance(source, dict) or source.get("page") != PAGE
            or source.get("official_download_url") != URL or not manifest.get("acquired_utc")
            or manifest.get("method") not in ("download", "manual")
            or not manifest.get("archive_integrity") or not manifest.get("entries")
            or not manifest.get("sample")):
        raise ValueError("missing or inconsistent dataset provenance")
    actual_url = manifest.get("actual_download_url")
    if actual_url != URL and (actual_url is not None or manifest["method"] == "download"):
        raise ValueError("inconsistent dataset download URL")
    for name, limit in ((ARCHIVE, ARCHIVE_LIMIT), (PAYLOAD, PAYLOAD_LIMIT)):
        actual = fingerprint(directory / name, limit)
        if actual != manifest["files"].get(name) or actual != REFERENCE[name]:
            raise ValueError(f"fingerprint mismatch for {name}")
    return manifest


def acquire(settings: DataConfig, archive: Path | None = None, logger: logging.Logger = LOG) -> Path:
    """Publish a verified directory or check the existing acquisition offline."""
    root = Path(settings.raw_dir)
    final = root / DIRECTORY
    if final.exists():
        manifest = verify(final)
        if archive and fingerprint(archive, ARCHIVE_LIMIT)["sha256"] != manifest["files"][ARCHIVE]["sha256"]:
            raise ValueError("supplied archive differs from existing acquisition")
        return final
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acquiring-", dir=root) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        partial = stage / "download.part"
        if archive is None:
            actual_url = _download(partial, settings, logger)
        else:
            actual_url = _browser_origin(archive)
            with archive.open("rb") as source, partial.open("xb") as output:
                _copy(source, output, ARCHIVE_LIMIT)
        partial.rename(stage / ARCHIVE)
        entries, payload = _extract(stage / ARCHIVE, stage / PAYLOAD)
        files = {ARCHIVE: fingerprint(stage / ARCHIVE, ARCHIVE_LIMIT), PAYLOAD: payload}
        if files != REFERENCE:
            raise ValueError("files differ from project-observed UCI reference")
        manifest = {
            "source": {"dataset": "ElectricityLoadDiagrams20112014", "identifier": "UCI 321",
                       "page": PAGE, "official_download_url": URL, "author": "Artur Trindade",
                       "attribution": "Trindade, A. (2015). ElectricityLoadDiagrams20112014. UCI Machine Learning Repository.",
                       "doi": "10.24432/C58C86", "license": "CC BY 4.0",
                       "license_url": "https://creativecommons.org/licenses/by/4.0/", "expected_clients": 370},
            "method": "download" if archive is None else "manual",
            "download_url_evidence": ("HTTP response" if archive is None else
                                      "browser HostUrl" if actual_url else "unknown"),
            "actual_download_url": actual_url, "import_filename": archive.name if archive else None,
            "acquired_utc": datetime.now(UTC).isoformat(), "files": files,
            "archive_integrity": "all entries read and CRC verified", "entries": entries,
            "sample": _inspect(stage / PAYLOAD),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(final)
        except OSError:
            if not final.exists():
                raise
            if verify(final)["files"] != files:
                raise ValueError("concurrent acquisition published different files")
    return final


def run_data(config: Config, operation: str, archive: Path | None) -> None:
    """Run acquisition or offline verification with per-invocation JSON logging."""
    directory = Path(config.data.raw_dir) / DIRECTORY
    run = create_run_dir(Path(config.experiment.output_dir), f"data-{operation}")
    with run_logger(run) as logger:
        logger.info("data_started", extra={"details": {"operation": operation, "python": platform.python_version()}})
        try:
            if operation == "acquire":
                acquire(config.data, archive, logger)
            else:
                verify(directory)
        except (OSError, ValueError, csv.Error) as exc:
            logger.error("data_failed", extra={"details": {"error": str(exc)}})
            raise ValueError(str(exc)) from exc
        logger.info("data_verified", extra={"details": {"manifest": str(directory / "manifest.json")}})
