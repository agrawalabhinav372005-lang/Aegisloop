# Phase 2.1 — Original UCI dataset acquisition

## Outcome

On 14 December 2026 IST, the acquisition CLI imported and validated the original UCI ZIP from the local Downloads directory. The browser's saved `HostUrl` matched the official download endpoint. The local manifest records the import time, source of that URL, exact byte counts, fingerprints, member inventory, sample format, and attribution. The extracted file preserves the original bytes. [UCI dataset page](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [Official ZIP](https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip)

## Locally verified observations

An independent streaming download from UCI completed successfully in run `data-acquire-20261213T212237Z-cd17f3c2ea594757b0a1d52c5c01f984`. The manual import finished first. The network run extracted and checked its own staged copy, compared both file fingerprints with the published import, and reused the matching directory. Thus the preserved acquisition record identifies the manual import, while the second route independently confirms byte identity with the official HTTPS response.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `electricityloaddiagrams20112014.zip` | 261,335,609 | `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1` |
| `LD2011_2014.txt` | 710,998,915 | `d51565f2cb5a6b768d06ba1bbd3c084c6e2f3aab07f00c6f2dcb80e90175124b` |

The ZIP contained the text file, the empty `__MACOSX/` directory entry, and its 1,080-byte `._LD2011_2014.txt` sidecar. All three entries passed CRC checks. Only the text file was extracted. The header contained 371 fields, including 370 distinct client labels. Each of the first four data records had 371 fields. These records used semicolons between fields and commas in fractional values. No sample consumption values are logged.

UCI identifies this as Artur Trindade's 2015 dataset, DOI `10.24432/C58C86`, licensed CC BY 4.0. The quarter-hour frequency, kW units, time-zone conventions, and collection period are provider descriptions. The checkpoint measured file identity and initial record structure. [Attribution and source metadata](../../DATA_SOURCES.md)

## Acquisition and verification

From the repository root, use the existing editable Python 3.12 installation.

~~~powershell
& .\.venv\Scripts\python.exe -m aegisloop data acquire --config configs/base.yaml
& .\.venv\Scripts\python.exe -m aegisloop data verify --config configs/base.yaml
~~~

To import a ZIP obtained from UCI, use this alternative acquisition command. The next verification command is the same for either input route.

~~~powershell
& .\.venv\Scripts\python.exe -m aegisloop data acquire --archive "$env:USERPROFILE\Downloads\electricityloaddiagrams20112014.zip" --config configs/base.yaml
~~~

Both commands emit structured events including the manifest path on success. Relative paths use the current working directory. Files live under `data/raw/uci-electricity-321/`, including `manifest.json`. The default paths for raw data, staging, and run logs are already Git-ignored.

Acquisition copies bytes in 1 MiB chunks and makes up to three HTTP attempts by default. The default 30-second socket timeout applies to blocking network operations such as connecting or waiting for more data. Transfers that keep making progress can take longer than 30 seconds. Transient transfer failures restart in a partial file. Allowed ZIP entries and expanded sizes are checked before extraction to a fixed filename. The extracted bytes are hashed again from disk. The completed directory becomes visible through a same-volume rename. Repeat acquisition and offline verification rehash the stored artifacts against both the manifest and the packaged reference. The original manifest survives repeat runs.

## Tests and execution evidence

### Audit follow-up on 17 December 2026 IST

Four new regression cases exposed the missing ZIP error context for BZIP2, an uncaught LZMA exception, and premature failure on headerless HTTP 503 responses in both recovery and retry-exhaustion scenarios. The fixes in `src/aegisloop/data.py` make corrupt members fail with exit status `1`, log `data_failed`, and leave no published output. `tests/unit/test_data.py` also checks attempt counts and backoff with fake HTTP responses.

The full suite passed **55 tests in 44.61 seconds** on Windows with Python 3.12.10 and pytest 9.2.0. The preserved UCI ZIP and text passed offline verification against the pinned SHA-256 references. Run `data-verify-20261216T184519Z-a296bdb5975543fb8f60c14344ea56bf` returned `0` and logged `data_verified`. The commands below reproduce these checks. Transcripts are in `runs/phase21-audit/before.txt`, `runs/phase21-audit/pytest.txt`, and `runs/phase21-audit/verify.txt`.

~~~powershell
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\python.exe -m aegisloop data verify --config configs/base.yaml
~~~

The follow-up also updated architecture and CLI documentation, the phase progress and experiment log, and the decisions and learning notes. [Deferred engineering improvements](../../DECISIONS.md)

### Original acquisition verification

~~~powershell
& .\.venv\Scripts\python.exe -m pytest tests/unit/test_data.py
& .\.venv\Scripts\python.exe -m pytest
~~~

Python 3.12.10 and pytest 9.2.0 on Windows ran **14 acquisition tests in 1.17 seconds** and **51 tests in 25.05 seconds** in the full suite. Both passed. The targeted tests generate small ZIPs in temporary directories and replace the network transport. Cases cover byte preservation, manifest serialization, reference mismatches, invalid ZIPs, CRC corruption, missing and unsafe members, incomplete and interrupted downloads, repeat acquisition, and tampering with either stored file. CLI integration includes the existing smoke command and commands reserved for later phases.

The actual test transcripts are `runs/phase21-verification/unit.txt` and `pytest.txt` in the same directory. The local import run was `data-acquire-20261213T212427Z-446068e40f0c49858833d93d741edea6`. After pinning the measured reference, `data-verify-20261213T212552Z-ad7bcaa6be5a49c48416652330ab8ca9` verified the local files. A second acquisition, `data-acquire-20261213T212555Z-aebc24218f764bf1a0a0ac5dac03d675`, reused them. Run IDs use UTC. Each run stores its actual output in `runs/<run-id>/events.jsonl`. Acquisition uses no random sampling seed.

## File inventory

| Area | Files |
| --- | --- |
| Acquisition, reference and CLI | `src/aegisloop/data.py`, `src/aegisloop/uci_321_reference.json`, `src/aegisloop/cli.py` |
| Settings and packaging | `src/aegisloop/config.py`, `configs/base.yaml`, `pyproject.toml` |
| Offline tests | `tests/unit/test_data.py` |
| Research documentation | This report, `docs/DATA_SOURCES.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`, `docs/LEARNING_NOTES.md`, `docs/EXPERIMENT_LOG.md` |

## Limitations and failure recovery

- The fingerprints are project measurements. The UCI catalog supplies attribution and file descriptions but does not list an independent SHA-256 reference.
- A repackaged upstream archive requires review even if its extracted text matches. A local mismatch fails verification and leaves the files available for investigation.
- The initial four records establish the observed format within that sample. Later observations were read only as bytes for preservation and integrity checks.
- Transfer retries restart from byte zero. A hard process kill may leave a private `.acquiring-*` staging directory, which future runs ignore. Normal exceptions and keyboard interrupts clean up their own staging area.
- Retain space for approximately 973 MB of raw files plus filesystem overhead per acquisition in progress. A manual import needs this space in addition to the existing input ZIP. Browser origin metadata is optional and can be lost when a file is copied. In that case a manual import records the actual download URL as unknown.
