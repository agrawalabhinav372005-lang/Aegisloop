"""Prepare chronological hourly development data from verified UCI readings."""

import calendar
import csv
import hashlib
import json
import math
import platform
import re
import tempfile
import time
from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np

from aegisloop import data
from aegisloop.config import Config, PreparationConfig
from aegisloop.run_logging import create_run_dir, run_logger

HOUR = timedelta(hours=1)
QUARTER = HOUR / 4
NUMBER = re.compile(r"[+-]?[0-9]+(?:,[0-9]+)?(?:[eE][+-]?[0-9]+)?")
QUOTED = re.compile(rb'"(?:[^"]|"")*"')
CLIENT = re.compile(r"MT_[0-9]{3}")
REASONS = {
    1: "missing_quarter",
    2: "dst_exclusion",
    4: "missing_reading",
    8: "malformed_reading",
    16: "negative_reading",
    32: "pre_activation_zero",
    64: "nonfinite_reading",
}
VERSION = 2
STRATA = ("strong", "moderate", "weak", "intermittent")
RANK_RULE = "Sort by lag24 then client ID. Select the lower median of each equal-count rank quartile."
STRATIFIED_RULE = ("Assign zero fraction >= 0.10 to intermittent. For the remainder, "
                   "assign lag24 >= 0.95 to strong, lag24 >= 0.90 to moderate and the rest to weak. "
                   "Select the lower median by lag24 (seasonal strata) or zero fraction "
                   "(intermittent), breaking ties by client ID.")


@dataclass(frozen=True)
class Schema:
    """Source column names and structurally validated row offsets."""

    clients: tuple[str, ...]
    timestamps: list[datetime]
    offsets: list[int]
    missing_quarters: int


@dataclass(frozen=True)
class Block:
    name: str
    start: datetime
    end: datetime

    @property
    def hours(self) -> int:
        return (self.end - self.start) // HOUR

    def manifest(self) -> dict:
        return {"name": self.name, "start": str(self.start), "end_exclusive": str(self.end),
                "hours": self.hours}


@dataclass
class Hourly:
    """Hour-by-client arrays on a regular grid, with bit flags for unavailable values."""

    demand: np.ndarray
    flags: np.ndarray
    activation: list[datetime | None]


def _timestamp(value: bytes) -> datetime:
    label = value.decode("ascii")
    if label.startswith('"') and label.endswith('"'):
        label = label[1:-1]
    result = datetime.fromisoformat(label)
    if len(label) != 19 or result.isoformat(sep=" ") != label or result.minute % 15 or result.second:
        raise ValueError(f"invalid quarter-hour label {label!r}")
    return result


def scan_schema(path: Path, *, expected_clients: int = 370) -> Schema:
    """Read timestamps and count CSV fields without decoding measurement tokens."""
    timestamps: list[datetime] = []
    offsets: list[int] = []
    gaps = 0
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")], delimiter=";", strict=True))
        clients = tuple(header[1:])
        if (not header or header[0] != "" or len(clients) != expected_clients
                or len(set(clients)) != expected_clients or not all(CLIENT.fullmatch(x) for x in clients)):
            raise ValueError("unexpected UCI timestamp heading or client identifiers")
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            label, separator, payload = line.partition(b";")
            # Quoted delimiters belong to the field, including in a malformed reading.
            structure = QUOTED.sub(b"", payload) if b'"' in payload else payload
            if not separator or structure.count(b";") != len(clients) - 1:
                raise ValueError(f"wrong field count at data row {len(timestamps) + 1}")
            stamp = _timestamp(label)
            if timestamps:
                previous = timestamps[-1]
                if stamp <= previous:
                    raise ValueError(f"duplicate or out-of-order timestamp {stamp}")
                gaps += (stamp - previous) // QUARTER - 1
            timestamps.append(stamp)
            offsets.append(offset)
    if not timestamps:
        raise ValueError("dataset has no rows")
    return Schema(clients, timestamps, offsets, gaps)


def _hour_end(stamp: datetime) -> datetime:
    return stamp.replace(minute=0) + (HOUR if stamp.minute else timedelta())


def chronological_blocks(schema: Schema) -> tuple[Block, list[Block]]:
    """Use floor of each cumulative percentage on the untouched hour-ending grid."""
    start = _hour_end(schema.timestamps[0])
    end = _hour_end(schema.timestamps[-1]) + HOUR
    count = (end - start) // HOUR
    outer = [start + (count * pct // 100) * HOUR for pct in (0, 50, 60, 75, 85, 100)]
    expert = Block("expert_development", start, outer[1])
    inner = [start + (expert.hours * pct // 100) * HOUR for pct in (0, 70, 85)]
    bounds = inner + outer[1:]
    names = ("expert_fit", "expert_validation", "expert_calibration", "gate_development",
             "controller_training", "policy_validation", "final_test")
    return expert, [Block(name, left, right) for name, left, right in zip(names, bounds, bounds[1:])]


def _transition_day(day: date) -> bool:
    if day.month not in (3, 10) or day.weekday() != calendar.SUNDAY:
        return False
    return day.day + 7 > calendar.monthrange(day.year, day.month)[1]


def dst_excluded(end: datetime) -> bool:
    """Mask both midnight labels adjoining a clock-change day."""
    return _transition_day(end.date()) or _transition_day((end - QUARTER).date())


def _reading(token: str) -> tuple[float, int]:
    token = token.strip()
    if not token:
        return np.nan, 4
    if token.lower() in {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
        return np.nan, 64
    if not NUMBER.fullmatch(token):
        return np.nan, 8
    value = float(token.replace(",", "."))
    if not math.isfinite(value):
        return np.nan, 64
    return (np.nan, 16) if value < 0 else (value, 0)


def aggregate(path: Path, schema: Schema, block: Block, clients: tuple[str, ...],
              activation: list[datetime | None] | None = None) -> Hourly:
    """Read only requested quarter labels and fail closed on incomplete hourly bins."""
    if activation is not None and len(activation) != len(clients):
        raise ValueError("activation state must have one entry per client")
    columns = [schema.clients.index(name) + 1 for name in clients]
    activated = [None] * len(columns) if activation is None else activation.copy()
    demand = np.full((block.hours, len(columns)), np.nan)
    flags = np.zeros(demand.shape, dtype=np.uint8)
    index = bisect_right(schema.timestamps, block.start - HOUR)
    quarters = np.empty((4, len(columns)))
    with path.open("rb") as stream:
        for hour in range(block.hours):
            end = block.start + hour * HOUR
            if dst_excluded(end):
                flags[hour] = 2
                index = bisect_right(schema.timestamps, end, lo=index)
                continue
            for slot in range(4):
                stamp = end - (3 - slot) * QUARTER
                if index == len(schema.timestamps) or stamp != schema.timestamps[index]:
                    flags[hour] |= 1
                    quarters[slot] = np.nan
                    continue
                stream.seek(schema.offsets[index])
                row = next(csv.reader([stream.readline().decode("utf-8", errors="replace")],
                                      delimiter=";", strict=True))
                index += 1
                for client, column in enumerate(columns):
                    value, reason = _reading(row[column])
                    if not reason and activated[client] is None:
                        if value > 0:
                            activated[client] = stamp
                        else:
                            reason = 32
                    flags[hour, client] |= reason
                    quarters[slot, client] = value
            valid = flags[hour] == 0
            demand[hour, valid] = (quarters[:, valid] / 4).sum(axis=0)
    return Hourly(demand, flags, activated)


def load_final_hours(path: Path, schema: Schema, final_test: Block, clients: tuple[str, ...],
                     development_activation: Path | list[datetime | None], *,
                     allow_final_test: bool = False) -> Hourly:
    """Explicit future evaluation access using the frozen clients and development state."""
    if not allow_final_test or final_test.name != "final_test":
        raise ValueError("final-test loading requires an explicit evaluation opt-in")
    cutoff = final_test.start - HOUR
    activation = development_activation
    if isinstance(activation, Path):
        state = json.loads(activation.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("client_ids") != list(clients):
            raise ValueError("activation state client IDs must match requested client order")
        if state.get("last_development_hour_end") != str(cutoff):
            raise ValueError("activation state cutoff must match the hour preceding final test")
        timestamps = state.get("activation")
        if not isinstance(timestamps, list) or not all(x is None or isinstance(x, str) for x in timestamps):
            raise ValueError("invalid serialized activation state")
        activation = [datetime.fromisoformat(x) if x is not None else None for x in timestamps]
    if len(activation) != len(clients):
        raise ValueError("activation state must have one entry per client")
    if any(x is not None and (x.tzinfo is not None or x > cutoff) for x in activation):
        raise ValueError("activation state must contain nominal timestamps through development only")
    return aggregate(path, schema, final_test, clients, activation)


def lag24(values: np.ndarray) -> tuple[float | None, int]:
    """Compute Pearson correlation from valid hourly pairs exactly 24 slots apart."""
    mask = np.isfinite(values[:-24]) & np.isfinite(values[24:])
    left, right = values[:-24][mask], values[24:][mask]
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None, len(left)
    correlation = float(np.corrcoef(left, right)[0, 1])
    return (correlation if np.isfinite(correlation) else None), len(left)


def profile_clients(hourly: Hourly, clients: tuple[str, ...], fit: Block,
                    config: PreparationConfig) -> list[dict]:
    """Measure coverage, activation and variation using only the fitting block."""
    denominator = sum(not dst_excluded(fit.start + hour * HOUR) for hour in range(fit.hours))
    profiles = []
    for column, client in enumerate(clients):
        activation = hourly.activation[column]
        values = hourly.demand[:, column]
        valid = values[np.isfinite(values)]
        mean = float(valid.mean()) if len(valid) else None
        std = float(valid.std()) if len(valid) else None
        cv = std / mean if mean else None
        corr, pairs = lag24(values)
        coverage = len(valid) / denominator if denominator else 0.0
        checks = {
            "late_or_absent_activation": activation is None or
                activation > fit.start - HOUR + timedelta(days=config.max_activation_days),
            "insufficient_coverage": coverage * 100 < config.min_coverage_pct,
            "low_variability": std is None or cv is None or std < config.min_std_kw or cv < config.min_cv,
            "insufficient_lag_information": corr is None or pairs < config.min_lag_pairs,
        }
        profiles.append({
            "client_id": client, "activation_proxy": str(activation) if activation else None,
            "valid_hours": len(valid), "coverage_denominator": denominator, "coverage": coverage,
            "missing_invalid_fraction": 1 - coverage, "post_activation_zero_fraction":
                float(np.count_nonzero(valid == 0) / len(valid)) if len(valid) else None,
            "mean_kw": mean, "std_kw": std, "cv": cv, "lag24": corr, "lag24_pairs": pairs,
            "eligible": not any(checks.values()),
            "ineligible_reasons": "|".join(reason for reason, failed in checks.items() if failed),
        })
    return profiles


def _stratum(profile: dict) -> str:
    if profile["post_activation_zero_fraction"] >= 0.10:
        return "intermittent"
    if profile["lag24"] >= 0.95:
        return "strong"
    if profile["lag24"] >= 0.90:
        return "moderate"
    return "weak"


def select_clients(profiles: list[dict], strategy: str = "rank_quartile") -> list[dict]:
    """Select lower medians using the configured expert-fit grouping."""
    ranked = sorted((x for x in profiles if x["eligible"]), key=lambda x: (x["lag24"], x["client_id"]))
    if strategy == "stratified":
        groups = {name: [] for name in STRATA}
        for profile in ranked:
            groups[_stratum(profile)].append(profile)
        empty = [name for name, group in groups.items() if not group]
        if empty:
            counts = ", ".join(f"{name}={len(group)}" for name, group in groups.items())
            raise ValueError(f"empty eligible strata: {', '.join(empty)} ({counts})")
        selected = []
        for name, group in groups.items():
            if name == "intermittent":
                group.sort(key=lambda x: (x["post_activation_zero_fraction"], x["client_id"]))
            rank = (len(group) - 1) // 2
            selected.append({**group[rank], "stratum": name, "stratum_population": len(group),
                             "stratum_rank": rank + 1})
        return selected
    if strategy != "rank_quartile":
        raise ValueError(f"unknown client selection strategy {strategy!r}")
    if len(ranked) < 4:
        raise ValueError(f"only {len(ranked)} eligible clients, at least four required")
    selected = []
    for quartile in range(4):
        lo, hi = len(ranked) * quartile // 4, len(ranked) * (quartile + 1) // 4
        rank = (lo + hi - 1) // 2
        selected.append({"quartile": quartile + 1, "rank": rank + 1, "first_rank": lo + 1,
                         "last_rank": hi, **ranked[rank]})
    return selected


def pairwise_pearson(hourly: Hourly, clients: tuple[str, ...], selection: list[dict]) -> list[dict]:
    """Report Pearson correlations on the intersection of valid expert-fit hours."""
    pairs = []
    for first, second in combinations((item["client_id"] for item in selection), 2):
        left = hourly.demand[:, clients.index(first)]
        right = hourly.demand[:, clients.index(second)]
        valid = np.isfinite(left) & np.isfinite(right)
        x, y = left[valid], right[valid]
        correlation = None
        if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
            result = float(np.corrcoef(x, y)[0, 1])
            if math.isfinite(result):
                correlation = result
        pairs.append({"clients": [first, second], "valid_pairs": len(x), "pearson": correlation})
    return pairs


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_development(path: Path, blocks: list[Block], hourly: Hourly,
                       clients: tuple[str, ...]) -> list[dict]:
    quality = []
    offset = 0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "client_id", "demand_kw", "is_valid", "invalid_reason", "partition"])
        for block in blocks:
            flags = hourly.flags[offset:offset + block.hours]
            for col, client in enumerate(clients):
                codes = flags[:, col]
                valid_count = int(np.count_nonzero(codes == 0))
                quality.append({"partition": block.name, "client_id": client, "valid": valid_count,
                                "invalid": block.hours - valid_count, "reasons": {
                                    reason: int(np.count_nonzero(codes & bit))
                                    for bit, reason in REASONS.items()}})
            for hour, row in enumerate(flags):
                stamp = str(block.start + hour * HOUR)
                for col, code in enumerate(row):
                    reasons = "|".join(label for bit, label in REASONS.items() if code & bit)
                    value = "" if code else float(hourly.demand[offset + hour, col])
                    writer.writerow([stamp, clients[col], value, int(code == 0), reasons, block.name])
            offset += block.hours
    return quality


def _artifact_fingerprints(directory: Path) -> dict:
    return {path.name: data.fingerprint(path, data.PAYLOAD_LIMIT)
            for path in sorted(directory.iterdir()) if path.name != "artifact_fingerprints.json"}


def _verify_output(directory: Path) -> None:
    recorded = json.loads((directory / "artifact_fingerprints.json").read_text(encoding="utf-8"))
    if recorded != _artifact_fingerprints(directory):
        raise ValueError(f"prepared artifact fingerprint mismatch at {directory}")


def prepare_dataset(config: Config) -> Path:
    """Verify source files, profile clients, and publish fingerprinted development artifacts."""
    started = time.perf_counter()
    directory = Path(config.data.raw_dir) / data.DIRECTORY
    source = data.verify(directory)
    settings = config.preparation
    provenance = {"version": VERSION, "preparation": asdict(settings), "source_files": source["files"]}
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    root = Path(settings.output_dir)
    destination = root / f"uci-321-phase2a-{identity[:20]}"
    if destination.exists():
        _verify_output(destination)
        return destination

    path = directory / data.PAYLOAD
    schema = scan_schema(path)
    expected = {f"MT_{number:03}" for number in range(1, 371)}
    if set(schema.clients) != expected:
        raise ValueError("client IDs differ from the expected UCI MT_001 through MT_370")
    expert, blocks = chronological_blocks(schema)
    fit = blocks[0]
    fitting_hours = aggregate(path, schema, fit, schema.clients)
    profiles = profile_clients(fitting_hours, schema.clients, fit, settings)
    selected = select_clients(profiles, settings.selection_strategy)
    original = select_clients(profiles, "rank_quartile")
    clients = tuple(item["client_id"] for item in selected)
    development = Block("development", fit.start, blocks[-1].start)
    hourly = aggregate(path, schema, development, clients)

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=root) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        with (stage / "client_profiles.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(profiles[0]))
            writer.writeheader()
            writer.writerows(profiles)
        _json(stage / "selected_clients.json", {
            "selection_block": fit.manifest(), "eligible_count": sum(p["eligible"] for p in profiles),
            "strategy": settings.selection_strategy,
            "rule": STRATIFIED_RULE if settings.selection_strategy == "stratified" else RANK_RULE,
            "thresholds": asdict(settings), "selected": selected,
            "pairwise_pearson": pairwise_pearson(fitting_hours, schema.clients, selected),
            "rank_quartile_comparison": {
                "rule": RANK_RULE, "selected": original,
                "pairwise_pearson": pairwise_pearson(fitting_hours, schema.clients, original),
            },
        })
        _json(stage / "activation_state.json", {
            "last_development_hour_end": str(development.end - HOUR),
            "client_ids": list(clients),
            "activation": [str(value) if value is not None else None for value in hourly.activation],
        })
        _json(stage / "splits.json", {
            "label_grid": "nominal Portuguese local hour-ending labels",
            "interval": "start inclusive, end exclusive over hour-ending labels",
            "rounding": "floor of cumulative percentages, expert sub-blocks relative to expert development",
            "expert_development": expert.manifest(), "blocks": [block.manifest() for block in blocks],
        })
        _json(stage / "preprocessing.json", {
            **provenance, "identity": identity, "python": platform.python_version(),
            "numpy": np.__version__, "selection_seed": None,
        })
        quality = _write_development(stage / "development_hourly.csv", blocks[:-1], hourly, clients)
        _json(stage / "data_quality.json", {
            "raw_rows": len(schema.timestamps), "raw_columns": len(schema.clients) + 1,
            "timestamp_header": "", "client_ids": list(schema.clients), "delimiter": ";", "decimal": ",",
            "first_timestamp": str(schema.timestamps[0]), "last_timestamp": str(schema.timestamps[-1]),
            "unique_ordered_aligned": True, "missing_quarter_labels": schema.missing_quarters,
            "reason_counts_may_overlap": True, "development_counts": quality,
            "elapsed_seconds_before_publishing": time.perf_counter() - started,
        })
        _json(stage / "artifact_fingerprints.json", _artifact_fingerprints(stage))
        try:
            stage.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            _verify_output(destination)
    return destination


def run_preparation(config: Config) -> None:
    """Run Phase 2A and log the prepared artifact path."""
    run = create_run_dir(Path(config.experiment.output_dir), "data-prepare")
    with run_logger(run) as logger:
        logger.info("preparation_started")
        try:
            result = prepare_dataset(config)
        except (OSError, ValueError, csv.Error) as exc:
            logger.error("preparation_failed", extra={"details": {"error": str(exc)}})
            raise ValueError(str(exc)) from exc
        logger.info("preparation_verified", extra={"details": {"directory": str(result)}})
