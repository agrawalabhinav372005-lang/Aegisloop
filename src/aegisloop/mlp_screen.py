"""Run the predefined seed-7 screen using the accepted bounded training loader."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from aegisloop.baselines import CLIENTS, MANIFEST_SHA
from aegisloop.mlp import Settings
from aegisloop.mlp_training import fit_client, load_data, load_model
from aegisloop.ridge_calibration import verified_point
from aegisloop.run_logging import create_run_dir

PROTOCOL = Path("configs/mlp_screen.yaml")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False))


def inventory(plan):
    root = Path("runs")
    original, ridge, frozen = (root / plan[key] for key in ("reference", "ridge", "ridge_frozen"))
    files = [p for p in original.rglob("*") if p.is_file()]
    files.extend(ridge.glob("*_selected.json"))
    files.extend(frozen.glob("*_selected.json"))
    files.extend(frozen.glob("*_gaussian.json"))
    return {str(p): digest(p) for p in sorted(files)}


def context(plan, client):
    original = Path("runs") / plan["reference"] / client
    meta = read(original / "model.json")
    model, scaler = load_model(original)
    src = meta["inputs"]
    source = Path(src["source"])
    if digest(source / "manifest.json") != MANIFEST_SHA or src["manifest"]["sha256"] != MANIFEST_SHA:
        raise ValueError("Unexpected source manifest")
    manifest = read(source / "manifest.json")
    info = manifest["clients"][client]
    if info["artifact"] != src["archive"] or info["scaler"] != asdict(scaler) or scaler.client_id != client:
        raise ValueError("Reference provenance mismatch")
    ridge = Path("runs") / plan["ridge"] / f"{client}_selected.json"
    verified_point(ridge, client, info["scaler"], src["manifest"], src["archive"])
    return original, meta, model, scaler, manifest, load_data(source, manifest, client)


def train():
    plan = yaml.safe_load(PROTOCOL.read_text())
    base = yaml.safe_load(Path(plan["base"]).read_text())
    out = create_run_dir(Path("runs"), "mlp-screen")
    save(out / "protocol.json", dict(**plan, base_settings=base))
    before = inventory(plan)
    save(out / "original_hashes.json", before)
    for client in CLIENTS:
        _, meta, _, scaler, _, (data, _, _, _) = context(plan, client)
        if meta["settings"] != base:
            raise ValueError("Original settings mismatch")
        for name, change in plan["candidates"].get(client, {}).items():
            settings = replace(Settings(**base), **change)
            directory = out / client / name
            directory.mkdir(parents=True)
            fit_client(directory, settings, data, scaler, meta["inputs"])
    if inventory(plan) != before:
        raise ValueError("Reference artifacts changed")
    print(out)


if __name__ == "__main__":
    train()
