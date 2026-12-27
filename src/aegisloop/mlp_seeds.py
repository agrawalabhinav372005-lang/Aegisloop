"""Reproduce the prespecified Phase 3.3E fits from pinned development runs."""

from pathlib import Path

import numpy as np
import torch

from aegisloop.mlp import Settings
from aegisloop.mlp_screen import context, digest, inventory, read, save
from aegisloop.mlp_training import fit_client, load_model
from aegisloop.run_logging import create_run_dir

SCREEN = Path("runs/mlp-screen-20261217T193752Z-042211e243424d5998e640eddd71084b")
PINS = {
    "protocol.json": "9a10ba264cc9153bd12884be2addb68747152fa43ef7ec3ca218cf35bbecd626",
    "original_hashes.json": "cf3741d238750632e7fc7d05a37c66c58fc4e74084be4c6fd7ac854db801b291",
    "MT_131/F2/model.json": "38598cd6843aad6afe6cf526effb4e45b98c4b8bbdbf344647dc28aee60eeac5",
    "MT_161/R2/model.json": "2368cf547a1e1aca65968e8dfd8689430cefdf2c9f4f97c1cd98999c762e6223",
}
SEEDS = (7, 21, 42)
CONFIGS = {"MT_313": ["original"], "MT_306": ["original"],
           "MT_161": ["original","R2"], "MT_131": ["original","F2"]}


def snapshot(plan: dict) -> dict:
    return inventory(plan) | {str(p):digest(p) for p in SCREEN.rglob("*") if p.is_file()}


def checkpoint(out: Path, plan: dict, client: str, name: str, seed: int) -> Path:
    if seed != 7:
        return out/client/name/str(seed)
    if name == "original":
        return Path("runs")/plan["reference"]/client
    return SCREEN/client/name


def train() -> Path:
    for file, expected in PINS.items():
        if digest(SCREEN/file) != expected:
            raise ValueError(f"Accepted fingerprint mismatch: {file}")
    plan = read(SCREEN/"protocol.json")
    if inventory(plan) != read(SCREEN/"original_hashes.json"):
        raise ValueError("Original artifacts changed since Phase 3.3D")
    before = snapshot(plan)
    settings = {}
    for client,names in CONFIGS.items():
        settings[client] = {}
        for name in names:
            base = plan["base_settings"] | plan["candidates"].get(client,{}).get(name,{})
            settings[client][name] = base
            source = checkpoint(SCREEN,plan,client,name,7)
            if read(source/"model.json")["settings"] != base:
                raise ValueError("Accepted seed-7 settings mismatch")
            load_model(source)
    out = create_run_dir(Path("runs"),"mlp-seeds")
    save(out/"seed_protocol.json", dict(reference=plan["reference"], screening=SCREEN.name,
        seeds=SEEDS,deployment_seed=7, configurations=settings, checkpoint_rule=plan["protocol"]["objective"],
        partitions={"expert_fit":12005,"expert_validation":2630}, finite_required=True,
        MT_131="F2 requires mean CRPS <= 1.05 x original, NLL gain >= 0.25 x abs(original mean NLL), "
               "restart 90% coverage gain >= 0.10 and the same thresholds at seed 7. Otherwise request review.",
        MT_161="Minimum mean validation normalized CRPS. Exact tie favors R2.",
        deployment_review="Flag seed 7 if validation CRPS exceeds BOTH alternative seeds by more than 5%.",
        diagnostics="Paired differences are corrected minus original. Report sample SD (ddof=1), no confidence intervals.",
        failure="Retain failures and request review for invalid configurations. Never substitute seeds."))
    save(out/"source_hashes.json", before)
    torch.set_num_threads(1)
    for client,names in CONFIGS.items():
        _, meta, _, scaler, _, (data,_,_,_) = context(plan,client)
        for name in names:
            source = checkpoint(out,plan,client,name,7)
            reference,old_scaler = load_model(source)
            if old_scaler != scaler or read(source/"model.json")["inputs"] != meta["inputs"]:
                raise ValueError("Seed-7 provenance mismatch")
            with np.load(source/"selected_validation.npz") as saved:
                for k,v in zip(("mean_z","sd_z"),reference.predict_distribution(data["expert_validation"][0])):
                    np.testing.assert_array_equal(v,saved[k])
            for seed in SEEDS[1:]:
                directory = checkpoint(out,plan,client,name,seed)
                directory.mkdir(parents=True)
                try:
                    fit_client(directory,Settings(**(settings[client][name] | {"seed":seed})),
                               data,scaler,meta["inputs"])
                except (RuntimeError, ValueError) as exc:
                    save(directory/"failure.json",dict(error=str(exc)))
    if before != snapshot(plan):
        raise ValueError("Source artifacts changed")
    return out


if __name__ == "__main__":
    print(train())
