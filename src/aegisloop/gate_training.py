"""Phase 4.1C inner-split training and deterministic checkpoint selection."""

import platform
import shutil
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

from aegisloop import baselines, complementarity as phase
from aegisloop.config import Config
from aegisloop.gate import Gate, evaluate, load_checkpoint, save_checkpoint, train_step
from aegisloop.gate_data import SELECTION, TRAIN, GateBatch, load_inner_selection, load_inner_training
from aegisloop.mixture import GaussianPair
from aegisloop.mlp_screen import digest, read, save
from aegisloop.reproducibility import seed_everything
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import write_table

PLAN_SHA = "c404122414520f595ac70346ce4bf65bdb60939926904b4c5cb8fea95576dc5e"
MIXTURES = {"mixture.py": "28f7b78009e79bc7610f3ffe9dc0400e6b21ed12598eedac5981d241c076434b",
            "torch_mixture.py": "6510d6882a9d17740cbce17ffb5af872962738a1617e9748c7afd05f2ad2efb3"}


@dataclass
class EarlyStopping:
    """The best epoch and the patience anchor serve different purposes."""

    patience: int
    min_delta: float
    best: float = np.inf
    best_epoch: int = -1
    anchor: float = np.inf
    stale: int = 0

    def observe(self, epoch: int, score: float) -> bool:
        if not np.isfinite(score):
            raise ValueError("Nonfinite selection CRPS")
        improved = score < self.best
        if improved:
            self.best, self.best_epoch = score, epoch
        if score < self.anchor - self.min_delta:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return improved


def verify_plan(path: Path) -> dict:
    if digest(path) != PLAN_SHA:
        raise ValueError("Training protocol differs from the accepted Phase 4.1B configuration")
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (plan["clients"] != list(phase.PINS) or plan["expert_order"] != phase.ORDER
            or plan["inner_training"] != list(TRAIN) or plan["inner_selection"] != list(SELECTION)
            or plan["batch_size"] != TRAIN[1] - TRAIN[0] or plan["optimizer"] != "Adam"):
        raise ValueError("Invalid gate training contract")
    return plan


def _inputs() -> dict:
    """Check accepted source identities without decoding protected observations."""
    provenance = phase.ACCEPTED_RUN / "provenance.json"
    inventory = phase._inventory()
    if digest(provenance) != inventory["provenance.json"]:
        raise ValueError("Unverified source provenance")
    files = read(provenance)
    files[str(phase.SOURCE / "manifest.json")] = baselines.MANIFEST_SHA
    for name, expected in MIXTURES.items():
        files[str(Path(__file__).with_name(name))] = expected
    for client in phase.PINS:
        name = f"{client}_development_fit.npz"
        files[str(phase.ACCEPTED_RUN / name)] = inventory[name]
    if any(digest(Path(path)) != expected for path, expected in files.items()):
        raise ValueError("Source fingerprint mismatch")
    return files


def fit_inner_constant(batch: GateBatch) -> tuple[float, list[float]]:
    if batch.rows != TRAIN or len(batch.targets) != TRAIN[1] - TRAIN[0]:
        raise ValueError("Constant comparator requires the complete inner-training split")
    return phase._constant_grid(batch.targets.numpy(), batch.means.numpy(), batch.scales.numpy())


def baseline_scores(out: Path, training: GateBatch, selection: GateBatch) -> tuple[list, list]:
    w, curve = fit_inner_constant(training)
    results = []
    for part, batch in (("train", training), ("selection", selection)):
        np.savez(out / f"{part}_baselines.npz", target_timestamps=batch.timestamps,
                 forecast_origins=batch.origins, means_z=batch.means.numpy(), scales_z=batch.scales.numpy(),
                 ridge_weights=np.array([1., 0., .5, w]))
        for name, weight in (("ridge", 1.), ("mlp", 0.), ("uniform", .5), ("constant", w)):
            pair = GaussianPair(batch.means.numpy(), batch.scales.numpy(), [weight, 1 - weight])
            nll, crps = pair.scores(batch.targets.numpy())
            results.append(dict(client=batch.client, partition=part, model=name, ridge_weight=weight,
                                count=len(nll), crps=crps.mean(), nll=nll.mean()))
    grid = [dict(client=training.client, ridge_weight=i / 100, crps=v) for i, v in enumerate(curve)]
    return results, grid


def _diagnostics(stats: dict, prefix: str) -> dict:
    weights = np.asarray(stats["weights"])
    row = {prefix + k: stats[k] for k in ("crps", "nll", "entropy", "saturation")}
    for j, name in enumerate(phase.ORDER):
        values = weights[:, j]
        for key, value in (("mean", values.mean()), ("sd", values.std()),
                           ("min", values.min()), ("max", values.max())):
            row[f"{prefix}{name}_{key}"] = value
    return row


@torch.no_grad()
def issue(gate: Gate, training: GateBatch, selection: GateBatch, path: Path) -> dict:
    """Persist the component forecasts and dynamic weights before epoch scoring."""
    gate.eval()
    arrays = {}
    for part, batch in (("train", training), ("selection", selection)):
        pair = gate.distribution(batch)
        arrays[f"{part}_weights"] = pair.weights.numpy()
        arrays[f"{part}_logits"] = pair.logits.numpy()
        arrays[f"{part}_means_z"] = batch.means.numpy()
        arrays[f"{part}_scales_z"] = batch.scales.numpy()
        arrays[f"{part}_forecast_origins"] = batch.origins
        arrays[f"{part}_target_timestamps"] = batch.timestamps
    np.savez(path, **arrays)
    return arrays


def fit_one(out: Path, settings: dict, plan: dict, training: GateBatch, selection: GateBatch, scaler) -> dict:
    """Save the earliest strict best checkpoint, including the untrained state."""
    out.mkdir(parents=True)
    save(out / "settings.json", settings)
    start = time.perf_counter()
    gate = Gate(settings["architecture"], settings["seed"])
    optimizer = torch.optim.Adam(gate.parameters(), lr=settings["lr"], weight_decay=settings["decay"])
    stopping = EarlyStopping(plan["patience"], plan["min_delta"])
    history = []
    epoch = 0
    try:
        for epoch in range(plan["epochs"] + 1):
            grad, hidden = None, None
            if epoch:
                grad = train_step(gate, optimizer, training)["gradient_norm"]
                if gate.architecture == "nonlinear":
                    hidden = torch.linalg.vector_norm(gate.network[0].weight.grad).item()
                if not all(torch.isfinite(p).all() for p in gate.parameters()):
                    raise ValueError("Nonfinite gate parameters")
            current = out / "current.npz"
            issued = issue(gate, training, selection, current)
            fit = evaluate(gate, training)
            val = evaluate(gate, selection)
            for part, stats in (("train", fit), ("selection", val)):
                np.testing.assert_array_equal(issued[f"{part}_weights"], stats["weights"])
            if epoch == 0:
                if not all(np.all(issued[f"{part}_weights"] == .5) for part in ("train", "selection")):
                    raise ValueError("Expected equal initial weights")
                shutil.copyfile(current, out / "initial.npz")
            if stopping.observe(epoch, val["crps"]):
                save_checkpoint(out / "best.pt", gate, scaler)
                shutil.copyfile(current, out / "best.npz")
            history.append(dict(epoch=epoch, gradient_norm=grad, hidden_gradient_norm=hidden,
                                anchor=stopping.anchor, stale=stopping.stale, best_epoch=stopping.best_epoch,
                                **_diagnostics(fit, "train_"), **_diagnostics(val, "selection_")))
            if stopping.stale >= stopping.patience:
                break
        restored, restored_scaler = load_checkpoint(out / "best.pt")
        if restored_scaler != scaler:
            raise ValueError("Reloaded scaler mismatch")
        with torch.no_grad(), np.load(out / "best.npz") as saved:
            for part, batch in (("train", training), ("selection", selection)):
                pair = restored.distribution(batch)
                np.testing.assert_array_equal(pair.logits.numpy(), saved[f"{part}_logits"])
                np.testing.assert_array_equal(pair.weights.numpy(), saved[f"{part}_weights"])
                np.testing.assert_array_equal(batch.origins, saved[f"{part}_forecast_origins"])
                np.testing.assert_array_equal(batch.timestamps, saved[f"{part}_target_timestamps"])
                stats = evaluate(restored, batch)
                for metric in ("crps", "nll"):
                    if stats[metric] != history[stopping.best_epoch][f"{part}_{metric}"]:
                        raise ValueError("Restored score mismatch")
    except (ValueError, RuntimeError, AssertionError, FloatingPointError) as exc:
        save(out / "failure.json", dict(epoch=epoch, error=str(exc), settings=settings))
        raise
    finally:
        if history:
            write_table(out / "epochs.csv", history)
    selected = history[stopping.best_epoch]
    return dict(**settings, status="ok", best_epoch=stopping.best_epoch, stop_epoch=epoch,
                stopped_by_patience=stopping.stale >= stopping.patience, seconds=time.perf_counter()-start,
                checkpoint=str(out / "best.pt"), sha256=digest(out / "best.pt"),
                **{k:v for k,v in selected.items() if k.startswith(("train_", "selection_"))})


def select_configuration(rows: list[dict], plan: dict) -> tuple[list[dict], dict]:
    """Rank complete seed panels only. Select the predetermined deployment seed."""
    candidates = []
    for arch, lr, decay in product(plan["architectures"], plan["learning_rates"], plan["weight_decays"]):
        group = [r for r in rows if (r["architecture"], r["lr"], r["decay"]) == (arch, lr, decay)]
        good = [r for r in group if r["status"] == "ok" and np.isfinite(r["selection_crps"])]
        if sorted(r["seed"] for r in good) != sorted(plan["seeds"]) or len(group) != len(plan["seeds"]):
            continue
        scores = [r["selection_crps"] for r in good]
        candidates.append(dict(client=good[0]["client"], architecture=arch, lr=lr, decay=decay,
                               mean_crps=np.mean(scores), sample_sd=np.std(scores, ddof=1),
                               **{f"seed_{r['seed']}": r["selection_crps"] for r in good}))
    if not candidates:
        raise ValueError("No complete seed panels")
    best = min(candidates, key=lambda r: (r["mean_crps"], r["architecture"] != "linear", r["lr"], r["decay"]))
    winner = next(r for r in rows if r["seed"] == plan["deployment_seed"] and
                  all(r[k] == best[k] for k in ("architecture", "lr", "decay")))
    return candidates, dict(**winner, mean_crps=best["mean_crps"])


def _settings(client, plan):
    for arch, lr, decay, seed in product(plan["architectures"], plan["learning_rates"],
                                        plan["weight_decays"], plan["seeds"]):
        yield dict(client=client, architecture=arch, lr=lr, decay=decay, seed=seed)


def _name(settings):
    return "{architecture}_lr{lr}_wd{decay}_seed{seed}".format(**settings)


def _repeat(out, settings, plan, training, selection, scaler):
    original = out / settings["client"] / _name(settings)
    repeat = out / "repeat" / _name(settings)
    fit_one(repeat, settings, plan, training, selection, scaler)
    files = ("epochs.csv", "best.pt", "best.npz", "initial.npz")
    if any(digest(original / name) != digest(repeat / name) for name in files):
        raise ValueError("Repeated gate run differs")
    return dict(**settings, **{name: digest(repeat / name) for name in files})


def run_training(config: Config, settings: Path) -> Path:
    plan = verify_plan(settings)
    if not config.experiment.deterministic or config.experiment.device != "cpu":
        raise ValueError("Expected deterministic CPU training")
    torch.set_num_threads(plan["threads"])
    seed_everything(plan["deployment_seed"])
    out = create_run_dir(Path(config.experiment.output_dir), "gate-training")
    shutil.copyfile(settings, out / "gate_training.yaml")
    save(out / "metadata.json", dict(phase="4.1C", run_id=out.name, settings_sha256=PLAN_SHA,
         source_run=phase.ACCEPTED_RUN.name, python=platform.python_version(), numpy=np.__version__,
         torch=torch.__version__, protocol=plan, epoch_zero="eligible", command="python -m aegisloop train-gate"))
    sources = _inputs()
    save(out / "provenance.json", sources)
    runs, baselines_table, grid, candidates, selected, repeats = [], [], [], [], [], []
    with run_logger(out) as log:
        for client in plan["clients"]:
            folder = out / client
            folder.mkdir()
            training, scaler = load_inner_training(client)
            scaler.save(folder / "scaler.json")
            selection = load_inner_selection(scaler)
            if (training.client != selection.client or training.rows != TRAIN or selection.rows != SELECTION
                    or training.timestamps[-1] + phase.STEP != selection.timestamps[0]):
                raise ValueError("Invalid inner split")
            gaps = np.flatnonzero(np.diff(selection.timestamps) != phase.STEP)
            save(folder / "alignment.json", dict(train_count=len(training.targets), selection_count=len(selection.targets),
                 selection_gaps=[[str(selection.timestamps[i]), str(selection.timestamps[i+1])] for i in gaps]))
            scores, curve = baseline_scores(folder, training, selection)
            baselines_table.extend(scores)
            grid.extend(curve)
            panel = []
            for spec in _settings(client, plan):
                dest = folder / _name(spec)
                try:
                    row = fit_one(dest, spec, plan, training, selection, scaler)
                except (ValueError, RuntimeError, AssertionError, FloatingPointError) as exc:
                    log.exception("gate_failed", extra={"details": spec})
                    row = dict(**spec, status="failed", error=str(exc))
                runs.append(row)
                panel.append(row)
            fields = dict.fromkeys(k for row in runs for k in row)
            write_table(out / "run_summary.csv", [fields | row for row in runs])
            ranked, winner = select_configuration(panel, plan)
            candidates.extend(ranked)
            selected.append(winner)
            if client == plan["clients"][0]:
                for arch in plan["architectures"]:
                    spec = next(s for s in _settings(client, plan) if s["architecture"] == arch)
                    repeats.append(_repeat(out, spec, plan, training, selection, scaler))
            log.info("gate_client_complete", extra={"details": {"client":client,"runs":len(panel)}})
        for name, rows in (("baseline_scores", baselines_table), ("constant_weight_objectives", grid),
                           ("seed_comparison", candidates), ("selected", selected), ("reproducibility", repeats)):
            write_table(out / f"{name}.csv", rows)
        if _inputs() != sources:
            raise ValueError("Expert or source artifacts changed")
        log.info("gate_training_complete", extra={"details": {"runs":len(runs),"directory":str(out)}})
    return out
