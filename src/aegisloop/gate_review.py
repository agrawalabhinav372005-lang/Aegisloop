"""Audit saved inner-split gate predictions and plot development diagnostics."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from aegisloop.gate import load_checkpoint
from aegisloop.gate_data import load_inner_selection, load_inner_training
from aegisloop.gate_training import _inputs, _name, _settings, select_configuration, verify_plan
from aegisloop.mlp_screen import digest, read, save
from aegisloop.ridge_figures import plot_hourly
from aegisloop.torch_mixture import TorchGaussianPair
from aegisloop.windows import write_table


def _table(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _audit(path, row, batches, scaler):
    if digest(path / "best.pt") != row["sha256"]:
        raise ValueError("Gate fingerprint mismatch")
    gate, fitted = load_checkpoint(path / "best.pt")
    if fitted != scaler or (gate.architecture, gate.seed) != (row["architecture"], row["seed"]):
        raise ValueError("Checkpoint identity mismatch")
    history = _table(path / "epochs.csv")
    epoch = min(range(len(history)), key=lambda i: float(history[i]["selection_crps"]))
    if (epoch, len(history)-1) != (row["best_epoch"], row["stop_epoch"]):
        raise ValueError("Selected epoch mismatch")
    with torch.no_grad(), np.load(path / "best.npz") as saved:
        for part, batch in batches.items():
            for key, values in (("target_timestamps", batch.timestamps), ("forecast_origins", batch.origins),
                                ("means_z", batch.means.numpy()), ("scales_z", batch.scales.numpy())):
                np.testing.assert_array_equal(saved[f"{part}_{key}"], values)
            logits = torch.from_numpy(saved[f"{part}_logits"])
            torch.testing.assert_close(gate(batch.features), logits, rtol=0, atol=0)
            pair = TorchGaussianPair(batch.means, batch.scales, logits)
            np.testing.assert_array_equal(pair.weights.numpy(), saved[f"{part}_weights"])
            nll, crps = pair.scores(batch.targets, "mean")
            for key, score in (("nll", nll), ("crps", crps)):
                if score.item() != row[f"{part}_{key}"]:
                    raise ValueError("Score mismatch with issued forecast")
    return history


def _figure(out, client, histories, winner, baseline, selection):
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(2, 2)
    for row, history in histories:
        epochs = [int(h["epoch"]) for h in history]
        color = "tab:blue" if row["architecture"] == "linear" else "tab:orange"
        selected = row["checkpoint"] == winner["checkpoint"]
        for ax, key in zip(axes[0], ("train_crps", "selection_crps")):
            ax.plot(epochs, [float(h[key]) for h in history], color=color, alpha=1 if selected else .22,
                    lw=2 if selected else .8, label="Seed 7 deployment" if selected else None)
            ax.set(xlabel="Epoch", ylabel="Normalized CRPS", title=key.split("_")[0].title())
        if selected:
            axes[0, 1].axvline(row["best_epoch"], ls=":", color="black", label="Restored epoch")
            axes[1, 0].plot(epochs[1:], [float(h["gradient_norm"]) for h in history[1:]], label="All parameters")
            if row["architecture"] == "nonlinear":
                axes[1, 0].plot(epochs[1:], [float(h["hidden_gradient_norm"]) for h in history[1:]],
                                 label="Hidden weights")
    for j, part in enumerate(("train", "selection")):
        ref = next(r for r in baseline if r["partition"] == part and r["model"] == "constant")
        axes[0,j].axhline(float(ref["crps"]), color="black", ls="--", label="Inner constant")
        axes[0,j].legend(fontsize=8)
    axes[1,0].set(xlabel="Update", ylabel="Pre-step gradient L2 norm")
    axes[1,0].legend()
    with np.load(Path(winner["checkpoint"]).parent / "best.npz") as saved:
        plot_hourly(axes[1,1], selection.timestamps, saved["selection_weights"][:,0], "Ridge share")
    axes[1,1].axhline(float(ref["ridge_weight"]), color="black", ls="--", label="Inner constant")
    axes[1,1].set(ylabel="Ridge probability", ylim=(0,1), title="Inner selection · seed 7")
    axes[1,1].tick_params(axis="x", labelrotation=25)
    axes[1,1].legend()
    fig.suptitle(f"{client} | Linear (blue), nonlinear (orange) · 24 inner-split fits")
    fig.savefig(out / f"{client}_gate_health.png", dpi=140)


def review(out: Path) -> None:
    plan = verify_plan(out / "gate_training.yaml")
    if _inputs() != read(out / "provenance.json"):
        raise ValueError("Changed inputs")
    torch.set_num_threads(plan["threads"])
    runs = _table(out / "run_summary.csv")
    if len(runs) != 96 or any(r["status"] != "ok" for r in runs):
        raise ValueError("Incomplete grid. Inspect run summary and failure records.")
    for row in runs:
        for field in ("seed", "best_epoch", "stop_epoch"):
            row[field] = int(row[field])
        for field in ("lr", "decay", "selection_crps", "selection_nll", "train_crps", "train_nll"):
            row[field] = float(row[field])
    baselines = _table(out / "baseline_scores.csv")
    selected = _table(out / "selected.csv")
    comparisons, health = [], []
    for client in plan["clients"]:
        training, scaler = load_inner_training(client)
        selection = load_inner_selection(scaler)
        batches = dict(train=training, selection=selection)
        rows = [r for r in runs if r["client"] == client]
        if [_name(r) for r in rows] != [_name(s) for s in _settings(client, plan)]:
            raise ValueError("Unexpected configuration order")
        histories = [(row, _audit(Path(row["checkpoint"]).parent, row, batches, scaler)) for row in rows]
        for row, history in histories:
            gradients = [float(h["gradient_norm"]) for h in history[1:]]
            hidden = [float(h["hidden_gradient_norm"]) for h in history[1:] if h["hidden_gradient_norm"]]
            health.append(dict(client=client, architecture=row["architecture"], lr=row["lr"],
                               decay=row["decay"], seed=row["seed"], best_epoch=row["best_epoch"],
                               stop_epoch=row["stop_epoch"], first_gradient=gradients[0],
                               max_gradient=max(gradients), last_gradient=gradients[-1],
                               first_hidden=hidden[0] if hidden else None, max_hidden=max(hidden, default=None),
                               max_saturation=max(float(h["selection_saturation"]) for h in history),
                               gap=row["selection_crps"]-row["train_crps"]))
        _, winner = select_configuration(rows, plan)
        recorded = next(r for r in selected if r["client"] == client)
        if winner["sha256"] != recorded["sha256"] or winner["checkpoint"] != recorded["checkpoint"]:
            raise ValueError("Deployment selection mismatch")
        baseline = [r for r in baselines if r["client"] == client]
        for part, batch in batches.items():
            with np.load(out / client / f"{part}_baselines.npz") as issued:
                np.testing.assert_array_equal(issued["target_timestamps"], batch.timestamps)
                np.testing.assert_array_equal(issued["forecast_origins"], batch.origins)
                np.testing.assert_array_equal(issued["means_z"], batch.means.numpy())
                np.testing.assert_array_equal(issued["scales_z"], batch.scales.numpy())
            for r in baseline:
                if r["partition"] == part:
                    comparisons.append(dict(client=client, partition=part, model=r["model"],
                                            crps=float(r["crps"]), nll=float(r["nll"])))
            for name in (*plan["architectures"], "selected"):
                model = winner if name == "selected" else select_configuration(
                    [r for r in rows if r["architecture"] == name], plan)[1]
                comparisons.append(dict(client=client, partition=part, model=name,
                    crps=model[f"{part}_crps"], nll=model[f"{part}_nll"]))
        _figure(out, client, histories, winner, baseline, selection)
    macro = []
    for part in ("train", "selection"):
        for name in ("ridge", "mlp", "uniform", "constant", "linear", "nonlinear", "selected"):
            group = [r for r in comparisons if r["partition"] == part and r["model"] == name]
            if len(group) != 4:
                raise ValueError("Incomplete macro comparison")
            macro.append(dict(partition=part, model=name, clients=4,
                              **{k:np.mean([r[k] for r in group]) for k in ("crps", "nll")}))
    write_table(out / "comparison.csv", comparisons)
    write_table(out / "macro.csv", macro)
    write_table(out / "health.csv", health)
    save(out / "verification.json", dict(restored_runs=len(runs), matched_forecasts=True,
                                          partitions=["inner_training", "inner_selection"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    review(parser.parse_args().run)
