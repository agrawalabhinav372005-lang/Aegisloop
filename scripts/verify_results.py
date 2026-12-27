"""Check published tables and redraw the two summary figures without private data."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
CLIENTS = ("MT_313", "MT_306", "MT_161", "MT_131")


def table(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_sources() -> None:
    for row in table("sources.csv"):
        file = ROOT / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Fingerprint mismatch for {file.name}")


def development() -> dict[str, float]:
    """Recompute equal-client summaries, including the sensitivity excluding MT_131."""
    rows = table("client_metrics.csv")
    macro = table("macro.csv")
    methods = {r["model"] for r in rows}
    if len(rows) != 32 or len(methods) != 8 or len(macro) != 16:
        raise ValueError("Unexpected development comparison size")
    scores = {}
    for row in macro:
        clients = CLIENTS if row["scope"] == "all" else CLIENTS[:-1]
        group = [r for r in rows if r["model"] == row["model"] and r["client"] in clients]
        if (len(group) != len(clients) or {r["client"] for r in group} != set(clients)
                or any(int(r["number_of_forecasts"]) != 1052 for r in group)):
            raise ValueError("Incomplete or duplicate client scores")
        for name in row.keys() - {"scope", "model", "clients"}:
            value = np.mean([float(r[name]) for r in group])
            np.testing.assert_allclose(value, float(row[name]), rtol=1e-10, atol=1e-10)
        if row["scope"] == "all":
            scores[row["model"]] = float(row["crps_z"])
    return scores


def synthetic() -> dict[tuple[str, str], float]:
    """Compare subsequent issued scores after the first update, using paired events."""
    forecasts = table("synthetic_forecasts.csv")
    summaries = table("synthetic_summary.csv")
    decisions = table("synthetic_decisions.csv")
    if (len(forecasts), len(summaries), len(decisions)) != (1728, 12, 60):
        raise ValueError("Incomplete synthetic evidence")
    differences = {}
    for architecture in ("linear", "nonlinear"):
        for scenario in ("stable", "ridge_shift", "mlp_shift"):
            def matches(row, action):
                return (row["architecture"], row["scenario"], row["policy"]) == (architecture, scenario, action)

            pairs = []
            for action in ("A0", "A1"):
                rows = [r for r in forecasts if matches(r, action)]
                summary, = [r for r in summaries if matches(r, action)]
                events = [r for r in decisions if matches(r, action)]
                if ([int(r["observation"]) for r in rows] != list(range(1, 145))
                        or [int(r["completed"]) for r in events] != [48, 72, 96, 120, 144]):
                    raise ValueError("Unexpected synthetic chronology")
                crps = np.array([float(r["crps"]) for r in rows])
                for name, subset in (("initial_crps", crps[:48]), ("subsequent_crps", crps[48:]),
                                     ("post_shift_crps", crps[72:]), ("mean_crps", crps)):
                    np.testing.assert_allclose(subset.mean(), float(summary[name]), atol=1e-12, rtol=1e-12)
                pairs.append(rows)
            a0, a1 = pairs
            if any((a["actual_z"], a["target"]) != (b["actual_z"], b["target"])
                   for a, b in zip(a0, a1, strict=True)):
                raise ValueError("Mismatched synthetic observations")
            differences[architecture, scenario] = np.mean(
                [float(b["crps"]) - float(a["crps"]) for a, b in zip(a0[48:], a1[48:], strict=True)])
    return differences


def draw(output: Path, scores: dict, differences: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(8, 4.4), layout="constrained")
    ax = fig.subplots()
    labels = {"phase34_constant": "Fitted constant", "dynamic": "Frozen gate",
              "inner_constant": "Inner constant", "ridge": "Ridge", "uniform": "Uniform mixture",
              "persistence": "Persistence", "mlp": "Calibrated MLP", "seasonal_naive": "Seasonal naive"}
    order = sorted(scores, key=scores.get)
    colors = {"phase34_constant": "#117b72", "dynamic": "#c05d29"}
    bars = ax.barh([labels[k] for k in order], [scores[k] for k in order],
                   color=[colors.get(k, "#8193a7") for k in order], height=.65)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.5f", padding=5)
    ax.set_xlim(0, .34)
    ax.set_title("One-hour forecasts on development validation", loc="left", weight="bold")
    ax.set_xlabel("Mean normalized CRPS across four clients  ·  lower is better")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output / "development_crps.png", dpi=170)

    fig = Figure(figsize=(8, 3.9), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(3)
    for offset, gate, color in [(-.18, "linear", "#117b72"), (.18, "nonlinear", "#476690")]:
        vals = [differences[gate, s] for s in ("stable", "ridge_shift", "mlp_shift")]
        bars = ax.bar(positions + offset, vals, width=.32, label=gate.capitalize(), color=color)
        ax.bar_label(bars, fmt="%+.5f", padding=3, fontsize=9)
    ax.set_xticks(positions, ["Stable", "Shift toward Ridge", "Shift toward MLP"])
    ax.set_title("Synthetic forecasts after the first update", loc="left", weight="bold")
    ax.set_ylabel("Normalized CRPS difference (A1 − A0)")
    ax.set_ylim(0, .015)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "synthetic_crps.png", dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, help="Optional output directory for reproduced plots")
    args = parser.parse_args()
    verify_sources()
    scores, differences = development(), synthetic()
    print(f"Verified 4,208 client-target pairs in the aggregate tables and {len(differences)} synthetic comparisons.")
    if args.figures:
        draw(args.figures, scores, differences)
