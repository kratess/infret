#!/usr/bin/env python3
"""Plot HNSW search benchmark data by distance, grouped by dataset size."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


DISTANCE_ORDER = ["cosine", "dot", "euclidean", "manhattan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Merged distance CSV file.")
    parser.add_argument("--baseline", type=Path, help="Optional merged baseline CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG/SVG image.")
    parser.add_argument("--title", help="Optional chart title.")
    return parser.parse_args()


def read_series(path: Path) -> dict[int, dict[str, tuple[float, float]]]:
    series: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"distance", "dataset_size", "recall_percent", "qps"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            series[int(row["dataset_size"])][row["distance"]] = (
                float(row["recall_percent"]),
                float(row["qps"]),
            )

    if not series:
        raise ValueError(f"no rows found in {path}")
    return series


def read_baselines(path: Path) -> dict[int, dict[str, float]]:
    baselines: dict[int, dict[str, float]] = defaultdict(dict)
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"distance", "dataset_size", "qps"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing baseline CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            baselines[int(row["dataset_size"])][row["distance"]] = float(row["qps"])

    return baselines


def plot(
    series: dict[int, dict[str, tuple[float, float]]],
    baselines: dict[int, dict[str, float]],
    output: Path,
    title: str | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, (recall_axis, qps_axis) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    distances = [distance for distance in DISTANCE_ORDER if any(distance in values for values in series.values())]
    x_positions = list(range(len(distances)))

    for size in sorted(series):
        recall = [series[size][distance][0] for distance in distances]
        qps = [series[size][distance][1] for distance in distances]
        line, = recall_axis.plot(x_positions, recall, marker="o", linewidth=2, label=f"{size:,} vectors")
        qps_axis.plot(x_positions, qps, marker="o", linewidth=2, color=line.get_color(), label=f"{size:,} vectors")

        if size in baselines:
            baseline_qps = [baselines[size][distance] for distance in distances]
            qps_axis.plot(
                x_positions,
                baseline_qps,
                linestyle="--",
                linewidth=1.8,
                color=line.get_color(),
                alpha=0.8,
                label=f"{size:,} vectors greedy baseline",
            )

    recall_axis.set_ylabel("Recall (%)")
    recall_axis.set_title(title or "HNSW search by distance")
    recall_axis.grid(True, alpha=0.35)
    recall_axis.legend(title="Index size")

    qps_axis.set_xticks(x_positions, distances)
    qps_axis.set_xlabel("Distance")
    qps_axis.set_ylabel("Queries per second")
    qps_axis.grid(True, alpha=0.35)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    baselines = read_baselines(args.baseline) if args.baseline else {}
    plot(read_series(args.input), baselines, args.output, args.title)


if __name__ == "__main__":
    main()
