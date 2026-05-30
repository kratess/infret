#!/usr/bin/env python3
"""Plot HNSW query throughput against recall, grouped by dataset size."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Search benchmark CSV file.")
    parser.add_argument("--baseline", type=Path, help="Optional greedy baseline CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG/SVG image.")
    parser.add_argument("--title", help="Optional chart title.")
    return parser.parse_args()


def read_series(path: Path) -> tuple[str, int | None, dict[int, list[tuple[float, float, int]]]]:
    series: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    sweep = None
    segments = None
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"dataset_size", "recall_percent", "qps"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        fieldnames = set(reader.fieldnames or [])
        is_custom = "benchmark" in fieldnames and "sweep" not in fieldnames

        for row in reader:
            row_sweep = row.get("benchmark") if is_custom else row.get("sweep")
            row_sweep = row_sweep or "efsearch"
            if sweep is not None and row_sweep != sweep:
                raise ValueError("search CSV must contain exactly one sweep type")
            sweep = row_sweep
            value = row.get("sweep_value") or row.get("ef") or row.get("efsearch")
            if is_custom and value is None:
                value = row["dataset_size"]
            if value is None:
                raise ValueError("missing CSV column: sweep_value, ef, or efsearch")
            row_segments = row.get("segments")
            if row_segments is not None:
                row_segments = int(row_segments)
                if segments is not None and row_segments != segments:
                    raise ValueError("search CSV must contain exactly one segment count")
                segments = row_segments
            size = int(row["dataset_size"])
            series[size].append(
                (float(row["recall_percent"]), float(row["qps"]), int(value))
            )
    if not series:
        raise ValueError(f"no search rows found in {path}")
    return sweep or "efsearch", segments, series


def read_baselines(path: Path) -> dict[int, float]:
    baselines: dict[int, float] = {}
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"dataset_size", "qps"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing baseline CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            baselines[int(row["dataset_size"])] = float(row["qps"])
    return baselines


def plot(
    series: dict[int, list[tuple[float, float, int]]],
    sweep: str,
    segments: int | None,
    baselines: dict[int, float],
    output: Path,
    title: str | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(10, 6))

    for size in sorted(series):
        points = sorted(series[size])
        recall = [point[0] for point in points]
        qps = [point[1] for point in points]
        line, = axis.plot(recall, qps, marker="o", linewidth=2, label=f"{size:,} vectors")
        for recall_percent, throughput, value in points:
            axis.annotate(f"{sweep}={value}", (recall_percent, throughput), xytext=(5, 5), textcoords="offset points")
        if size in baselines:
            axis.axhline(
                baselines[size],
                color=line.get_color(),
                linestyle="--",
                linewidth=1.8,
                alpha=0.8,
                label=f"{size:,} vectors greedy baseline",
            )

    axis.set_xlabel("Recall (%)")
    axis.set_ylabel("Queries per second")
    default_title = "HNSW search throughput vs recall"
    if segments is not None:
        default_title += f" ({segments} segments)"
    axis.set_title(title or default_title)
    axis.margins(x=0.08, y=0.18)
    axis.legend(title="Index size")
    axis.grid(True, alpha=0.35)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    baselines = read_baselines(args.baseline) if args.baseline else {}
    sweep, segments, series = read_series(args.input)
    plot(series, sweep, segments, baselines, args.output, args.title)


if __name__ == "__main__":
    main()
