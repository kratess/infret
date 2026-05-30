#!/usr/bin/env python3
"""Plot HNSW insert benchmark CSV data, grouped by dataset size."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


SWEEP_LABELS = {
    "efconstruction": "efconstruction",
    "m": "m",
    "custom": "dataset size",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Benchmark CSV file.")
    parser.add_argument("--baseline", type=Path, help="Optional flat insert baseline CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG/SVG image.")
    parser.add_argument(
        "--sweep",
        choices=sorted(SWEEP_LABELS),
        help="Parameter to plot on the x-axis. Defaults to the sweep found in the CSV.",
    )
    parser.add_argument(
        "--title",
        help="Optional chart title.",
    )
    return parser.parse_args()


def read_baselines(path: Path) -> tuple[int | None, dict[int, float]]:
    baselines: dict[int, float] = {}
    segments = None
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"dataset_size", "elapsed_seconds"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing baseline CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            row_segments = row.get("segments")
            if row_segments is not None:
                row_segments = int(row_segments)
                if segments is not None and row_segments != segments:
                    raise ValueError("insert baseline CSV must contain exactly one segment count")
                segments = row_segments
            baselines[int(row["dataset_size"])] = float(row["elapsed_seconds"])
    return segments, baselines


def read_series(
    path: Path, expected_sweep: str | None
) -> tuple[str, int | None, dict[int, dict[int, float]]]:
    series: dict[int, dict[int, float]] = defaultdict(dict)
    sweep = None
    segments = None
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = set(reader.fieldnames or [])
        if {"sweep", "sweep_value"}.issubset(fieldnames):
            mode = "sweep"
        elif {"benchmark", "dataset_size", "elapsed_seconds"}.issubset(fieldnames):
            mode = "custom"
        else:
            mode = "invalid"

        required = {"dataset_size", "elapsed_seconds"}
        if mode == "sweep":
            required.update({"sweep", "sweep_value"})
        elif mode == "custom":
            required.add("benchmark")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            row_sweep = row["sweep"] if mode == "sweep" else row["benchmark"]
            if row_sweep not in SWEEP_LABELS:
                raise ValueError(f"unsupported sweep '{row_sweep}' in {path}")
            if expected_sweep is not None and row_sweep != expected_sweep:
                continue
            if sweep is not None and row_sweep != sweep:
                raise ValueError("insert CSV must contain exactly one sweep type")
            sweep = row_sweep
            row_segments = row.get("segments")
            if row_segments is not None:
                row_segments = int(row_segments)
                if segments is not None and row_segments != segments:
                    raise ValueError("insert CSV must contain exactly one segment count")
                segments = row_segments
            size = int(row["dataset_size"])
            value = int(row["sweep_value"]) if mode == "sweep" else size
            series[size][value] = float(row["elapsed_seconds"])
    if sweep is None or not series:
        if expected_sweep is None:
            raise ValueError(f"no rows found in {path}")
        raise ValueError(f"no rows found for sweep '{expected_sweep}' in {path}")
    return sweep, segments, series


def plot(
    series: dict[int, dict[int, float]],
    sweep: str,
    segments: int | None,
    baselines: dict[int, float],
    output: Path,
    title: str | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(10, 6))

    for size in sorted(series):
        values = sorted(series[size])
        elapsed = [series[size][value] for value in values]
        if sweep == "custom":
            axis.plot(values, elapsed, marker="o", linewidth=2, label="custom")
            break
        line, = axis.plot(values, elapsed, marker="o", linewidth=2, label=f"{size:,} inserts")
        if size in baselines:
            axis.axhline(
                baselines[size],
                color=line.get_color(),
                linestyle="--",
                linewidth=1.8,
                alpha=0.8,
                label=f"{size:,} inserts baseline",
            )

    axis.set_xlabel(SWEEP_LABELS[sweep])
    axis.set_ylabel("Insert time (seconds)")
    axis.set_yscale("log")
    axis.margins(y=0.45)
    default_title = f"HNSW insert time by {SWEEP_LABELS[sweep]}"
    if segments is not None:
        default_title += f" ({segments} segments)"
    axis.set_title(title or default_title)
    if sweep == "custom":
        axis.legend().remove()
    else:
        axis.legend(title="Dataset size")
    axis.grid(True, alpha=0.35)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    baseline_segments, baselines = read_baselines(args.baseline) if args.baseline else (None, {})
    sweep, segments, series = read_series(args.input, args.sweep)
    if baseline_segments is not None and segments is not None and baseline_segments != segments:
        raise ValueError("insert and baseline CSV files must use the same segment count")
    plot(series, sweep, segments, baselines, args.output, args.title)


if __name__ == "__main__":
    main()
