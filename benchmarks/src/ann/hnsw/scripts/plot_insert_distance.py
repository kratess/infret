#!/usr/bin/env python3
"""Plot HNSW insert benchmark data by dataset size, grouped by distance."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


DISTANCE_ORDER = ["cosine", "dot", "euclidean", "manhattan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Merged distance CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG/SVG image.")
    parser.add_argument("--title", help="Optional chart title.")
    return parser.parse_args()


def read_series(path: Path) -> tuple[int | None, dict[str, dict[int, float]]]:
    series: dict[str, dict[int, float]] = defaultdict(dict)
    segments = None
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"distance", "dataset_size", "elapsed_seconds"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            row_segments = row.get("segments")
            if row_segments is not None:
                row_segments = int(row_segments)
                if segments is not None and row_segments != segments:
                    raise ValueError("insert CSV must contain exactly one segment count")
                segments = row_segments
            series[row["distance"]][int(row["dataset_size"])] = float(row["elapsed_seconds"])

    if not series:
        raise ValueError(f"no rows found in {path}")
    return segments, series


def plot(
    series: dict[str, dict[int, float]],
    segments: int | None,
    output: Path,
    title: str | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(10, 6))

    for distance in DISTANCE_ORDER:
        if distance not in series:
            continue
        sizes = sorted(series[distance])
        elapsed = [series[distance][size] for size in sizes]
        axis.plot(sizes, elapsed, marker="o", linewidth=2, label=distance)

    axis.set_xlabel("Dataset size")
    axis.set_ylabel("Insert time (seconds)")
    axis.set_yscale("log")
    axis.margins(y=0.45)
    default_title = "HNSW insert time by distance"
    if segments is not None:
        default_title += f" ({segments} segments)"
    axis.set_title(title or default_title)
    axis.legend(title="Distance")
    axis.grid(True, alpha=0.35)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    segments, series = read_series(args.input)
    plot(series, segments, args.output, args.title)


if __name__ == "__main__":
    main()
