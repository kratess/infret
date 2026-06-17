#!/usr/bin/env python3
"""Plot clustered HNSW winner-cluster rank distribution by dataset size."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Clustered summary CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG/SVG image.")
    parser.add_argument("--title", help="Optional chart title.")
    return parser.parse_args()


def read_series(path: Path) -> tuple[int | None, dict[int, list[tuple[int, float]]]]:
    series: dict[int, list[tuple[int, float]]] = defaultdict(list)
    clusters = None
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"dataset_size", "cluster_rank", "winner_percent"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            row_clusters = row.get("clusters")
            if row_clusters is not None:
                row_clusters = int(row_clusters)
                if clusters is not None and clusters != row_clusters:
                    raise ValueError("summary CSV must contain exactly one cluster count")
                clusters = row_clusters

            size = int(row["dataset_size"])
            series[size].append((int(row["cluster_rank"]), float(row["winner_percent"])))

    if not series:
        raise ValueError(f"no summary rows found in {path}")
    return clusters, series


def plot(
    series: dict[int, list[tuple[int, float]]],
    clusters: int | None,
    output: Path,
    title: str | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(10, 6))

    for size in sorted(series):
        points = sorted(series[size])
        ranks = [point[0] for point in points]
        percents = [point[1] for point in points]
        axis.plot(ranks, percents, marker="o", linewidth=2, label=f"{size:,} vectors")

    axis.set_xlabel("Centroid rank of winning cluster")
    axis.set_ylabel("Queries (%)")
    axis.set_xticks(sorted({rank for points in series.values() for rank, _ in points}))
    default_title = "Clustered HNSW winner-cluster rank distribution"
    if clusters is not None:
        default_title += f" ({clusters} clusters)"
    axis.set_title(title or default_title)
    axis.legend(title="Dataset size")
    axis.grid(True, alpha=0.35)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    clusters, series = read_series(args.input)
    plot(series, clusters, args.output, args.title)


if __name__ == "__main__":
    main()
