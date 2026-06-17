#!/usr/bin/env python3
"""Plot static clustered batch HNSW comparison results."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--rank-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def selected_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        rows = [row for row in reader if row["selected"] == "true"]
    if not rows:
        raise ValueError(f"no selected rows found in {path}")
    return rows


def rank_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        rows = list(reader)
    if not rows:
        raise ValueError(f"no cluster rank rows found in {path}")
    return rows


def plot_recall_qps(rows: list[dict[str, str]], output: Path) -> None:
    labels = [
        "Normal\nall partitions" if row["method"] == "normal_all_partitions" else "Clustered\nfirst cluster"
        for row in rows
    ]
    recall = [float(row["recall_percent"]) for row in rows]
    qps = [float(row["qps"]) for row in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, (recall_axis, qps_axis) = plt.subplots(1, 2, figsize=(11, 5))
    colors = ["#2f5d62", "#d17a22"]

    recall_axis.bar(labels, recall, color=colors)
    recall_axis.set_ylabel("Recall (%)")
    recall_axis.set_ylim(0, 105)
    recall_axis.set_title("Recall")
    for idx, value in enumerate(recall):
        recall_axis.text(idx, value + 1.5, f"{value:.2f}%", ha="center")

    qps_axis.bar(labels, qps, color=colors)
    qps_axis.set_ylabel("Queries per second")
    qps_axis.set_title("Throughput")
    for idx, value in enumerate(qps):
        qps_axis.text(idx, value * 1.02, f"{value:,.0f}", ha="center")

    figure.suptitle("Static clustered batch HNSW: first cluster vs all partitions")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def plot_rank_distribution(rows: list[dict[str, str]], output: Path) -> None:
    ranks = [int(row["cluster_rank"]) for row in rows]
    percents = [float(row["winner_percent"]) for row in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(ranks, percents, color="#2f5d62")
    axis.set_xlabel("Centroid rank of winning cluster")
    axis.set_ylabel("Queries (%)")
    axis.set_title("Winning result cluster rank when all clusters are searched")
    axis.set_xticks(ranks)
    axis.set_ylim(0, max(100, max(percents) * 1.1))
    for rank, percent in zip(ranks, percents, strict=True):
        axis.text(rank, percent + 1.0, f"{percent:.2f}%", ha="center")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    plot_recall_qps(selected_rows(args.comparison), args.output_dir / "comparison.png")
    plot_rank_distribution(rank_rows(args.rank_summary), args.output_dir / "cluster_rank_summary.png")


if __name__ == "__main__":
    main()
