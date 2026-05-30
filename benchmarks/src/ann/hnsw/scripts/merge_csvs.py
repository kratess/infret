#!/usr/bin/env python3
"""Merge CSV files that share the same header into one output file."""

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Merged CSV output path.")
    parser.add_argument(
        "--inputs",
        required=True,
        nargs="+",
        type=Path,
        help="Input CSV files to merge in order.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    header: list[str] | None = None
    rows: list[dict[str, str]] = []

    for path in args.inputs:
        with path.open(newline="") as input_file:
            reader = csv.DictReader(input_file)
            fieldnames = reader.fieldnames or []
            if header is None:
                header = fieldnames
            elif fieldnames != header:
                raise ValueError(f"CSV header mismatch in {path}")
            rows.extend(reader)

    if header is None:
        raise ValueError("no input CSV files provided")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
