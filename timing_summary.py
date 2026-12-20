"""Summarize a saved benchmark CSV using only the Python standard library."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


DEFAULT_CSV = Path(__file__).resolve().with_name("timings.csv")
FIELDS = ("train_ns", "promote_ns", "verify_ns", "predict_34_ns", "once_ns", "per_row_ns")


def summarize(path):
    """Report milliseconds and compare the two loading policies within each round."""
    samples = {name: [] for name in FIELDS}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if sorted(reader.fieldnames or []) != sorted(("round", *FIELDS)):
            raise ValueError("Expected the columns written by benchmark.py")
        for number, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of columns on line {reader.line_num}")
            if row["round"] != str(number):
                raise ValueError(f"Expected round {number} on line {reader.line_num}")
            for name in FIELDS:
                value = row[name]
                if not value.isascii() or not value.isdecimal():
                    raise ValueError(f"Invalid {name} in round {number}")
                samples[name].append(int(value))

    count = len(samples["once_ns"])
    if not count:
        raise ValueError("No measured rounds")
    # Nearest rank, with the first observation at index zero.
    p95_index = (95 * count - 1) // 100
    timings = {}
    for name, values in samples.items():
        timings[name.removesuffix("_ns")] = {
            "median_ms": median(values) / 1_000_000,
            "p95_ms": sorted(values)[p95_index] / 1_000_000,
        }
    differences = [each - once for each, once in zip(samples["per_row_ns"], samples["once_ns"])]
    return {
        "rounds": count,
        "timings": timings,
        "median_per_row_minus_once_ms": median(differences) / 1_000_000,
        "once_faster": sum(d > 0 for d in differences),
        "per_row_faster": sum(d < 0 for d in differences),
        "ties": differences.count(0),
    }


def print_summary(report):
    print(f"{report['rounds']} measured rounds")
    print(f"{'Measurement':<16} {'Median (ms)':>12} {'p95 (ms)':>12}")
    for name, values in report["timings"].items():
        print(f"{name:<16} {values['median_ms']:12.4f} {values['p95_ms']:12.4f}")
    print(f"Median paired difference (per row minus once)  {report['median_per_row_minus_once_ms']:.4f} ms")
    print(f"Faster once per batch  {report['once_faster']}    "
          f"Faster per row  {report['per_row_faster']}    Ties  {report['ties']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV,
                        help="CSV from benchmark.py (default: the bundled timings.csv)")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON")
    args = parser.parse_args()
    try:
        report = summarize(args.csv)
    except (OSError, csv.Error, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_summary(report)


if __name__ == "__main__":
    main()
