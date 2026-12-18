"""Time the local CLI functions after imports, using a temporary signing key."""
import argparse
import csv
import math
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pipeline import HERE, dataset, load_release, predict, promote, train


def timed(task, *args):
    start = perf_counter_ns()
    result = task(*args)
    return result, perf_counter_ns() - start


def measure(folder, repeats, warmup):
    data = HERE / "wine.csv"
    candidate, release = folder / "candidate.json", folder / "release.json"
    private = Ed25519PrivateKey.generate()
    public = private.public_key()
    _, held = dataset(data)

    def batch(approved, reload_each):
        if not reload_each:
            model = load_release(release, public, approved)
        labels = []
        for sample, _ in held:
            if reload_each:
                model = load_release(release, public, approved)
            labels.append(predict(model, sample))
        return labels

    for i in range(warmup + repeats):
        _, fitting = timed(train, data, candidate)
        result, signing = timed(promote, data, candidate, private, release, i + 1)
        approved = result["manifest_sha256"]
        model, checking = timed(load_release, release, public, approved)
        predictions, scoring = timed(lambda: [predict(model, x) for x, _ in held])
        # Alternate execution order to share any file-cache or scheduling effects.
        batches = {}
        for reload_each in (i % 2 == 0, i % 2 != 0):
            labels, duration = timed(batch, approved, reload_each)
            if labels != predictions:
                raise ValueError("Predictions changed between loading policies")
            batches[reload_each] = duration
        if i >= warmup:
            yield dict(round=i + 1 - warmup, train_ns=fitting, promote_ns=signing,
                       verify_ns=checking, predict_34_ns=scoring,
                       once_ns=batches[False], per_row_ns=batches[True])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        rows = list(measure(Path(temp), repeats=100, warmup=5))
    with args.output.open("w", encoding="ascii", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(platform.system(), platform.machine(), platform.python_version())
    for name in list(rows[0])[1:]:
        ms = sorted(row[name] / 1e6 for row in rows)
        p95 = ms[math.ceil(.95 * len(ms)) - 1]
        print(f"{name} median {median(ms):.4f} ms, p95 {p95:.4f} ms")


if __name__ == "__main__":
    main()
