"""Train, promote, and verify a numeric classifier without object deserialization."""
import argparse
import base64
import csv
from getpass import getpass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import tempfile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

HERE = Path(__file__).resolve().parent
DATA_HASH = "10e8a802908b34f86e5da8ce962f3c806694bc98450a18f61851af59f324bede"
FORMAT = "wine-centroids-v1"
LIMIT = 32_768
FEATURES = 13
MIN_ACCURACY = 0.85
RELEASE_FORMAT = "wine-release-v2"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def bounded_read(path, limit=LIMIT):
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("File exceeds size limit")
    return raw


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def unique_fields(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON field")
    return result


def decode(raw):
    try:
        obj = json.loads(raw.decode("ascii"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def vector(values):
    if (not isinstance(values, list) or len(values) != FEATURES or
            any(type(v) not in (int, float) or not -1e9 <= v <= 1e9 for v in values)):
        raise ValueError("Expected 13 bounded, finite numeric features")
    return values


def dataset(path):
    raw = bounded_read(path)
    if sha256(raw) != DATA_HASH:
        raise ValueError("Input does not match the pinned dataset")
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if next(rows) != ["178", "13", "class_0", "class_1", "class_2"]:
        raise ValueError("Unexpected dataset schema")
    groups = [[], [], []]
    for row in rows:
        label = int(row[-1])
        if label not in (0, 1, 2):
            raise ValueError("Invalid class")
        groups[label].append((vector(list(map(float, row[:-1]))), label))
    train, validation = [], []
    for label, group in enumerate(groups):
        random.Random(17 + label).shuffle(group)
        split = len(group) // 5
        validation.extend(group[:split])
        train.extend(group[split:])
    if len(train) + len(validation) != 178 or any(len(g) < 5 for g in groups):
        raise ValueError("Incomplete dataset")
    return train, validation


def fit(rows):
    cols = list(zip(*(x for x, _ in rows)))
    means = [statistics.mean(c) for c in cols]
    scales = [statistics.pstdev(c) or 1.0 for c in cols]
    centers = []
    for label in range(3):
        samples = [x for x, target in rows if target == label]
        centers.append([(statistics.mean(c) - mean) / sd
                        for c, mean, sd in zip(zip(*samples), means, scales)])
    return dict(format=FORMAT, data_sha256=DATA_HASH, means=means, scales=scales, centers=centers)


def validate(model):
    if set(model) != {"format", "data_sha256", "means", "scales", "centers"}:
        raise ValueError("Unexpected model fields")
    if model["format"] != FORMAT or model["data_sha256"] != DATA_HASH:
        raise ValueError("Unsupported model version or dataset")
    vector(model["means"])
    if (min(vector(model["scales"])) < 1e-9 or
            not isinstance(model["centers"], list) or len(model["centers"]) != 3):
        raise ValueError("Invalid scales or centroids")
    for center in model["centers"]:
        vector(center)


def distances(model, sample):
    standardized = [(v - m) / s for v, m, s in zip(vector(sample), model["means"], model["scales"])]
    return [math.dist(standardized, c) for c in model["centers"]]


def predict(model, sample):
    scores = distances(model, sample)
    return scores.index(min(scores))


def atomic_write(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def train(data_path, candidate):
    rows, _ = dataset(data_path)
    atomic_write(candidate, encode(fit(rows)))


def require_quality(model, held):
    correct = sum(predict(model, v) == y for v, y in held)
    if not held or correct / len(held) < MIN_ACCURACY:
        raise ValueError(f"Validation accuracy below the {MIN_ACCURACY:.0%} promotion threshold")
    return correct


def release_record(payload, revision, correct, total):
    # Capture the files used by the release job, never paths supplied by the trainer.
    return dict(format=RELEASE_FORMAT, revision=revision, model_sha256=sha256(payload),
                data_sha256=DATA_HASH, code_sha256=sha256(Path(__file__).read_bytes()),
                lock_sha256=sha256((HERE / "uv.lock").read_bytes()),
                python=platform.python_version(), correct=correct, total=total)


def validate_record(record):
    digests = {"data_sha256", "model_sha256", "code_sha256", "lock_sha256"}
    if set(record) != digests | {"format", "revision", "python", "correct", "total"}:
        raise ValueError("Unexpected manifest fields")
    if record["format"] != RELEASE_FORMAT or record["data_sha256"] != DATA_HASH:
        raise ValueError("Unexpected manifest version or dataset")
    if not all(isinstance(record[k], str) and re.fullmatch("[a-f0-9]{64}", record[k]) for k in digests):
        raise ValueError("Invalid manifest digest")
    if not isinstance(record["python"], str) or not record["python"]:
        raise ValueError("Missing interpreter version")
    if type(record["revision"]) is not int or record["revision"] < 1:
        raise ValueError("Invalid release revision")
    correct, total = record["correct"], record["total"]
    if (type(total) is not int or total != 34 or type(correct) is not int or
            not 0 <= correct <= total or correct / total < MIN_ACCURACY):
        raise ValueError("Invalid validation result")


def signed_release(payload, record, key):
    manifest = encode(record)
    envelope = dict(payload=base64.b64encode(payload).decode("ascii"),
                    manifest=base64.b64encode(manifest).decode("ascii"),
                    signature=key.sign(manifest).hex())
    return encode(envelope)


def promote(data_path, candidate, key, release, revision):
    rows, held = dataset(data_path)
    payload = bounded_read(candidate)
    # Rebuild independently before a candidate can reach the signing operation.
    if payload != encode(fit(rows)):
        raise ValueError("Candidate differs from the trusted rebuild")
    model = decode(payload)
    validate(model)
    correct = require_quality(model, held)
    record = release_record(payload, revision, correct, len(held))
    validate_record(record)
    serialized = signed_release(payload, record, key)
    if len(serialized) > LIMIT:
        raise ValueError("Release exceeds the loader limit")
    atomic_write(release, serialized)
    return dict(training=len(rows), validation=len(held), correct=correct, revision=revision,
                dataset_sha256=DATA_HASH, model_sha256=sha256(payload), manifest_sha256=sha256(encode(record)))


def load_release(release, trusted_key, expected_manifest):
    """Key and approved manifest digest must come from trusted deployment configuration."""
    envelope = decode(bounded_read(release))
    if (set(envelope) != {"payload", "manifest", "signature"} or
            not all(isinstance(v, str) for v in envelope.values()) or
            not re.fullmatch("[a-f0-9]{128}", envelope["signature"])):
        raise ValueError("Invalid signed envelope")
    manifest = base64.b64decode(envelope["manifest"], validate=True)
    trusted_key.verify(bytes.fromhex(envelope["signature"]), manifest)
    if sha256(manifest) != expected_manifest:
        raise ValueError("Release is not the approved deployment")
    record = decode(manifest)
    validate_record(record)
    raw = base64.b64decode(envelope["payload"], validate=True)
    if sha256(raw) != record["model_sha256"]:
        raise ValueError("Model digest differs from signed manifest")
    model = decode(raw)
    validate(model)
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE / "wine.csv")
    cmds = cli.add_subparsers(dest="action", required=True)
    cmds.add_parser("train").add_argument("candidate", type=Path)
    promote_cmd = cmds.add_parser("promote")
    promote_cmd.add_argument("candidate", type=Path)
    promote_cmd.add_argument("private_key", type=Path, help="Password-encrypted Ed25519 PEM")
    promote_cmd.add_argument("release", type=Path)
    promote_cmd.add_argument("--revision", type=int, required=True, help="Positive release number")
    predict_cmd = cmds.add_parser("predict")
    predict_cmd.add_argument("release", type=Path)
    predict_cmd.add_argument("public_key", type=Path, help="Ed25519 PEM from the release owner")
    predict_cmd.add_argument("--expected-manifest", required=True, help="Approved SHA-256 from deployment configuration")
    predict_cmd.add_argument("features", type=float, nargs=FEATURES)
    args = cli.parse_args()
    if args.action == "train":
        train(args.data, args.candidate)
    elif args.action == "promote":
        key = serialization.load_pem_private_key(bounded_read(args.private_key), getpass("Key password: ").encode())
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("Expected an Ed25519 signing key")
        print(json.dumps(promote(args.data, args.candidate, key, args.release, args.revision), indent=2))
    else:
        public = serialization.load_pem_public_key(bounded_read(args.public_key))
        if not isinstance(public, Ed25519PublicKey):
            raise ValueError("Expected an Ed25519 verification key")
        print(predict(load_release(args.release, public, args.expected_manifest), args.features))


if __name__ == "__main__":
    main()
