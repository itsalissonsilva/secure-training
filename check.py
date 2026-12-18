"""Exercise the complete local release and verify the failure paths with inert data."""
import base64
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pipeline import (HERE, LIMIT, dataset, distances, encode, load_release, predict, promote,
                      require_quality, sha256, signed_release, train, validate)


def compare(model, held, original):
    labels = [predict(model, x) for x, _ in held]
    changed = [dict(row=i, truth=y, before=a, after=b)
               for i, ((_, y), a, b) in enumerate(zip(held, original, labels), 1) if a != b]
    return dict(correct=require_quality(model, held), changes=changed,
                bytes=len(encode(model)), sha256=sha256(encode(model)))


def check(folder):
    data = HERE / "wine.csv"
    candidate, release = folder / "candidate.json", folder / "release.json"
    train(data, candidate)
    key = Ed25519PrivateKey.generate()
    previous = folder / "previous.json"
    prior = promote(data, candidate, key, previous, revision=1)
    result = promote(data, candidate, key, release, revision=2)
    expected = result["manifest_sha256"]
    public = key.public_key()
    model = load_release(release, public, expected)
    training, validation = dataset(data)
    labels = [predict(model, x) for x, _ in validation]
    matrix = [[sum(y == i and pred == j for (_, y), pred in zip(validation, labels))
               for j in range(3)] for i in range(3)]
    tc = TestCase()
    tc.assertEqual(load_release(previous, public, prior["manifest_sha256"]), model)
    tc.assertEqual(prior["model_sha256"], result["model_sha256"])
    tc.assertNotEqual(prior["manifest_sha256"], expected)
    with tc.assertRaisesRegex(ValueError, "approved deployment"):
        load_release(previous, public, expected)
    tc.assertEqual(sum(matrix[i][i] for i in range(3)), result["correct"])
    tc.assertEqual(encode(model), candidate.read_bytes())
    before_signing = json.loads(candidate.read_bytes())
    tc.assertEqual(labels, [predict(before_signing, x) for x, _ in validation])
    runs = {"original": compare(model, validation, labels)}
    original = release.read_bytes()
    # Simulate a publication failure at the replacement call.
    with patch("pipeline.os.replace", side_effect=OSError("simulated publication failure")):
        with tc.assertRaisesRegex(OSError, "simulated publication failure"):
            promote(data, candidate, key, release, revision=3)
    tc.assertEqual(original, release.read_bytes())
    tc.assertEqual(set(folder.iterdir()), {candidate, release, previous})
    # A byte difference alone suffices, even if all decoded values are identical.
    candidate.write_bytes(encode(model) + b"\n")
    tc.assertEqual(json.loads(candidate.read_bytes()), model)
    with tc.assertRaisesRegex(ValueError, "trusted rebuild"):
        promote(data, candidate, key, release, revision=3)
    # All variants remain well-formed and pass the same accuracy check.
    for places in (1, 0):
        revised = copy.deepcopy(model)
        revised["centers"] = [[round(v, places) for v in center] for center in model["centers"]]
        validate(revised)
        stats = compare(revised, validation, labels)
        for change in stats["changes"]:
            sample = validation[change["row"] - 1][0]
            change["distances"] = [distances(m, sample) for m in (model, revised)]
        tc.assertEqual(stats["correct"], result["correct"])
        tc.assertEqual(len(stats["changes"]), 0 if places else 2)
        runs[f"rounded_{places}"] = stats
        candidate.write_bytes(encode(revised))
        with tc.assertRaisesRegex(ValueError, "trusted rebuild"):
            promote(data, candidate, key, release, revision=3)
        tc.assertEqual(original, release.read_bytes())

    other_data = folder / "changed.csv"
    other_data.write_bytes(data.read_bytes() + b"\n")
    with tc.assertRaisesRegex(ValueError, "pinned dataset"):
        train(other_data, candidate)
    # Exercise the quality threshold in isolation on controlled labels.
    x = validation[0][0]
    match = predict(model, x)
    miss = (match + 1) % 3
    tc.assertEqual(require_quality(model, [(x, match)] * 17 + [(x, miss)] * 3), 17)
    with tc.assertRaisesRegex(ValueError, "85%"):
        require_quality(model, [(x, match)] * 16 + [(x, miss)] * 4)

    with tc.assertRaises(InvalidSignature):
        load_release(release, Ed25519PrivateKey.generate().public_key(), expected)
    envelope = json.loads(original)
    fixture = folder / "fixture.json"
    manifest = base64.b64decode(envelope["manifest"])
    record = json.loads(manifest)
    revised_record = encode(dict(record, revision=3))
    fixture.write_bytes(encode(dict(envelope, manifest=base64.b64encode(revised_record).decode())))
    with tc.assertRaises(InvalidSignature):
        load_release(fixture, public, expected)
    envelope["payload"] = base64.b64encode(candidate.read_bytes()).decode()
    fixture.write_bytes(encode(envelope))
    with tc.assertRaisesRegex(ValueError, "Model digest"):
        load_release(fixture, public, expected)
    # A test-only signature isolates the shape check from signature verification.
    invalid = copy.deepcopy(model)
    invalid["centers"][0].pop()
    raw = encode(invalid)
    invalid_record = dict(record, model_sha256=sha256(raw))
    fixture.write_bytes(signed_release(raw, invalid_record, key))
    with tc.assertRaisesRegex(ValueError, "13 bounded"):
        load_release(fixture, public, sha256(encode(invalid_record)))
    fixture.write_bytes(b" " * (LIMIT + 1))
    with tc.assertRaisesRegex(ValueError, "size limit"):
        load_release(fixture, public, expected)
    fixture.write_bytes(b'{"payload":"a","payload":"b"}')
    with tc.assertRaisesRegex(ValueError, "Duplicate"):
        load_release(fixture, public, expected)
    with tc.assertRaisesRegex(ValueError, "13 bounded"):
        predict(model, [float("nan")] * 13)
    tc.assertEqual(original, release.read_bytes())
    return dict(**result, train_counts=[sum(y == i for _, y in training) for i in range(3)],
                confusion=matrix, variants=runs, release_bytes=len(original), manifest_bytes=len(manifest),
                manifest=record, previous_manifest_sha256=prior["manifest_sha256"],
                checks=["verified round trip", "changed dataset rejected", "both rounded candidates rejected",
                        "prior release preserved", "quality threshold boundary", "wrong key rejected",
                        "changed payload rejected", "signed wrong shape rejected", "oversize file rejected",
                        "duplicate field rejected", "nonfinite input rejected", "older signed release rejected",
                        "modified manifest rejected", "publication failure preserved previous file",
                        "extra newline in candidate rejected"])


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(check(Path(folder)), indent=2))
