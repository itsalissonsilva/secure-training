"""Run the three pipeline commands with a fresh encrypted signing key per test."""
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


SCRIPT = Path(__file__).resolve().with_name("pipeline.py")
SAMPLE = "13.24 2.59 2.87 21 118 2.8 2.69 0.39 1.82 4.32 1.04 2.93 735".split()

# getpass may read the controlling terminal even when stdin is a pipe.
# Substitute only the prompt and let the CLI decrypt the PEM itself.
PROMPT = """
import runpy
import sys
from unittest.mock import patch

sys.argv.pop(0)
with patch("getpass.getpass", return_value=sys.stdin.read()):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


class PipelineCLI(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.candidate = self.folder / "candidate.json"
        self.release = self.folder / "release.json"
        self.private = self.folder / "private.pem"
        self.public = self.folder / "public.pem"
        self.password = secrets.token_hex(24)
        key = Ed25519PrivateKey.generate()
        self.private.write_bytes(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(self.password.encode("ascii")),
        ))
        self.public.write_bytes(key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
        ))
        self.cli("train", self.candidate)

    def cli(self, action, *args, error=None):
        command = [sys.executable, "-B"]
        password = ""
        if action == "promote":
            command.extend(["-c", PROMPT])
            password = self.password
        result = subprocess.run(
            [*command, SCRIPT, action, *args], cwd=self.folder,
            input=password, text=True, capture_output=True, timeout=30,
        )
        if self.password in result.stdout or self.password in result.stderr:
            self.fail("The CLI printed the test passphrase")
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertRegex(result.stderr, error)
        return result.stdout.strip()

    def promote(self, revision):
        output = self.cli("promote", self.candidate, self.private, self.release,
                          "--revision", str(revision))
        report = json.loads(output)
        self.assertEqual(report["revision"], revision)
        self.assertEqual(report["model_sha256"], hashlib.sha256(self.candidate.read_bytes()).hexdigest())
        return report

    def predict(self, release, report, error=None):
        return self.cli("predict", release, self.public, "--expected-manifest",
                        report["manifest_sha256"], *SAMPLE, error=error)

    def test_only_the_approved_revision_can_predict(self):
        first = self.promote(1)
        old = self.folder / "first.json"
        old.write_bytes(self.release.read_bytes())
        second = self.promote(2)
        self.assertEqual(first["model_sha256"], second["model_sha256"])
        self.assertNotEqual(first["manifest_sha256"], second["manifest_sha256"])
        self.assertEqual(self.predict(old, first), "0")
        self.assertEqual(self.predict(self.release, second), "0")
        self.predict(old, second, error="Release is not the approved deployment")

    def test_changed_candidate_preserves_the_approved_release(self):
        approved = self.promote(1)
        original = self.release.read_bytes()
        self.candidate.write_bytes(self.candidate.read_bytes() + b"\n")
        self.cli("promote", self.candidate, self.private, self.release, "--revision", "2",
                 error="Candidate differs from the trusted rebuild")
        self.assertEqual(self.release.read_bytes(), original)
        self.assertEqual(self.predict(self.release, approved), "0")

    def test_failed_replacement_cleans_up_the_temporary_file(self):
        # A regular file cannot replace a directory, even under a privileged account.
        self.release.mkdir()
        marker = self.release / "keep"
        marker.write_bytes(b"original")
        before = set(self.folder.iterdir())
        self.cli("promote", self.candidate, self.private, self.release, "--revision", "1",
                 error="PermissionError|IsADirectoryError|OSError")
        self.assertEqual(set(self.folder.iterdir()), before)
        self.assertEqual(marker.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
