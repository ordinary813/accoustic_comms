"""Legacy regression: without the new flags, the outputs are identical to the original code's.

The expected values in tests/data/legacy_baseline.json were produced by the ORIGINAL code
(commit 57c30ba) before any change. The lab recordings are outside the repository; set
ACOMMS_RECORDINGS to their folder (default: ../../recordingsFromLab) or those checks are skipped.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELPERS = os.path.join(REPO, "tests", "helpers")
BASELINE = json.load(open(os.path.join(REPO, "tests", "data", "legacy_baseline.json")))
RECORDINGS = os.environ.get("ACOMMS_RECORDINGS", os.path.join(REPO, "..", "..", "recordingsFromLab"))
CUT = os.path.join(RECORDINGS, "cut", "cut")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(args, cwd, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    return subprocess.run([sys.executable] + args, cwd=cwd, env=env, capture_output=True, check=True)


class LegacyTransmitter(unittest.TestCase):
    def test_transmitter_files_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            for setup in "ABC":
                out = run([os.path.join(REPO, "transmitter.py"), setup], tmp)
                self.assertEqual(out.stdout, b"", "the original transmitter prints nothing")
            files = sorted(os.listdir(os.path.join(tmp, "lab_files")))
            self.assertEqual(files, sorted(BASELINE["tx_wav_sha256"]))
            for name in files:
                self.assertEqual(sha(os.path.join(tmp, "lab_files", name)), BASELINE["tx_wav_sha256"][name], name)

    def test_explicit_legacy_values_give_the_same_file(self):
        # --guard-ms 20 --fec none is the original configuration
        with tempfile.TemporaryDirectory() as tmp:
            run([os.path.join(REPO, "transmitter.py"), "C", "--guard-ms", "20", "--fec", "none"], tmp)
            self.assertEqual(sha(os.path.join(tmp, "lab_files", "7-17_HELLO.wav")), BASELINE["tx_wav_sha256"]["7-17_HELLO.wav"])

    def test_default_parameters_unchanged(self):
        import params
        self.assertEqual((params.sample_rate, params.chirp_length, params.silence_after_chirp, params.tone_length,
                          params.silence_after_tone, params.bits_per_packet, params.silence_between_packets,
                          params.detection_threshold),
                         (62500, 0.05, 0.05, 0.01, 0.02, 64, 0.5, 0.3))
        self.assertEqual(params.messages, {"HELLO": "HELLO WORLD", "PROJECT7": "PROJECT 7 IS THE BEST"})


@unittest.skipUnless(os.path.isdir(CUT), f"lab recordings not found at {RECORDINGS}")
class LegacyReceiver(unittest.TestCase):
    def test_receiver_results_identical_on_lab_recordings(self):
        files = sorted(glob.glob(os.path.join(RECORDINGS, "*.wav")) + glob.glob(os.path.join(CUT, "*.wav")))
        for setup in "ABC":
            out = run([os.path.join(HELPERS, "rx_fingerprint.py"), setup] + files, REPO)
            got = json.loads(out.stdout)
            expected = BASELINE["receiver"][setup]
            self.assertGreater(len(got), 0)
            for key, value in got.items():
                self.assertEqual(value, expected[key], f"setup {setup}: {key}")

    def test_receiver_results_identical_on_transmitter_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for setup in "ABC":
                run([os.path.join(REPO, "transmitter.py"), setup], tmp)
            files = sorted(glob.glob(os.path.join(tmp, "lab_files", "*.wav")))
            for setup in "ABC":
                got = json.loads(run([os.path.join(HELPERS, "rx_fingerprint.py"), setup] + files, REPO).stdout)
                for key, value in got.items():
                    self.assertEqual(value, BASELINE["receiver"][setup][key], f"setup {setup}: {key}")

    def test_play_output_identical(self):
        # play.py with a silent stand-in for winsound; the first line (with the path) is left out
        for name, digest in BASELINE["play_stdout_sha256"].items():
            setup = name[0]
            out = run([os.path.join(REPO, "play.py"), os.path.join(CUT, name), setup], REPO, {"PYTHONPATH": HELPERS})
            self.assertEqual(hashlib.sha256(out.stdout.replace(b"\r\n", b"\n").split(b"\n", 1)[1]).hexdigest(), digest, name)


if __name__ == "__main__":
    unittest.main()
