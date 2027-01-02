"""Run the receiver (legacy path, no new flags) on WAV files and print a JSON fingerprint.

usage: python rx_fingerprint.py <setup> <wav> [<wav> ...]
The setup letter goes through sys.argv exactly like the original scripts (params.py reads it at import).
"""
import hashlib
import json
import os
import sys

setup, files = sys.argv[1], sys.argv[2:]
sys.argv = [sys.argv[0], setup]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from params import sample_rate  # noqa: E402
from receiver import receive, matched_filter_tones, clustering_tones  # noqa: E402


def load(path):
    rate, y = wavfile.read(path)
    if y.ndim > 1:
        y = y[:, 0]
    y = np.trim_zeros(y, "b")
    y = resample_poly(y.astype(float), sample_rate, rate)
    return y / np.max(np.abs(y))


res = {}
for f in files:
    y = load(f)
    for name, m in (("mf", matched_filter_tones), ("km", clustering_tones)):
        pk = receive(y, m)
        res[os.path.basename(f) + "|" + name] = {
            "n": len(pk), "starts": [int(s) for s, _ in pk],
            "bits_sha": hashlib.sha256(b"".join(np.asarray(b, dtype=np.int64).tobytes() for _, b in pk)).hexdigest()}
print(json.dumps(res))
