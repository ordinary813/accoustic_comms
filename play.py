# play a recording and decode it, run: python play.py recording.wav C
# the letter is the setup it was sent with
import io
import os
import sys
import winsound
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from params import sample_rate, setup, messages
from transmitter import make_bits
from receiver import receive, matched_filter_tones, clustering_tones

os.system("")       # turns on colors in the old Windows terminal
green, red, normal = "\033[92m", "\033[91m", "\033[0m"


def load(path: str) -> np.ndarray:
    rate, y = wavfile.read(path)
    if y.ndim > 1:
        y = y[:, 0]
    y = np.trim_zeros(y, "b")           # the recorder pads the end with silence
    y = resample_poly(y.astype(float), sample_rate, rate)
    return y / np.max(np.abs(y))


def play(y: np.ndarray) -> None:
    wav = io.BytesIO()
    wavfile.write(wav, sample_rate, (0.5 * y * 32767).astype(np.int16))
    winsound.PlaySound(wav.getvalue(), winsound.SND_MEMORY)     # waits until the sound ends


def closest(bits: np.ndarray) -> np.ndarray:
    # the packet we sent, from all the messages, that is most similar to the received one
    all_sent = np.concatenate([make_bits(message) for message in messages.values()])
    return min(all_sent, key=lambda sent: np.sum(bits != sent))


def colored_text(bits: np.ndarray, sent: np.ndarray) -> str:
    # green = correct character, red = character with wrong bits
    text = ""
    for i in range(0, len(bits), 8):
        code = np.packbits(bits[i:i + 8])[0]
        if np.array_equal(bits[i:i + 8], sent[i:i + 8]):
            text += green + chr(code)
        else:
            text += red + (chr(code) if 32 < code < 127 else "?")
    return text + normal


y = load(sys.argv[1])
print(f"playing {sys.argv[1]}, {len(y) / sample_rate:.1f} s")
play(y)

for name, method in (("matched filter receiver", matched_filter_tones), ("k-means receiver", clustering_tones)):
    packets = [bits for start, bits in receive(y, method)]
    print(f"\n{name}: setup {setup}, {len(packets)} packets")
    if not packets:
        continue
    wrong = 0
    for i, bits in enumerate(packets, 1):
        sent = closest(bits)
        wrong += np.sum(bits != sent)
        print(f"[PACKET {i}] {colored_text(bits, sent)}")
    if wrong:
        print(f"{red}{wrong} of {len(packets) * len(sent)} bits are wrong{normal}")
    else:
        print(f"{green}all bits are correct{normal}")
