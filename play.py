# play a recording and decode it, run: python play.py recording.wav C
# the letter is the setup it was sent with
# optional: --guard-ms N --fec {none,hamming} --inputs-file PATH (must match how it was sent)
import argparse
import io
import os
import winsound
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from params import sample_rate, setup, messages, setups
from transmitter import make_bits
from receiver import receive, receive_decoded, matched_filter_tones, clustering_tones
from protocol import make_protocol, add_protocol_arguments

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
    # (only used to color the printout; the experiment scoring in experiment.py does not do this)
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


parser = argparse.ArgumentParser(description="Play a recording and decode it with both receivers.")
parser.add_argument("recording")
add_protocol_arguments(parser)
parser.add_argument("--inputs-file", metavar="PATH",
                    help="compare against the messages of this ID<TAB>MESSAGE file instead of params.py")
args, rest = parser.parse_known_args()
if [a for a in rest if a.startswith("-")]:
    parser.error(f"unknown option(s): {' '.join(a for a in rest if a.startswith('-'))}")
new_flags = args.guard_ms is not None or args.fec != "none" or args.inputs_file is not None
if args.inputs_file:
    from inputs import read_inputs_file
    messages = dict(read_inputs_file(args.inputs_file))
letters = [a for a in rest if a in setups]
proto = make_protocol(letters[-1] if letters else "A", args.guard_ms, args.fec) if new_flags else None

y = load(args.recording)
print(f"playing {args.recording}, {len(y) / sample_rate:.1f} s")
play(y)

for name, method in (("matched filter receiver", matched_filter_tones), ("k-means receiver", clustering_tones)):
    if proto is None:
        packets = [bits for start, bits in receive(y, method)]
        statuses = [None] * len(packets)
        print(f"\n{name}: setup {setup}, {len(packets)} packets")
    else:
        decoded = receive_decoded(y, method, proto)
        packets = [p.data_bits for p in decoded]
        statuses = [p.status for p in decoded]
        print(f"\n{name}: setup {proto.setup}, guard {proto.guard_ms_actual:g} ms, fec {proto.fec}, {len(packets)} packets")
    if not packets:
        continue
    wrong = 0
    for i, (bits, status) in enumerate(zip(packets, statuses), 1):
        sent = closest(bits)
        wrong += np.sum(bits != sent)
        note = f"  [{status}]" if status and status != "n/a" else ""
        print(f"[PACKET {i}] {colored_text(bits, sent)}{note}")
    if wrong:
        print(f"{red}{wrong} of {len(packets) * len(sent)} bits are wrong{normal}")
    else:
        print(f"{green}all bits are correct{normal}")
