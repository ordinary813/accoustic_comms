import argparse
import hashlib
import os
import sys
import numpy as np
from scipy.io import wavfile
# the original names stay importable from this module (e.g. transmitter.chirp_f1), even where unused here
from params import (  # noqa: F401
    sample_rate,
    setup, chirp_f1, chirp_f2, tone_freqs,
    chirp_length, silence_after_chirp, tone_length, silence_after_tone, silence_between_packets,
    bits_per_packet, messages, setups,
)
import fec
from protocol import Protocol, legacy_protocol, make_protocol, add_protocol_arguments


chars_per_packet = bits_per_packet // 8         # 8 characters per packet


def text_to_bits(text: str) -> list[int]:
    bits = []
    for char in text:
        ascii_val = ord(char)
        binary = format(ascii_val, "08b")       # convert to 8 bit binary, pad with 0s (string)
        for digit in binary:
            bits.append(int(digit))
    return bits


def make_bits(message: str) -> np.ndarray:
    # pad message to fit packet size
    while len(message) % chars_per_packet != 0:
        message += " "
    packets = []
    # slice to packets
    for i in range(0, len(message), chars_per_packet):
        packets.append(text_to_bits(message[i:i + chars_per_packet]))
    return np.array(packets)


def encode_bits(data_packets: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    # the bits that are sent: the data itself, or its Hamming(72,64) codewords
    proto = proto or legacy_protocol()
    if proto.fec == "hamming":
        return fec.encode_packets(data_packets)
    return np.asarray(data_packets)


def silence(length: float) -> np.ndarray:
    return np.zeros(int(length * sample_rate))


# proto=None everywhere below means the original configuration from params.py
def make_chirp(proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    t = np.arange(proto.chirp_samples) / sample_rate
    rise = (proto.chirp_f2 - proto.chirp_f1) / chirp_length    # Hz per second
    return np.sin(2 * np.pi * (proto.chirp_f1 * t + rise * t**2 / 2))


def make_tone(freq: float, proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    t = np.arange(proto.tone_samples) / sample_rate
    return np.sin(2 * np.pi * freq * t)


def make_packet(bits: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    if proto is not None and len(bits) != proto.coded_bits:
        raise ValueError(f"a packet of this format carries {proto.coded_bits} bits, got {len(bits)}")
    proto = proto or legacy_protocol()
    parts = [make_chirp(proto), np.zeros(proto.after_chirp_samples)]
    for i in range(0, len(bits), 2):
        # 00 -> 0   01 -> 1
        # 10 -> 2   11 -> 3
        tone = 2 * bits[i] + bits[i + 1]
        parts.append(make_tone(proto.tone_freqs[tone], proto))
        parts.append(np.zeros(proto.guard_samples))
    return np.concatenate(parts)


def make_signal(all_bits: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    parts = [np.zeros(proto.between_packets_samples)]
    for bits in all_bits:
        parts.append(make_packet(bits, proto))
        parts.append(np.zeros(proto.between_packets_samples))
    return np.concatenate(parts)


def to_int16(x: np.ndarray) -> np.ndarray:
    x = 0.8 * x / np.max(np.abs(x))         # 80% of full scale, no clipping
    return (x * 32767).astype(np.int16)


def write_new_wav(name: str, samples: np.ndarray) -> bool:
    # write, but never replace an existing file that has different content; returns True if written
    data = to_int16(samples)
    if os.path.exists(name):
        tmp = name + ".tmp"
        wavfile.write(tmp, sample_rate, data)
        same = _sha256(tmp) == _sha256(name)
        os.remove(tmp)
        if not same:
            raise FileExistsError(f"{name} exists with different content; not overwriting it")
        return False
    wavfile.write(name, sample_rate, data)
    return True


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def legacy_main() -> None:
    # the original behavior, unchanged
    os.makedirs("lab_files", exist_ok=True)
    prefix = f"{chirp_f1 // 1000}-{chirp_f2 // 1000}"
    for message_name, message in messages.items():
        x = make_signal(make_bits(message))
        name = f"lab_files/{prefix}_{message_name}.wav"
        wavfile.write(name, sample_rate, to_int16(x))


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description="Make the sound files. Without flags: the original messages of params.py for one setup "
                    "(python transmitter.py C). All flags are optional.")
    add_protocol_arguments(parser)
    parser.add_argument("--inputs-file", metavar="PATH",
                        help="send the ID<TAB>MESSAGE records of this file instead of the messages in params.py")
    parser.add_argument("--experiment", action="store_true",
                        help="write the 24 experiment WAVs (setups A/B/C x guards 0/5/15/30 ms x fec none/hamming) "
                             "with their manifests")
    parser.add_argument("--experiment-dir", metavar="DIR", help="with --experiment: output folder (default experiment)")
    parser.add_argument("--run-id", help="with --experiment: run name (default run01)")
    args, rest = parser.parse_known_args(argv)
    unknown_flags = [a for a in rest if a.startswith("-")]
    if unknown_flags:
        parser.error(f"unknown option(s): {' '.join(unknown_flags)}")
    # the setup letter is found the same way as params.py does, but only among the positional arguments
    letters = [a for a in rest if a in setups]
    chosen_setup = letters[-1] if letters else "A"

    if args.experiment:
        if letters:
            parser.error("--experiment generates all setups A, B and C; do not give a setup letter")
        if args.guard_ms is not None or args.fec != "none":
            parser.error("--experiment sweeps the guard interval and error correction itself; "
                         "do not combine it with --guard-ms or --fec")
        import experiment
        inputs_file = args.inputs_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs.tsv")
        experiment.generate_experiment(inputs_file, args.experiment_dir or "experiment", args.run_id or "run01")
        return
    if args.experiment_dir or args.run_id:
        parser.error("--experiment-dir and --run-id are only used with --experiment")

    if args.guard_ms is None and args.fec == "none" and args.inputs_file is None:
        legacy_main()
        return

    from inputs import read_inputs_file
    records = read_inputs_file(args.inputs_file) if args.inputs_file else list(messages.items())
    proto = make_protocol(chosen_setup, args.guard_ms, args.fec)
    os.makedirs("lab_files", exist_ok=True)
    prefix = f"{proto.chirp_f1 // 1000}-{proto.chirp_f2 // 1000}"
    suffix = "" if proto.is_legacy else "_" + proto.label.split("_", 2)[2]     # e.g. _guard_015ms_fec_hamming
    print(f"setup {proto.setup}, guard {proto.guard_samples} samples ({proto.guard_ms_actual:g} ms), "
          f"fec {proto.fec}, {proto.n_tones} tones per packet")
    for message_name, message in records:
        x = make_signal(encode_bits(make_bits(message), proto), proto)
        name = f"lab_files/{prefix}_{message_name}{suffix}.wav"
        written = write_new_wav(name, x)
        print(f"{'wrote' if written else 'unchanged'} {name}, {len(x) / sample_rate:.2f} s")


if __name__ == "__main__":
    main()
