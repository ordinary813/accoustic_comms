"""Packet format and timing, shared by the transmitter and the receiver.

A `Protocol` describes one transmitter/receiver configuration: the frequency
setup (A/B/C), the guard interval (silence after every payload tone) and the
error-correction code. Everything that depends on those, such as the number of
tones per packet and the packet length in samples, is derived here once, so
the transmitter and the receiver cannot disagree.

`legacy_protocol()` is the original configuration from `params.py`, computed
with the original expressions, so the default behavior does not change.

Rounding rule (defined only here): a guard interval given in milliseconds is
converted to samples with round-half-up, `floor(ms * sample_rate / 1000 + 0.5)`.
At 62 500 Hz: 0 ms -> 0, 5 ms -> 313 (5.008 ms), 15 ms -> 938 (15.008 ms),
20 ms -> 1250, 30 ms -> 1875. The fixed parts (chirp, silence after the chirp,
tone, silence between packets) keep the original `int(seconds * sample_rate)`.
"""
import math
from dataclasses import dataclass

import params
import fec as fec_codes

FEC_CHOICES = ("none", "hamming")
RESEARCH_GUARDS_MS = (0, 5, 15, 30)
LEGACY_GUARD_MS = params.silence_after_tone * 1000      # 20 ms
MAX_GUARD_MS = 1000.0


def validate_guard_ms(ms: float) -> float:
    try:
        ms = float(ms)
    except (TypeError, ValueError):
        raise ValueError(f"guard interval must be a number of milliseconds, got {ms!r}")
    if not math.isfinite(ms):
        raise ValueError(f"guard interval must be finite, got {ms}")
    if ms < 0:
        raise ValueError(f"guard interval cannot be negative, got {ms} ms")
    if ms > MAX_GUARD_MS:
        raise ValueError(f"guard interval of {ms} ms is not supported (maximum {MAX_GUARD_MS:g} ms)")
    return ms


def guard_ms_to_samples(ms: float, sample_rate: int = params.sample_rate) -> int:
    ms = validate_guard_ms(ms)
    return int(math.floor(ms * sample_rate / 1000 + 0.5))


def guard_label(ms: float) -> str:
    # 5 -> "005", 2.5 -> "002p5"
    ms = validate_guard_ms(ms)
    if ms == int(ms):
        return f"{int(ms):03d}"
    whole, frac = f"{ms:.3f}".rstrip("0").split(".")
    return f"{int(whole):03d}p{frac}"


@dataclass(frozen=True)
class Protocol:
    setup: str
    guard_samples: int
    fec: str = "none"
    guard_ms: float = LEGACY_GUARD_MS       # the requested value, used for labels

    def __post_init__(self):
        if self.setup not in params.setups:
            raise ValueError(f"unknown setup {self.setup!r}, choose from {sorted(params.setups)}")
        if self.fec not in FEC_CHOICES:
            raise ValueError(f"unknown error correction {self.fec!r}, choose from {FEC_CHOICES}")
        if not isinstance(self.guard_samples, int) or self.guard_samples < 0:
            raise ValueError(f"guard_samples must be a non-negative integer, got {self.guard_samples!r}")
        if self.fec == "hamming" and params.bits_per_packet != fec_codes.DATA_BITS:
            raise ValueError(f"Hamming(72,64) needs bits_per_packet = 64, params.py has {params.bits_per_packet}")
        if len(self.tone_freqs) != 4:
            raise ValueError("the 2-bits-per-tone mapping needs exactly 4 tone frequencies")

    # frequencies
    @property
    def chirp_f1(self) -> int:
        return params.setups[self.setup][0]

    @property
    def chirp_f2(self) -> int:
        return params.setups[self.setup][1]

    @property
    def tone_freqs(self) -> list[int]:
        return params.setups[self.setup][2]

    # bits
    @property
    def data_bits(self) -> int:
        return params.bits_per_packet

    @property
    def coded_bits(self) -> int:
        return fec_codes.CODE_LENGTH if self.fec == "hamming" else self.data_bits

    @property
    def n_tones(self) -> int:
        return self.coded_bits // 2

    # samples (fixed parts use the original int(seconds * sample_rate))
    @property
    def sample_rate(self) -> int:
        return params.sample_rate

    @property
    def chirp_samples(self) -> int:
        return int(params.chirp_length * params.sample_rate)

    @property
    def after_chirp_samples(self) -> int:
        return int(params.silence_after_chirp * params.sample_rate)

    @property
    def tone_samples(self) -> int:
        return int(params.tone_length * params.sample_rate)

    @property
    def between_packets_samples(self) -> int:
        return int(params.silence_between_packets * params.sample_rate)

    @property
    def first_tone_offset(self) -> int:
        return self.chirp_samples + self.after_chirp_samples

    @property
    def slot_step(self) -> int:
        return self.tone_samples + self.guard_samples

    @property
    def packet_samples(self) -> int:
        # chirp, silence, and n_tones x (tone + guard), the last guard included, as in the original
        return self.first_tone_offset + self.n_tones * self.slot_step

    @property
    def guard_ms_actual(self) -> float:
        return self.guard_samples * 1000 / params.sample_rate

    @property
    def is_legacy(self) -> bool:
        return self.fec == "none" and self.guard_samples == legacy_guard_samples()

    @property
    def label(self) -> str:
        return f"setup_{self.setup}_guard_{guard_label(self.guard_ms)}ms_fec_{self.fec}"

    def describe(self) -> dict:
        return {
            "setup": self.setup,
            "chirp_f1_hz": self.chirp_f1,
            "chirp_f2_hz": self.chirp_f2,
            "tone_freqs_hz": list(self.tone_freqs),
            "guard_ms_requested": self.guard_ms,
            "guard_samples": self.guard_samples,
            "guard_ms_actual": self.guard_ms_actual,
            "fec": self.fec,
            "sample_rate": self.sample_rate,
            "data_bits_per_packet": self.data_bits,
            "coded_bits_per_packet": self.coded_bits,
            "tones_per_packet": self.n_tones,
            "bits_per_tone": 2,
            "chirp_samples": self.chirp_samples,
            "after_chirp_samples": self.after_chirp_samples,
            "tone_samples": self.tone_samples,
            "packet_samples": self.packet_samples,
            "between_packets_samples": self.between_packets_samples,
        }


def legacy_guard_samples() -> int:
    return int(params.silence_after_tone * params.sample_rate)     # the original expression


def legacy_protocol(setup: str | None = None) -> Protocol:
    return Protocol(setup or params.setup, legacy_guard_samples(), "none", LEGACY_GUARD_MS)


def make_protocol(setup: str, guard_ms: float | None = None, fec: str = "none") -> Protocol:
    # guard_ms=None means the original guard; 0 is a real value (no guard)
    if guard_ms is None:
        return Protocol(setup, legacy_guard_samples(), fec, LEGACY_GUARD_MS)
    guard_ms = validate_guard_ms(guard_ms)
    return Protocol(setup, guard_ms_to_samples(guard_ms), fec, guard_ms)


def argparse_guard_ms(text: str) -> float:
    import argparse
    try:
        return validate_guard_ms(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def add_protocol_arguments(parser) -> None:
    parser.add_argument("--guard-ms", type=argparse_guard_ms, default=None, metavar="N",
                        help=f"silence after every payload tone, in ms (research values "
                             f"{', '.join(map(str, RESEARCH_GUARDS_MS))}; default {LEGACY_GUARD_MS:g}, the original)")
    parser.add_argument("--fec", choices=FEC_CHOICES, default="none",
                        help="error correction: none (original) or hamming = extended Hamming(72,64) SECDED")
