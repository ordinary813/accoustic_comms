from dataclasses import dataclass
import numpy as np
from scipy.signal import firwin, fftconvolve, find_peaks
from scipy.cluster.vq import kmeans2
# the original names stay importable from this module (e.g. transmitter.chirp_f1), even where unused here
from params import (  # noqa: F401
    sample_rate,
    chirp_f1, chirp_f2, tone_freqs,
    chirp_length, silence_after_chirp, tone_length, silence_after_tone,
    bits_per_packet, detection_threshold,
)
from transmitter import make_chirp
import fec
from protocol import Protocol, legacy_protocol

Packet = tuple[int, np.ndarray]     # (start sample, bits)

# Every function takes an optional `proto` (see protocol.py). Leaving it out gives the
# original configuration of params.py and the original results.


# duration of a packet
def packet_length(proto: Protocol | None = None) -> float:
    if proto is None:
        return chirp_length + silence_after_chirp + bits_per_packet // 2 * (tone_length + silence_after_tone)
    return proto.packet_samples / sample_rate


def bandpass(y: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    h = firwin(401, [proto.chirp_f1 - 500, proto.chirp_f2 + 500], fs=sample_rate, pass_zero=False)
    return fftconvolve(y, h, mode="same")


def chirp_match(y: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    # 0 = nothing like the chirp, 1 = exactly the chirp, at any volume
    c = make_chirp(proto)
    match = fftconvolve(y, c[::-1], mode="valid")
    energy = fftconvolve(y**2, np.ones(len(c)), mode="valid")
    energy = np.maximum(energy, 1e-6 * energy.max())
    return np.abs(match) / np.sqrt(energy * np.sum(c**2))


def find_packet_starts(y: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    n = proto.packet_samples
    last_tone_end = n - proto.guard_samples
    starts, _ = find_peaks(chirp_match(y, proto), height=detection_threshold, distance=n)
    return starts[starts + last_tone_end <= len(y)]


def get_slots(y: np.ndarray, start: int, proto: Protocol | None = None) -> np.ndarray:
    # one row per tone slot
    proto = proto or legacy_protocol()
    n = proto.tone_samples
    first = start + proto.first_tone_offset
    step = proto.slot_step
    return np.array([y[first + i * step:first + i * step + n] for i in range(proto.n_tones)])


def tone_energies(slots: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    # matched filter: correlate every slot with every tone
    proto = proto or legacy_protocol()
    t = np.arange(slots.shape[1]) / sample_rate
    tones = np.exp(-2j * np.pi * np.outer(proto.tone_freqs, t))
    return np.abs(slots @ tones.T)**2


def matched_filter_tones(slots: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    return np.argmax(tone_energies(slots, proto), axis=1)


def clustering_tones(slots: np.ndarray, proto: Protocol | None = None) -> np.ndarray:
    proto = proto or legacy_protocol()
    freqs = np.fft.rfftfreq(slots.shape[1], 1 / sample_rate)
    band = (freqs >= proto.chirp_f1) & (freqs <= proto.chirp_f2)
    spectrum = np.abs(np.fft.rfft(slots, axis=1)[:, band])**2
    points = spectrum / spectrum.sum(axis=1, keepdims=True)
    # K-means depends on its random start, so run it 10 times and keep the tightest groups
    runs = [kmeans2(points, len(proto.tone_freqs), minit="++", seed=s) for s in range(10)]
    centers, cluster = min(runs, key=lambda run: np.sum((points - run[0][run[1]])**2))
    # the cluster with the lowest peak frequency is tone 0, the next is tone 1, ...
    peaks = list(freqs[band][np.argmax(centers, axis=1)])
    tone_of_cluster = np.array([sorted(peaks).index(p) for p in peaks])
    return tone_of_cluster[cluster]


def tones_to_bits(tones: np.ndarray) -> np.ndarray:
    bits: list[int] = []
    for tone in tones:
        bits += [tone // 2, tone % 2]
    return np.array(bits)


def receive(y: np.ndarray, find_tones=matched_filter_tones, proto: Protocol | None = None) -> list[Packet]:
    # returns the hard-decision bits of every packet: 64 data bits, or 72 code bits with --fec hamming
    if proto is None:
        y = bandpass(y)
        starts = find_packet_starts(y)
        if len(starts) == 0:
            return []
        slots = np.concatenate([get_slots(y, start) for start in starts])
        tones = find_tones(slots).reshape(len(starts), -1)
        return [(start, tones_to_bits(t)) for start, t in zip(starts, tones)]
    y = bandpass(y, proto)
    starts = find_packet_starts(y, proto)
    if len(starts) == 0:
        return []
    slots = np.concatenate([get_slots(y, start, proto) for start in starts])
    tones = find_tones(slots, proto=proto).reshape(len(starts), -1)
    return [(start, tones_to_bits(t)) for start, t in zip(starts, tones)]


@dataclass(frozen=True)
class DecodedPacket:
    start: int                  # sample of the chirp, at 62.5 kHz
    coded_bits: np.ndarray      # hard decisions before error correction (64 or 72)
    data_bits: np.ndarray       # the 64 data bits after error correction
    status: str                 # clean / corrected / uncorrectable, or "n/a" without error correction


def decode_fec(bits: np.ndarray, proto: Protocol) -> tuple[np.ndarray, str]:
    # works only on the demodulator's decisions, never on what was sent
    if proto.fec == "hamming":
        result = fec.decode(bits)
        return result.data, result.status
    return np.asarray(bits), "n/a"


def receive_decoded(y: np.ndarray, find_tones=matched_filter_tones, proto: Protocol | None = None) -> list[DecodedPacket]:
    proto = proto or legacy_protocol()
    out = []
    for start, bits in receive(y, find_tones, proto):
        data, status = decode_fec(bits, proto)
        out.append(DecodedPacket(int(start), bits, data, status))
    return out
