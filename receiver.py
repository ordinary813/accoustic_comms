import numpy as np
from scipy.signal import firwin, fftconvolve, find_peaks
from scipy.cluster.vq import kmeans2
from params import (
    sample_rate,
    chirp_f1, chirp_f2, tone_freqs,
    chirp_length, silence_after_chirp, tone_length, silence_after_tone,
    bits_per_packet, detection_threshold,
)
from transmitter import make_chirp

Packet = tuple[int, np.ndarray]     # (start sample, bits)


# duration of a packet
def packet_length() -> float:
    return chirp_length + silence_after_chirp + bits_per_packet // 2 * (tone_length + silence_after_tone)


def bandpass(y: np.ndarray) -> np.ndarray:
    h = firwin(401, [chirp_f1 - 500, chirp_f2 + 500], fs=sample_rate, pass_zero=False)
    return fftconvolve(y, h, mode="same")


def chirp_match(y: np.ndarray) -> np.ndarray:
    # 0 = nothing like the chirp, 1 = exactly the chirp, at any volume
    c = make_chirp()
    match = fftconvolve(y, c[::-1], mode="valid")
    energy = fftconvolve(y**2, np.ones(len(c)), mode="valid")
    energy = np.maximum(energy, 1e-6 * energy.max())
    return np.abs(match) / np.sqrt(energy * np.sum(c**2))


def find_packet_starts(y: np.ndarray) -> np.ndarray:
    n = int(packet_length() * sample_rate)
    last_tone_end = n - int(silence_after_tone * sample_rate)
    starts, _ = find_peaks(chirp_match(y), height=detection_threshold, distance=n)
    return starts[starts + last_tone_end <= len(y)]


def get_slots(y: np.ndarray, start: int) -> np.ndarray:
    # one row per tone slot
    n = int(tone_length * sample_rate)
    first = start + int((chirp_length + silence_after_chirp) * sample_rate)
    step = n + int(silence_after_tone * sample_rate)
    return np.array([y[first + i * step:first + i * step + n] for i in range(bits_per_packet // 2)])


def tone_energies(slots: np.ndarray) -> np.ndarray:
    # matched filter: correlate every slot with every tone
    t = np.arange(slots.shape[1]) / sample_rate
    tones = np.exp(-2j * np.pi * np.outer(tone_freqs, t))
    return np.abs(slots @ tones.T)**2


def matched_filter_tones(slots: np.ndarray) -> np.ndarray:
    return np.argmax(tone_energies(slots), axis=1)


def clustering_tones(slots: np.ndarray) -> np.ndarray:
    freqs = np.fft.rfftfreq(slots.shape[1], 1 / sample_rate)
    band = (freqs >= chirp_f1) & (freqs <= chirp_f2)
    spectrum = np.abs(np.fft.rfft(slots, axis=1)[:, band])**2
    points = spectrum / spectrum.sum(axis=1, keepdims=True)
    # K-means depends on its random start, so run it 10 times and keep the tightest groups
    runs = [kmeans2(points, len(tone_freqs), minit="++", seed=s) for s in range(10)]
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


def receive(y: np.ndarray, find_tones=matched_filter_tones) -> list[Packet]:
    y = bandpass(y)
    starts = find_packet_starts(y)
    if len(starts) == 0:
        return []
    slots = np.concatenate([get_slots(y, start) for start in starts])
    tones = find_tones(slots).reshape(len(starts), -1)
    return [(start, tones_to_bits(t)) for start, t in zip(starts, tones)]
