import os
import numpy as np
from scipy.io import wavfile
from params import (
    sample_rate,
    setup, chirp_f1, chirp_f2, tone_freqs,
    chirp_length, silence_after_chirp, tone_length, silence_after_tone, silence_between_packets,
    bits_per_packet, messages,
)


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


def silence(length: float) -> np.ndarray:
    return np.zeros(int(length * sample_rate))


def make_chirp() -> np.ndarray:
    t = np.arange(int(chirp_length * sample_rate)) / sample_rate
    rise = (chirp_f2 - chirp_f1) / chirp_length    # Hz per second
    return np.sin(2 * np.pi * (chirp_f1 * t + rise * t**2 / 2))


def make_tone(freq: float) -> np.ndarray:
    t = np.arange(int(tone_length * sample_rate)) / sample_rate
    return np.sin(2 * np.pi * freq * t)


def make_packet(bits: np.ndarray) -> np.ndarray:
    parts = [make_chirp(), silence(silence_after_chirp)]
    for i in range(0, len(bits), 2):
        # 00 -> 0   01 -> 1
        # 10 -> 2   11 -> 3
        tone = 2 * bits[i] + bits[i + 1]
        parts.append(make_tone(tone_freqs[tone]))
        parts.append(silence(silence_after_tone))
    return np.concatenate(parts)


def make_signal(all_bits: np.ndarray) -> np.ndarray:
    parts = [silence(silence_between_packets)]
    for bits in all_bits:
        parts.append(make_packet(bits))
        parts.append(silence(silence_between_packets))
    return np.concatenate(parts)


if __name__ == "__main__":
    os.makedirs("lab_files", exist_ok=True)
    prefix = f"{chirp_f1 // 1000}-{chirp_f2 // 1000}"
    for message_name, message in messages.items():
        x = make_signal(make_bits(message))
        x = 0.8 * x / np.max(np.abs(x))         # 80% of full scale, no clipping
        name = f"lab_files/{prefix}_{message_name}.wav"
        wavfile.write(name, sample_rate, (x * 32767).astype(np.int16))
