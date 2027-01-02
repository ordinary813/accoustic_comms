"""Extended Hamming(72,64) SECDED code for one 64-bit data packet.

Codeword layout, in the order the bits are sent (2 bits per tone, as usual):

    index  0 .. 63   the 64 data bits, unchanged and in their original order (systematic)
    index 64 .. 70   Hamming parity bits p1, p2, p4, p8, p16, p32, p64
    index 71         overall parity bit (even parity over all 72 bits)

This is a Hamming(127,120) code shortened to positions 1..71, plus an overall
parity bit. Each bit has a Hamming position:

    data bit i      -> DATA_POSITIONS[i], the i-th position in 1..71 that is not a power of 2
                       (3, 5, 6, 7, 9, 10, ..., 71)
    parity index 64+j -> 2**j

Parity bit p(2**j) is the XOR of the data bits whose position has bit j set.
The syndrome of a received word is the XOR of the positions of all set bits
among the first 71, so a single error at position q gives syndrome q.

Decoding, with s = syndrome and o = XOR of all 72 bits:

    s == 0, o == 0   clean
    o == 1, s == 0   the overall parity bit is wrong: corrected
    o == 1, s in 1..71  one error at position s: corrected (it may be a parity bit)
    o == 1, s > 71   impossible for one error (shortened code): uncorrectable
    o == 0, s != 0   two errors: uncorrectable

Limits: it corrects any ONE wrong bit and detects any TWO wrong bits. Three or
more wrong bits can be miscorrected and reported as "corrected" or even "clean".
A wrong 4-FSK tone changes one or two bits, so one wrong tone is not always
correctable, and a missed packet cannot be recovered at all.
"""
from dataclasses import dataclass

import numpy as np

DATA_BITS = 64
PARITY_BITS = 7
CODE_LENGTH = DATA_BITS + PARITY_BITS + 1     # 72

CLEAN = "clean"
CORRECTED = "corrected"
UNCORRECTABLE = "uncorrectable"

DATA_POSITIONS = [p for p in range(1, DATA_BITS + PARITY_BITS + 1) if p & (p - 1)]
PARITY_POSITIONS = [1 << j for j in range(PARITY_BITS)]
POSITIONS = np.array(DATA_POSITIONS + PARITY_POSITIONS)       # Hamming position of codeword indices 0..70
assert len(DATA_POSITIONS) == DATA_BITS and POSITIONS.max() == 71
INDEX_OF_POSITION = {int(p): i for i, p in enumerate(POSITIONS)}
# H[j, k] = bit j of the position of codeword index k
H = (POSITIONS[None, :] >> np.arange(PARITY_BITS)[:, None]) & 1


@dataclass(frozen=True)
class DecodeResult:
    data: np.ndarray            # 64 data bits (left as received when uncorrectable)
    status: str                 # clean, corrected or uncorrectable
    syndrome: int
    corrected_index: int | None  # codeword index that was flipped, if any


def _as_bits(bits, n: int) -> np.ndarray:
    bits = np.asarray(bits).astype(np.int64)
    if bits.shape != (n,):
        raise ValueError(f"expected {n} bits, got shape {bits.shape}")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("bits must be 0 or 1")
    return bits


def encode(data) -> np.ndarray:
    d = _as_bits(data, DATA_BITS)
    parity = (H[:, :DATA_BITS] @ d) % 2
    overall = (d.sum() + parity.sum()) % 2
    return np.concatenate([d, parity, [overall]]).astype(np.int64)


def syndrome(word) -> int:
    w = _as_bits(word, CODE_LENGTH)
    s = (H @ w[:CODE_LENGTH - 1]) % 2
    return int(np.sum(s << np.arange(PARITY_BITS)))


def decode(word) -> DecodeResult:
    w = _as_bits(word, CODE_LENGTH).copy()
    s = syndrome(w)
    overall = int(w.sum() % 2)
    if s == 0 and overall == 0:
        return DecodeResult(w[:DATA_BITS], CLEAN, 0, None)
    if overall == 1:
        if s == 0:
            index = CODE_LENGTH - 1
        elif s in INDEX_OF_POSITION:
            index = INDEX_OF_POSITION[s]
        else:   # position 72..127 does not exist in the shortened code: at least 3 errors
            return DecodeResult(w[:DATA_BITS], UNCORRECTABLE, s, None)
        w[index] ^= 1
        return DecodeResult(w[:DATA_BITS], CORRECTED, s, index)
    return DecodeResult(w[:DATA_BITS], UNCORRECTABLE, s, None)     # even number of errors


def encode_packets(packets) -> np.ndarray:
    packets = np.asarray(packets)
    if packets.size == 0:
        return np.zeros((0, CODE_LENGTH), dtype=np.int64)
    return np.array([encode(p) for p in packets])


def decode_packets(words) -> list[DecodeResult]:
    return [decode(w) for w in np.asarray(words)]
