import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fec  # noqa: E402


def edge_payloads():
    yield np.zeros(64, int)
    yield np.ones(64, int)
    yield np.arange(64) % 2
    yield 1 - np.arange(64) % 2
    for i in (0, 1, 31, 62, 63):
        e = np.zeros(64, int)
        e[i] = 1
        yield e


class Hamming7264(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.word = fec.encode(self.rng.integers(0, 2, 64))

    def test_layout_and_lengths(self):
        self.assertEqual(fec.CODE_LENGTH, 72)
        self.assertEqual(len(fec.DATA_POSITIONS), 64)
        self.assertEqual(fec.DATA_POSITIONS[:5], [3, 5, 6, 7, 9])
        self.assertEqual(fec.DATA_POSITIONS[-1], 71)
        self.assertEqual(sorted(fec.POSITIONS.tolist()), list(range(1, 72)))
        d = self.rng.integers(0, 2, 64)
        w = fec.encode(d)
        self.assertEqual(w.shape, (72,))
        np.testing.assert_array_equal(w[:64], d)                  # systematic
        self.assertEqual(int(w.sum()) % 2, 0)                     # overall even parity
        self.assertEqual(fec.syndrome(w), 0)
        # each Hamming parity bit covers the data bits whose position has that bit set
        for j in range(7):
            covered = [i for i, p in enumerate(fec.DATA_POSITIONS) if p >> j & 1]
            self.assertEqual(w[64 + j], int(d[covered].sum()) % 2)

    def test_round_trip_random_and_edge_cases(self):
        payloads = list(edge_payloads()) + [self.rng.integers(0, 2, 64) for _ in range(500)]
        for d in payloads:
            r = fec.decode(fec.encode(d))
            self.assertEqual(r.status, fec.CLEAN)
            np.testing.assert_array_equal(r.data, d)

    def test_every_single_bit_error_is_corrected(self):
        for d in [self.word[:64]] + list(edge_payloads()):
            w = fec.encode(d)
            for i in range(72):
                bad = w.copy()
                bad[i] ^= 1
                r = fec.decode(bad)
                self.assertEqual(r.status, fec.CORRECTED, f"bit {i}")
                self.assertEqual(r.corrected_index, i)
                np.testing.assert_array_equal(r.data, d)

    def test_every_double_bit_error_is_detected(self):
        n = 0
        for i, j in itertools.combinations(range(72), 2):
            bad = self.word.copy()
            bad[i] ^= 1
            bad[j] ^= 1
            self.assertEqual(fec.decode(bad).status, fec.UNCORRECTABLE, f"bits {i},{j}")
            n += 1
        self.assertEqual(n, 72 * 71 // 2)

    def test_uncorrectable_keeps_received_data(self):
        bad = self.word.copy()
        bad[[3, 40]] ^= 1
        r = fec.decode(bad)
        np.testing.assert_array_equal(r.data, bad[:64])

    def test_triple_errors_are_not_claimed_correctable(self):
        # 3 errors: either flagged, or (mis)corrected to a wrong word; never silently equal to the original
        statuses = set()
        for _ in range(300):
            bad = self.word.copy()
            bad[self.rng.choice(72, 3, replace=False)] ^= 1
            r = fec.decode(bad)
            statuses.add(r.status)
            if r.status != fec.UNCORRECTABLE:
                self.assertFalse(np.array_equal(r.data, self.word[:64]) and r.status == fec.CLEAN)
        self.assertIn(fec.UNCORRECTABLE, statuses)   # syndromes 72..127 are detected

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            fec.encode(np.zeros(63, int))
        with self.assertRaises(ValueError):
            fec.decode(np.zeros(64, int))
        with self.assertRaises(ValueError):
            fec.encode(np.full(64, 2))

    def test_packet_helpers(self):
        data = self.rng.integers(0, 2, (5, 64))
        words = fec.encode_packets(data)
        self.assertEqual(words.shape, (5, 72))
        results = fec.decode_packets(words)
        self.assertTrue(all(r.status == fec.CLEAN for r in results))


if __name__ == "__main__":
    unittest.main()
