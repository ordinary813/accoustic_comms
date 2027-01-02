"""Guard interval timing and transmitter/receiver agreement."""
import argparse
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import params  # noqa: E402
from protocol import (guard_ms_to_samples, make_protocol, legacy_protocol, add_protocol_arguments,  # noqa: E402
                      Protocol, guard_label)
from transmitter import make_packet, make_signal, make_bits, encode_bits  # noqa: E402
from receiver import receive_decoded, matched_filter_tones, clustering_tones, packet_length  # noqa: E402


class GuardSamples(unittest.TestCase):
    def test_sample_counts(self):
        # round half up at 62 500 Hz
        self.assertEqual({g: guard_ms_to_samples(g) for g in (0, 5, 15, 20, 30)},
                         {0: 0, 5: 313, 15: 938, 20: 1250, 30: 1875})

    def test_legacy_default(self):
        p = legacy_protocol("A")
        self.assertEqual(p.guard_samples, int(params.silence_after_tone * params.sample_rate))
        self.assertEqual(p.guard_samples, 1250)
        self.assertEqual(p.packet_samples, int(packet_length() * params.sample_rate))   # original formula
        self.assertEqual(p.packet_samples, 66250)
        self.assertTrue(p.is_legacy)
        self.assertEqual(make_protocol("A", None), make_protocol("A", 20.0))

    def test_zero_guard_is_zero_not_default(self):
        parser = argparse.ArgumentParser()
        add_protocol_arguments(parser)
        self.assertEqual(parser.parse_args(["--guard-ms", "0"]).guard_ms, 0.0)
        self.assertIsNone(parser.parse_args([]).guard_ms)
        p = make_protocol("A", 0)
        self.assertEqual(p.guard_samples, 0)
        self.assertFalse(p.is_legacy)
        self.assertEqual(p.packet_samples, 6250 + 32 * 625)

    def test_invalid_values_rejected(self):
        parser = argparse.ArgumentParser()
        add_protocol_arguments(parser)
        for bad in (["--guard-ms", "-5"], ["--guard-ms", "nan"], ["--guard-ms", "inf"], ["--guard-ms", "abc"],
                    ["--guard-ms", "5000"], ["--fec", "rs"]):
            with self.assertRaises(SystemExit, msg=bad):
                parser.parse_args(bad)
        with self.assertRaises(ValueError):
            make_protocol("D", 5)
        with self.assertRaises(ValueError):
            Protocol("A", -1)

    def test_labels(self):
        self.assertEqual(make_protocol("A", 5, "hamming").label, "setup_A_guard_005ms_fec_hamming")
        self.assertEqual(guard_label(0), "000")
        self.assertEqual(guard_label(2.5), "002p5")

    def test_transmitter_and_receiver_agree(self):
        for g in (0, 5, 15, 20, 30):
            for code, tones in (("none", 32), ("hamming", 36)):
                p = make_protocol("B", g, code)
                self.assertEqual(p.n_tones, tones)
                coded = encode_bits(make_bits("HELLO WORLD"), p)
                self.assertEqual(coded.shape, (2, 2 * tones))
                pkt = make_packet(coded[0], p)
                self.assertEqual(len(pkt), p.packet_samples)
                self.assertEqual(len(pkt), 6250 + tones * (625 + guard_ms_to_samples(g)))
                x = make_signal(coded, p)
                self.assertEqual(len(x), 2 * p.packet_samples + 3 * p.between_packets_samples)
                for method in (matched_filter_tones, clustering_tones):
                    got = receive_decoded(x, method, p)
                    self.assertEqual([q.start for q in got], [p.between_packets_samples,
                                                              2 * p.between_packets_samples + p.packet_samples])
                    np.testing.assert_array_equal(np.array([q.data_bits for q in got]), make_bits("HELLO WORLD"))

    def test_packet_length_mismatch_rejected(self):
        p = make_protocol("A", 5, "hamming")
        with self.assertRaises(ValueError):
            make_packet(make_bits("HELLO WO")[0], p)      # 64 bits where 72 are expected


if __name__ == "__main__":
    unittest.main()
