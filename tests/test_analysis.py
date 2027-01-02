"""analyze_experiment.py on the SYNTHETIC fixture in tests/helpers/synthetic_results.py (known answers)."""
import os
import shutil
import sys
import tempfile
import unittest

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests", "helpers"))
import analyze_experiment  # noqa: E402
from synthetic_results import write_fixture, config, pkt  # noqa: E402


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def row(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    sel = df[m]
    assert len(sel) == 1, (kw, len(sel))
    return sel.iloc[0]


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.results = os.path.join(cls.tmp, "results")
        write_fixture(cls.results)
        cls.out = os.path.join(cls.tmp, "analysis")
        analyze_experiment.main(["--results-dir", cls.results, "--output-dir", cls.out])
        cls.cfg = pd.read_csv(os.path.join(cls.out, "configuration_summary.csv"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_outputs_exist(self):
        for name in ("configuration_summary.csv", "fec_comparison.csv", "guard_time_comparison.csv",
                     "frequency_setup_comparison.csv", "receiver_comparison.csv", "per_input_results.csv",
                     "analysis_summary.md", "missing_conditions.csv", "fig_payload_ber_vs_guard.png",
                     "fig_pre_fec_ber_vs_guard.png", "fig_speed_vs_reliability.png", "fig_duration_vs_guard.png",
                     "fig_heatmap_packet_failure_rate.png", "fig_setup_comparison.png", "fig_receiver_difference.png",
                     "fig_hamming_status_counts.png", "fig_fec_effect.png"):
            self.assertTrue(os.path.exists(os.path.join(self.out, name)), name)

    def test_ber_is_pooled_not_averaged(self):
        r = row(self.cfg, setup="A", guard_ms=0, fec="none", receiver="matched_filter")
        self.assertEqual((r.useful_bit_errors, r.useful_bits_compared), (2, 128))
        self.assertAlmostEqual(r.post_fec_payload_ber, 2 / 128)
        self.assertAlmostEqual(r.packet_failure_rate, 1 / 3)
        self.assertAlmostEqual(r.message_success_rate, 1 / 2)
        self.assertEqual(r.extra_packets, 1)

    def test_missing_and_uncorrectable_lower_success(self):
        r = row(self.cfg, setup="A", guard_ms=0, fec="hamming", receiver="matched_filter")
        self.assertEqual((r.packets_expected, r.packets_detected, r.packets_missed), (3, 2, 1))
        self.assertEqual((r.packets_corrected, r.packets_uncorrectable, r.packets_clean), (1, 1, 0))
        self.assertEqual((r.packets_successful, r.packets_failed), (1, 2))
        self.assertAlmostEqual(r.post_fec_payload_ber, 3 / 88)
        self.assertAlmostEqual(r.payload_coverage, 88 / 128)
        self.assertEqual(r.message_success_rate, 0)
        self.assertAlmostEqual(r.goodput_packets_bps, 64 / 3.3)

    def test_zero_errors_not_claimed_as_zero_ber(self):
        r = row(self.cfg, setup="A", guard_ms=30, fec="none", receiver="matched_filter")
        self.assertEqual(r.useful_bit_errors, 0)
        self.assertEqual(r.post_fec_payload_ber, 0)
        self.assertAlmostEqual(r.payload_ber_zero_upper95_approx, 3 / 128)

    def test_uncoded_has_no_fec_statuses(self):
        r = row(self.cfg, setup="A", guard_ms=0, fec="none", receiver="matched_filter")
        self.assertTrue(pd.isna(r.packets_corrected) and pd.isna(r.packets_uncorrectable))

    def test_missing_configuration_reported(self):
        miss = pd.read_csv(os.path.join(self.out, "missing_conditions.csv"))
        r = row(miss, setup="A", guard_ms=30, fec="hamming", receiver="matched_filter")
        self.assertEqual(r.status, "missing configuration")
        self.assertEqual(len(miss[(miss.setup == "B")]), 16)
        self.assertFalse(((self.cfg.setup == "A") & (self.cfg.guard_ms == 30) & (self.cfg.fec == "hamming")).any())

    def test_fec_comparison(self):
        f = pd.read_csv(os.path.join(self.out, "fec_comparison.csv"), keep_default_na=False, na_values=[""])
        r = row(f, setup="A", guard_ms=0, receiver="matched_filter", input_id="ALL")
        self.assertAlmostEqual(r.packet_failure_rate_diff_pp, (2 / 3 - 1 / 3) * 100)
        self.assertEqual(r.hamming_packet_failure_verdict, "worse")
        r30 = row(f, setup="A", guard_ms=30, receiver="matched_filter", input_id="ALL")
        self.assertFalse(r30.paired)
        self.assertEqual(r30.hamming_packet_failure_verdict, "n/a")
        short = row(f, setup="A", guard_ms=0, receiver="matched_filter", input_id="SHORT")
        self.assertAlmostEqual(short.post_fec_payload_ber_diff_pp, (3 / 24 - 0) * 100)
        self.assertTrue(pd.isna(short.post_fec_payload_ber_rel_change))      # relative change undefined from 0

    def test_per_input_unequal_lengths(self):
        p = pd.read_csv(os.path.join(self.out, "per_input_results.csv"))
        long_ = row(p, setup="A", guard_ms=0, fec="none", receiver="matched_filter", input_id="LONG")
        self.assertEqual((long_.useful_bits_total, long_.useful_bit_errors), (104, 2))
        short = row(p, setup="A", guard_ms=0, fec="none", receiver="matched_filter", input_id="SHORT")
        self.assertEqual(short.useful_bits_total, 24)

    def test_receiver_pairs_use_same_recording(self):
        rc = pd.read_csv(os.path.join(self.out, "receiver_comparison.csv"), keep_default_na=False, na_values=[""])
        r = row(rc, recording_id="rA0n", input_id="ALL")
        self.assertTrue(r.paired)
        self.assertAlmostEqual(r.packet_failure_rate_diff_pp, (2 / 3 - 1 / 3) * 100)
        self.assertEqual((r.packets_only_matched_filter_ok, r.packets_only_kmeans_ok, r.packets_both_ok,
                          r.packets_both_failed), (1, 0, 1, 1))

    def test_guard_time_comparison(self):
        g = pd.read_csv(os.path.join(self.out, "guard_time_comparison.csv"))
        r = row(g, setup="A", guard_ms=0, fec="hamming", receiver="matched_filter")
        self.assertAlmostEqual(r.baseline_airtime_s, 3.0)
        self.assertAlmostEqual(r.time_saved_s, 3.0 - 3.3)          # synthetic: Hamming at 0 ms is "slower" here
        self.assertFalse(r.meets_target)

    def test_summary_mentions_synthetic(self):
        text = read_text(os.path.join(self.out, "analysis_summary.md"))
        self.assertIn("synthetic_fixture", text)
        self.assertIn("NOT physical pool measurements", text)
        self.assertIn("Only one recording per configuration", text)


class AnalysisChecks(unittest.TestCase):
    def test_duplicates_reported_and_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = os.path.join(tmp, "r")
            write_fixture(res, subdir="a")
            write_fixture(res, subdir="b")
            out = os.path.join(tmp, "o")
            analyze_experiment.main(["--results-dir", res, "--output-dir", out])
            cfg = pd.read_csv(os.path.join(out, "configuration_summary.csv"))
            r = row(cfg, setup="A", guard_ms=0, fec="none", receiver="matched_filter")
            self.assertEqual(r.useful_bits_compared, 128)             # not doubled
            self.assertIn("duplicate", read_text(os.path.join(out, "data_issues.txt")))

    def test_mixed_data_sources_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = os.path.join(tmp, "r")
            write_fixture(res)
            write_fixture(res, [config("B", 5, "none", "matched_filter", "pool1",
                                       {"LONG": [pkt(64), pkt(40)], "SHORT": [pkt(24)]}, source="pool_recording")], "p")
            with self.assertRaises(SystemExit):
                analyze_experiment.main(["--results-dir", res, "--output-dir", os.path.join(tmp, "o")])
            analyze_experiment.main(["--results-dir", res, "--output-dir", os.path.join(tmp, "o"),
                                     "--data-source", "pool_recording"])
            cfg = pd.read_csv(os.path.join(tmp, "o", "configuration_summary.csv"))
            self.assertEqual(set(cfg.data_source), {"pool_recording"})

    def test_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = os.path.join(tmp, "r")
            write_fixture(res)
            out = os.path.join(tmp, "o")
            analyze_experiment.main(["--results-dir", res, "--output-dir", out, "--receiver", "kmeans",
                                     "--input-id", "SHORT"])
            cfg = pd.read_csv(os.path.join(out, "configuration_summary.csv"))
            self.assertEqual(set(cfg.receiver), {"kmeans"})
            self.assertEqual(set(cfg.useful_bits_total), {24})

    def test_invalid_denominator_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = os.path.join(tmp, "r")
            d = write_fixture(res)
            path = os.path.join(d, "rA30n_messages.csv")
            m = pd.read_csv(path)
            m.loc[0, "useful_bits_total"] = 0
            m.to_csv(path, index=False)
            out = os.path.join(tmp, "o")
            analyze_experiment.main(["--results-dir", res, "--output-dir", out])
            self.assertIn("invalid/missing denominators", read_text(os.path.join(out, "data_issues.txt")))


if __name__ == "__main__":
    unittest.main()
