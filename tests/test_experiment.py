"""Batch generation, clean digital loopback, corrupted codewords, and scoring.

No physical recording is used here. "Recordings" in these tests are either the transmit files
themselves (digital loopback) or transmit audio degraded on the computer (simulated_channel).
Set ACOMMS_FAST=1 to skip the slow full 24-configuration loopback.
"""
import csv
import glob
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import fec  # noqa: E402
import experiment  # noqa: E402
from experiment import (generate_experiment, build_experiment_signal, experiment_protocols, score_decoded,  # noqa: E402
                        score_recording, align_starts, load_recording, RECEIVERS)
from inputs import read_inputs_file  # noqa: E402
from protocol import make_protocol  # noqa: E402
from receiver import receive_decoded, DecodedPacket, matched_filter_tones  # noqa: E402
from transmitter import make_bits, encode_bits, make_packet, make_signal, to_int16  # noqa: E402
from params import sample_rate  # noqa: E402

INPUTS = os.path.join(REPO, "inputs.tsv")
RECORDS = read_inputs_file(INPUTS)
EXPECTED_PACKETS = sum((len(m) + 7) // 8 for _, m in RECORDS)     # 136


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.exp = os.path.join(cls.tmp.name, "experiment")
        generate_experiment(INPUTS, cls.exp, "runT")
        cls.tx = os.path.join(cls.exp, "runT", "tx")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_24_distinct_pairs(self):
        wavs = sorted(glob.glob(os.path.join(self.tx, "*_tx.wav")))
        mans = sorted(glob.glob(os.path.join(self.tx, "*_manifest.json")))
        self.assertEqual(len(wavs), 24)
        self.assertEqual(len(mans), 24)
        labels = {os.path.basename(w)[:-7] for w in wavs}
        self.assertEqual(labels, {os.path.basename(m)[:-14] for m in mans})
        self.assertEqual(labels, {p.label for p in experiment_protocols()})
        self.assertIn("setup_A_guard_005ms_fec_hamming", labels)
        self.assertEqual(len({experiment.sha256_file(w) for w in wavs}), 24)

    def test_manifest_contents(self):
        for m in glob.glob(os.path.join(self.tx, "*_manifest.json")):
            man = json.load(open(m))
            cfg = man["config"]
            self.assertEqual(man["input_ids"], [r[0] for r in RECORDS])
            self.assertEqual(man["n_packets"], EXPECTED_PACKETS)
            self.assertEqual([x["n_packets"] for x in man["messages"]], [(len(t) + 7) // 8 for _, t in RECORDS])
            coded_len = 72 if cfg["fec"] == "hamming" else 64
            self.assertEqual(cfg["coded_bits_per_packet"], coded_len)
            self.assertEqual(cfg["tones_per_packet"], coded_len // 2)
            for p in man["packets"]:
                self.assertEqual(len(p["coded_bits"]), coded_len)
                self.assertEqual(len(p["data_bits"]), 64)
                self.assertEqual(p["end_sample"] - p["start_sample"], cfg["packet_samples"])
            self.assertEqual(sum(p["useful_bits"] for p in man["packets"]), 8 * sum(len(t) for _, t in RECORDS))
            rate, x = wavfile.read(os.path.join(self.tx, man["tx_wav"]))
            self.assertEqual(rate, sample_rate)
            self.assertEqual(len(x), man["total_samples"])
            self.assertAlmostEqual(man["duration_s"], len(x) / rate)
            self.assertEqual(experiment.sha256_file(os.path.join(self.tx, man["tx_wav"])), man["tx_wav_sha256"])

    def test_no_overwrite(self):
        before = {f: experiment.sha256_file(f) for f in glob.glob(os.path.join(self.tx, "*"))}
        with self.assertRaises(SystemExit):
            generate_experiment(INPUTS, self.exp, "runT")
        self.assertEqual(before, {f: experiment.sha256_file(f) for f in glob.glob(os.path.join(self.tx, "*"))})

    def test_reproducible_ground_truth(self):
        for proto in experiment_protocols()[::5]:
            x, man = build_experiment_signal(RECORDS, proto)
            saved = json.load(open(os.path.join(self.tx, proto.label + "_manifest.json")))
            self.assertEqual(man["packets"], saved["packets"])
            _, wav = wavfile.read(os.path.join(self.tx, proto.label + "_tx.wav"))
            np.testing.assert_array_equal(to_int16(x), wav)

    def test_packet_starts_in_wav(self):
        # the samples at a packet's start are that packet's chirp
        proto = make_protocol("C", 0, "hamming")
        x, man = build_experiment_signal(RECORDS, proto)
        for p in man["packets"][:5]:
            bits = np.array([int(c) for c in p["coded_bits"]])
            np.testing.assert_array_equal(x[p["start_sample"]:p["end_sample"]], make_packet(bits, proto))

    @unittest.skipIf(os.environ.get("ACOMMS_FAST"), "ACOMMS_FAST set")
    def test_full_loopback_all_configurations(self):
        # 24 configurations x 10 inputs x 2 receivers: exact text, packet counts, no errors
        for m in sorted(glob.glob(os.path.join(self.tx, "*_manifest.json"))):
            man = json.load(open(m))
            proto = experiment.protocol_from_manifest(man)
            y = load_recording(os.path.join(self.tx, man["tx_wav"]))
            for name, method in RECEIVERS.items():
                decoded = receive_decoded(y, method, proto)
                self.assertEqual(len(decoded), EXPECTED_PACKETS, f"{proto.label} {name}")
                self.assertTrue(all(len(d.coded_bits) == proto.coded_bits for d in decoded))
                _, msgs, summary = score_decoded(man, decoded, name, {"data_source": "digital_loopback"},
                                                 int(0.1 * sample_rate))
                self.assertEqual(summary["packets_successful"], EXPECTED_PACKETS, f"{proto.label} {name}")
                for row, (rid, text) in zip(msgs, RECORDS):
                    self.assertEqual(row["input_id"], rid)
                    self.assertTrue(row["message_success"])
                    self.assertEqual(row["decoded_text"], experiment.escape_text(text))


class CorruptedCodewords(unittest.TestCase):
    def transmit(self, coded, proto):
        return make_signal(np.array([coded]), proto)

    def test_single_and_double_errors_through_the_receiver(self):
        proto = make_protocol("A", 5, "hamming")
        data = make_bits("HELLO WO")[0]
        word = fec.encode(data)
        # both receivers, one flipped code bit (in a parity bit and in a data bit), and two flipped bits
        for flips, expected in (([], fec.CLEAN), ([66], fec.CORRECTED), ([9], fec.CORRECTED), ([71], fec.CORRECTED),
                                ([2, 40], fec.UNCORRECTABLE)):
            bad = word.copy()
            bad[flips] ^= 1
            x = self.transmit(bad, proto)
            for method in (matched_filter_tones,):     # K-means needs all 4 tones across more packets
                (pkt,) = receive_decoded(x, method, proto)
                np.testing.assert_array_equal(pkt.coded_bits, bad)       # the channel itself is clean
                self.assertEqual(pkt.status, expected, flips)
                if expected != fec.UNCORRECTABLE:
                    np.testing.assert_array_equal(pkt.data_bits, data)

    def test_uncorrectable_is_never_success(self):
        proto = make_protocol("A", 5, "hamming")
        text = "HELLO WORLD OF THE SEAS!"          # 3 packets
        _, man = build_experiment_signal([("X", text)], proto)
        starts = [p["start_sample"] for p in man["packets"]]
        data = make_bits(text)
        codes = encode_bits(data, proto)
        # packet 0: flagged uncorrectable although its data bits happen to be right (2 parity errors)
        # packet 1: missed; packet 2: clean
        decoded = [DecodedPacket(starts[0], codes[0], data[0], fec.UNCORRECTABLE),
                   DecodedPacket(starts[2], codes[2], data[2], fec.CLEAN)]
        packets, msgs, s = score_decoded(man, decoded, "matched_filter", {}, 6250)
        self.assertEqual(s["packets_successful"], 1)
        self.assertEqual(s["packets_uncorrectable"], 1)
        self.assertEqual(s["packets_clean"], 1)
        self.assertEqual(s["packets_missed"], 1)
        self.assertEqual(s["packets_failed"], 2)
        self.assertFalse(msgs[0]["message_success"])
        self.assertEqual(s["useful_bits_compared"], 128)
        self.assertEqual(s["useful_bits_total"], 192)
        self.assertEqual(s["useful_bits_compared_accepted"], 64)
        self.assertEqual(s["useful_bits_delivered_packets"], 64)
        self.assertEqual(s["goodput_message_bps"], 0)
        self.assertEqual(msgs[0]["decoded_text"], "HELLO WO" + "\\?" * 8 + "HE SEAS!")


class Scoring(unittest.TestCase):
    def test_align_offset_drift_missing_extra(self):
        expected = np.arange(20) * 60000 + 31250
        detected = list(1.0002 * expected + 77777)
        del detected[5]                       # missed
        detected.insert(3, 200000.0)          # extra, between two packets
        mapping, info = align_starts(detected, expected, 6250)
        self.assertEqual(len(mapping), 19)
        self.assertNotIn(5, mapping)
        self.assertNotIn(3, mapping.values())  # the extra one
        self.assertEqual(mapping[0], 0)
        self.assertEqual(mapping[6], 6)
        self.assertAlmostEqual(info["align_slope"], 1.0002, places=6)

    def test_align_nothing_detected(self):
        mapping, info = align_starts([], [1, 2, 3], 100)
        self.assertEqual(mapping, {})
        self.assertEqual(info["align_matched"], 0)

    def simulated_recording(self, path, proto, records):
        """Degrade the transmit audio on the computer: delay, missing chirp, extra packet, noise, 128 kHz."""
        x, man = build_experiment_signal(records, proto)
        p1 = man["packets"][1]
        x = x.copy()
        x[p1["start_sample"]:p1["start_sample"] + proto.chirp_samples] = 0      # its chirp is lost -> missed
        gap_start = man["messages"][0]["end_sample"]
        extra = make_packet(encode_bits(make_bits("EXTRAPKT"), proto)[0], proto)
        x[gap_start + 30000:gap_start + 30000 + len(extra)] += extra            # a packet nobody scheduled
        x = np.concatenate([np.zeros(48611), x])
        x = x + np.random.default_rng(1).normal(0, 0.02, len(x))
        y = resample_poly(x, 128000, 62500)
        wavfile.write(path, 128000, (0.5 * y / np.max(np.abs(y)) * 32767).astype(np.int16))
        return man

    def test_missed_extra_and_same_audio_for_both_receivers(self):
        proto = make_protocol("B", 0, "none")
        records = [("FIRST", "HELLO WORLD OF THE SEA"), ("SECOND", "OK"), ("THIRD", "0123456789")]
        with tempfile.TemporaryDirectory() as tmp:
            rec = os.path.join(tmp, proto.label + "_rx.wav")
            man = self.simulated_recording(rec, proto, records)
            man |= {"run_id": "sim", "tx_wav_sha256": "not-this-file"}
            mpath = os.path.join(tmp, "manifest.json")
            json.dump(man, open(mpath, "w"))
            summaries = score_recording(rec, mpath, os.path.join(tmp, "res"), "simulated_channel")
            self.assertEqual({s["receiver"] for s in summaries}, set(RECEIVERS))
            self.assertEqual(len({s["recording_sha256"] for s in summaries}), 1)   # same audio for both
            for s in summaries:
                self.assertEqual(s["data_source"], "simulated_channel")
                self.assertEqual(s["packets_expected"], 6)
                self.assertEqual(s["packets_missed"], 1)
                self.assertEqual(s["extra_packets"], 1)
                self.assertEqual(s["packets_successful"], 5)
                self.assertEqual(s["messages_success"], 2)
            msgs = read_csv(os.path.join(tmp, "res", "sim", proto.label + "_rx_messages.csv"))
            first = [m for m in msgs if m["input_id"] == "FIRST"]
            self.assertTrue(all(m["message_success"] == "False" for m in first))
            self.assertTrue(all(m["packets_missed"] == "1" for m in first))
            self.assertTrue(all(m["decoded_text"] == "HELLO WO" + "\\?" * 8 + "HE SEA" for m in first))
            with self.assertRaises(SystemExit):        # results are not overwritten silently
                score_recording(rec, mpath, os.path.join(tmp, "res"), "simulated_channel")

    def test_decoding_does_not_see_the_manifest_bits(self):
        proto = make_protocol("C", 15, "hamming")
        records = [("A1", "ABCDEFGHIJKLMNOP"), ("A2", "qrstuvwxyz012345")]
        with tempfile.TemporaryDirectory() as tmp:
            rec = os.path.join(tmp, "r.wav")
            man = self.simulated_recording(rec, proto, records) | {"run_id": "s", "tx_wav_sha256": ""}
            wrong = json.loads(json.dumps(man))
            for p in wrong["packets"]:
                p["data_bits"] = "0" * 64
                p["coded_bits"] = "0" * 72
            for name, m in (("good", man), ("wrong", wrong)):
                json.dump(m, open(os.path.join(tmp, name + ".json"), "w"))
                score_recording(rec, os.path.join(tmp, name + ".json"), os.path.join(tmp, name), "simulated_channel")
            good = json.load(open(os.path.join(tmp, "good", "s", "r_decode.json")))["decoded_packets"]
            bad = json.load(open(os.path.join(tmp, "wrong", "s", "r_decode.json")))["decoded_packets"]
            self.assertEqual(good, bad)       # same decisions whatever the ground truth says
            s_good = read_csv(os.path.join(tmp, "good", "s", "r_summary.csv"))
            s_bad = read_csv(os.path.join(tmp, "wrong", "s", "r_summary.csv"))
            self.assertNotEqual([r["packets_successful"] for r in s_good], [r["packets_successful"] for r in s_bad])

    def test_transmit_file_scored_as_pool_is_relabelled(self):
        proto = make_protocol("A", 30, "none")
        with tempfile.TemporaryDirectory() as tmp:
            x, man = build_experiment_signal([("OK", "OK"), ("N", "0123456789")], proto)
            wav = os.path.join(tmp, "tx.wav")
            wavfile.write(wav, sample_rate, to_int16(x))
            man |= {"run_id": "t", "tx_wav_sha256": experiment.sha256_file(wav)}
            json.dump(man, open(os.path.join(tmp, "m.json"), "w"))
            s = score_recording(wav, os.path.join(tmp, "m.json"), os.path.join(tmp, "res"), "pool_recording")
            self.assertTrue(all(r["data_source"] == "digital_loopback" for r in s))


if __name__ == "__main__":
    unittest.main()
