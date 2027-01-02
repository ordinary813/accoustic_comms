"""SYNTHETIC results fixture for testing analyze_experiment.py. NOT experiment data.

Every row has data_source = synthetic_fixture. Known answers (run "fx", setup A):

  inputs: LONG = 13 chars (104 useful bits, 2 packets), SHORT = 3 chars (24 useful bits, 1 packet)

  A / 0 ms / none / matched_filter     LONG p0: 2 useful-bit errors; LONG p1 and SHORT clean
        -> 3 packets, 1 failed; payload BER 2/128 (the mean of message BERs would be 0.0096)
  A / 0 ms / none / kmeans             as above, but SHORT also has 1 error -> 2 failed; BER 3/128
  A / 0 ms / hamming / matched_filter  LONG p0 corrected (0 errors), LONG p1 MISSED,
                                       SHORT detected uncorrectable with 3 useful-bit errors
        -> 1 successful, 2 failed; BER 3/88; coverage 88/128; 0 of 2 messages
  A / 30 ms / none / matched_filter    no errors at all (zero-error condition), BER 0/128
  A / 30 ms / hamming                  MISSING configuration (no file)
"""
import os

from experiment import summarize, write_csv

INPUTS = [("LONG", 13), ("SHORT", 3)]


def pkt(useful_bits, detected=True, status="n/a", useful_errors=0, coded_errors=None, coded_bits=64):
    if not detected:
        return {"detected": False, "fec_status": "missed", "packet_success": False, "coded_bits": coded_bits,
                "data_bits": 64, "useful_bits": useful_bits, "coded_bit_errors": None, "data_bit_errors": None,
                "useful_bit_errors": None}
    return {"detected": True, "fec_status": status, "coded_bits": coded_bits, "data_bits": 64, "useful_bits": useful_bits,
            "coded_bit_errors": useful_errors if coded_errors is None else coded_errors,
            "data_bit_errors": useful_errors, "useful_bit_errors": useful_errors,
            "packet_success": status != "uncorrectable" and useful_errors == 0}


def config(setup, guard, code, receiver, recording, packets_by_input, source="synthetic_fixture", run="fx", extra=0):
    fec_on = code == "hamming"
    per_packet_air = 1.1 if fec_on else 1.0
    base = {"data_source": source, "run_id": run, "recording_id": recording, "setup": setup, "guard_ms": guard,
            "fec": code, "receiver": receiver, "recording_sha256": "sha-" + recording}
    msgs, packets = [], []
    for mi, (rid, n_chars) in enumerate(INPUTS):
        plist = packets_by_input[rid]
        for k, p in enumerate(plist):
            packets.append(base | {"input_id": rid, "message_index": mi, "packet_index": len(packets),
                                   "packet_in_message": k, "is_extra": False} | p)
        s = summarize(plist, fec_on)
        msgs.append(base | s | {"input_id": rid, "message_index": mi, "n_chars": n_chars,
                                "message_success": all(p["packet_success"] for p in plist),
                                "airtime_s": len(plist) * per_packet_air})
    summary = base | {"tx_duration_s": 10.0 + sum(m["airtime_s"] for m in msgs), "extra_packets": extra,
                      "decode_runtime_s": 0.5}
    return msgs, packets, summary


def fixture_configs():
    H = {"status": "clean", "coded_bits": 72}
    return [
        config("A", 0, "none", "matched_filter", "rA0n",
               {"LONG": [pkt(64, useful_errors=2), pkt(40)], "SHORT": [pkt(24)]}, extra=1),
        config("A", 0, "none", "kmeans", "rA0n",
               {"LONG": [pkt(64, useful_errors=2), pkt(40)], "SHORT": [pkt(24, useful_errors=1)]}),
        config("A", 0, "hamming", "matched_filter", "rA0h",
               {"LONG": [pkt(64, status="corrected", coded_errors=1, coded_bits=72), pkt(40, detected=False, coded_bits=72)],
                "SHORT": [pkt(24, status="uncorrectable", useful_errors=3, coded_errors=4, coded_bits=72)]}),
        config("A", 30, "none", "matched_filter", "rA30n", {"LONG": [pkt(64), pkt(40)], "SHORT": [pkt(24)]}),
        config("A", 30, "none", "kmeans", "rA30n", {"LONG": [pkt(64), pkt(40)], "SHORT": [pkt(24)]}),
        config("A", 0, "hamming", "kmeans", "rA0h",
               {"LONG": [pkt(64, **H), pkt(40, **H)], "SHORT": [pkt(24, **H)]}),
    ]


def write_fixture(results_dir, configs=None, subdir="fx"):
    out = os.path.join(results_dir, subdir)
    os.makedirs(out, exist_ok=True)
    by_rec = {}
    for msgs, packets, summary in configs or fixture_configs():
        rec = summary["recording_id"]
        d = by_rec.setdefault(rec, ([], [], []))
        d[0].extend(msgs)
        d[1].extend(packets)
        d[2].append(summary)
    for rec, (msgs, packets, summaries) in by_rec.items():
        write_csv(os.path.join(out, rec + "_messages.csv"), msgs)
        write_csv(os.path.join(out, rec + "_packets.csv"), packets)
        write_csv(os.path.join(out, rec + "_summary.csv"), summaries)
    return out
