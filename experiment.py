"""FEC x guard-interval recording experiment: make the transmit files, then decode and score recordings.

1. Make the 24 transmit WAVs and their manifests (this is only the audio to play, not a recording):

       python transmitter.py --experiment [--inputs-file inputs.tsv] [--experiment-dir experiment] [--run-id run01]

2. Play every experiment/run01/tx/<config>_tx.wav in the pool, record it, and save the recording as
   experiment/run01/rx/<config>_rx.wav (more recordings of one file: <config>_rx2.wav, ...).

3. Decode every recording with both receivers and score it against its manifest:

       python experiment.py score --run-dir experiment/run01 --results-dir experiment/received_results

   `python experiment.py loopback --run-dir experiment/run01 --results-dir experiment/loopback_results`
   decodes the transmit files themselves (clean digital loopback, no water). Those results are
   labelled data_source=digital_loopback and must not be reported as pool measurements.

The receivers get only the configuration (setup, guard interval, code), never the manifest's bits.
The manifest is used afterwards, for scoring only. Detected packets are paired with the scheduled
ones by TIME only (see align_starts), never by their content.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

import params
from params import sample_rate
from protocol import Protocol, make_protocol, RESEARCH_GUARDS_MS, FEC_CHOICES
from transmitter import make_bits, encode_bits, make_packet, to_int16
from receiver import receive_decoded, matched_filter_tones, clustering_tones
from inputs import read_inputs_file

RECEIVERS = {"matched_filter": matched_filter_tones, "kmeans": clustering_tones}
SETUPS = ("A", "B", "C")
MANIFEST_VERSION = 1
DEFAULT_TOLERANCE_S = 0.1
MISSING = "\uffff"     # stands for one character of a missed packet (decoded characters are always < 256)


# ---------------------------------------------------------------- generation

def experiment_protocols() -> list[Protocol]:
    return [make_protocol(s, g, f) for s in SETUPS for g in RESEARCH_GUARDS_MS for f in FEC_CHOICES]


def bits_str(bits) -> str:
    return "".join(str(int(b)) for b in bits)


def build_experiment_signal(records: list[tuple[str, str]], proto: Protocol) -> tuple[np.ndarray, dict]:
    """All messages in one signal:
    [0.5 s] msg1-pkt1 [0.5 s] msg1-pkt2 [0.5 s] ... [+1.0 s] msg2-pkt1 [0.5 s] ...
    Each packet is followed by the original 0.5 s silence; between two messages there is
    silence_between_messages (1.0 s) more."""
    between = np.zeros(proto.between_packets_samples)
    gap = np.zeros(int(params.silence_between_messages * sample_rate))
    parts = [between]
    pos = len(between)
    messages, packets = [], []
    for mi, (rid, text) in enumerate(records):
        if mi > 0:
            parts.append(gap)
            pos += len(gap)
        data = make_bits(text)
        coded = encode_bits(data, proto)
        first_index = len(packets)
        msg_start = pos
        for k, (d, c) in enumerate(zip(data, coded)):
            pkt = make_packet(c, proto)
            useful_chars = min(8, len(text) - 8 * k)
            packets.append({
                "packet_index": len(packets),
                "input_id": rid,
                "message_index": mi,
                "packet_in_message": k,
                "start_sample": pos,
                "start_time_s": pos / sample_rate,
                "end_sample": pos + len(pkt),
                "useful_bits": 8 * useful_chars,
                "padding_bits": proto.data_bits - 8 * useful_chars,
                "data_bits": bits_str(d),
                "coded_bits": bits_str(c),
            })
            parts += [pkt, between]
            pos += len(pkt) + len(between)
        messages.append({
            "message_index": mi,
            "input_id": rid,
            "message": text,
            "n_chars": len(text),
            "useful_bits": 8 * len(text),
            "padded_chars": 8 * len(data),
            "n_packets": len(data),
            "first_packet_index": first_index,
            "start_sample": msg_start,
            "end_sample": pos,          # after the last packet's 0.5 s silence
            "coded_bits_sent": len(data) * proto.coded_bits,
        })
    x = np.concatenate(parts)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "note": "ground truth for SCORING only; the receivers never read it",
        "config": proto.describe() | {"label": proto.label,
                                      "silence_between_messages_samples": len(gap)},
        "total_samples": len(x),
        "duration_s": len(x) / sample_rate,
        "n_messages": len(messages),
        "n_packets": len(packets),
        "messages": messages,
        "packets": packets,
    }
    return x, manifest


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def generate_experiment(inputs_file: str, experiment_dir: str, run_id: str) -> list[str]:
    records = read_inputs_file(inputs_file)
    tx_dir = os.path.join(experiment_dir, run_id, "tx")
    protos = experiment_protocols()
    targets = [os.path.join(tx_dir, p.label + suffix) for p in protos for suffix in ("_tx.wav", "_manifest.json")]
    existing = [t for t in targets if os.path.exists(t)]
    if existing:
        raise SystemExit(f"{len(existing)} experiment files already exist in {tx_dir} (e.g. {existing[0]}); "
                         f"nothing was written. Use another --run-id.")
    os.makedirs(tx_dir, exist_ok=True)
    with open(inputs_file, "rb") as f:
        inputs_bytes = f.read()
    with open(os.path.join(tx_dir, "inputs_used.tsv"), "wb") as f:
        f.write(inputs_bytes)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan = []
    for proto in protos:
        x, manifest = build_experiment_signal(records, proto)
        wav_name = proto.label + "_tx.wav"
        wav_path = os.path.join(tx_dir, wav_name)
        wavfile.write(wav_path, sample_rate, to_int16(x))
        manifest |= {
            "run_id": run_id,
            "created_utc": created,
            "tx_wav": wav_name,
            "tx_wav_sha256": sha256_file(wav_path),
            "inputs_file": os.path.basename(inputs_file),
            "inputs_sha256": hashlib.sha256(inputs_bytes).hexdigest(),
            "input_ids": [m["input_id"] for m in manifest["messages"]],
            "wav_format": "16-bit PCM mono, peak at 80% of full scale",
        }
        with open(os.path.join(tx_dir, proto.label + "_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
        plan.append({"label": proto.label, "setup": proto.setup, "guard_ms": proto.guard_ms,
                     "guard_samples": proto.guard_samples, "fec": proto.fec,
                     "packets": manifest["n_packets"], "duration_s": round(manifest["duration_s"], 4),
                     "tx_wav": wav_name, "record_as": proto.label + "_rx.wav"})
        print(f"wrote {wav_path}  {manifest['n_packets']} packets  {manifest['duration_s']:.1f} s")
    write_csv(os.path.join(tx_dir, "experiment_plan.csv"), plan)
    total = sum(p["duration_s"] for p in plan)
    print(f"\n{len(plan)} transmit files in {tx_dir}, {total / 60:.1f} min of audio in total. "
          f"These are the files to PLAY; put the recordings in {os.path.join(experiment_dir, run_id, 'rx')}")
    return [os.path.join(tx_dir, p["tx_wav"]) for p in plan]


# ---------------------------------------------------------------- decoding and scoring

def load_recording(path: str) -> np.ndarray:
    # same as play.py's load(): first channel, trim the recorder's trailing zeros, resample, normalize
    rate, y = wavfile.read(path)
    if y.ndim > 1:
        y = y[:, 0]
    y = np.trim_zeros(y, "b")
    y = resample_poly(y.astype(float), sample_rate, rate)
    peak = np.max(np.abs(y)) if len(y) else 0
    return y / peak if peak > 0 else y


def protocol_from_manifest(manifest: dict) -> Protocol:
    c = manifest["config"]
    proto = make_protocol(c["setup"], c["guard_ms_requested"], c["fec"])
    if proto.guard_samples != c["guard_samples"] or proto.packet_samples != c["packet_samples"]:
        raise ValueError("manifest timing does not match this code's packet format")
    return proto


def _distance_to_nearest(sorted_detected: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    # for every predicted start: how far away is the closest detection?
    i = np.searchsorted(sorted_detected, predicted)
    last = len(sorted_detected) - 1
    left = np.abs(predicted - sorted_detected[np.clip(i - 1, 0, last)])
    right = np.abs(sorted_detected[np.clip(i, 0, last)] - predicted)
    return np.minimum(left, right)


def _best_offset(d: np.ndarray, e: np.ndarray, tolerance: int) -> float:
    # try every (detection - scheduled start) as the offset; keep the one that lines up the most packets
    best_key, best_offset = None, 0.0
    for offset in np.unique((d[:, None] - e[None, :]).ravel()):
        dist = _distance_to_nearest(d, e + offset)
        close = dist <= tolerance
        key = (close.sum(), -dist[close].sum())       # most matches, then smallest total distance
        if best_key is None or key > best_key:
            best_key, best_offset = key, float(offset)
    return best_offset


def _fit_drift(d: np.ndarray, e: np.ndarray, offset: float, tolerance: int) -> tuple[float, float]:
    # fit detected = slope * scheduled + offset through the lined-up packets (clock drift between sound cards)
    close = _distance_to_nearest(d, e + offset) <= tolerance
    if close.sum() < 3:
        return 1.0, offset
    nearest = d[np.argmin(np.abs(d[None, :] - (e[close] + offset)[:, None]), axis=1)]
    slope, fitted_offset = np.polyfit(e[close], nearest, 1)
    if abs(slope - 1) > 0.01:                       # not a plausible drift: keep slope 1
        return 1.0, float(np.median(nearest - e[close]))
    return float(slope), float(fitted_offset)


def align_starts(detected, expected, tolerance: int) -> tuple[dict[int, int], dict]:
    """Pair detected chirp positions with scheduled packet starts, by TIME only (never by content).

    The recording starts at an unknown offset and the two sound cards' clocks may differ a little,
    so detected = slope * expected + offset. Steps:
      1. the offset that lines up the most scheduled packets with a detection (within `tolerance` samples);
      2. a small clock drift (slope) fitted through those pairs;
      3. each scheduled packet takes the nearest unused detection within the tolerance.
    Scheduled packets without a detection are missed; detections without a packet are extra.
    Returns {scheduled index: detected index} and alignment info. If most packets are missing, the offset
    can lock onto the wrong packet (with one detection it is ambiguous which packet it was): check
    align_matched and align_rms_residual_samples."""
    info = {"align_offset_samples": None, "align_slope": None, "align_matched": 0, "align_rms_residual_samples": None}
    order = np.argsort(np.asarray(detected, dtype=float), kind="stable")
    d = np.asarray(detected, dtype=float)[order]
    e = np.asarray(expected, dtype=float)
    if len(d) == 0 or len(e) == 0:
        return {}, info

    slope, offset = _fit_drift(d, e, _best_offset(d, e, tolerance), tolerance)
    predicted = slope * e + offset

    # all (scheduled, detected) pairs within the tolerance, closest first, each used once
    candidates = sorted((abs(d[j] - predicted[i]), i, j)
                        for i in range(len(e)) for j in range(len(d)) if abs(d[j] - predicted[i]) <= tolerance)
    mapping, used = {}, set()
    for _, i, j in candidates:
        if i not in mapping and j not in used:
            mapping[i] = j
            used.add(j)

    residuals = [d[j] - predicted[i] for i, j in mapping.items()]
    info = {"align_offset_samples": offset, "align_slope": slope, "align_matched": len(mapping),
            "align_rms_residual_samples": float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None}
    return {i: int(order[j]) for i, j in mapping.items()}, info      # indices into the ORIGINAL `detected`


def escape_text(text: str) -> str:
    # printable ASCII as is, backslash as \\, other characters as \xNN; a missed packet's characters are \?
    out = []
    for c in text:
        if c == "\\":
            out.append("\\\\")
        elif c == MISSING:
            out.append("\\?")
        elif 32 <= ord(c) <= 126:
            out.append(c)
        else:
            out.append(f"\\x{ord(c):02x}")
    return "".join(out)


def bits_to_chars(bits) -> list[str]:
    b = np.asarray(bits, dtype=np.uint8)
    return [chr(int(v)) for v in np.packbits(b)]


def ratio(num, den):
    return num / den if den else None


def to_bit_array(text: str) -> np.ndarray:
    return np.array([int(c) for c in text])


def score_packet(truth: dict, packet, fec_on: bool) -> tuple[dict, list[str]]:
    """One scheduled packet: compare the receiver's packet (or None if missed) with what was sent.
    Returns the packet's score columns and its 8 decoded characters."""
    if packet is None:
        return {"detected": False, "detected_start_sample": None, "fec_status": "missed",
                "coded_bit_errors": None, "data_bit_errors": None, "useful_bit_errors": None,
                "padding_bit_errors": None, "packet_success": False, "decoded_text": ""}, [MISSING] * 8
    data_wrong = np.asarray(packet.data_bits) != to_bit_array(truth["data_bits"])
    coded_wrong = np.asarray(packet.coded_bits) != to_bit_array(truth["coded_bits"])
    useful = truth["useful_bits"]            # the first `useful` data bits are message, the rest padding
    status = packet.status if fec_on else "n/a"
    chars = bits_to_chars(packet.data_bits)
    return {"detected": True, "detected_start_sample": packet.start, "fec_status": status,
            "coded_bit_errors": int(coded_wrong.sum()),
            "data_bit_errors": int(data_wrong.sum()),
            "useful_bit_errors": int(data_wrong[:useful].sum()),
            "padding_bit_errors": int(data_wrong[useful:].sum()),
            # success = detected, not flagged uncorrectable, and every data bit right
            "packet_success": bool(status != "uncorrectable" and not data_wrong.any()),
            "decoded_text": escape_text("".join(chars))}, chars


def score_message(message: dict, rows: list[dict], chars: dict, air_per_packet: float, fec_on: bool) -> dict:
    text = "".join(c for r in rows for c in chars[r["packet_index"]])
    row = summarize(rows, fec_on) | {
        "input_id": message["input_id"], "message_index": message["message_index"], "n_chars": message["n_chars"],
        "message_success": all(r["packet_success"] for r in rows),
        "decoded_text": escape_text(text[:message["n_chars"]]),
        "decoded_text_padded": escape_text(text),
        "expected_text": escape_text(message["message"]),
        "airtime_s": message["n_packets"] * air_per_packet,
    }
    row["useful_bitrate_bps"] = ratio(row["useful_bits_total"], row["airtime_s"])
    row["goodput_packets_bps"] = ratio(row["useful_bits_delivered_packets"], row["airtime_s"])
    row["goodput_message_bps"] = ratio(row["useful_bits_total"] if row["message_success"] else 0, row["airtime_s"])
    return row


def score_decoded(manifest: dict, decoded: list, receiver: str, meta: dict, tolerance: int) -> tuple[list, list, dict]:
    """Compare one receiver's decisions with the manifest (ground truth).
    Returns packet rows (scheduled packets, then extra detections), message rows and one summary row."""
    cfg = manifest["config"]
    fec_on = cfg["fec"] == "hamming"
    truth = manifest["packets"]
    mapping, align = align_starts([p.start for p in decoded], [t["start_sample"] for t in truth], tolerance)
    base = meta | {"setup": cfg["setup"], "guard_ms": cfg["guard_ms_requested"], "guard_samples": cfg["guard_samples"],
                   "guard_ms_actual": cfg["guard_ms_actual"], "fec": cfg["fec"], "receiver": receiver}

    packet_rows, chars = [], {}
    for i, t in enumerate(truth):
        score, chars[i] = score_packet(t, decoded[mapping[i]] if i in mapping else None, fec_on)
        packet_rows.append(base | {
            "input_id": t["input_id"], "message_index": t["message_index"], "packet_in_message": t["packet_in_message"],
            "packet_index": i, "is_extra": False, "expected_start_sample": t["start_sample"],
            "coded_bits": cfg["coded_bits_per_packet"], "data_bits": cfg["data_bits_per_packet"],
            "useful_bits": t["useful_bits"], "padding_bits": t["padding_bits"]} | score)
    scheduled = list(packet_rows)
    extras = [p for j, p in enumerate(decoded) if j not in set(mapping.values())]
    for p in extras:
        packet_rows.append(base | {"input_id": "", "is_extra": True, "detected": True, "detected_start_sample": p.start,
                                   "fec_status": p.status if fec_on else "n/a",
                                   "decoded_text": escape_text("".join(bits_to_chars(p.data_bits)))})

    air_per_packet = (cfg["packet_samples"] + cfg["between_packets_samples"]) / sample_rate
    message_rows = [base | score_message(m, [r for r in scheduled if r["message_index"] == m["message_index"]],
                                         chars, air_per_packet, fec_on)
                    for m in manifest["messages"]]

    duration = manifest["duration_s"]          # the whole transmit file, with its lead silence and message gaps
    summary = base | summarize(scheduled, fec_on) | align | {
        "extra_packets": len(extras),
        "messages_expected": len(message_rows),
        "messages_success": sum(r["message_success"] for r in message_rows),
        "useful_bits_in_successful_messages": sum(r["useful_bits_total"] for r in message_rows if r["message_success"]),
        "tx_duration_s": duration,
    }
    summary["message_success_rate"] = ratio(summary["messages_success"], summary["messages_expected"])
    summary["useful_bitrate_bps"] = summary["useful_bits_total"] / duration
    summary["coded_bitrate_bps"] = summary["coded_bits_sent"] / duration
    summary["goodput_packets_bps"] = summary["useful_bits_delivered_packets"] / duration
    summary["goodput_message_bps"] = summary["useful_bits_in_successful_messages"] / duration
    return packet_rows, message_rows, summary


def summarize(rows: list[dict], fec_on: bool) -> dict:
    det = [r for r in rows if r["detected"]]
    accepted = [r for r in det if r["fec_status"] != "uncorrectable"]
    s = {
        "packets_expected": len(rows),
        "packets_detected": len(det),
        "packets_missed": len(rows) - len(det),
        "packets_successful": sum(r["packet_success"] for r in rows),
        "packets_clean": sum(r["fec_status"] == "clean" for r in det) if fec_on else None,
        "packets_corrected": sum(r["fec_status"] == "corrected" for r in det) if fec_on else None,
        "packets_uncorrectable": sum(r["fec_status"] == "uncorrectable" for r in det) if fec_on else None,
        # detected, accepted by the receiver, but wrong (includes Hamming miscorrections)
        "packets_wrong_undetected": sum(r["data_bit_errors"] > 0 for r in accepted),
        "coded_bits_sent": sum(r["coded_bits"] for r in rows),
        "coded_bits_compared": sum(r["coded_bits"] for r in det),
        "coded_bit_errors": sum(r["coded_bit_errors"] for r in det),
        "data_bits_sent": sum(r["data_bits"] for r in rows),
        "data_bits_compared": sum(r["data_bits"] for r in det),
        "data_bit_errors": sum(r["data_bit_errors"] for r in det),
        "useful_bits_total": sum(r["useful_bits"] for r in rows),
        "useful_bits_compared": sum(r["useful_bits"] for r in det),
        "useful_bit_errors": sum(r["useful_bit_errors"] for r in det),
        "useful_bits_compared_accepted": sum(r["useful_bits"] for r in accepted),
        "useful_bit_errors_accepted": sum(r["useful_bit_errors"] for r in accepted),
        "useful_bits_delivered_packets": sum(r["useful_bits"] for r in rows if r["packet_success"]),
    }
    s["packets_failed"] = s["packets_expected"] - s["packets_successful"]
    s["pre_fec_ber"] = ratio(s["coded_bit_errors"], s["coded_bits_compared"])
    s["post_fec_data_ber"] = ratio(s["data_bit_errors"], s["data_bits_compared"])
    s["post_fec_payload_ber"] = ratio(s["useful_bit_errors"], s["useful_bits_compared"])
    s["payload_coverage"] = ratio(s["useful_bits_compared"], s["useful_bits_total"])
    s["packet_detection_rate"] = ratio(s["packets_detected"], s["packets_expected"])
    s["packet_success_rate"] = ratio(s["packets_successful"], s["packets_expected"])
    s["packet_failure_rate"] = ratio(s["packets_failed"], s["packets_expected"])
    return s


def write_csv(path: str, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()})


def score_recording(recording: str, manifest_path: str, results_dir: str, data_source: str,
                    tolerance_s: float = DEFAULT_TOLERANCE_S, overwrite: bool = False) -> list[dict]:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    proto = protocol_from_manifest(manifest)
    rec_sha = sha256_file(recording)
    if data_source == "pool_recording" and rec_sha == manifest.get("tx_wav_sha256"):
        print(f"WARNING: {recording} is byte-identical to the transmit file; scoring it as digital_loopback")
        data_source = "digital_loopback"
    recording_id = os.path.splitext(os.path.basename(recording))[0]
    out_dir = os.path.join(results_dir, manifest["run_id"])
    stem = os.path.join(out_dir, recording_id)
    outputs = [stem + s for s in ("_packets.csv", "_messages.csv", "_summary.csv", "_decode.json")]
    if not overwrite and any(os.path.exists(o) for o in outputs):
        raise SystemExit(f"results for {recording_id} already exist in {out_dir}; use --overwrite to replace them")
    os.makedirs(out_dir, exist_ok=True)

    y = load_recording(recording)
    meta = {"data_source": data_source, "run_id": manifest["run_id"], "recording_id": recording_id,
            "recording_file": os.path.basename(recording), "recording_sha256": rec_sha,
            "config_label": manifest["config"]["label"]}
    all_packets, all_messages, summaries, raw = [], [], [], {}
    for name, method in RECEIVERS.items():
        t0 = time.perf_counter()
        try:
            decoded = receive_decoded(y, method, proto)      # sees only the audio and the configuration
            error = ""
        except Exception as e:     # e.g. K-means failing on a recording with too few tones
            decoded, error = [], f"{type(e).__name__}: {e}"
        runtime = time.perf_counter() - t0
        packets, messages, summary = score_decoded(manifest, decoded, name, meta, int(round(tolerance_s * sample_rate)))
        summary |= {"recording_duration_s": len(y) / sample_rate, "decode_runtime_s": runtime, "receiver_error": error}
        all_packets += packets
        all_messages += messages
        summaries.append(summary)
        raw[name] = [{"start": p.start, "coded_bits": bits_str(p.coded_bits), "data_bits": bits_str(p.data_bits),
                      "status": p.status} for p in decoded]
    write_csv(outputs[0], all_packets)
    write_csv(outputs[1], all_messages)
    write_csv(outputs[2], summaries)
    with open(outputs[3], "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "config": manifest["config"], "tolerance_s": tolerance_s,
                   "decoded_packets": raw}, f, indent=1)
    for s in summaries:
        print(f"{recording_id:45s} {s['receiver']:15s} packets {s['packets_successful']}/{s['packets_expected']} ok, "
              f"{s['packets_missed']} missed, {s['extra_packets']} extra, messages {s['messages_success']}/{s['messages_expected']}"
              + (f"  ERROR {s['receiver_error']}" if s["receiver_error"] else ""))
    return summaries


def find_pairs(run_dir: str, recordings_dir: str, suffix_glob: str) -> tuple[list[tuple[str, str]], list[str]]:
    manifests = sorted(glob.glob(os.path.join(run_dir, "tx", "*_manifest.json")))
    if not manifests:
        raise SystemExit(f"no manifests in {os.path.join(run_dir, 'tx')}")
    pairs, missing = [], []
    for m in manifests:
        label = os.path.basename(m)[:-len("_manifest.json")]
        recs = sorted(glob.glob(os.path.join(recordings_dir, label + suffix_glob)))
        if not recs:
            missing.append(label)
        pairs += [(r, m) for r in recs]
    return pairs, missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in (("score", "decode and score recordings made in the pool"),
                           ("loopback", "decode and score the transmit files themselves (no water)")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--run-dir", help="experiment/<run_id>, with tx/ inside (and rx/ for score)")
        p.add_argument("--results-dir", required=True)
        p.add_argument("--tolerance-s", type=float, default=DEFAULT_TOLERANCE_S,
                       help="max timing difference between a detection and a scheduled packet (default 0.1 s)")
        p.add_argument("--overwrite", action="store_true", help="replace existing result files")
        if name == "score":
            p.add_argument("--recordings-dir", help="default: <run-dir>/rx")
            p.add_argument("--recording", help="score a single recording (needs --manifest)")
            p.add_argument("--manifest")
            p.add_argument("--data-source", choices=("pool_recording", "simulated_channel"), default="pool_recording",
                           help="label of the results; use simulated_channel for audio degraded on a computer")
    args = parser.parse_args(argv)

    if args.command == "score" and (args.recording or args.manifest):
        if not (args.recording and args.manifest):
            parser.error("--recording and --manifest go together")
        score_recording(args.recording, args.manifest, args.results_dir, args.data_source, args.tolerance_s, args.overwrite)
        return
    if not args.run_dir:
        parser.error("give --run-dir")
    if args.command == "loopback":
        pairs, missing = find_pairs(args.run_dir, os.path.join(args.run_dir, "tx"), "_tx.wav")
        source = "digital_loopback"
    else:
        pairs, missing = find_pairs(args.run_dir, args.recordings_dir or os.path.join(args.run_dir, "rx"), "_rx*.wav")
        source = args.data_source
    for rec, man in pairs:
        score_recording(rec, man, args.results_dir, source, args.tolerance_s, args.overwrite)
    if missing:
        print(f"\n{len(missing)} configuration(s) have no recording and were not scored:")
        for label in missing:
            print("  " + label)


if __name__ == "__main__":
    main()
