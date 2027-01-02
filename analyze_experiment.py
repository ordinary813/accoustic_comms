"""Analyze scored results of the FEC x guard-interval experiment (offline; no audio is played or recorded).

    python analyze_experiment.py --results-dir experiment/received_results --output-dir experiment/analysis

Reads the *_messages.csv, *_packets.csv and *_summary.csv files written by `experiment.py score`
(searched recursively), and writes CSV tables, PNG figures and analysis_summary.md to --output-dir.
It does not import the transmitter or the receiver.

Conventions
- Every rate is a ratio of summed counts (total errors / total compared bits), never a mean of
  per-message rates. Denominators are written next to every rate.
- Missed packets are never counted as correct: packet failure = scheduled packets that were missed,
  flagged uncorrectable, or decoded wrong, divided by ALL scheduled packets. BER is only over the
  packets that were detected, so it is always shown together with payload coverage.
- "Payload" = the original message bits (8 per character), without padding or parity.
  Pre-FEC BER is over the sent code bits (72 per packet with Hamming, 64 without).
- Rates in bit/s use the message air time: every packet (chirp, guards, parity) plus its 0.5 s
  silence; the lead silence and the 1 s between messages are in the file duration instead.
- Missing configurations, inputs and denominators stay missing (empty cells, gaps in plots);
  they are never filled with zero errors. A zero error count is an observation, not proof of BER 0.
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DESIGN_SETUPS = ("A", "B", "C")
DESIGN_GUARDS = (0.0, 5.0, 15.0, 30.0)
DESIGN_FECS = ("none", "hamming")
DESIGN_RECEIVERS = ("matched_filter", "kmeans")

FEC_COLOR = {"none": "#257de0", "hamming": "#f47230"}
FEC_LABEL = {"none": "uncoded", "hamming": "Hamming(72,64)"}
RX_STYLE = {"matched_filter": {"ls": "-", "marker": "o"}, "kmeans": {"ls": "--", "marker": "s"}}
RX_LABEL = {"matched_filter": "matched filter", "kmeans": "K-means"}
SETUP_COLOR = {"A": "#00b894", "B": "#6a4ce2", "C": "#ec4647"}
STATUS_COLOR = {"clean": "#84b9f3", "corrected": "#f2a600", "uncorrectable": "#ec4647", "missed": "#9c9c9c"}
TEXT = "#191919"
GRID = "#e5e5e5"

KEY = ["data_source", "run_id", "recording_id", "setup", "guard_ms", "fec", "receiver", "input_id"]
COUNTS = ["packets_expected", "packets_detected", "packets_missed", "packets_successful", "packets_failed",
          "packets_clean", "packets_corrected", "packets_uncorrectable", "packets_wrong_undetected",
          "coded_bits_sent", "coded_bits_compared", "coded_bit_errors",
          "data_bits_sent", "data_bits_compared", "data_bit_errors",
          "useful_bits_total", "useful_bits_compared", "useful_bit_errors", "useful_bits_delivered_packets"]
FEC_ONLY = ["packets_clean", "packets_corrected", "packets_uncorrectable"]
REQUIRED = KEY + COUNTS + ["message_success", "airtime_s"]
METRICS = {   # column: (label, is a fraction shown in %)
    "post_fec_payload_ber": ("post-FEC payload BER", True),
    "pre_fec_ber": ("pre-FEC coded-bit BER", True),
    "packet_failure_rate": ("packet failure rate", True),
    "message_success_rate": ("complete-message success rate", True),
    "packet_detection_rate": ("packet detection rate", True),
    "payload_coverage": ("payload coverage", True),
    "goodput_packets_bps": ("verified goodput (successful packets), bit/s", False),
    "goodput_message_bps": ("verified goodput (successful messages), bit/s", False),
    "useful_bitrate_bps": ("useful payload bit rate, bit/s", False),
}


# ---------------------------------------------------------------- loading and checks

def to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: v if isinstance(v, bool) else {"true": True, "false": False}.get(str(v).strip().lower(), np.nan))


def read_all(results_dir: str, pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results_dir, "**", pattern), recursive=True))
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"input_id": str, "run_id": str, "recording_id": str, "setup": str},
                         keep_default_na=True)
        df["source_file"] = os.path.relpath(f, results_dir)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load(results_dir: str, issues: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    msgs = read_all(results_dir, "*_messages.csv")
    if msgs.empty:
        raise SystemExit(f"no *_messages.csv files under {results_dir}")
    missing_cols = [c for c in REQUIRED if c not in msgs.columns]
    if missing_cols:
        raise SystemExit(f"result files lack required columns: {missing_cols}")
    packets = read_all(results_dir, "*_packets.csv")
    summaries = read_all(results_dir, "*_summary.csv")
    for df in (msgs, packets, summaries):
        if not df.empty:
            df["guard_ms"] = df["guard_ms"].astype(float)
            df["input_id"] = df.get("input_id", pd.Series(dtype=str)).fillna("")
    msgs["message_success"] = to_bool(msgs["message_success"])
    if not packets.empty:
        packets["packet_success"] = to_bool(packets["packet_success"])
        packets["is_extra"] = to_bool(packets["is_extra"])

    # invalid or inconsistent denominators: reported and left out, never repaired
    bad = ((msgs["packets_expected"].fillna(0) <= 0) | (msgs["useful_bits_total"].fillna(0) <= 0)
           | (msgs["airtime_s"].fillna(0) <= 0)
           | (msgs["packets_detected"] > msgs["packets_expected"])
           | (msgs["packets_successful"] > msgs["packets_detected"])
           | (msgs["useful_bit_errors"] > msgs["useful_bits_compared"])
           | (msgs["coded_bit_errors"] > msgs["coded_bits_compared"])
           | (msgs["useful_bits_compared"] > msgs["useful_bits_total"])
           | msgs["message_success"].isna()
           | (msgs[[c for c in COUNTS if c not in FEC_ONLY]] < 0).any(axis=1)
           | msgs[[c for c in COUNTS if c not in FEC_ONLY]].isna().any(axis=1))
    for _, r in msgs[bad].iterrows():
        issues.append(f"invalid/missing denominators, row excluded: {r['source_file']} "
                      f"{r['setup']}/{r['guard_ms']:g} ms/{r['fec']}/{r['receiver']}/{r['input_id']}")
    msgs = msgs[~bad].copy()

    dup = msgs.duplicated(KEY, keep="first")
    for _, r in msgs[dup].iterrows():
        issues.append(f"duplicate result, later copy ignored: {r['source_file']} "
                      f"({r['recording_id']}, {r['receiver']}, {r['input_id']})")
    msgs = msgs[~dup].copy()
    if not packets.empty:
        cols = [c for c in KEY[:-1] + ["packet_index", "is_extra", "detected_start_sample"] if c in packets]
        packets = packets.drop_duplicates(cols, keep="first")
    if not summaries.empty:
        summaries = summaries.drop_duplicates(KEY[:-1], keep="first")
    return msgs, packets, summaries


def apply_filters(df: pd.DataFrame, args) -> pd.DataFrame:
    if df.empty:
        return df
    m = pd.Series(True, index=df.index)
    for col, values in (("setup", args.setup), ("receiver", args.receiver), ("fec", args.fec),
                        ("run_id", args.run_id), ("data_source", args.data_source)):
        if values:
            m &= df[col].isin(values)
    if args.guard_ms:
        m &= df["guard_ms"].isin([float(g) for g in args.guard_ms])
    if args.input_id and "input_id" in df:
        m &= df["input_id"].isin(args.input_id) | (df["input_id"] == "")
    return df[m].copy()


# ---------------------------------------------------------------- aggregation

def ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def aggregate(msgs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    df = msgs.copy()
    df["useful_bits_in_successful_messages"] = df["useful_bits_total"] * df["message_success"].astype(int)
    df["messages_success"] = df["message_success"].astype(int)
    g = df.groupby(keys, dropna=False)
    out = g[COUNTS + ["useful_bits_in_successful_messages", "messages_success", "airtime_s"]].sum(min_count=1)
    # a FEC status count exists only if every row had it (uncoded rows have none)
    for c in FEC_ONLY:
        out.loc[g[c].apply(lambda s: s.isna().any()), c] = np.nan
    out["messages_expected"] = g.size()
    out["n_recordings"] = g["recording_id"].nunique()
    out["n_inputs"] = g["input_id"].nunique()
    out = out.reset_index()
    out["pre_fec_ber"] = ratio(out.coded_bit_errors, out.coded_bits_compared)
    out["post_fec_data_ber"] = ratio(out.data_bit_errors, out.data_bits_compared)
    out["post_fec_payload_ber"] = ratio(out.useful_bit_errors, out.useful_bits_compared)
    out["payload_coverage"] = ratio(out.useful_bits_compared, out.useful_bits_total)
    out["packet_detection_rate"] = ratio(out.packets_detected, out.packets_expected)
    out["packet_success_rate"] = ratio(out.packets_successful, out.packets_expected)
    out["packet_failure_rate"] = ratio(out.packets_failed, out.packets_expected)
    out["message_success_rate"] = ratio(out.messages_success, out.messages_expected)
    out["useful_bitrate_bps"] = ratio(out.useful_bits_total, out.airtime_s)
    out["goodput_packets_bps"] = ratio(out.useful_bits_delivered_packets, out.airtime_s)
    out["goodput_message_bps"] = ratio(out.useful_bits_in_successful_messages, out.airtime_s)
    out["seconds_per_packet"] = ratio(out.airtime_s, out.packets_expected)
    out["parity_overhead"] = ratio(out.coded_bits_sent, out.data_bits_sent) - 1
    out["padding_overhead"] = ratio(out.data_bits_sent, out.useful_bits_total) - 1
    zero = (out.useful_bit_errors == 0) & (out.useful_bits_compared > 0)
    # "rule of three": a rough 95% upper bound for an observed zero, assuming independent bit errors,
    # which symbol and packet errors violate; an indication only
    out["payload_ber_zero_upper95_approx"] = np.where(zero, ratio(3, out.useful_bits_compared), np.nan)
    return out


def config_table(msgs, summaries, expected_inputs: int) -> pd.DataFrame:
    keys = ["data_source", "run_id", "setup", "guard_ms", "fec", "receiver"]
    t = aggregate(msgs, keys)
    t["expected_inputs"] = expected_inputs
    t["inputs_missing"] = expected_inputs - t["n_inputs"] / t["n_recordings"].clip(lower=1)
    if not summaries.empty:
        s = summaries.groupby(keys, dropna=False).agg(
            file_duration_s=("tx_duration_s", "mean"), extra_packets=("extra_packets", "sum"),
            decode_runtime_s=("decode_runtime_s", "mean")).reset_index()
        t = t.merge(s, on=keys, how="left")
    else:
        t["file_duration_s"] = t["extra_packets"] = t["decode_runtime_s"] = np.nan
    # spread across recordings (only meaningful with >1 independent recording)
    per_rec = aggregate(msgs, keys + ["recording_id"])
    spread = per_rec.groupby(keys, dropna=False)["packet_failure_rate"].agg(
        packet_failure_rate_min="min", packet_failure_rate_max="max", packet_failure_rate_sd="std").reset_index()
    t = t.merge(spread, on=keys, how="left")
    t.loc[t.n_recordings < 2, ["packet_failure_rate_min", "packet_failure_rate_max", "packet_failure_rate_sd"]] = np.nan
    return t.sort_values(keys).reset_index(drop=True)


def missing_design(msgs: pd.DataFrame, input_ids: list[str]) -> pd.DataFrame:
    rows = []
    for (ds, run), d in msgs.groupby(["data_source", "run_id"]):
        for s in DESIGN_SETUPS:
            for gms in DESIGN_GUARDS:
                for f in DESIGN_FECS:
                    for r in DESIGN_RECEIVERS:
                        sel = d[(d.setup == s) & (d.guard_ms == gms) & (d.fec == f) & (d.receiver == r)]
                        have = set(sel.input_id)
                        miss = [i for i in input_ids if i not in have]
                        if miss:
                            rows.append({"data_source": ds, "run_id": run, "setup": s, "guard_ms": gms, "fec": f,
                                         "receiver": r, "status": "missing configuration" if not have else "missing inputs",
                                         "missing_inputs": " ".join(miss) if have else "all"})
    return pd.DataFrame(rows, columns=["data_source", "run_id", "setup", "guard_ms", "fec", "receiver", "status", "missing_inputs"])


def compare(agg: pd.DataFrame, pair_keys: list[str], col: str, a: str, b: str, metrics: list[str]) -> pd.DataFrame:
    """Rows with col == a vs col == b, matched on pair_keys; diff = b - a."""
    A = agg[agg[col] == a].set_index(pair_keys)
    B = agg[agg[col] == b].set_index(pair_keys)
    idx = A.index.union(B.index)
    out = pd.DataFrame(index=idx)
    out["paired"] = idx.isin(A.index) & idx.isin(B.index)
    for m in metrics:
        va, vb = A[m].reindex(idx), B[m].reindex(idx)
        out[f"{m}_{a}"] = va
        out[f"{m}_{b}"] = vb
        frac = METRICS.get(m, ("", True))[1]
        out[f"{m}_diff" + ("_pp" if frac else "")] = (vb - va) * (100 if frac else 1)
        out[f"{m}_rel_change"] = np.where(va > 0, (vb - va) / va, np.nan)
    for c in ("packets_expected", "useful_bits_compared", "useful_bits_total", "messages_expected"):
        out[f"{c}_{a}"] = A[c].reindex(idx)
        out[f"{c}_{b}"] = B[c].reindex(idx)
    return out.reset_index()


def verdict(diff, lower_is_better=True):
    if pd.isna(diff):
        return "n/a"
    if diff == 0:
        return "same"
    better = diff < 0 if lower_is_better else diff > 0
    return "better" if better else "worse"


# ---------------------------------------------------------------- comparison tables

FEC_COMPARED = ["post_fec_payload_ber", "pre_fec_ber", "packet_failure_rate", "message_success_rate",
                "packet_detection_rate", "payload_coverage", "goodput_packets_bps", "goodput_message_bps"]
RX_COMPARED = ["post_fec_payload_ber", "packet_failure_rate", "message_success_rate", "goodput_packets_bps"]


def fec_tables(cfg: pd.DataFrame, per_input: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hamming vs uncoded at the same run, setup, guard and receiver: all inputs together (input_id ALL)
    and per input. Returns (the ALL rows, all rows)."""
    keys = ["data_source", "run_id", "setup", "guard_ms", "receiver"]
    overall = compare(cfg, keys, "fec", "none", "hamming", FEC_COMPARED)
    overall.insert(5, "input_id", "ALL")
    per = compare(per_input, keys + ["input_id"], "fec", "none", "hamming", FEC_COMPARED)
    both = pd.concat([overall, per], ignore_index=True)
    both["hamming_packet_failure_verdict"] = both["packet_failure_rate_diff_pp"].map(verdict)
    both["hamming_payload_ber_verdict"] = both["post_fec_payload_ber_diff_pp"].map(verdict)
    return overall, both


def guard_table(cfg: pd.DataFrame, baseline_guard_ms: float, target: float) -> pd.DataFrame:
    """Every configuration against the UNCODED baseline guard (30 ms) of the same setup and receiver:
    time saved and reliability change, and whether it meets the (illustrative) packet-failure target."""
    keys = ["data_source", "run_id", "setup", "receiver"]
    t = cfg[keys + ["guard_ms", "fec", "n_inputs", "file_duration_s", "airtime_s", "seconds_per_packet",
                    "parity_overhead", "useful_bitrate_bps", "goodput_packets_bps", "goodput_message_bps",
                    "packet_failure_rate", "message_success_rate", "post_fec_payload_ber", "decode_runtime_s"]].copy()
    baseline = cfg[(cfg.fec == "none") & (cfg.guard_ms == baseline_guard_ms)].set_index(keys)
    index = pd.MultiIndex.from_frame(t[keys])
    for c in ("airtime_s", "file_duration_s", "packet_failure_rate", "message_success_rate", "n_inputs"):
        t[f"baseline_{c}"] = baseline[c].reindex(index).values if len(baseline) else np.nan
    same_inputs = t.n_inputs == t.baseline_n_inputs          # compare like-for-like messages only
    t["time_saved_s"] = np.where(same_inputs, t.baseline_airtime_s - t.airtime_s, np.nan)
    t["time_saved_frac"] = ratio(t.time_saved_s, t.baseline_airtime_s)
    t["packet_failure_change_pp"] = (t.packet_failure_rate - t.baseline_packet_failure_rate) * 100
    t["message_success_change_pp"] = (t.message_success_rate - t.baseline_message_success_rate) * 100
    t["reliability_target"] = target
    meets = t.packet_failure_rate <= target
    t["meets_target"] = np.where(t.packet_failure_rate.isna(), None, meets)
    t["faster_and_meets_target"] = np.where(t.time_saved_s.isna() | t.packet_failure_rate.isna(), None,
                                            (t.time_saved_s > 0) & meets)
    return t


def setup_table(cfg: pd.DataFrame) -> pd.DataFrame:
    """Setups A/B/C at the same run, guard, code and receiver, with the best one named:
    lowest packet failure, then lowest payload BER, then highest goodput (ties are reported as ties)."""
    keys = ["data_source", "run_id", "guard_ms", "fec", "receiver"]
    t = cfg[keys + ["setup", "packets_expected", "useful_bits_compared", "post_fec_payload_ber", "pre_fec_ber",
                    "packet_failure_rate", "message_success_rate", "goodput_packets_bps"]].copy()
    best = []
    for key, d in t.groupby(keys, dropna=False):
        d = d.dropna(subset=["packet_failure_rate"])
        present = "".join(sorted(d.setup))
        if len(d) < 2:
            best.append((*key, present, "n/a (fewer than 2 setups)"))
            continue
        rank = pd.DataFrame({"setup": d.setup, "failure": d.packet_failure_rate,
                             "ber": d.post_fec_payload_ber.fillna(np.inf), "speed": -d.goodput_packets_bps.fillna(0)})
        rank = rank.sort_values(["failure", "ber", "speed"])
        top = rank.iloc[0]
        ties = rank[(rank.failure == top.failure) & (rank.ber == top.ber) & (rank.speed == top.speed)]
        best.append((*key, present, "tie " + "/".join(ties.setup) if len(ties) > 1 else top.setup))
    return t.merge(pd.DataFrame(best, columns=keys + ["setups_present", "best_setup"]), on=keys, how="left")


def receiver_tables(msgs: pd.DataFrame, packets: pd.DataFrame, issues: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """K-means vs matched filter on the SAME recording: metric differences, and per packet which receiver
    decoded it correctly. Returns (the ALL rows per recording, all rows incl. per input)."""
    keys = ["data_source", "run_id", "recording_id", "setup", "guard_ms", "fec"]
    overall = compare(aggregate(msgs, keys + ["receiver"]), keys, "receiver", "matched_filter", "kmeans", RX_COMPARED)
    overall.insert(6, "input_id", "ALL")
    counts = ["packets_both_ok", "packets_only_matched_filter_ok", "packets_only_kmeans_ok", "packets_both_failed"]
    if not packets.empty and "packet_index" in packets:
        scheduled = packets[packets.is_extra == False].dropna(subset=["packet_index"])  # noqa: E712
        ok = scheduled.pivot_table(index=keys + ["packet_index"], columns="receiver", values="packet_success", aggfunc="first")
        if {"matched_filter", "kmeans"} <= set(ok.columns):
            ok = ok.dropna(subset=["matched_filter", "kmeans"]).astype(bool)
            mf, km = ok.matched_filter, ok.kmeans
            table = pd.DataFrame(dict(zip(counts, (mf & km, mf & ~km, ~mf & km, ~mf & ~km))))
            overall = overall.merge(table.groupby(keys).sum().reset_index(), on=keys, how="left")
        if "recording_sha256" in packets and (packets.groupby(keys)["recording_sha256"].nunique() > 1).any():
            issues.append("a recording_id has different audio hashes for the two receivers; those pairs are not comparable")
    for c in counts:
        if c not in overall:
            overall[c] = np.nan
    per = compare(aggregate(msgs, keys + ["input_id", "receiver"]), keys + ["input_id"],
                  "receiver", "matched_filter", "kmeans", RX_COMPARED)
    return overall, pd.concat([overall, per], ignore_index=True)


# ---------------------------------------------------------------- figures

def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xticks(DESIGN_GUARDS)


def save(fig, out_dir, name, formats, banner):
    fig.text(0.5, 0.995, banner, ha="center", va="top", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=150)
    plt.close(fig)


def facet_vs_guard(cfg, metric, out_dir, name, title, formats, banner, percent=True):
    setups = [s for s in DESIGN_SETUPS if s in set(cfg.setup)]
    rxs = [r for r in DESIGN_RECEIVERS if r in set(cfg.receiver)]
    if not setups or not rxs:
        return
    fig, axes = plt.subplots(len(rxs), len(setups), figsize=(3.6 * len(setups), 2.8 * len(rxs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, r in enumerate(rxs):
        for j, s in enumerate(setups):
            ax = axes[i][j]
            style_axes(ax)
            for f in DESIGN_FECS:
                d = cfg[(cfg.setup == s) & (cfg.receiver == r) & (cfg.fec == f)].groupby("guard_ms")[metric].mean()
                d = d.reindex(DESIGN_GUARDS)      # missing guards stay as gaps
                y = d.values * (100 if percent else 1)
                ax.plot(d.index, y, color=FEC_COLOR[f], lw=2, marker=RX_STYLE[r]["marker"], ms=6,
                        ls=RX_STYLE[r]["ls"], label=FEC_LABEL[f])
            ax.set_title(f"setup {s} · {RX_LABEL[r]}", fontsize=9, color=TEXT)
            if i == len(rxs) - 1:
                ax.set_xlabel("guard interval (ms)", fontsize=8)
            if j == 0:
                ax.set_ylabel(title + (" (%)" if percent else ""), fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(title + " vs guard interval", fontsize=10, color=TEXT, y=0.955)
    save(fig, out_dir, name, formats, banner)


def fig_status_counts(cfg, out_dir, formats, banner):
    h = cfg[cfg.fec == "hamming"]
    setups = [s for s in DESIGN_SETUPS if s in set(h.setup)]
    rxs = [r for r in DESIGN_RECEIVERS if r in set(h.receiver)]
    if h.empty or not setups:
        return
    fig, axes = plt.subplots(len(rxs), len(setups), figsize=(3.6 * len(setups), 2.8 * len(rxs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, r in enumerate(rxs):
        for j, s in enumerate(setups):
            ax = axes[i][j]
            style_axes(ax)
            d = h[(h.setup == s) & (h.receiver == r)].groupby("guard_ms")[
                ["packets_clean", "packets_corrected", "packets_uncorrectable", "packets_missed"]].sum(min_count=1)
            bottom = np.zeros(len(d))
            for col, key in (("packets_clean", "clean"), ("packets_corrected", "corrected"),
                             ("packets_uncorrectable", "uncorrectable"), ("packets_missed", "missed")):
                v = d[col].fillna(0).values
                ax.bar(d.index, v, bottom=bottom, width=3, color=STATUS_COLOR[key], edgecolor="white", lw=1, label=key)
                bottom += v
            ax.set_title(f"setup {s} · {RX_LABEL[r]}", fontsize=9)
            if i == len(rxs) - 1:
                ax.set_xlabel("guard interval (ms)", fontsize=8)
            if j == 0:
                ax.set_ylabel("Hamming packets (count)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Hamming decoder status of every scheduled packet", fontsize=10, y=0.955)
    save(fig, out_dir, "fig_hamming_status_counts", formats, banner)


def fig_diff(comp, value_col, group_col, out_dir, name, title, ylabel, formats, banner, color_by_fec=False):
    setups = [s for s in DESIGN_SETUPS if s in set(comp.setup)]
    if comp.empty or not setups:
        return
    fig, axes = plt.subplots(1, len(setups), figsize=(3.6 * len(setups), 3), sharey=True, squeeze=False)
    for j, s in enumerate(setups):
        ax = axes[0][j]
        style_axes(ax)
        ax.axhline(0, color="#666666", lw=1)
        for gval in sorted(set(comp[group_col])):
            d = comp[(comp.setup == s) & (comp[group_col] == gval)].groupby("guard_ms")[value_col].mean().reindex(DESIGN_GUARDS)
            if color_by_fec:
                kw = {"color": FEC_COLOR[gval], "marker": "o", "ls": "-", "label": FEC_LABEL[gval]}
            else:
                kw = {"color": "#444444", **RX_STYLE[gval], "label": RX_LABEL[gval]}
            ax.plot(d.index, d.values, lw=2, ms=6, **kw)
        ax.set_title(f"setup {s}", fontsize=9)
        ax.set_xlabel("guard interval (ms)", fontsize=8)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10, y=0.93)
    save(fig, out_dir, name, formats, banner)


def fig_time(cfg, out_dir, formats, banner):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, col, lab in ((axes[0], "file_duration_s", "transmit file duration (s)"),
                         (axes[1], "seconds_per_packet", "air time per packet incl. 0.5 s gap (s)"),
                         (axes[2], "useful_bitrate_bps", "useful payload bit rate (bit/s)")):
        style_axes(ax)
        for f in DESIGN_FECS:
            d = cfg[cfg.fec == f].groupby("guard_ms")[col].mean().reindex(DESIGN_GUARDS)
            ax.plot(d.index, d.values, color=FEC_COLOR[f], lw=2, marker="o", ms=6, label=FEC_LABEL[f])
        ax.set_xlabel("guard interval (ms)", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Transmission time (physical air time, not decoding time)", fontsize=10, y=0.93)
    save(fig, out_dir, "fig_duration_vs_guard", formats, banner)


def pareto(df, x, y):
    pts = df[[x, y]].to_numpy()
    keep = []
    for i, (xi, yi) in enumerate(pts):
        if np.isnan(xi) or np.isnan(yi):
            keep.append(False)
            continue
        dominated = any((xj >= xi and yj <= yi and (xj > xi or yj < yi)) for xj, yj in pts if not (np.isnan(xj) or np.isnan(yj)))
        keep.append(not dominated)
    return np.array(keep, dtype=bool)


def short_label(r):
    return f"{r.setup}/{r.guard_ms:g}ms/{'H' if r.fec == 'hamming' else 'U'}/{'MF' if r.receiver == 'matched_filter' else 'KM'}"


def fig_scatter(cfg, out_dir, formats, banner):
    d = cfg.dropna(subset=["goodput_packets_bps", "packet_failure_rate"]).copy()
    if d.empty:
        return d
    d["pareto"] = pareto(d, "goodput_packets_bps", "packet_failure_rate")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for f in DESIGN_FECS:
        for r in DESIGN_RECEIVERS:
            e = d[(d.fec == f) & (d.receiver == r)]
            ax.scatter(e.goodput_packets_bps, e.packet_failure_rate * 100, s=50, color=FEC_COLOR[f],
                       marker=RX_STYLE[r]["marker"], edgecolor="white", lw=1.5,
                       label=f"{FEC_LABEL[f]} · {RX_LABEL[r]}")
    front = d[d.pareto].sort_values("goodput_packets_bps")
    ax.plot(front.goodput_packets_bps, front.packet_failure_rate * 100, color="#666666", lw=1, ls=":")
    # configurations at exactly the same point share one label
    for (x, y), grp in front.groupby(["goodput_packets_bps", "packet_failure_rate"]):
        names = [short_label(r) for r in grp.itertuples()]
        text = ", ".join(names) if len(names) <= 2 else f"{names[0]} and {len(names) - 1} more at this point"
        ax.annotate(text, (x, y * 100), fontsize=7, xytext=(4, 4), textcoords="offset points", color=TEXT)
    ax.set_xlabel("verified goodput: useful bits of successful packets / air time (bit/s)", fontsize=8)
    ax.set_ylabel("packet failure rate (%)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Speed vs reliability (labelled: Pareto frontier; U=uncoded, H=Hamming)", fontsize=10)
    save(fig, out_dir, "fig_speed_vs_reliability", formats, banner)
    return d


def fig_setup_bars(cfg, out_dir, formats, banner):
    metrics = ["post_fec_payload_ber", "packet_failure_rate", "message_success_rate", "goodput_packets_bps"]
    combos = [(r, f) for r in DESIGN_RECEIVERS for f in DESIGN_FECS if ((cfg.receiver == r) & (cfg.fec == f)).any()]
    if not combos:
        return
    fig, axes = plt.subplots(len(metrics), len(combos), figsize=(3.4 * len(combos), 2.5 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False)
    for i, m in enumerate(metrics):
        lab, frac = METRICS[m]
        for j, (r, f) in enumerate(combos):
            ax = axes[i][j]
            style_axes(ax)
            for k, s in enumerate(DESIGN_SETUPS):
                d = cfg[(cfg.receiver == r) & (cfg.fec == f) & (cfg.setup == s)].groupby("guard_ms")[m].mean()
                d = d.reindex(DESIGN_GUARDS)
                ax.bar(d.index + (k - 1) * 1.2, d.values * (100 if frac else 1), width=1.1,
                       color=SETUP_COLOR[s], edgecolor="white", lw=0.5, label=f"setup {s}")
                for gms in d.index[d.isna()]:      # a gap must not look like a zero
                    ax.text(gms + (k - 1) * 1.2, 0, "missing", rotation=90, fontsize=6, color="#666666",
                            ha="center", va="bottom")
            if i == 0:
                ax.set_title(f"{RX_LABEL[r]} · {FEC_LABEL[f]}", fontsize=9)
            if j == 0:
                ax.set_ylabel(lab + (" (%)" if frac else ""), fontsize=7)
            if i == len(metrics) - 1:
                ax.set_xlabel("guard interval (ms)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Frequency setups A / B / C at equal guard, receiver and code", fontsize=10, y=0.975)
    save(fig, out_dir, "fig_setup_comparison", formats, banner)


def fig_heatmaps(cfg, out_dir, formats, banner):
    for m in ("post_fec_payload_ber", "packet_failure_rate"):
        lab = METRICS[m][0]
        combos = [(r, f) for r in DESIGN_RECEIVERS for f in DESIGN_FECS]
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
        vmax = np.nanmax(cfg[m].values * 100) if cfg[m].notna().any() else 1
        vmax = vmax if vmax > 0 else 1
        for ax, (r, f) in zip(axes.ravel(), combos):
            d = cfg[(cfg.receiver == r) & (cfg.fec == f)]
            grid = np.full((3, 4), np.nan)
            ns = np.full((3, 4), np.nan)
            den = "useful_bits_compared" if m == "post_fec_payload_ber" else "packets_expected"
            for _, row in d.iterrows():
                if row.setup in DESIGN_SETUPS and row.guard_ms in DESIGN_GUARDS:
                    a, b = DESIGN_SETUPS.index(row.setup), DESIGN_GUARDS.index(row.guard_ms)
                    grid[a, b] = row[m] * 100
                    ns[a, b] = row[den]
            ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            for a in range(3):
                for b in range(4):
                    if np.isnan(ns[a, b]):
                        ax.text(b, a, "missing", ha="center", va="center", fontsize=7, color="#666666")
                    else:
                        v = grid[a, b]
                        txt = "n/a" if np.isnan(v) else f"{v:.2f}%"
                        ax.text(b, a, f"{txt}\nn={int(ns[a, b])}", ha="center", va="center", fontsize=7,
                                color="white" if (not np.isnan(v) and v > 0.6 * vmax) else TEXT)
            ax.set_xticks(range(4), [f"{g:g} ms" for g in DESIGN_GUARDS], fontsize=8)
            ax.set_yticks(range(3), [f"setup {s}" for s in DESIGN_SETUPS], fontsize=8)
            ax.set_title(f"{RX_LABEL[r]} · {FEC_LABEL[f]}", fontsize=9)
        fig.suptitle(f"{lab} (%) by setup and guard; n = " +
                     ("payload bits compared" if m == "post_fec_payload_ber" else "scheduled packets"), fontsize=10, y=0.955)
        save(fig, out_dir, f"fig_heatmap_{m}", formats, banner)


# ---------------------------------------------------------------- summary text

def fmt_pct(v, digits=2):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{digits}f}%"


def fmt_num(v, digits=1):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def rate_with_counts(row, num: str, den: str, digits: int = 2) -> str:
    # "12.50% (17/136)", or n/a when the condition is missing
    if row is None or not row[den]:
        return "n/a"
    return f"{fmt_pct(row[num] / row[den], digits)} ({int(row[num])}/{int(row[den])})"


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_summary(path, ctx):
    cfg, fec_cfg, guard_cmp, setup_cmp, rx_cfg, missing, issues = (ctx[k] for k in
                                                                   ("cfg", "fec_cfg", "guard_cmp", "setup_cmp", "rx_cfg", "missing", "issues"))
    L = ["# Experiment analysis summary", ""]
    L.append(f"Data source(s): **{', '.join(ctx['sources'])}**. " + ctx["source_note"])
    L.append(f"Generated from {ctx['n_files']} message result file(s), {ctx['n_rows']} receiver×message rows, "
             f"{cfg[['setup', 'guard_ms', 'fec']].drop_duplicates().shape[0]} of 24 transmitter configurations, "
             f"runs: {', '.join(sorted(set(cfg.run_id)))}. Filters: {ctx['filters'] or 'none'}.")
    L.append("")
    max_rec = int(cfg.n_recordings.max()) if len(cfg) else 0
    if max_rec <= 1:
        L.append("Only one recording per configuration: every difference below is a single observation; "
                 "no variability or significance can be estimated. Bits and packets within one recording are "
                 "correlated, so they are not independent trials.")
    else:
        L.append(f"Up to {max_rec} recordings per configuration; the min/max/sd columns in configuration_summary.csv "
                 "show the spread between recordings. No significance tests are done.")
    L += ["", "## Data completeness", ""]
    L.append(f"- Missing configurations or inputs: {len(missing)} (configuration × receiver) entries, see `missing_conditions.csv`.")
    n_missing_cfg = (missing.status == "missing configuration").sum() if len(missing) else 0
    L.append(f"- Entirely missing (configuration × receiver): {n_missing_cfg}.")
    L.append(f"- Data issues (duplicates, invalid denominators): {len(issues)}" + (":" if issues else "."))
    L += [f"  - {i}" for i in issues[:30]]
    if len(issues) > 30:
        L.append(f"  - ... {len(issues) - 30} more in data_issues.txt")

    L += ["", "## A. Does Hamming(72,64) improve reliability?", ""]
    # pool only conditions observed with BOTH codes, so the two columns cover the same setups and inputs
    m = ctx["msgs"]
    pk = ["data_source", "run_id", "setup", "guard_ms", "receiver", "input_id"]
    both = m.groupby(pk)["fec"].transform("nunique") == 2
    n_unmatched = int((~both).sum())
    L.append("Pooled over setups (sums of counts, per receiver and guard), using only conditions observed with both "
             "codes" + (f" ({n_unmatched} unmatched receiver×message rows left out)" if n_unmatched else "") +
             ". Packet failure counts missed, uncorrectable and wrong packets against all scheduled packets.")
    L.append("")
    pooled = aggregate(m[both], ["receiver", "guard_ms", "fec"]) if both.any() else aggregate(m.iloc[:0], ["receiver", "guard_ms", "fec"])
    rows = []
    for (r, gms), d in pooled.groupby(["receiver", "guard_ms"]):
        none = d[d.fec == "none"].iloc[0] if (d.fec == "none").any() else None
        ham = d[d.fec == "hamming"].iloc[0] if (d.fec == "hamming").any() else None
        rows.append({"receiver": RX_LABEL.get(r, r), "guard": f"{gms:g} ms",
                     "packet failure uncoded": rate_with_counts(none, "packets_failed", "packets_expected"),
                     "packet failure Hamming": rate_with_counts(ham, "packets_failed", "packets_expected"),
                     "payload BER uncoded": rate_with_counts(none, "useful_bit_errors", "useful_bits_compared", 3),
                     "payload BER Hamming": rate_with_counts(ham, "useful_bit_errors", "useful_bits_compared", 3),
                     "Hamming corrected / uncorrectable": "n/a" if ham is None or pd.isna(ham.packets_corrected)
                     else f"{int(ham.packets_corrected)} / {int(ham.packets_uncorrectable)}"})
    L.append(md_table(pd.DataFrame(rows)))
    if len(fec_cfg):
        paired = fec_cfg[fec_cfg.paired]
        v = paired["packet_failure_rate_diff_pp"].map(verdict)
        L.append(f"Matched Hamming-vs-uncoded comparisons (same run, setup, guard, receiver; all inputs): {len(paired)}. "
                 f"Hamming had a lower packet failure rate in {(v == 'better').sum()}, higher in {(v == 'worse').sum()}, "
                 f"equal in {(v == 'same').sum()}.")
        worse = paired[v == "worse"]
        if len(worse):
            L.append("Conditions where Hamming was worse (packet failure, percentage points):")
            L += [f"- setup {r.setup}, {r.guard_ms:g} ms, {RX_LABEL.get(r.receiver, r.receiver)}: "
                  f"{r.packet_failure_rate_diff_pp:+.2f} pp" for r in worse.itertuples()]
    h = cfg[cfg.fec == "hamming"]
    if len(h) and h.packets_uncorrectable.notna().any():
        L.append(f"\nHamming status over all coded packets: {int(h.packets_clean.sum())} clean, "
                 f"{int(h.packets_corrected.sum())} corrected, {int(h.packets_uncorrectable.sum())} detected uncorrectable, "
                 f"{int(h.packets_missed.sum())} missed; {int(h.packets_wrong_undetected.sum())} accepted packets were still "
                 "wrong (miscorrected or undetected errors).")

    L += ["", "## B. Time and the speed–reliability trade-off", ""]
    tt = cfg.groupby(["guard_ms", "fec"]).agg(file_s=("file_duration_s", "mean"), s_per_packet=("seconds_per_packet", "mean"),
                                              rate=("useful_bitrate_bps", "mean")).reset_index()
    L.append(md_table(pd.DataFrame({"guard": tt.guard_ms.map(lambda g: f"{g:g} ms"), "code": tt.fec.map(FEC_LABEL),
                                    "file duration (s)": tt.file_s.map(fmt_num),
                                    "air time per packet (s)": tt.s_per_packet.map(lambda v: fmt_num(v, 3)),
                                    "useful bit rate (bit/s)": tt.rate.map(fmt_num)})))
    target = ctx["target"]
    L.append(f"Reliability target (illustrative, set with --reliability-target): packet failure rate ≤ {100 * target:g}%.")
    cand = guard_cmp[(guard_cmp.fec == "hamming") & (guard_cmp.guard_ms < ctx["baseline_guard"])]
    ok = cand[cand.faster_and_meets_target == True]  # noqa: E712
    if len(cand) == 0:
        L.append(f"No Hamming configuration with a guard below {ctx['baseline_guard']:g} ms could be compared with the uncoded "
                 f"{ctx['baseline_guard']:g} ms baseline.")
    else:
        L.append(f"Hamming with a guard shorter than {ctx['baseline_guard']:g} ms vs uncoded {ctx['baseline_guard']:g} ms, per setup and receiver:")
        L.append("")
        L.append(md_table(pd.DataFrame({
            "setup": cand.setup, "receiver": cand.receiver.map(lambda r: RX_LABEL.get(r, r)),
            "guard": cand.guard_ms.map(lambda g: f"{g:g} ms"),
            "time saved": [f"{fmt_num(a)} s ({fmt_pct(b, 1)})" for a, b in zip(cand.time_saved_s, cand.time_saved_frac)],
            "packet failure": [f"{fmt_pct(a)} vs {fmt_pct(b)}" for a, b in zip(cand.packet_failure_rate, cand.baseline_packet_failure_rate)],
            "meets target": cand.meets_target})))
        if len(ok):
            L.append(f"{len(ok)} of these are faster than the baseline AND meet the illustrative target. "
                     + ("With one recording per configuration this is an observation, not a proven winner." if max_rec <= 1 else ""))
        else:
            L.append("None of them is faster while meeting the illustrative target (or evidence is missing).")
    sc = ctx["scatter"]
    if sc is not None and len(sc):
        front = sc[sc.pareto].sort_values("goodput_packets_bps", ascending=False)
        L.append("\nPareto frontier (higher goodput, lower packet failure; none of them is beaten on both):")
        L += [f"- {short_label(r)}: goodput {r.goodput_packets_bps:.1f} bit/s, packet failure {fmt_pct(r.packet_failure_rate)}"
              for r in front.itertuples()]
        feasible = sc[sc.packet_failure_rate <= target].sort_values("goodput_packets_bps", ascending=False)
        if len(feasible):
            b = feasible.iloc[0]
            L.append(f"\nHighest goodput under the illustrative target: {short_label(b)} "
                     f"({b.goodput_packets_bps:.1f} bit/s, packet failure {fmt_pct(b.packet_failure_rate)}).")
        low = sc.sort_values(["packet_failure_rate", "goodput_packets_bps"], ascending=[True, False]).iloc[0]
        L.append(f"Lowest packet failure rate: {short_label(low)} ({fmt_pct(low.packet_failure_rate)}, "
                 f"{low.goodput_packets_bps:.1f} bit/s).")

    L += ["", "## C. Frequency setups", ""]
    if len(setup_cmp):
        best = setup_cmp.drop_duplicates(["data_source", "run_id", "guard_ms", "fec", "receiver"])
        counts = best.best_setup.value_counts()
        L.append("Best setup per (guard, code, receiver): lowest packet failure, then lowest payload BER, then highest goodput. "
                 + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ".")
        L.append("")
        L.append(md_table(pd.DataFrame({"guard": best.guard_ms.map(lambda g: f"{g:g} ms"), "code": best.fec.map(FEC_LABEL),
                                        "receiver": best.receiver.map(lambda r: RX_LABEL.get(r, r)),
                                        "setups compared": best.setups_present, "best": best.best_setup})))

    L += ["## D. Receivers (same recordings)", ""]
    if len(rx_cfg):
        L.append("Paired on the same recording, configuration and packet. mf = matched filter, km = K-means.")
        L.append("")
        L.append(md_table(pd.DataFrame({
            "setup": rx_cfg.setup, "guard": rx_cfg.guard_ms.map(lambda g: f"{g:g} ms"), "code": rx_cfg.fec.map(FEC_LABEL),
            "packet failure mf": rx_cfg.packet_failure_rate_matched_filter.map(fmt_pct),
            "packet failure km": rx_cfg.packet_failure_rate_kmeans.map(fmt_pct),
            "only mf ok": rx_cfg.packets_only_matched_filter_ok.map(lambda v: "n/a" if pd.isna(v) else int(v)),
            "only km ok": rx_cfg.packets_only_kmeans_ok.map(lambda v: "n/a" if pd.isna(v) else int(v))})))
    else:
        L.append("No recording was decoded by both receivers.")

    L += ["## Limitations", "",
          "- SECDED corrects one wrong bit per 72-bit codeword and detects two. A wrong 4-FSK tone can flip two bits "
          "(e.g. tone 0 ↔ 3), which is detected but not corrected; three or more wrong bits can be miscorrected. "
          "Missed packets (no chirp detected) cannot be recovered by the code.",
          "- There is no in-band message ID or length: packets are attributed to messages by their timing "
          "relative to the manifest schedule (see experiment.py align_starts).",
          "- The K-means receiver needs all four tones in the recording and clusters the whole recording at once.",
          "- A zero error count means no error was observed in that many bits, not that the true BER is zero; "
          "`payload_ber_zero_upper95_approx` is a rough rule-of-three bound that assumes independent bits.",
          "- Rates use air time (packets plus their 0.5 s gaps); file setup and handling time is not included.",
          ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--setup", nargs="+", choices=DESIGN_SETUPS)
    p.add_argument("--receiver", nargs="+", choices=DESIGN_RECEIVERS)
    p.add_argument("--fec", nargs="+", choices=DESIGN_FECS)
    p.add_argument("--guard-ms", nargs="+", type=float)
    p.add_argument("--input-id", nargs="+")
    p.add_argument("--run-id", nargs="+")
    p.add_argument("--data-source", nargs="+",
                   help="pool_recording, digital_loopback or synthetic_fixture; required if the results mix them")
    p.add_argument("--reliability-target", type=float, default=0.05,
                   help="illustrative maximum packet failure rate (default 0.05)")
    p.add_argument("--baseline-guard-ms", type=float, default=30.0)
    p.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    args = p.parse_args(argv)

    issues: list[str] = []
    msgs, packets, summaries = load(args.results_dir, issues)
    sources = sorted(set(msgs.data_source))
    if len(sources) > 1 and not args.data_source:
        raise SystemExit(f"the results mix data sources {sources}; choose with --data-source (never pool them)")
    msgs, packets, summaries = (apply_filters(d, args) for d in (msgs, packets, summaries))
    if msgs.empty:
        raise SystemExit("no results left after filtering")
    sources = sorted(set(msgs.data_source))
    os.makedirs(args.output_dir, exist_ok=True)
    if sources == ["pool_recording"]:
        banner, note = "pool recordings", "These are scored physical recordings."
    else:
        banner = " + ".join(s.upper().replace("_", " ") for s in sources) + " — NOT pool measurements"
        note = "**These results are NOT physical pool measurements** and must not be reported as such."

    input_ids = list(dict.fromkeys(msgs.sort_values("message_index").input_id)) if "message_index" in msgs else sorted(set(msgs.input_id))
    cfg = config_table(msgs, summaries, len(input_ids))
    cfg.to_csv(os.path.join(args.output_dir, "configuration_summary.csv"), index=False)

    per_input = aggregate(msgs, ["data_source", "run_id", "setup", "guard_ms", "fec", "receiver", "input_id"])
    per_input.to_csv(os.path.join(args.output_dir, "per_input_results.csv"), index=False)

    missing = missing_design(msgs, input_ids)
    missing.to_csv(os.path.join(args.output_dir, "missing_conditions.csv"), index=False)

    fec_cfg, fec_all = fec_tables(cfg, per_input)
    fec_all.to_csv(os.path.join(args.output_dir, "fec_comparison.csv"), index=False)
    guard_cmp = guard_table(cfg, args.baseline_guard_ms, args.reliability_target)
    guard_cmp.to_csv(os.path.join(args.output_dir, "guard_time_comparison.csv"), index=False)
    setup_cmp = setup_table(cfg)
    setup_cmp.to_csv(os.path.join(args.output_dir, "frequency_setup_comparison.csv"), index=False)
    rx_cfg, rx_all = receiver_tables(msgs, packets, issues)
    rx_all.to_csv(os.path.join(args.output_dir, "receiver_comparison.csv"), index=False)

    with open(os.path.join(args.output_dir, "data_issues.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(issues) + ("\n" if issues else "no issues\n"))

    # figures
    fm = args.formats
    facet_vs_guard(cfg, "post_fec_payload_ber", args.output_dir, "fig_payload_ber_vs_guard", "post-FEC payload BER", fm, banner)
    facet_vs_guard(cfg, "pre_fec_ber", args.output_dir, "fig_pre_fec_ber_vs_guard", "pre-FEC coded-bit BER", fm, banner)
    facet_vs_guard(cfg, "packet_failure_rate", args.output_dir, "fig_packet_failure_vs_guard", "packet failure rate", fm, banner)
    facet_vs_guard(cfg, "message_success_rate", args.output_dir, "fig_message_success_vs_guard", "complete-message success", fm, banner)
    facet_vs_guard(cfg, "packet_detection_rate", args.output_dir, "fig_detection_vs_guard", "packet detection rate", fm, banner)
    facet_vs_guard(cfg, "goodput_packets_bps", args.output_dir, "fig_goodput_vs_guard",
                   "verified goodput (bit/s)", fm, banner, percent=False)
    fig_status_counts(cfg, args.output_dir, fm, banner)
    fig_diff(fec_cfg[fec_cfg.paired], "packet_failure_rate_diff_pp", "receiver", args.output_dir, "fig_fec_effect",
             "Hamming minus uncoded: packet failure rate (below 0 = Hamming better)", "difference (percentage points)", fm, banner)
    fig_time(cfg, args.output_dir, fm, banner)
    scatter = fig_scatter(cfg, args.output_dir, fm, banner)
    fig_setup_bars(cfg, args.output_dir, fm, banner)
    fig_heatmaps(cfg, args.output_dir, fm, banner)
    rxp = rx_cfg[rx_cfg.paired]
    fig_diff(rxp, "packet_failure_rate_diff_pp", "fec", args.output_dir, "fig_receiver_difference",
             "K-means minus matched filter, same recordings: packet failure rate", "difference (percentage points)",
             fm, banner, color_by_fec=True)

    filters = ", ".join(f"{k}={v}" for k, v in vars(args).items()
                        if k in ("setup", "receiver", "fec", "guard_ms", "input_id", "run_id", "data_source") and v)
    write_summary(os.path.join(args.output_dir, "analysis_summary.md"), {
        "cfg": cfg, "fec_cfg": fec_cfg, "guard_cmp": guard_cmp, "setup_cmp": setup_cmp, "rx_cfg": rx_cfg,
        "missing": missing, "issues": issues, "sources": sources, "source_note": note, "msgs": msgs,
        "n_files": msgs.source_file.nunique(), "n_rows": len(msgs), "filters": filters, "target": args.reliability_target,
        "baseline_guard": args.baseline_guard_ms, "scatter": scatter})
    print(f"wrote tables, figures and analysis_summary.md to {args.output_dir} "
          f"({len(msgs)} rows, data source {', '.join(sources)}, {len(issues)} data issue(s))")


if __name__ == "__main__":
    main()
