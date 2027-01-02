# Code map

What each file is for, and what each function in it does. The original files are marked *(original)*; their new
parts are marked **new**. In every original function, the optional `proto` argument is new. Leaving it out gives
the original behavior.

## How the pieces fit

```
params.py ──► protocol.py ──► transmitter.py ──► WAV ──► (pool) ──► recording
  settings     one config:        text → bits → [fec.py] → tones
               setup, guard,
               code, lengths      receiver.py: recording → tones → bits → [fec.py] → data bits
                                  play.py:       plays + prints both receivers (lab demo)
inputs.tsv ─► inputs.py ─────────► transmitter.py --experiment ─► experiment/<run>/tx/*_tx.wav + *_manifest.json
                                  experiment.py score:  recordings + manifests → *_packets/_messages/_summary.csv
                                  analyze_experiment.py: those CSVs → tables, figures, analysis_summary.md
```

---

## `params.py` *(original)*: all the settings

No functions. It holds the sample rate (62 500 Hz), the three frequency setups, the timing (chirp 50 ms, 50 ms
silence, tone 10 ms, **guard 20 ms**, 0.5 s between packets), 64 bits per packet, the default messages and the
detection threshold. When it is imported it reads the setup letter (`A`/`B`/`C`) from the command line.
**New:** `silence_between_messages = 1.0`, used only in the experiment files.

## `protocol.py` **new**: one configuration's packet format

A `Protocol` holds a setup, a guard interval and a code, and works out every length from them, so the
transmitter and the receiver always agree.

| Function | What it does |
|---|---|
| `validate_guard_ms(ms)` | Checks a guard interval: a finite number, at least 0, at most 1000 ms. Raises `ValueError` otherwise. |
| `guard_ms_to_samples(ms)` | Converts ms to samples, rounding half up. This is the only place rounding is defined (5 ms → 313). |
| `guard_label(ms)` | Gives the guard as it appears in file names: `5` → `005`, `2.5` → `002p5`. |
| `class Protocol(setup, guard_samples, fec, guard_ms)` | A frozen record of one configuration. It checks its own values when created. |
| `.chirp_f1`, `.chirp_f2`, `.tone_freqs` | The setup's chirp band and its four tone frequencies. |
| `.data_bits` / `.coded_bits` / `.n_tones` | 64 data bits; 64 or 72 bits sent; 32 or 36 tones per packet. |
| `.sample_rate`, `.chirp_samples`, `.after_chirp_samples`, `.tone_samples`, `.between_packets_samples` | The fixed parts in samples, computed with the original `int(seconds × rate)`. |
| `.first_tone_offset` | Samples from the start of the chirp to the first tone. |
| `.slot_step` | Samples from one tone's start to the next tone's start (tone + guard). |
| `.packet_samples` | The length of a whole packet in samples. It includes the last guard, as the original did. |
| `.guard_ms_actual` | The guard interval actually produced, in ms (e.g. 5.008). |
| `.is_legacy` | True for the original configuration (20 ms guard, no code). |
| `.label` | The configuration's name, e.g. `setup_A_guard_005ms_fec_hamming`. |
| `.describe()` | All of the above as a dictionary, written into the manifests. |
| `legacy_guard_samples()` | The original guard in samples, from the original expression (1250). |
| `legacy_protocol(setup)` | The original configuration. This is what every `proto=None` means. |
| `make_protocol(setup, guard_ms, fec)` | Builds a configuration from the command-line values. `guard_ms=None` means the original 20 ms, while `0` means no guard. |
| `argparse_guard_ms(text)` | Reads `--guard-ms` for argparse and gives a clear error for bad values. |
| `add_protocol_arguments(parser)` | Adds `--guard-ms` and `--fec` to a command-line parser. Both the transmitter and `play.py` use it. |

## `fec.py` **new**: extended Hamming(72,64) SECDED

Codeword = 64 data bits unchanged, then parity bits p1, p2, p4, …, p64, then one overall parity bit. The module
docstring gives the exact bit positions.

| Function | What it does |
|---|---|
| `class DecodeResult` | The decoder's answer: the 64 data bits, the status (`clean`, `corrected` or `uncorrectable`), the syndrome, and which bit was flipped. |
| `_as_bits(bits, n)` | Checks that the input is exactly *n* zeros and ones. |
| `encode(data)` | Turns 64 data bits into a 72-bit codeword. |
| `syndrome(word)` | The Hamming position that the parity checks point to. It is 0 when all checks pass. |
| `decode(word)` | Corrects one wrong bit, or flags two wrong bits as `uncorrectable`. When a packet is uncorrectable, its data is left as received. |
| `encode_packets(packets)` | Runs `encode` on every row of an (n, 64) array. |
| `decode_packets(words)` | Runs `decode` on every codeword. |

## `inputs.py` **new**: reading `ID<TAB>MESSAGE` files

| Function | What it does |
|---|---|
| `class InputsError` | The error raised for a bad inputs file. |
| `validate_records(records)` | Checks (id, message) pairs: IDs must be non-empty, unique, and made of letters, digits, `_` and `-`. Messages must be non-empty printable ASCII. This is also the list-based API. |
| `parse_inputs(text)` | Splits each line at its first tab and keeps the message exactly as written. It accepts LF or CRLF line endings and skips blank lines. |
| `read_inputs_file(path)` | Reads and checks a file, for example `inputs.tsv` (the ten experiment messages). |

## `transmitter.py` *(original)*: text to sound

| Function | What it does |
|---|---|
| `text_to_bits(text)` | Turns each character into 8 ASCII bits, most significant bit first. |
| `make_bits(message)` | Pads the text with spaces to a multiple of 8 characters, then gives one row of 64 bits per packet. |
| `encode_bits(data, proto)` **new** | Gives the bits that are actually sent: the data itself, or its Hamming codewords. |
| `silence(length)` | Zeros for *length* seconds. |
| `make_chirp(proto)` | The rising chirp that marks the start of a packet. |
| `make_tone(freq, proto)` | One tone. |
| `make_packet(bits, proto)` | Chirp, silence, then each pair of bits as a tone followed by its guard silence. |
| `make_signal(all_bits, proto)` | All the packets, with 0.5 s of silence before, between and after them. |
| `to_int16(x)` | Scales to 80 % of full scale and converts to 16-bit samples, as before. |
| `write_new_wav(name, x)` **new** | Writes a WAV, but refuses to replace an existing file that has different content. |
| `_sha256(path)` **new** | Computes a file hash. |
| `legacy_main()` **new (original code moved)** | The original program: writes the messages of `params.py` to `lab_files/`. |
| `main()` **new** | Reads the command line. Without new flags it runs `legacy_main()`. With `--guard-ms`, `--fec` or `--inputs-file` it writes files with the settings in their names. With `--experiment` it calls `experiment.generate_experiment`. |

## `receiver.py` *(original)*: sound to bits

| Function | What it does |
|---|---|
| `packet_length(proto)` | The duration of a packet, in seconds. |
| `bandpass(y, proto)` | Keeps only the chirp and tone frequencies (401-tap FIR filter). |
| `chirp_match(y, proto)` | How similar each point of the recording is to the chirp, from 0 to 1, at any volume. |
| `find_packet_starts(y, proto)` | The peaks of the chirp match above 0.3, at least one packet apart. |
| `get_slots(y, start, proto)` | Cuts out the windows of a packet's 32 or 36 tones. |
| `tone_energies(slots, proto)` | The energy of every window at each of the four tone frequencies. |
| `matched_filter_tones(slots, proto)` | **Receiver 1:** picks the tone with the most energy. |
| `clustering_tones(slots, proto)` | **Receiver 2:** sorts the windows into 4 groups with K-means. The group with the lowest frequency is tone 0. |
| `tones_to_bits(tones)` | Turns each tone back into its 2 bits. |
| `receive(y, find_tones, proto)` | The whole pipeline. Gives (start, hard-decision bits) for every packet: 64 bits, or 72 with Hamming. |
| `class DecodedPacket` **new** | One packet after decoding: its start, its bits before correction, its 64 data bits after correction, and its status. |
| `decode_fec(bits, proto)` **new** | Runs the Hamming decoder on the demodulator's decisions (status `n/a` without a code). |
| `receive_decoded(y, find_tones, proto)` **new** | Runs `receive` and then `decode_fec` on every packet. Both receivers use the same decoder. |

## `play.py` *(original)*: lab demo

Plays a recording (Windows only) and prints what both receivers decoded, in color.
**New:** the flags `--guard-ms`, `--fec` and `--inputs-file`. With `--fec hamming` it also prints each packet's status.

| Function | What it does |
|---|---|
| `load(path)` | Reads a WAV: first channel, trailing zeros removed, resampled to 62.5 kHz, normalized. |
| `play(y)` | Plays the audio and waits until it ends. |
| `closest(bits)` | The sent packet most similar to the received one. It is used only to color the printout, never for scoring. |
| `colored_text(bits, sent)` | Prints correct characters in green and wrong ones in red. |

## `experiment.py` **new**: the 24-file experiment, then decoding and scoring

| Function | What it does |
|---|---|
| `experiment_protocols()` | The 24 configurations: setups A/B/C × guards 0/5/15/30 ms × code none/hamming. |
| `bits_str(bits)` | Writes bits as a `"0101…"` string for the manifest. |
| `build_experiment_signal(records, proto)` | Joins all the messages into one signal and builds its manifest: message boundaries, each packet's start sample, its data bits and its sent bits. |
| `sha256_file(path)` | Computes a file hash. |
| `generate_experiment(inputs_file, dir, run_id)` | Writes the 24 `*_tx.wav` files and their `*_manifest.json` files, plus `experiment_plan.csv` and a copy of the inputs. It refuses to overwrite anything. |
| `load_recording(path)` | Reads a recording, the same way as `play.load`. |
| `protocol_from_manifest(manifest)` | Rebuilds the configuration, which is the only thing the receiver is told. |
| `_distance_to_nearest(d, predicted)` | For each predicted start, the distance to the closest detection. |
| `_best_offset(d, e, tol)` | The recording offset that lines up the most scheduled packets with detections. |
| `_fit_drift(d, e, offset, tol)` | Fits a small clock difference between the playing and recording sound cards. |
| `align_starts(detected, expected, tol)` | Pairs detected packets with scheduled packets **by time only**. Unpaired scheduled packets are missed; unpaired detections are extra. |
| `escape_text(text)` | Makes decoded text safe for CSV: `\\`, `\xNN`, and `\?` for the characters of a missed packet. |
| `bits_to_chars(bits)` | Turns 64 data bits into 8 characters. |
| `ratio(num, den)` | Divides, giving None when the denominator is 0. |
| `to_bit_array(text)` | Turns a `"0101…"` string into an array. |
| `score_packet(truth, packet, fec_on)` | Scores one scheduled packet: whether it was detected, its status, its errors in code, data, useful and padding bits, and whether it succeeded. |
| `score_message(message, rows, chars, air, fec_on)` | Scores one message: its packet totals, decoded text, success, air time and rates. |
| `score_decoded(manifest, decoded, receiver, meta, tol)` | Scores one receiver on one recording: packet rows, message rows and a summary row. |
| `summarize(rows, fec_on)` | Adds up packet rows into counts and rates. Every rate keeps its own denominator. |
| `write_csv(path, rows)` | Writes a list of dictionaries, with empty cells for missing values. |
| `score_recording(recording, manifest, results_dir, source)` | Decodes one recording with both receivers and writes `*_packets.csv`, `*_messages.csv`, `*_summary.csv` and `*_decode.json`. |
| `find_pairs(run_dir, recordings_dir, pattern)` | Matches each recording to its manifest by name and lists the configurations that have no recording. |
| `main()` | The command line: `score` for pool recordings and `loopback` for the transmit files themselves. |

## `analyze_experiment.py` **new**: tables, figures and summary (standalone)

It reads only the CSV files that `experiment.py` writes, and never imports the transmitter or the receiver.

| Function | What it does |
|---|---|
| `to_bool(s)` | Reads `True` / `False` cells. |
| `read_all(dir, pattern)` | Reads every matching CSV under a folder, including subfolders. |
| `load(dir, issues)` | Loads all results, removes rows with invalid denominators, and drops duplicates. Each one is reported in `issues`. |
| `apply_filters(df, args)` | Applies `--setup`, `--receiver`, `--fec`, `--guard-ms`, `--input-id`, `--run-id` and `--data-source`. |
| `ratio(num, den)` | Divides column by column, giving NaN when the denominator is 0. |
| `aggregate(msgs, keys)` | Sums the counts per group, then computes the rates from those sums (never averages of rates). |
| `config_table(msgs, summaries, n_inputs)` | One row per configuration × receiver. Gives `configuration_summary.csv`. |
| `missing_design(msgs, input_ids)` | Every configuration, receiver or input of the 24-configuration design that has no data. Gives `missing_conditions.csv`. |
| `compare(agg, keys, col, a, b, metrics)` | Puts two groups side by side with their differences (percentage points) and relative changes. |
| `verdict(diff)` | Labels a difference as better, worse, same or n/a. |
| `fec_tables(cfg, per_input)` | Hamming vs uncoded, overall and per input. Gives `fec_comparison.csv`. |
| `guard_table(cfg, baseline, target)` | Every configuration vs uncoded 30 ms: time saved, reliability change and whether it meets the target. Gives `guard_time_comparison.csv`. |
| `setup_table(cfg)` | Compares setups A/B/C and names the best per setting. Gives `frequency_setup_comparison.csv`. |
| `receiver_tables(msgs, packets, issues)` | K-means vs matched filter on the same recordings, including which packets only one of them got right. Gives `receiver_comparison.csv`. |
| `style_axes`, `save` | Shared figure styling, and saving with the data-source banner. |
| `facet_vs_guard(cfg, metric, …)` | Draws a metric against guard interval: one panel per setup × receiver, one line per code. |
| `fig_status_counts` | Draws bars of Hamming packets: clean, corrected, uncorrectable and missed. |
| `fig_diff` | Draws a difference (Hamming − uncoded, or K-means − matched filter) against guard interval. |
| `fig_time` | Draws file duration, air time per packet and useful bit rate against guard interval. |
| `pareto(df, x, y)`, `short_label(row)` | Finds the configurations that no other one beats on both speed and reliability, and gives their short labels. |
| `fig_scatter` | Draws speed against reliability, with the Pareto frontier labelled. |
| `fig_setup_bars`, `fig_heatmaps` | Compare setups A/B/C: grouped bars, and setup × guard heatmaps that show n. |
| `fmt_pct`, `fmt_num`, `rate_with_counts`, `md_table` | Format text for the summary. |
| `write_summary(path, ctx)` | Writes `analysis_summary.md` from the computed tables only. |
| `main()` | The command line: loads, filters, writes all tables, figures and the summary. |

## `tests/`

| File | What it checks |
|---|---|
| `test_legacy.py` | Without flags, the transmitter WAVs, the receiver results on all lab recordings and the `play.py` printouts are identical to the original code's (`tests/data/legacy_baseline.json`). |
| `test_fec.py` | Round trips; all 72 single-bit errors are corrected; all 2556 double-bit errors are detected; layout and parity; bad input is rejected. |
| `test_protocol.py` | Guard samples for 0/5/15/20/30 ms, a zero guard really being zero, invalid values, and transmitter/receiver agreement for every guard and code. |
| `test_inputs.py` | `inputs.tsv` content, the first-tab split, line endings, any number of records, and malformed files. |
| `test_experiment.py` | The 24 files and manifests, no overwriting, reproducible ground truth, full loopback of all 24 configurations, corrupted codewords through the receiver, alignment with missed and extra packets, the same audio for both receivers, and that decoding never sees the manifest bits. |
| `test_analysis.py` | The analysis on a synthetic fixture with known answers: pooled BER, missed and uncorrectable packets, zero errors, a missing configuration, unequal lengths, duplicates, mixed data sources and filters. |
| `helpers/rx_fingerprint.py` | Runs the legacy receiver and prints a fingerprint of its results. |
| `helpers/winsound.py` | A silent stand-in for `winsound`, so `play.py` can be tested. |
| `helpers/synthetic_results.py` | The **synthetic** results fixture (labelled `synthetic_fixture`; it is not experiment data). |
