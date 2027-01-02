# Underwater acoustic communication, with Hamming error correction

This is the project README extended with the optional guard-interval, Hamming(72,64) and experiment
features. The original `README.md` is unchanged and still describes the default behavior. For a map of every
file and function see `CODE_MAP.md`.

> **Status:** the pool recordings of the 24-configuration experiment have **not been made yet**. Everything
> here was checked with clean digital loopback, computer-simulated channels and a synthetic results fixture,
> none of which are pool measurements.

Sends short text messages through water as sound, with one transmitter and one receiver.

| File | Job |
|---|---|
| `params.py` | all the parameters |
| `transmitter.py` | text to sound |
| `receiver.py` | sound to bits |
| `play.py` | plays a recording and prints what both versions of the receiver got |
| `protocol.py` | packet format and timing for a chosen setup, guard interval and error correction (new, optional) |
| `fec.py` | extended Hamming(72,64) error correction (new, optional) |
| `inputs.py`, `inputs.tsv` | reading `ID<TAB>MESSAGE` files; the ten experiment messages (new) |
| `experiment.py` | decodes and scores the recordings of the FEC × guard experiment (new) |
| `analyze_experiment.py` | tables, figures and a summary from the scored results (new, standalone) |
| `tests/` | unit and regression tests (new) |

## The signal

A message is split into packets of 64 bits (8 characters). Each packet looks like this:

```
chirp (50 ms) | silence (50 ms) | tone (10 ms) | silence (20 ms) | tone | silence | ...
```

**Chirp.** Marks the start of the packet. Its frequency rises from $f_1$ to $f_2$ during $T_c = 50$ ms:

$$s(t) = \sin\left(2\pi\left(f_1 t + \frac{f_2 - f_1}{2T_c}t^2\right)\right)$$

**Tones.** Every tone carries 2 bits, so a packet has 32 tones:

| Bits | 00 | 01 | 10 | 11 |
|---|---|---|---|---|
| Tone | 0 | 1 | 2 | 3 |

The silence after each tone lets the echoes fade before the next one. One tone and its silence take 30 ms, so during the tones the rate is $2 / 0.03 \approx 67$ bits per second. A whole packet, with its chirp, takes 1.06 s, which gives $64 / 1.06 \approx 60$ bits per second. There is also a 0.5 s pause before, between and after the packets, so all of `HELLO` takes 3.6 s, about 35 bits per second.

**Setups.** There are three choices of frequencies:

| Setup | Chirp $f_1$ to $f_2$ | Tones 0, 1, 2, 3 |
|---|---|---|
| A | 7 to 12 kHz | 8, 9, 10, 11 kHz |
| B | 12 to 17 kHz | 13, 14, 15, 16 kHz |
| C | 7 to 17 kHz | 7.5, 10.5, 13.5, 16.5 kHz |

**Messages.** We sent two messages with every setup:

| Name | Text | Packets | Bits | Symbols (tones) | Length |
|---|---|---|---|---|---|
| `HELLO` | HELLO WORLD | 2 | 128 | 64 | 3.6 s |
| `PROJECT7` | PROJECT 7 IS THE BEST | 3 | 192 | 96 | 5.2 s |

Every character is 8 bits (ASCII), and spaces are added at the end to fill the last packet. For example, `HELLO WORLD` is sent as `HELLO WO` and `RLD` with 5 spaces.

The sound files are named by the chirp's frequencies and the message, so `7-17_HELLO.wav` is `HELLO WORLD` in setup C.

## The receiver

**1. Filter.** Keep only the frequencies of the chirp and the tones.

**2. Find the packets.** Slide the known chirp $s$ along the recording $y$ and measure how similar they are:

$$\rho[n] = \frac{\left|\sum_k y[n+k]\,s[k]\right|}{\sqrt{\sum_k y[n+k]^2}\,\sqrt{\sum_k s[k]^2}}$$

$\rho$ is between 0 (nothing like the chirp) and 1 (exactly the chirp), at any volume. A peak above 0.3 is the start of a packet.

**3. Decide which tone was sent.** There are two methods:

- **Matched filter:** measure the energy at each of the four tone frequencies $f_m$, and choose the largest. $f_s$ is the sampling rate.

$$E_m = \left|\sum_n y[n]\,e^{-j2\pi f_m n/f_s}\right|^2$$

- **K-means:** calculate the spectrum of every tone in the recording, and let K-means divide them into 4 groups. The group with the lowest frequency is tone 0, the next is tone 1, and so on. All four tones have to appear in the recording. K-means starts from random groups, so we run it from 10 different starts and keep the result with the tightest groups.

**4. Back to bits.** Every tone gives its 2 bits.

## How to run

Install the libraries:

```
pip install numpy scipy
```

Create the sound files of setup C (they are saved in `lab_files/`):

```
python transmitter.py C
```

Send one of them through the water, and record it on the other side. Then play the recording and decode it, with the same setup:

```
python play.py lab_files/recording.wav C
```

It prints the text that each version of the receiver got. Correct characters are green and characters with wrong bits are red. The recording can have any sampling rate. `play.py` works only on Windows.

To try the code without a recording, use the transmitted file itself, for example `lab_files/7-17_HELLO.wav`. It didn't pass through the water, so it has no noise or echoes.

The messages, frequencies and lengths can be changed in `params.py`.

## Optional extensions: guard interval, error correction, experiment

Everything in this section is optional and **off by default**. The commands above, without new flags, still
give exactly the original files and printouts (checked byte for byte by `tests/test_legacy.py`).

### New flags

| Flag | Meaning | Default |
|---|---|---|
| `--guard-ms N` | silence after every payload tone, in ms. Research values 0, 5, 15, 30. `0` means no guard. Negative, non-numeric and values over 1000 ms are refused. | 20 (the original) |
| `--fec {none,hamming}` | `hamming` = extended Hamming(72,64) SECDED | `none` |
| `--inputs-file PATH` | send the `ID<TAB>MESSAGE` records of a file instead of the messages in `params.py` | the messages in `params.py` |
| `--experiment` | write the 24 experiment WAVs with their manifests (transmitter only) | off |

`transmitter.py` and `play.py` accept the first three, and the receiver must use the same values as the
transmitter. `receiver.py` takes the same settings as an optional `proto` argument, e.g.
`receive(y, matched_filter_tones, make_protocol("C", 15, "hamming"))` or `receive_decoded(...)`, which
also returns each packet's Hamming status. Without `proto` every function behaves as before.

**Guard interval to samples** (defined once, in `protocol.py`): `floor(ms × 62500 / 1000 + 0.5)`, so
0 → 0, 5 → 313 (5.008 ms), 15 → 938 (15.008 ms), 20 → 1250, 30 → 1875 samples. Only the silence after the
tones changes; the chirp, the 50 ms after it, the 10 ms tones and the 0.5 s between packets stay fixed.

**Extended Hamming(72,64).** Each 64-bit packet (8 characters, padded with spaces as before) is sent as a
72-bit codeword, so 36 tones instead of 32, with the same 2-bits-per-tone mapping:

```
bits 0..63   the data bits, unchanged (systematic)
bits 64..70  parity bits p1 p2 p4 p8 p16 p32 p64
bit  71      overall parity (the 72 bits have even parity)
```

Data bit *i* has Hamming position = the *i*-th number in 1..71 that is not a power of 2 (3, 5, 6, 7, 9, …, 71),
and `p(2^j)` is the XOR of the data bits whose position has bit *j* set. The receiver classifies the tones as
usual, then decodes every packet (the same code for both receiver methods):

| syndrome | overall parity | result |
|---|---|---|
| 0 | even | `clean` |
| any valid position (or 0) | odd | one bit wrong → flipped back: `corrected` |
| not 0 | even | two bits wrong: `uncorrectable` (data left as received, never reported as recovered) |
| 72..127 | odd | impossible with one error: `uncorrectable` |

Limits: it corrects **one** wrong bit per packet and detects **two**. A wrong tone flips one or two bits
(tone 0 ↔ 3 flips both), so a single wrong tone is not always correctable; three or more wrong bits can be
miscorrected; and a packet whose chirp was missed cannot be recovered at all.

### Single messages with the new flags

The files go to `lab_files/` with the settings in their names, so the original files are never replaced.

```
python transmitter.py C --guard-ms 0                    # lab_files/7-17_HELLO_guard_000ms_fec_none.wav, ...
python transmitter.py C --guard-ms 15 --fec hamming     # lab_files/7-17_HELLO_guard_015ms_fec_hamming.wav, ...
python transmitter.py B --inputs-file inputs.tsv --fec hamming

python play.py recording.wav C --guard-ms 0
python play.py recording.wav C --guard-ms 15 --fec hamming     # also prints [clean]/[corrected]/[uncorrectable]
```

### The FEC × guard-interval experiment

Design: setups A, B, C × guard 0, 5, 15, 30 ms × no code / Hamming = **24 transmit files**, each with the
ten messages of `inputs.tsv` in the same order (136 packets, 240 message transmissions per repetition).
Both receivers decode the same recording, so one repetition gives 480 receiver-message results.

**1. Make the transmit files** (audio to play, *not* recordings):

```
python transmitter.py --experiment                       # uses inputs.tsv, writes experiment/run01/tx/
python transmitter.py --experiment --run-id run02        # another repetition; existing files are never overwritten
```

For every configuration this writes `setup_A_guard_005ms_fec_hamming_tx.wav` and
`setup_A_guard_005ms_fec_hamming_manifest.json`, plus `experiment_plan.csv` (the 24 files and their
durations, 78 min in total) and a copy of the inputs. Each file is
`[0.5 s] packet [0.5 s] packet [0.5 s] … [+1.0 s between messages] …`: the original framing, with 1 s of
extra silence between two messages. The manifest holds the configuration, the message order and
boundaries, every packet's start sample, its data bits and sent (coded) bits, the useful (unpadded) bits,
and the exact duration. It is the ground truth for **scoring only**; the receivers never read it.

**2. Record.** Play each `*_tx.wav` in the pool and save the recording as
`experiment/run01/rx/setup_A_guard_005ms_fec_hamming_rx.wav` (same name, `_rx` instead of `_tx`; further
recordings of the same file: `_rx2.wav`, …). Any sampling rate works.

**3. Decode and score** every recording with both receivers:

```
python experiment.py score --run-dir experiment/run01 --results-dir experiment/received_results
python experiment.py score --recording my.wav --manifest experiment/run01/tx/setup_C_guard_000ms_fec_none_manifest.json --results-dir experiment/received_results
```

This writes, per recording, `*_packets.csv` (every scheduled packet, plus extra detections),
`*_messages.csv`, `*_summary.csv` and `*_decode.json` (the raw decisions). Configurations without a
recording are listed. Recordings have no message IDs or lengths inside them, so the detected chirps are
paired with the scheduled packets **by time only**: the offset (and a small clock drift) that lines up the
most packets within ±0.1 s is found, and each scheduled packet takes the nearest detection. Unpaired scheduled
packets are *missed*, unpaired detections are *extra*. Content is never used for pairing.

`python experiment.py loopback --run-dir experiment/run01 --results-dir experiment/loopback_results`
decodes the transmit files themselves. Those results are labelled `digital_loopback` (so is any "recording"
that is byte-identical to its transmit file) and are not pool measurements.

**Metrics** (per configuration × receiver × message): expected / detected / missed / extra / successful /
failed packets; clean / corrected / uncorrectable counts (Hamming only); pre-FEC BER over the sent code bits;
post-FEC BER over the useful message bits (and over the 64 data bits with padding), both only over detected
packets and shown with the payload coverage; packet and message success against **all** scheduled ones; the
exact decoded text (a missed packet's characters are written `\?`, other unprintable ones `\xNN`); air time,
useful bit rate and verified goodput (useful bits of correct packets, or of complete messages, per second of
air time). A packet is successful only if it was detected, not flagged uncorrectable, and all 64 data bits
are right.

**4. Analyze** (offline, standalone):

```
python analyze_experiment.py --results-dir experiment/received_results --output-dir experiment/analysis
python analyze_experiment.py --results-dir experiment/received_results --output-dir experiment/analysis_mf --receiver matched_filter --guard-ms 0 5
```

Filters: `--setup --receiver --fec --guard-ms --input-id --run-id --data-source`; also
`--reliability-target` (illustrative maximum packet failure rate, default 0.05) and `--baseline-guard-ms` (30).
It writes `configuration_summary.csv`, `fec_comparison.csv`, `guard_time_comparison.csv`,
`frequency_setup_comparison.csv`, `receiver_comparison.csv`, `per_input_results.csv`,
`missing_conditions.csv`, `data_issues.txt`, PNG figures (BER, failure, message success, detection and goodput vs
guard; Hamming status counts; Hamming-minus-uncoded; duration; speed vs reliability with the Pareto frontier;
setup bars and heatmaps; receiver differences) and `analysis_summary.md`. Rates are totals of errors over totals
of compared bits; missing conditions stay missing and are listed; results from different data sources are never pooled.

### Tests

```
python -m unittest discover -s tests -t .                # about 4 minutes
$env:ACOMMS_FAST=1; python -m unittest discover -s tests -t .      # PowerShell; skips the full 24-configuration loopback
```

`tests/test_legacy.py` compares against outputs of the original code stored in `tests/data/legacy_baseline.json`;
it looks for the lab recordings in `../../recordingsFromLab` (or `ACOMMS_RECORDINGS`). The synthetic results in
`tests/helpers/synthetic_results.py` are test data only.
