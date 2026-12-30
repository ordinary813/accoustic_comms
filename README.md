# Underwater acoustic communication

Sends short text messages through water as sound, with one transmitter and one receiver.

| File | Job |
|---|---|
| `params.py` | all the parameters |
| `transmitter.py` | text to sound |
| `receiver.py` | sound to bits |
| `play.py` | plays a recording and prints what both versions of the receiver got |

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
