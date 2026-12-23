import sys

sample_rate = 62500

# setup: (chirp_f1, chirp_f2, tone_freqs)
setups: dict[str, tuple[int, int, list[int]]] = {
    "A": (7000, 17000, [8000, 10000, 12000, 14000]),
    "B": (10000, 20000, [12000, 14000, 16000, 18000]),
    "C": (15000, 25000, [16000, 18000, 20000, 22000]),
}
setup = "A"
for arg in sys.argv[1:]:
    if arg in setups:
        setup = arg
chirp_f1, chirp_f2, tone_freqs = setups[setup]

chirp_length = 0.05
silence_after_chirp = 0.05
tone_length = 0.01
silence_after_tone = 0.02

bits_per_packet = 64                # multiple of 8
silence_between_packets = 0.5

messages: list[str] = ["HELLO WORLD", "PROJECT 7 IS THE BEST"]

detection_threshold = 0.3
