import sys

sample_rate = 62500

# setup: (chirp_f1, chirp_f2, tone_freqs)
setups: dict[str, tuple[int, int, list[int]]] = {
    "A": (7000, 12000, [8000, 9000, 10000, 11000]),
    "B": (12000, 17000, [13000, 14000, 15000, 16000]),
    "C": (7000, 17000, [7500, 10500, 13500, 16500]),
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
silence_between_messages = 1.0      # only in the --experiment files: extra silence between two messages

messages: dict[str, str] = {
    "HELLO": "HELLO WORLD",
    "PROJECT7": "PROJECT 7 IS THE BEST",
}

detection_threshold = 0.3

# EXPERIMENTS
# 1.    Noise only      [X]
#       Noise only      [X]
# 2.    baseline of A   [X]
#       baseline of B   [X]
#       baseline of C   [X]
# 3.    HELLO LO        [X]
#       HELLO MID       [X]
#       HELLO HI        [X]
