import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

def nibbles_to_fsk_signal(nibbles, sample_rate=44100, bit_duration=0.01):

    frequencies = np.linspace(1000, 5500, 16)
    samples_per_bit = int(sample_rate * bit_duration)

    signal_data = []

    for nibble in nibbles:
        freq = frequencies[nibble]
        t = np.linspace(0, bit_duration, samples_per_bit, endpoint=False)
        tone = np.sin(2 * np.pi * freq * t)
        signal_data.extend(tone)

    return np.array(signal_data)


def fsk_signal_to_nibbles(fsk_signal, sample_rate=44100, bit_duration=0.01):

    frequencies = np.linspace(1000, 5500, 16)
    samples_per_bit = int(sample_rate * bit_duration)
    nibbles = []

    num_bits = len(fsk_signal) // samples_per_bit

    for i in range(num_bits):
        start_idx = i * samples_per_bit
        end_idx = start_idx + samples_per_bit
        chunk = fsk_signal[start_idx:end_idx]

        fft_result = np.fft.fft(chunk)
        fft_freqs = np.fft.fftfreq(len(chunk), 1/sample_rate)

        positive_mask = fft_freqs > 0
        fft_magnitude = np.abs(fft_result[positive_mask])
        fft_freqs_positive = fft_freqs[positive_mask]

        peak_freq_idx = np.argmax(fft_magnitude)
        peak_freq = fft_freqs_positive[peak_freq_idx]

        freq_diffs = np.abs(frequencies - peak_freq)
        decoded_nibble = np.argmin(freq_diffs)

        nibbles.append(decoded_nibble)

    return nibbles
