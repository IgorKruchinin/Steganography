import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

from encode_and_check import *
from fsk_modulation import *

def create_test_container(duration=5.0, sample_rate=44100, frequency=440):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = (np.sin(2 * np.pi * frequency * t) * 0.5 * 32767).astype(np.int16)
    return audio


def embed_message_in_audio(container, message, sample_rate=44100,
                           bit_duration=0.01, stego_amplitude=0.05):

    nibbles = encode_message(message)

    fsk_signal = nibbles_to_fsk_signal(nibbles, sample_rate, bit_duration)

    fsk_scaled = (fsk_signal * stego_amplitude * 32767).astype(np.int16)

    stego_container = container.copy()

    min_len = min(len(stego_container), len(fsk_scaled))
    stego_container[:min_len] += fsk_scaled[:min_len]

    stego_container = np.clip(stego_container, -32768, 32767).astype(np.int16)

    print(f"\nСообщение встроено в аудио-контейнер")
    print(f"Длина контейнера: {len(container)} отсчетов ({len(container)/sample_rate:.2f} сек)")
    print(f"Длина FSK-сигнала: {len(fsk_signal)} отсчетов ({len(fsk_signal)/sample_rate:.2f} сек)")
    print(f"Количество полубайтов: {len(nibbles)}")

    return stego_container, nibbles, len(nibbles)


def extract_message_from_audio(stego_container, sample_rate=44100,
                               bit_duration=0.01, expected_nibbles=None):
    nyquist = sample_rate / 2
    low = 1000 / nyquist
    high = 5500 / nyquist
    b, a = signal.butter(3, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, stego_container.astype(float))

    max_val = np.max(np.abs(filtered))
    if max_val > 0:
        filtered = filtered / max_val

    if expected_nibbles is not None:
        samples_per_bit = int(sample_rate * bit_duration)
        expected_samples = expected_nibbles * samples_per_bit
        filtered = filtered[:expected_samples]
        print(f"\nОграничиваем демодуляцию до {expected_samples} отсчетов ({expected_nibbles} полубайтов)")

    nibbles = fsk_signal_to_nibbles(filtered, sample_rate, bit_duration)

    print(f"\nИзвлечено полубайтов: {len(nibbles)}")

    is_valid, verification_msg = verify_integrity(nibbles)

    if is_valid and len(nibbles) > 1:
        try:
            message = decode_message(nibbles[:-1])
            print(f"Декодированное сообщение: '{message}'")
            return message, is_valid, verification_msg
        except UnicodeDecodeError as e:
            return None, False, f"ОШИБКА декодирования UTF-8: {e}"
    else:
        return None, is_valid, verification_msg
