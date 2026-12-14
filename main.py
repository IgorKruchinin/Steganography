import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

from encode_and_check import *
from fsk_modulation import *
from embed_extract import *
from steg_detector import *

def main():
    print("="*70)
    print("СТЕГАНОГРАФИЧЕСКАЯ СИСТЕМА С ПРОВЕРКОЙ ЦЕЛОСТНОСТИ")
    print("="*70)

    sample_rate = 44100
    bit_duration = 0.01
    secret_message = "IgorDoingCourseWork"

    print("\n[ШАГ 1] Создание аудио-контейнера...")
    container = create_test_container(duration=5.0, sample_rate=sample_rate, frequency=440)
    wavfile.write('original_container.wav', sample_rate, container)
    print("Контейнер сохранен: original_container.wav")

    print("\n[ШАГ 2] Встраивание секретного сообщения...")
    stego_container, original_nibbles, num_nibbles = embed_message_in_audio(
        container, secret_message, sample_rate, bit_duration
    )
    wavfile.write('stego_container.wav', sample_rate, stego_container)
    print("Стеганографический контейнер сохранен: stego_container.wav")

    print("\nВизуализация спектров...")
    visualize_spectrum(container, sample_rate, "Спектр оригинального контейнера (весь сигнал)")

    visualize_spectrum(container, sample_rate, "Спектр оригинального контейнера",
                      time_window=1.0, start_time=0)

    visualize_spectrum(stego_container, sample_rate, "Спектр стеганографического контейнера (весь сигнал)")

    visualize_spectrum(stego_container, sample_rate, "Спектр стеганографического контейнера",
                      time_window=1.0, start_time=0)

    diff_signal = stego_container.astype(float) - container.astype(float)
    visualize_spectrum(diff_signal, sample_rate, "Разница (FSK-сигнал)",
                      time_window=1.0, start_time=0)

    print("\n[ШАГ 3] Извлечение сообщения и проверка целостности...")
    extracted_message, is_valid, verification_msg = extract_message_from_audio(
        stego_container, sample_rate, bit_duration, expected_nibbles=num_nibbles
    )
    print(f"\n{verification_msg}")

    if is_valid and extracted_message:
        print(f"\nУСПЕХ: Сообщение успешно извлечено!")
        print(f"Оригинальное: '{secret_message}'")
        print(f"Извлеченное:  '{extracted_message}'")
        print(f"Совпадение: {secret_message == extracted_message}")

    print("\n[ШАГ 4] Анализ на наличие стеганографии...")

    print("\nАнализ оригинального контейнера:")
    is_stego_original, report_original = detect_steganography('original_container.wav')
    print(report_original)

    print("\nАнализ стеганографического контейнера:")
    is_stego_stego, report_stego = detect_steganography(
        'stego_container.wav',
        reference_file_path='original_container.wav'
    )
    print(report_stego)

    print("\n[ШАГ 5] Имитация повреждения данных (для демонстрации работы чексуммы)...")
    corrupted_container = stego_container.copy()
    corruption_start = int(sample_rate * 0.05)  # 50 мс (в начале, где FSK)
    corruption_end = min(corruption_start + 100, len(corrupted_container))
    corrupted_container[corruption_start:corruption_end] ^= 32767

    wavfile.write('corrupted_container.wav', sample_rate, corrupted_container)
    print("Поврежденный контейнер сохранен: corrupted_container.wav")

    print("\nПопытка извлечения из поврежденного контейнера:")
    extracted_corrupted, is_valid_corrupted, verification_corrupted = extract_message_from_audio(
        corrupted_container, sample_rate, bit_duration, expected_nibbles=num_nibbles
    )
    print(f"\n{verification_corrupted}")

    print("\n" + "="*70)
    print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("="*70)

if __name__ == "__main__":
    main()
