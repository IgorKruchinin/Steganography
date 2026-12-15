import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

def detect_steganography(audio_file_path, reference_file_path=None,
                        fsk_low=1000, fsk_high=5500):
    sample_rate, audio = wavfile.read(audio_file_path)

    fft_result = np.fft.fft(audio.astype(float))
    fft_freqs = np.fft.fftfreq(len(audio), 1/sample_rate)

    positive_mask = fft_freqs > 0
    fft_magnitude = np.abs(fft_result[positive_mask])
    fft_freqs_positive = fft_freqs[positive_mask]

    fsk_mask = (fft_freqs_positive >= fsk_low) & (fft_freqs_positive <= fsk_high)
    fsk_spectrum = fft_magnitude[fsk_mask]

    mean_amplitude = np.mean(fsk_spectrum)
    std_amplitude = np.std(fsk_spectrum)
    max_amplitude = np.max(fsk_spectrum)

    if reference_file_path:
        sample_rate_ref, audio_ref = wavfile.read(reference_file_path)
        fft_result_ref = np.fft.fft(audio_ref.astype(float))
        fft_freqs_ref = np.fft.fftfreq(len(audio_ref), 1/sample_rate_ref)
        positive_mask_ref = fft_freqs_ref > 0
        fft_magnitude_ref = np.abs(fft_result_ref[positive_mask_ref])
        fft_freqs_positive_ref = fft_freqs[positive_mask_ref]

        fsk_mask_ref = (fft_freqs_positive_ref >= fsk_low) & (fft_freqs_positive_ref <= fsk_high)
        fsk_spectrum_ref = fft_magnitude_ref[fsk_mask_ref]

        max_amplitude_ref = np.max(fsk_spectrum_ref)

        ratio = max_amplitude / max_amplitude_ref if max_amplitude_ref > 0 else float('inf')

        report = f"Спектральный анализ аудиофайла:\n"
        report += f"  Максимальная амплитуда в диапазоне FSK: {max_amplitude:.2f}\n"
        report += f"  Максимальная амплитуда в эталонном файле: {max_amplitude_ref:.2f}\n"
        report += f"  Отношение: {ratio:.2f}x\n"

        if ratio > 10:
            is_detected = True
            report += f"\n  РЕЗУЛЬТАТ: Обнаружены признаки стеганографии!"
            report += f"\n  Амплитуда в {ratio:.1f} раз превышает эталонный сигнал."
        else:
            is_detected = False
            report += f"\n  РЕЗУЛЬТАТ: Признаков стеганографии не обнаружено."
    else:
        threshold = mean_amplitude + 6 * std_amplitude
        peaks_mask = fsk_spectrum > threshold
        num_peaks = np.sum(peaks_mask)

        report = f"Спектральный анализ аудиофайла:\n"
        report += f"  Максимальная амплитуда: {max_amplitude:.2f}\n"
        report += f"  Порог обнаружения: {threshold:.2f}\n"
        report += f"  Количество пиков: {num_peaks}\n"

        if num_peaks > 100:
            is_detected = True
            report += f"\n  РЕЗУЛЬТАТ: Обнаружены признаки стеганографии!"
        else:
            is_detected = False
            report += f"\n  РЕЗУЛЬТАТ: Признаков стеганографии не обнаружено."

    return is_detected, report

def visualize_spectrum(audio_data, sample_rate, title="Спектр сигнала",
                       time_window=None, start_time=0):
    if time_window is not None:
        start_sample = int(start_time * sample_rate)
        end_sample = int((start_time + time_window) * sample_rate)
        audio_data = audio_data[start_sample:end_sample]
        time_info = f" (окно {start_time}-{start_time+time_window} сек)"
    else:
        time_info = ""

    fft_result = np.fft.fft(audio_data.astype(float))
    fft_freqs = np.fft.fftfreq(len(audio_data), 1/sample_rate)

    positive_mask = fft_freqs > 0
    fft_magnitude = np.abs(fft_result[positive_mask])
    fft_freqs_positive = fft_freqs[positive_mask]

    display_mask = fft_freqs_positive < 10000

    plt.figure(figsize=(12, 6))
    plt.plot(fft_freqs_positive[display_mask], fft_magnitude[display_mask],
             linewidth=0.5)
    plt.xlabel('Частота (Гц)')
    plt.ylabel('Амплитуда')
    plt.title(title + time_info)
    plt.grid(True)
    plt.xlim(0, 10000)
    plt.tight_layout()

    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + time_info.replace(" ", "_")
    plt.savefig(f'{filename}.png', dpi=150)
    print(f"Спектр сохранен: {filename}.png")
    plt.close()
