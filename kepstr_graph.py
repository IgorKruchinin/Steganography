import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

BLOCK_SIZE = 4096
DELTA_0 = 37
DELTA_1 = 187
WINDOW = 5

def plot_cepstrum_comparison(orig_path, stego_path, title_prefix):
    print(f"Генерация графика кепстра для: {orig_path} ...")

    orig, sr = sf.read(orig_path)
    stego, sr = sf.read(stego_path)

    if len(orig.shape) > 1:
        orig = np.mean(orig, axis=1)
        stego = np.mean(stego, axis=1)

    b_orig = orig[:BLOCK_SIZE]
    b_stego = stego[:BLOCK_SIZE]

    cep_orig = np.fft.irfft(np.log(np.abs(np.fft.rfft(b_orig)) + 1e-10))
    cep_stego = np.fft.irfft(np.log(np.abs(np.fft.rfft(b_stego)) + 1e-10))
    cep_diff = cep_stego - cep_orig

    view_range = 300

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f'Кепстральный анализ: {title_prefix}', fontsize=14, fontweight='bold')

    x = np.arange(view_range)
    y_diff = cep_diff[:view_range]

    axes[0].plot(x, cep_orig[:view_range], color='blue', linewidth=1)
    axes[0].set_ylabel('Амплитуда')
    axes[0].set_title('1. Кепстр исходного сигнала (видны естественные пики)')
    axes[0].grid(True, alpha=0.3)
    axes[0].axvline(x=DELTA_0, color='gray', linestyle=':', alpha=0.5)
    axes[0].axvline(x=DELTA_1, color='gray', linestyle=':', alpha=0.5)

    axes[1].plot(x, cep_stego[:view_range], color='darkorange', linewidth=1)
    axes[1].set_ylabel('Амплитуда')
    axes[1].set_title('2. Кепстр стегосигнала (пики эха смешаны с естественными)')
    axes[1].grid(True, alpha=0.3)
    axes[1].axvline(x=DELTA_0, color='gray', linestyle=':', alpha=0.5)
    axes[1].axvline(x=DELTA_1, color='gray', linestyle=':', alpha=0.5)

    axes[2].plot(x, y_diff, color='red', linewidth=1.2)
    axes[2].set_ylabel('Амплитуда')
    axes[2].set_title('3. Дифференциальный кепстр (C_stego - C_orig). Естественные пики уничтожены!')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(0, color='black', linestyle='-', linewidth=0.8)

    axes[3].vlines(x, 0, y_diff, color='red', linewidth=1.2)
    axes[3].plot(x, y_diff, 'o', color='red', markersize=4)
    axes[3].axhline(0, color='black', linewidth=0.8)

    axes[3].set_xlabel('Лаг (отсчеты)')
    axes[3].set_ylabel('Амплитуда')
    axes[3].set_title('4. Дифференциальный кепстр ("иголки"). Пики эха четко видны!')
    axes[3].grid(True, alpha=0.3)

    for ax in [axes[2], axes[3]]:
        ax.axvline(x=DELTA_0, color='green', linestyle='--', linewidth=2, label=f'Δ0 = {DELTA_0} (бит 0)')
        ax.axvline(x=DELTA_1, color='purple', linestyle='--', linewidth=2, label=f'Δ1 = {DELTA_1} (бит 1)')

        ax.axvspan(DELTA_0 - WINDOW, DELTA_0 + WINDOW, color='green', alpha=0.15)
        ax.axvspan(DELTA_1 - WINDOW, DELTA_1 + WINDOW, color='purple', alpha=0.15)

        ax.legend(loc='upper right')

    filename = f"cepstrum_{title_prefix.replace(' ', '_').lower()}.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ График сохранен как: {filename}")
    plt.show()

if __name__ == "__main__":
    plot_cepstrum_comparison('song.wav', 'stego_song.wav', 'Музыкальный фрагмент (song.wav)')
    plot_cepstrum_comparison('sinus440.wav', 'stego_sinus440.wav', 'Синусоида 440 Гц (sinus440.wav)')
