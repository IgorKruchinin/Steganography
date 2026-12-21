import numpy as np
import soundfile as sf

INPUT_AUDIO1 = 'song.wav'
INPUT_AUDIO2 = "sinus440.wav"
STEGO_AUDIO1 = 'stego_song.wav'
STEGO_AUDIO2 = "stego_sinus440.wav"

ALPHA = 0.3
DELTA_0 = 37
DELTA_1 = 187
BLOCK_SIZE = 4096

def embed_data(audio, bits):
    stego = audio.copy()
    num_blocks = min(len(bits), len(audio) // BLOCK_SIZE)
    for i in range(num_blocks):
        s = i * BLOCK_SIZE
        block = audio[s:s+BLOCK_SIZE].copy()
        d = DELTA_0 if bits[i] == 0 else DELTA_1
        block[d:] += ALPHA * audio[s:s+BLOCK_SIZE-d]
        stego[s:s+BLOCK_SIZE] = block
    return stego

def extract_data(stego, original, num_bits):
    bits = []
    num_blocks = min(num_bits, len(stego) // BLOCK_SIZE)
    w = 5
    for i in range(num_blocks):
        s = i * BLOCK_SIZE
        b_stego = stego[s:s+BLOCK_SIZE]
        b_orig  = original[s:s+BLOCK_SIZE]

        cep_s = np.fft.irfft(np.log(np.abs(np.fft.rfft(b_stego)) + 1e-10))
        cep_o = np.fft.irfft(np.log(np.abs(np.fft.rfft(b_orig))  + 1e-10))
        diff  = cep_s - cep_o

        p0 = np.max(diff[DELTA_0-w:DELTA_0+w+1])
        p1 = np.max(diff[DELTA_1-w:DELTA_1+w+1])
        bits.append(0 if p0 > p1 else 1)
    return bits

def analyze(input_path: str, output_path: str, text: str):
    print(f"Анализ {input_path}")
    audio, sr = sf.read(input_path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    print(f"Частота дискретизации: {sr} Гц")

    bits = []
    for char in text:
        bits.extend([int(b) for b in format(ord(char), '08b')])

    print(f"Исходные биты ({len(bits)} шт): {bits[:16]}...")

    stego = embed_data(audio, bits)

    peak = np.max(np.abs(stego))
    if peak > 1.0:
        stego = stego / peak

    sf.write(output_path, stego, sr)
    print("Данные успешно скрыты!")

    extracted_bits = extract_data(stego, audio, len(bits))
    print(f"Извлеченные биты: {extracted_bits[:16]}...")

    if bits == extracted_bits:
        print("УСПЕХ: Извлеченные данные полностью совпадают!")
        decoded_text = ""
        for i in range(0, len(extracted_bits), 8):
            byte = extracted_bits[i:i+8]
            if len(byte) == 8:
                decoded_text += chr(int("".join(map(str, byte)), 2))
        print(f"Скрытый текст: {decoded_text}")
    else:
        print("ОШИБКА: Данные исказились.")
        matches = sum(1 for a, b in zip(bits, extracted_bits) if a == b)
        print(f"Совпадений: {matches}/{len(bits)}")

if __name__ == "__main__":
    secret = "HELLO"
    analyze(INPUT_AUDIO1, STEGO_AUDIO1, secret)
    analyze(INPUT_AUDIO2, STEGO_AUDIO2, secret)
