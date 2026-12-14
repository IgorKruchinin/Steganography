import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

def encode_message(message: str):

    bytes_data = message.encode('utf-8')
    nibbles = []

    for byte in bytes_data:
        nibbles.append(byte >> 4)       # Старшие 4 бита (0-15)
        nibbles.append(byte & 0x0F)     # Младшие 4 бита (0-15)

    checksum = 0
    for n in nibbles:
        checksum ^= n

    nibbles.append(checksum)

    print(f"Исходное сообщение: '{message}'")
    print(f"Длина в байтах: {len(bytes_data)}")
    print(f"Количество полубайтов (без чексуммы): {len(nibbles) - 1}")
    print(f"Значение XOR-чексуммы: {checksum} (0x{checksum:02X})")

    return nibbles


def verify_integrity(nibbles):

    if len(nibbles) < 2:
        return False, "Ошибка: недостаточно данных"

    received_checksum = nibbles[-1]
    data_nibbles = nibbles[:-1]

    calculated_checksum = 0
    for n in data_nibbles:
        calculated_checksum ^= n

    print(f"Принятая чексумма: {received_checksum} (0x{received_checksum:02X})")
    print(f"Вычисленная чексумма: {calculated_checksum} (0x{calculated_checksum:02X})")

    if received_checksum == calculated_checksum:
        return True, "Целостность данных подтверждена"
    else:
        return False, "ОШИБКА: Контрольная сумма не совпадает! Данные повреждены."


def decode_message(nibbles):

    bytes_data = []

    for i in range(0, len(nibbles), 2):
        if i + 1 < len(nibbles):
            byte = (nibbles[i] << 4) | nibbles[i+1]
            bytes_data.append(byte)

    message = bytes(bytes_data).decode('utf-8')
    return message
