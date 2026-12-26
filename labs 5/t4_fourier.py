# Задание 4. Гауссова свёртка в частотной и пространственной областях.
import os
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def convolve_dft(image, kernel):
    height, width = image.shape
    kh, kw = kernel.shape
    rows = cv2.getOptimalDFTSize(height + kh - 1)
    cols = cv2.getOptimalDFTSize(width + kw - 1)
    image_pad = np.zeros((rows, cols), np.float32)
    kernel_pad = np.zeros_like(image_pad)
    image_pad[:height, :width] = image
    kernel_pad[:kh, :kw] = kernel
    image_spectrum = cv2.dft(image_pad, flags=cv2.DFT_COMPLEX_OUTPUT)
    kernel_spectrum = cv2.dft(kernel_pad, flags=cv2.DFT_COMPLEX_OUTPUT)
    product = cv2.mulSpectrums(image_spectrum, kernel_spectrum, 0)
    full = cv2.idft(product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    y, x = kh // 2, kw // 2
    return full[y:y + height, x:x + width].copy()


def convolve_direct(image, kernel):
    kh, kw = kernel.shape
    padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('yxij,ij->yx', windows, kernel[::-1, ::-1])


def measure(operation, repeats=5):
    result = operation()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        elapsed.append(1000 * (perf_counter() - start))
    return result, median(elapsed)


def main():
    cv2.setNumThreads(1)
    source = shrink(load(os.path.join(DATA, 'rocket.jpg'), cv2.IMREAD_GRAYSCALE), 360)
    image = source.astype(np.float32)
    print('kernel | direct, ms | DFT, ms | separable, ms | max abs error')
    for size in (5, 11, 21, 41, 81):
        vector = cv2.getGaussianKernel(size, size / 6, cv2.CV_32F)
        kernel = vector @ vector.T
        direct, direct_ms = measure(lambda: convolve_direct(image, kernel))
        frequency, frequency_ms = measure(lambda: convolve_dft(image, kernel))
        separated, separated_ms = measure(lambda: cv2.sepFilter2D(
            image, -1, vector, vector, borderType=cv2.BORDER_CONSTANT))
        error = float(np.max(np.abs(frequency - direct)))
        assert np.allclose(frequency, direct, atol=0.01, rtol=0)
        assert np.allclose(frequency, separated, atol=0.01, rtol=0)
        print(f'{size:2}x{size:<2} | {direct_ms:10.3f} | {frequency_ms:7.3f} | '
              f'{separated_ms:13.3f} | {error:.6f}')

    panels = [caption(source, 'Input'),
              caption(cv2.convertScaleAbs(direct), 'Direct 81x81'),
              caption(cv2.convertScaleAbs(frequency), 'DFT 81x81')]
    show('lab5_t4_fourier', tile(panels, 3))
    wait()


if __name__ == '__main__':
    main()
