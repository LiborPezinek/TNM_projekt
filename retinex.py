"""Varianty Retinexu pro osmibitové RGB snímky v pořadí červená, zelená, modrá."""

import cv2
import numpy as np

def _working_sigmas(rgb):
    """Vrátí naškálovaná měřítka 15, 80 a 250 pixelů pro delší stranu délky 1000 px."""

    ratio = max(rgb.shape[:2]) / 1000.0
    return (15 * ratio, 80 * ratio, 250 * ratio)

def _SCB(response, original):
    """Simplest Color Balance. Roztáhne 1. až 99. percentil výsledku na interval 0 až 255."""
    
    low, high = np.percentile(response, [1, 99], axis=(0, 1))
    span = high - low
    # Konstantní plocha může po konvoluci kolísat na úrovni zaokrouhlení.
    has_contrast = span > 1e-10
    stretched = (response - low) * (255.0 / np.where(has_contrast, span, 1.0))
    return np.where(has_contrast, np.clip(stretched, 0, 255), original)

def _uint8(values):
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)

def _rgb_float(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("Očekáván neprázdný obraz RGB tvaru (výška, šířka, 3).")
    if rgb.dtype != np.uint8:
        raise ValueError("Vstupní obraz musí mít typ uint8 a hodnoty 0 až 255.")
    return rgb.astype(np.float64)



def single_scale(channel, sigma):
    """Surová odezva SSR pro jeden nebo více nezávislých kanálů."""

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma musí být kladná a konečná.")
    
    # Gaussovo jádro
    radius = int(np.ceil(4 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    squared_offsets = offsets**2
    squared_distance = squared_offsets[:, None] + squared_offsets[None, :]
    kernel = np.exp(-squared_distance / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    kernel /= kernel.sum()

    source = np.asarray(channel, dtype=np.float64)

    # konvoluce vstupu a jádra
    convolution = cv2.filter2D(source, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    # r(x,y) = log I(x,y) - log[(G_sigma * I)(x,y)]
    return np.log1p(source) - np.log1p(np.maximum(convolution, 0.0))


def multi_scale(channel, sigmas):
    """Průměr surových odezev SSR."""

    sigmas = tuple(sigmas)
    if not sigmas:
        raise ValueError("MSR potřebuje alespoň jedno měřítko.")

    # r(x,y) = r(x,y) + r(x,y) + ...
    response = single_scale(channel, sigmas[0])
    for sigma in sigmas[1:]:
        response += single_scale(channel, sigma)

    return response / len(sigmas)

def restore_color(source, response):
    positive = source + 1.0
    factor = np.log(125.0 * positive / positive.sum(axis=2, keepdims=True))
    return _uint8(_SCB(response * factor, source))

def preserve_chromaticity(source, sigmas):
    intensity = source.mean(axis=2)
    target = _SCB(multi_scale(intensity, sigmas), intensity)
    gain = np.divide(target, intensity, out=np.zeros_like(target), where=intensity > 0)
    # Jeden násobek pro celé RGB zachová poměr složek i u sytých barev.
    cap = 255.0 / np.maximum(source.max(axis=2), 1.0)
    return _uint8(source * np.minimum(gain, cap)[:, :, None])


def apply_all(rgb):
    """Vrátí čtyři pojmenované výsledky."""

    source = _rgb_float(rgb)
    sigmas = _working_sigmas(source)

    # r(x,y)
    middle_response = single_scale(source, sigmas[1])
    response = multi_scale(source, sigmas)

    return {
        "SSR": _uint8(_SCB(middle_response, source)),
        "MSR": _uint8(_SCB(response, source)),
        "MSRCR": restore_color(source, response),
        "MSRCP": preserve_chromaticity(source, sigmas),
    }
