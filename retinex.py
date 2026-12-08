"""Varianty Retinexu pro osmibitové RGB snímky v pořadí červená, zelená, modrá."""

import cv2
import numpy as np

def _working_sigmas(rgb):
    """Vrátí naškálovaná měřítka 15, 80 a 250 pixelů pro delší stranu délky 1000 px."""

    ratio = max(rgb.shape[:2]) / 1000.0
    return (15 * ratio, 80 * ratio, 250 * ratio)

def _SCB(response, original):
    """Simplest Color Balance. Mapuje 1. a 99. percentil každé složky na 0 a 255."""

    low, high = np.percentile(response, [1, 99], axis=(0, 1))
    span = high - low
    clipped = np.clip(response, low, high)

    # Při shodných percentilech zachováme původní složku.
    normalized = (clipped - low) / np.where(span > 0, span, 1.0)
    
    return np.where(span > 0, 255.0 * normalized, original)

def _uint8(values):
    """Ořízne a zaokrouhlí na celé číslo v rozsahu 0 až 255."""

    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)

def _rgb_float(rgb):
    """Převede vstupní obraz RGB na float64 a ověří jeho tvar a typ."""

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
    
    # Gaussův průměr leží v rozsahu vstupu. Ořez odstraní zaokrouhlovací
    # chybu, kterou by normalizace mohla zesílit u konstantního kanálu.
    np.clip(convolution, source.min(axis=(0, 1)), source.max(axis=(0, 1)), out=convolution)

    # r(x,y) = log(I(x,y) + 1) - log((G_sigma * I)(x,y) + 1)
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
    """MSR s obnovou barev pomocí Color Restoration Function."""

    positive_source = source + 1.0
    # C(x,y) = log(125 * (I(x,y) + 1) / sum(I(x,y) + 1))
    color_restoration_func = np.log(125.0 * positive_source / positive_source.sum(axis=2, keepdims=True))

    return _uint8(_SCB(response * color_restoration_func, source))

def preserve_chromaticity(source, sigmas):
    """MSR s uchováním chromatické složky."""

    # J(x,y) = I(x,y) / sum(I(x,y))
    intensity = source.mean(axis=2)
    # J' = SCB(r_j^MSR)
    target = _SCB(multi_scale(intensity, sigmas), intensity)
    # A_1 = J' / J
    gain = np.divide(target, intensity, out=np.zeros_like(target), where=intensity > 0)
    # A_2 = 255 / max(I)
    cap = 255.0 / np.maximum(source.max(axis=2), 1.0)

    # O(x,y) = I(x,y) * min(A_1, A_2)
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
