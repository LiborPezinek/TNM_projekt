"""Varianty Retinexu pro osmibitové RGB snímky v pořadí červená, zelená, modrá."""

import cv2
import numpy as np


def _working_sigmas(rgb):
    """Měřítka 15, 80 a 250 pixelů platí pro delší stranu délky 1000 px."""
    ratio = max(rgb.shape[:2]) / 1000.0
    return (15 * ratio, 80 * ratio, 250 * ratio)


def single_scale(channel, sigma):
    """Surová odezva SSR pro jednu rovinu nebo více nezávislých kanálů."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma musí být kladná a konečná.")
    source = np.asarray(channel, dtype=np.float64)
    radius = int(np.ceil(4 * sigma))
    kernel = cv2.getGaussianKernel(2 * radius + 1, sigma, cv2.CV_64F)
    # Gaussovo jádro je separabilní. Dva jednorozměrné filtry šetří práci
    # zejména u největšího měřítka. Odraz na okraji zabraňuje tmavému lemu.
    horizontal = cv2.filter2D(source, -1, kernel.T, borderType=cv2.BORDER_REFLECT_101)
    surround = cv2.filter2D(horizontal, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return np.log1p(source) - np.log1p(np.maximum(surround, 0.0))


def multi_scale(channel, sigmas):
    """Průměr surových odezev SSR. Měřítka se zadávají v pixelech."""
    sigmas = tuple(sigmas)
    if not sigmas:
        raise ValueError("MSR potřebuje alespoň jedno měřítko.")
    response = single_scale(channel, sigmas[0])
    for sigma in sigmas[1:]:
        response += single_scale(channel, sigma)
    return response / len(sigmas)


def _stretch(response, original):
    """Roztáhne 1. až 99. percentil každé složky na interval 0 až 255."""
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


def ssr(rgb):
    """Jedno měřítko, vypočtené nezávisle pro každý barevný kanál."""
    source = _rgb_float(rgb)
    middle = _working_sigmas(source)[1]
    return _uint8(_stretch(single_scale(source, middle), source))


def msr(rgb):
    """Průměr tří měřítek s rovnoměrnými vahami."""
    source = _rgb_float(rgb)
    response = multi_scale(source, _working_sigmas(source))
    return _uint8(_stretch(response, source))


def _restore_color(source, response):
    positive = source + 1.0
    factor = np.log(125.0 * positive / positive.sum(axis=2, keepdims=True))
    return _uint8(_stretch(response * factor, source))


def msrcr(rgb):
    """MSR s obnovou barev pomocí relativního zastoupení každého kanálu."""
    source = _rgb_float(rgb)
    response = multi_scale(source, _working_sigmas(source))
    return _restore_color(source, response)


def _preserve_chromaticity(source, sigmas):
    intensity = source.mean(axis=2)
    target = _stretch(multi_scale(intensity, sigmas), intensity)
    gain = np.divide(target, intensity, out=np.zeros_like(target), where=intensity > 0)
    # Jeden násobek pro celé RGB zachová poměr složek i u sytých barev.
    cap = 255.0 / np.maximum(source.max(axis=2), 1.0)
    return _uint8(source * np.minimum(gain, cap)[:, :, None])


def msrcp(rgb):
    """MSR na intenzitě, následovaný společnou změnou všech tří kanálů."""
    source = _rgb_float(rgb)
    return _preserve_chromaticity(source, _working_sigmas(source))


def apply_all(rgb):
    """Vrátí čtyři pojmenované výsledky a sdílí stejné barevné odezvy."""
    source = _rgb_float(rgb)
    sigmas = _working_sigmas(source)
    small, middle, large = sigmas
    middle_response = single_scale(source, middle)
    response = single_scale(source, small)
    response += middle_response
    response += single_scale(source, large)
    response /= 3.0
    return {
        "SSR": _uint8(_stretch(middle_response, source)),
        "MSR": _uint8(_stretch(response, source)),
        "MSRCR": _restore_color(source, response),
        "MSRCP": _preserve_chromaticity(source, sigmas),
    }
