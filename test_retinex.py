import unittest

import numpy as np

from retinex import (
    preserve_chromaticity,
    restore_color,
    _rgb_float,
    _SCB,
    _uint8,
    _working_sigmas,
    apply_all,
    multi_scale,
    single_scale,
)


# Samostatné výpočty pro porovnání s dávkovým výsledkem apply_all.
def ssr(rgb):
    """Jedno měřítko, vypočtené nezávisle pro každý barevný kanál."""
    source = _rgb_float(rgb)
    middle = _working_sigmas(source)[1]
    return _uint8(_SCB(single_scale(source, middle), source))


def msr(rgb):
    """Průměr tří měřítek s rovnoměrnými vahami."""
    source = _rgb_float(rgb)
    response = multi_scale(source, _working_sigmas(source))
    return _uint8(_SCB(response, source))


def msrcr(rgb):
    """MSR s obnovou barev pomocí relativního zastoupení každého kanálu."""
    source = _rgb_float(rgb)
    response = multi_scale(source, _working_sigmas(source))
    return restore_color(source, response)


def msrcp(rgb):
    """MSR na intenzitě, následovaný společnou změnou všech tří kanálů."""
    source = _rgb_float(rgb)
    return preserve_chromaticity(source, _working_sigmas(source))


def color_scene():
    """Barevná testovací scéna se stíny, hranami a zcela černým bodem."""
    y, x = np.indices((24, 40))
    rgb = np.stack((20 + 4 * x, 30 + 7 * y, 80 + 90 * (x > y)), axis=-1)
    rgb[3:17, 7:20] //= 4
    rgb[0, 0] = 0
    return rgb.astype(np.uint8)


class RetinexTests(unittest.TestCase):
    def test_scb_percentile_mapping(self):
        # Ze 101 uspořádaných hodnot jsou 1. a 99. percentil na indexech 1 a 99.
        ramp = np.arange(101, dtype=float).reshape(1, 101)
        expected = 255 * np.clip((ramp - 1) / 98, 0, 1)
        response = np.stack((ramp - 50, ramp * 1e-13, np.zeros_like(ramp)), axis=-1)
        original = np.full(response.shape, 42, dtype=np.uint8)
        result = _SCB(response, original)
        np.testing.assert_allclose(result[..., 0], expected)
        np.testing.assert_allclose(result[..., 1], expected)
        np.testing.assert_array_equal(result[..., 2], original[..., 2])
        np.testing.assert_allclose(_SCB(ramp, original[..., 0]), expected)

    def test_batch_matches_individual_methods(self):
        rgb = color_scene()
        original = rgb.copy()
        outputs = apply_all(rgb)
        self.assertEqual(list(outputs), ["SSR", "MSR", "MSRCR", "MSRCP"])
        for method in (ssr, msr, msrcr, msrcp):
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(outputs[method.__name__.upper()], method(rgb))
        np.testing.assert_array_equal(rgb, original)

    def test_ssr_at_center_of_isolated_bright_point(self):
        channel = np.full((33, 33), 20, dtype=np.uint8)
        channel[16, 16] = 180
        sigma = 2
        offsets = np.arange(-4 * sigma, 4 * sigma + 1)
        weights = np.exp(-(offsets**2) / (2 * sigma**2))
        center_weight = 1 / weights.sum() ** 2
        expected = np.log1p(180.0) - np.log1p(20 + 160 * center_weight)
        self.assertAlmostEqual(single_scale(channel, sigma)[16, 16], expected, places=6)

    def test_msr_averages_raw_ssr_responses(self):
        channel = color_scene()[..., 0]
        scales = (1, 2, 5)
        responses = [single_scale(channel, sigma) for sigma in scales]
        np.testing.assert_allclose(multi_scale(channel, (1,)), responses[0])
        np.testing.assert_allclose(multi_scale(channel, scales), np.mean(responses, axis=0))

    def test_constant_images_remain_constant(self):
        for color in [(0, 0, 0), (0, 75, 170), (255, 255, 255)]:
            rgb = np.full((16, 25, 3), color, dtype=np.uint8)
            for method in (ssr, msr, msrcr, msrcp):
                with self.subTest(color=color, method=method.__name__):
                    result = method(rgb)
                    self.assertEqual(result.dtype, np.uint8)
                    np.testing.assert_array_equal(result, rgb)

    def test_msrcr_weights_each_channel_before_percentile_stretch(self):
        rgb = color_scene()
        # Delší strana má 40 px, proto zde použijeme 4 % referenčních měřítek.
        scales = (0.6, 3.2, 10.0)
        shifted = rgb.astype(float) + 1
        restoration = np.log(125 * shifted / shifted.sum(axis=2, keepdims=True))
        result = apply_all(rgb)["MSRCR"]
        for c in range(3):
            raw = multi_scale(rgb[..., c], scales) * restoration[..., c]
            low, high = np.percentile(raw, (1, 99))
            expected = 255 * np.clip((raw - low) / (high - low), 0, 1)
            np.testing.assert_allclose(result[..., c], expected, atol=0.501)

    def test_msrcp_changes_brightness_and_preserves_channel_ratios(self):
        rgb = color_scene()
        result = apply_all(rgb)["MSRCP"]
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0])
        self.assertFalse(np.array_equal(result, rgb))
        self.assertEqual(result.max(), 255)
        # Společný zisk odhadneme z nejsilnějšího kanálu. Jeho zaokrouhlení
        # a zaokrouhlení druhého kanálu mohou dohromady přidat 1 úroveň.
        nonblack = rgb.max(axis=2) > 0
        original = rgb[nonblack].astype(float)
        output = result[nonblack].astype(float)
        gain = output.max(axis=1) / original.max(axis=1)
        np.testing.assert_allclose(output, gain[:, None] * original, atol=1.00001)


if __name__ == "__main__":
    unittest.main()
