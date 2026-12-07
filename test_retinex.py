import unittest

import numpy as np

from retinex import apply_all, msr, msrcp, msrcr, multi_scale, single_scale, ssr


def color_scene():
    """Barevná testovací scéna se stíny, hranami a zcela černým bodem."""
    y, x = np.indices((24, 40))
    rgb = np.stack((20 + 4 * x, 30 + 7 * y, 80 + 90 * (x > y)), axis=-1)
    rgb[3:17, 7:20] //= 4
    rgb[0, 0] = 0
    return rgb.astype(np.uint8)


class RetinexTests(unittest.TestCase):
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
        result = msrcr(rgb)
        for c in range(3):
            raw = multi_scale(rgb[..., c], scales) * restoration[..., c]
            low, high = np.percentile(raw, (1, 99))
            expected = 255 * np.clip((raw - low) / (high - low), 0, 1)
            np.testing.assert_allclose(result[..., c], expected, atol=0.501)

    def test_msrcp_changes_brightness_and_preserves_channel_ratios(self):
        rgb = color_scene()
        result = msrcp(rgb)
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
