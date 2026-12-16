import unittest

from llm_gateway.pricing import PRICE_TABLE, calculate_cost


class TestPricing(unittest.TestCase):
    def test_price_table_contains_expected_models_and_rates(self) -> None:
        self.assertEqual(
            PRICE_TABLE,
            {
                "cheap-model": {"input": 0.10, "output": 0.20},
                "strong-model": {"input": 0.50, "output": 1.00},
            },
        )

    def test_calculate_cost_cheap_model(self) -> None:
        cost = calculate_cost("cheap-model", prompt_tokens=1_000, completion_tokens=500)
        self.assertAlmostEqual(cost, 0.0002)

    def test_calculate_cost_strong_model(self) -> None:
        cost = calculate_cost("strong-model", prompt_tokens=2_000, completion_tokens=1_000)
        self.assertAlmostEqual(cost, 0.002)

    def test_calculate_cost_gemini_models(self) -> None:
        lite_cost = calculate_cost(
            "gemini-2.5-flash-lite", prompt_tokens=1_000, completion_tokens=500
        )
        self.assertAlmostEqual(lite_cost, 0.0003)

        flash_cost = calculate_cost(
            "gemini-2.5-flash", prompt_tokens=1_000, completion_tokens=500
        )
        self.assertAlmostEqual(flash_cost, 0.00155)

        lite35_cost = calculate_cost(
            "gemini-3.5-flash-lite", prompt_tokens=1_000, completion_tokens=500
        )
        self.assertAlmostEqual(lite35_cost, 0.00155)

        flash3_cost = calculate_cost(
            "gemini-3-flash-preview", prompt_tokens=1_000, completion_tokens=500
        )
        self.assertAlmostEqual(flash3_cost, 0.002)

    def test_calculate_cost_zero_tokens(self) -> None:
        self.assertEqual(calculate_cost("cheap-model", 0, 0), 0.0)

    def test_calculate_cost_unknown_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cost("unknown-model", 100, 100)

    def test_calculate_cost_negative_tokens_raises(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cost("cheap-model", -1, 100)
        with self.assertRaises(ValueError):
            calculate_cost("cheap-model", 100, -1)


if __name__ == "__main__":
    unittest.main()
