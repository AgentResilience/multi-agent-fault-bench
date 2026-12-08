import unittest
from decimal import Decimal

from mafb.evaluator import (
    evaluate,
    extract_ground_truth,
    extract_prediction,
)


class TestEvaluator(unittest.TestCase):

    def test_correct(self):
        result = evaluate(
            "Calculation: 12 + 6\nFINAL_ANSWER: 18",
            "12 + 6 = 18\n#### 18",
        )
        self.assertTrue(result.is_correct)

    def test_incorrect(self):
        result = evaluate(
            "FINAL_ANSWER: 15",
            "#### 18",
        )
        self.assertFalse(result.is_correct)

    def test_missing_marker(self):
        self.assertIsNone(
            extract_prediction("The answer is 18")
        )

    def test_duplicate_marker(self):
        self.assertIsNone(
            extract_prediction(
                "FINAL_ANSWER: 15\nFINAL_ANSWER: 18"
            )
        )

    def test_negative(self):
        self.assertTrue(
            evaluate("FINAL_ANSWER: -5", "#### -5")
            .is_correct
        )

    def test_decimal(self):
        self.assertTrue(
            evaluate("FINAL_ANSWER: 2.50", "#### 2.5")
            .is_correct
        )

    def test_comma_separator(self):
        self.assertEqual(
            extract_prediction("FINAL_ANSWER: 1,200"),
            Decimal("1200"),
        )

    def test_malformed_number(self):
        self.assertIsNone(
            extract_prediction("FINAL_ANSWER: 1,2")
        )

    def test_invalid_ground_truth(self):
        with self.assertRaises(ValueError):
            extract_ground_truth("No answer marker")

    def test_empty_response(self):
        result = evaluate("", "#### 18")
        self.assertFalse(result.is_correct)
        self.assertEqual(
            result.parse_status, "unparseable"
        )

    def test_trailing_content(self):
        self.assertIsNone(
            extract_prediction(
                "FINAL_ANSWER: 18\nAdditional text"
            )
        )

    def test_zero_answer(self):
        self.assertTrue(
            evaluate("FINAL_ANSWER: 0", "#### 0")
            .is_correct
        )


if __name__ == "__main__":
    unittest.main()
