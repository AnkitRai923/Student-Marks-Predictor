import unittest

from src.train_demo_subjects import generate_records, train_demo_models
from src.subject_prediction import (
    EDUCATION_DIFFICULTY,
    SUBJECTS,
    bundled_records,
    estimate_from_grades,
    predict_subject,
    predict_with_difficulty,
    study_gap,
    study_target,
    train_subject_models,
    understanding_penalty,
    validate_records,
)


class SubjectPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = bundled_records()
        cls.models = train_subject_models(cls.records)

    def test_bundled_subjects_and_probabilities(self):
        self.assertIn("math", self.models)
        self.assertNotIn("portuguese", self.models)
        self.assertIn("physics", SUBJECTS)
        self.assertIn("indian knowledge system", SUBJECTS)
        for subject, model in self.models.items():
            features = self.records[self.records["subject"] == subject].iloc[0].to_dict()
            outcome, probability, score = predict_subject(model, features)
            self.assertIn(outcome, ("Pass", "Fail"))
            self.assertTrue(0 <= probability <= 1)
            self.assertTrue(0 <= score <= 100)

    def test_custom_subject_name(self):
        records = self.records[self.records["subject"] == "math"].copy()
        records["subject"] = "Physics"
        self.assertIn("physics", train_subject_models(records))

    def test_missing_and_invalid_values_rejected(self):
        with self.assertRaises(ValueError):
            validate_records(self.records.drop(columns=["final_score"]))
        invalid = self.records.copy()
        invalid.loc[invalid.index[0], "period1_grade"] = 30
        with self.assertRaises(ValueError):
            validate_records(invalid)

    def test_insufficient_training_data_rejected(self):
        with self.assertRaises(ValueError):
            train_subject_models(self.records.head(3))

    def test_grade_estimates(self):
        self.assertEqual(estimate_from_grades(8, 8), ("Pass", 0.5, 40.0))
        self.assertGreater(estimate_from_grades(14, 14)[1], 0.5)
        self.assertLess(estimate_from_grades(6, 6)[1], 0.5)
        with self.assertRaises(ValueError):
            estimate_from_grades(21, 10)

    def test_synthetic_training_is_labelled(self):
        records = generate_records(rows_per_subject=100)
        self.assertEqual(len(records), 900)
        models = train_demo_models(records[records["subject"] == "physics"])
        self.assertEqual(models["physics"].data_source, "synthetic")

    def test_difficulty_reduces_estimates(self):
        features = self.records.iloc[0].to_dict()
        model = self.models["math"]
        _, low_probability, low_score = predict_with_difficulty(model, features, 0)
        _, high_probability, high_score = predict_with_difficulty(model, features, 15)
        self.assertLessEqual(high_probability, low_probability)
        self.assertLessEqual(high_score, low_score)
        self.assertEqual(EDUCATION_DIFFICULTY["Postgraduate"]["2nd year"], 15)

    def test_understanding_improves_scenario(self):
        features = self.records.iloc[0].to_dict()
        model = self.models["math"]
        low = predict_with_difficulty(model, features, understanding_penalty(0))
        high = predict_with_difficulty(model, features, understanding_penalty(100))
        self.assertLessEqual(low[1], high[1])
        self.assertLessEqual(low[2], high[2])
        with self.assertRaises(ValueError):
            understanding_penalty(101)

    def test_home_study_compensates_for_low_understanding(self):
        self.assertEqual(study_target(100), 2)
        self.assertEqual(study_target(0), 10)
        self.assertGreater(study_gap(0, "2-5 hours/week"), 0)
        self.assertEqual(study_gap(0, ">10 hours/week"), 0)
        self.assertLess(
            understanding_penalty(0, ">10 hours/week"),
            understanding_penalty(0, "2-5 hours/week"),
        )


if __name__ == "__main__":
    unittest.main()
