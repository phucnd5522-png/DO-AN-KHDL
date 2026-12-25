import unittest

import numpy as np

from src.models import threshold_for_review_capacity


class ModelTrainingTests(unittest.TestCase):
    def test_validation_threshold_respects_daily_review_capacity(self):
        probabilities = np.array([0.1, 0.2, 0.3, 0.4])
        validation_days = np.array([1, 1, 2, 2])

        threshold = threshold_for_review_capacity(
            probabilities,
            validation_days,
            capacity_per_day=1,
        )

        self.assertEqual(threshold, 0.4)
        for day in np.unique(validation_days):
            daily_alerts = (probabilities[validation_days == day] >= threshold).sum()
            self.assertLessEqual(int(daily_alerts), 1)

    def test_validation_threshold_does_not_exceed_capacity_on_tied_scores(self):
        probabilities = np.array([0.1, 0.3, 0.3, 0.4])
        validation_days = np.array([1, 1, 2, 2])

        threshold = threshold_for_review_capacity(
            probabilities,
            validation_days,
            capacity_per_day=1,
        )

        for day in np.unique(validation_days):
            daily_alerts = (probabilities[validation_days == day] >= threshold).sum()
            self.assertLessEqual(int(daily_alerts), 1)


if __name__ == "__main__":
    unittest.main()
