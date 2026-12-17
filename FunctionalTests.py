import unittest
import pandas as pd
from BaselineModel import output_path, METRICS, load_experiment_data, input_fingerprints
from CleaningStrategies import AdaptiveCleaner, standardise_missing, MISSING_LABEL, RARE_LABEL
from AdaptiveCleaning import candidate_configs, rank_candidates, load_selection


class CleaningTests(unittest.TestCase):
    def test_missing_marker_semantics(self):
        frame = pd.DataFrame({"gender": ["Unknown/Invalid", "Female"],
                              "race": ["?", "Other"], "admission_type_id": ["5", "1"],
                              "A1Cresult": ["None", "Norm"]})
        cleaned = standardise_missing(frame)
        self.assertTrue(cleaned.iloc[0, :3].isna().all())
        self.assertEqual(cleaned.loc[0, "A1Cresult"], "None")
        self.assertEqual(frame.loc[0, "race"], "?")

    def test_threshold_and_constant_removal(self):
        frame = pd.DataFrame({"sparse": ["?", "?", "x"], "constant": ["x"] * 3,
                              "keep": ["a", "b", "c"]})
        cleaner = AdaptiveCleaner(missing_threshold=0.5).fit(frame)
        self.assertEqual(cleaner.drop_missing_, ["sparse"])
        self.assertEqual(cleaner.drop_constant_, ["constant"])
        self.assertEqual(cleaner.transform(frame).columns.tolist(), ["keep"])

    def test_training_only_mode(self):
        train = pd.DataFrame({"feature": ["a", "a", "b", "?"]})
        validation = pd.DataFrame({"feature": ["b", "b", "?"]})
        cleaner = AdaptiveCleaner(imputation="mode").fit(train)
        self.assertEqual(cleaner.transform(validation).iloc[2, 0], "a")

    def test_missing_category_and_rare_grouping(self):
        train = pd.DataFrame({"feature": ["a", "a", "b", "?"],
                              "A1Cresult": ["None", "Norm", "Norm", "Norm"]})
        cleaner = AdaptiveCleaner(rare_min_count=2).fit(train)
        result = cleaner.transform(pd.DataFrame({"feature": ["new", "?"],
                                                 "A1Cresult": ["None", "Norm"]}))
        self.assertEqual(result["feature"].tolist(), [RARE_LABEL, MISSING_LABEL])
        self.assertEqual(result["A1Cresult"].tolist(), ["None", "Norm"])

    def test_configuration_and_ranking(self):
        self.assertEqual(len(candidate_configs((1.0, 0.6), ("category", "mode"), 20, True)), 8)
        self.assertEqual(len(candidate_configs((0.6,), ("mode",), 20, False)), 1)
        with self.assertRaises(ValueError):
            candidate_configs((0,), ("mode",), 20, True)
        frame = pd.DataFrame({"Strategy": ["C01", "C02", "C03"],
                              "Macro F1": [0.4, 0.5, 0.5], "Encoded Features": [20, 50, 10]})
        self.assertEqual(rank_candidates(frame, "Macro F1").iloc[0]["Strategy"], "C03")

    def test_partitions(self):
        X, y, groups, partitions = load_experiment_data()
        self.assertEqual(len(X), 99343)
        self.assertEqual(X.shape[1], 47)
        self.assertTrue({"encounter_id", "patient_nbr", "readmitted"}.isdisjoint(X.columns))
        sets = [set(groups.iloc[i]) for i in partitions.values()]
        self.assertTrue(all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i+1, 3)))
        self.assertEqual(sum(map(len, partitions.values())), len(X))

    def test_selected_strategy_and_cleaning_outputs(self):
        selection = load_selection()
        self.assertEqual(selection["Fingerprints"], input_fingerprints())
        summary = pd.read_csv(output_path / "SelectedCleaningSummary.csv")
        self.assertEqual(summary["Partition"].tolist(), ["Training", "Validation"])
        self.assertEqual(summary["Encounters"].tolist(), [59669, 19756])
        self.assertTrue(summary["Missing After"].eq(0).all())
        self.assertTrue(summary["Missing Before"].gt(0).all())

    def test_evaluation_outputs(self):
        final = pd.read_csv(output_path / "FinalTestResults.csv")
        self.assertEqual(final["Strategy"].tolist(), ["Baseline", "Selected cleaning"])
        self.assertTrue(final["Testing Encounters"].eq(19918).all())
        self.assertTrue(final["Training Encounters"].eq(59669).all())
        self.assertTrue(final[list(METRICS)].apply(lambda c: c.between(0, 1).all()).all())
        matrices = pd.read_csv(output_path / "FinalConfusionMatrices.csv")
        self.assertEqual(len(matrices), 18)
        self.assertTrue(matrices.groupby("Strategy")["Count"].sum().eq(19918).all())
        scale = pd.read_csv(output_path / "ScalabilityResults.csv")
        self.assertEqual(len(scale), 9)
        self.assertTrue(scale["Training Time (Seconds)"].gt(0).all())
        self.assertTrue(scale["Validation Encounters"].eq(19756).all())
        for name in ("FinalPerformance.png", "Scalability.png"):
            self.assertTrue((output_path / name).is_file())


def main():
    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("FUNCTIONAL AND INTEGRATION TESTS")
    print("=" * 65, flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CleaningTests)
    import sys
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    print("\nVERIFICATION SUMMARY")
    print("Tests executed:", result.testsRun)
    print("Failures:", len(result.failures))
    print("Errors:", len(result.errors))
    print("All tests passed:", result.wasSuccessful())
    print("=" * 65)
    if not result.wasSuccessful():
        raise RuntimeError("Functional verification failed.")


if __name__ == "__main__":
    main()