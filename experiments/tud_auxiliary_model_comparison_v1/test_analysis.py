"""Small regression tests for the isolated statistical comparison."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("tud_aux_compare", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        x = np.linspace(1., 2., 48)
        self.frame = pd.DataFrame({"time":pd.date_range("2025-01-01",periods=48,freq="h"),
            "it_mw":x,"ambient_c":np.sin(np.arange(48)),"y":3+4*x})

    def test_known_linear_equation(self):
        model = study.fit_model(self.frame,"y",["it_mw"])
        self.assertAlmostEqual(model["intercept_kw"],3.)
        self.assertAlmostEqual(model["slopes"]["it_mw"],4.)
        np.testing.assert_allclose(study.predict(self.frame,model),self.frame.y,atol=1e-12)

    def test_training_constant_and_no_refit_on_evaluation(self):
        fit = self.frame.iloc[:24]
        model = study.fit_model(fit,"y",[])
        later = self.frame.iloc[24:].copy()
        later["y"] = 10000.
        np.testing.assert_allclose(study.predict(later,model),fit.y.mean())

    def test_signed_values_and_errors(self):
        result = study.metrics(np.array([-.1,1.,2.]),np.array([-.2,2.,1.]))
        self.assertEqual(result["prediction_negative_count"],1)
        self.assertEqual(result["observed_negative_count"],1)
        self.assertAlmostEqual(result["mae_kw"],.7)
        self.assertAlmostEqual(result["bias_kw"],-.1/3)
        self.assertAlmostEqual(result["underestimate_max_kw"],1.)

    def test_diagnostic_not_selected(self):
        definitions = {"constant":{"features":[]},"it_linear":{"features":["it_mw"]},"diagnostic_hp":{"features":["it_mw","ambient_c"]}}
        rows = [{"model":"constant","mae_kw":1.},{"model":"it_linear","mae_kw":1.},{"model":"diagnostic_hp","mae_kw":0.}]
        selected = study.select_model(rows,["constant","it_linear"],definitions)
        self.assertEqual(selected["model"],"constant")

    def test_test_labels_do_not_affect_prediction(self):
        model = study.fit_model(self.frame.iloc[:24],"y",["it_mw","ambient_c"])
        evaluation = self.frame.iloc[24:].copy()
        before = study.predict(evaluation,model)
        evaluation["y"] = -123456.
        np.testing.assert_array_equal(before,study.predict(evaluation,model))

    def test_source_and_temporal_boundaries(self):
        cfg = study.read(Path(__file__).with_name("config.json"))
        frame = study.load_data(cfg)
        self.assertEqual(len(frame),744)
        self.assertEqual(frame.loc[frame.split=="train","time"].max(),pd.Timestamp("2025-03-18 23:00"))
        self.assertEqual(frame.loc[frame.split=="test","time"].min(),pd.Timestamp("2025-03-25 00:00"))
        self.assertEqual(int(frame.flag_rkw_sum_negative.sum()),123)


if __name__ == "__main__":
    unittest.main()
