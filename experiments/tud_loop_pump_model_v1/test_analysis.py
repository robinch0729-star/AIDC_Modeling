"""Regression tests for the isolated loop-group comparison."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("tud_loop_study", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class LoopAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = study.read(Path(__file__).with_name("config.json"))
        cls.data, cls.quality = study.load_data(cls.cfg)

    def test_four_it_eight_pump_unique_channels(self):
        groups = self.cfg["groups"]
        it = [c for d in groups.values() for c in d["it_columns"]]
        pumps = [c for d in groups.values() for c in d["pump_columns"]]
        self.assertEqual(len(it),len(set(it)))
        self.assertEqual(len(it),4)
        self.assertEqual(len(pumps),len(set(pumps)))
        self.assertEqual(len(pumps),8)
        self.assertEqual(len(groups["dlr"]["it_columns"]),1)
        self.assertEqual(len(groups["dlr"]["pump_columns"]),4)

    def test_feature_definitions_no_target_or_unobserved_inputs(self):
        for group in self.cfg["groups"]:
            self.assertEqual(study.features_for(self.cfg,group,"constant"),[])
            self.assertEqual(study.features_for(self.cfg,group,"total_it"),["total_it_mw"])
            self.assertEqual(study.features_for(self.cfg,group,"assigned_it"),[f"{group}_it_mw"])
            f = study.features_for(self.cfg,group,"assigned_it_temperature")
            self.assertNotIn(f"{group}_pump_kw",f)
            self.assertTrue(set(f).issubset(self.data.columns))
        self.assertEqual(len(study.features_for(self.cfg,"dlr","assigned_it_temperature")),3)

    def test_raw_units_and_group_reconciliation(self):
        raw = pd.read_excel(study.ROOT/self.cfg["source_workbook"])
        np.testing.assert_allclose(self.data.dlr_it_mw,raw["LZR.DLR.Racks-AK.HPC-Wirkleistung"]/1e6,rtol=0,atol=1e-12)
        np.testing.assert_allclose(self.data.total_it_mw,raw["Summe Kälte [kW]"]/1000,rtol=0,atol=1e-12)
        pumps = [c for d in self.cfg["groups"].values() for c in d["pump_columns"]]
        np.testing.assert_allclose(self.data.total_pump_kw,raw[pumps].sum(axis=1),rtol=0,atol=1e-10)
        self.assertEqual(len(self.data),744)

    def test_forward_folds(self):
        expected = [(288,144),(432,144),(576,168)]
        for f,(nt,ne) in zip(self.cfg["folds"],expected):
            a,b = pd.Timestamp(f["fit_end_exclusive"]),pd.Timestamp(f["eval_end_exclusive"])
            training = self.data.loc[self.data.time<a]
            evaluation = self.data.loc[(self.data.time>=a)&(self.data.time<b)]
            self.assertEqual(len(training),nt)
            self.assertEqual(len(evaluation),ne)
            self.assertLess(training.time.max(),evaluation.time.min())

    def test_known_equation_and_no_clipping(self):
        frame = pd.DataFrame({"time":pd.date_range("2025-01-01",periods=30,freq="h"),"x":np.linspace(0,2,30)})
        frame["y"] = -2+3*frame.x
        model = study.fit(frame,"y",["x"])
        self.assertAlmostEqual(model["intercept_kw"],-2.)
        self.assertAlmostEqual(model["slopes"]["x"],3.)
        np.testing.assert_allclose(study.predict(frame,model),frame.y,atol=1e-12)
        self.assertLess(study.predict(frame,model)[0],0)

    def test_target_values_do_not_change_prediction(self):
        training,evaluation = self.data.iloc[:432],self.data.iloc[432:576].copy()
        model = study.fit(training,"dlr_pump_kw",["dlr_it_mw","t01_c","t04_c"])
        a = study.predict(evaluation,model)
        evaluation["dlr_pump_kw"] = 99999.
        np.testing.assert_array_equal(a,study.predict(evaluation,model))

    def test_group_sum_equals_direct_shared_regressor_fit(self):
        training,evaluation = self.data.iloc[:576],self.data.iloc[576:]
        for features in ([],["total_it_mw"]):
            direct = study.predict(evaluation,study.fit(training,"total_pump_kw",features))
            grouped = sum(study.predict(evaluation,study.fit(training,f"{g}_pump_kw",features)) for g in self.cfg["groups"])
            np.testing.assert_allclose(grouped,direct,rtol=0,atol=1e-10)

    def test_metrics_preserve_bias_and_negative_predictions(self):
        m = study.metrics([1,2,3],[-1,2,4])
        self.assertAlmostEqual(m["mae_kw"],1.)
        self.assertAlmostEqual(m["bias_kw"],-1/3)
        self.assertEqual(m["negative_predictions"],1)
        self.assertAlmostEqual(m["underestimate_max_kw"],2.)

    def test_rank_deficient_features_are_rejected(self):
        f = self.data.iloc[:24].copy()
        f["duplicate"] = f.total_it_mw
        with self.assertRaises(ValueError):
            study.fit(f,"total_pump_kw",["total_it_mw","duplicate"])


if __name__ == "__main__":
    unittest.main()
