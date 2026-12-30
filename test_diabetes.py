"""Regression tests for split-before-imputation and the bundled data."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import Diabetes as model


class HoldoutTests(unittest.TestCase):
    def test_imputer_only_sees_training_features_during_fit(self):
        with redirect_stdout(io.StringIO()):
            raw = model.load_dataset(model.DEFAULT_DATA)
            self.assertEqual(raw.shape, (768, 9))
            before = raw.copy()
            with patch.object(model, "IterativeImputer") as factory:
                spy = factory.return_value
                spy.fit_transform.side_effect = lambda x: x.fillna(-1)
                spy.transform.side_effect = lambda x: x.fillna(-2)
                train, test = model.prepare_split(raw)

        spy.fit_transform.assert_called_once()
        spy.transform.assert_called_once()
        self.assertEqual((len(train), len(test)), (537, 231))
        self.assertTrue(set(train.index).isdisjoint(test.index))
        for call, frame in [(spy.fit_transform, train), (spy.transform, test)]:
            expected = raw.loc[frame.index, model.FEATURES].copy()
            cols = model.ZERO_AS_MISSING
            expected[cols] = expected[cols].replace(0, np.nan)
            pd.testing.assert_frame_equal(call.call_args.args[0], expected)
            pd.testing.assert_series_equal(frame.Outcome, raw.loc[frame.index, model.TARGET])
        pd.testing.assert_frame_equal(raw, before)

    def test_headerless_data_preserves_first_row(self):
        data = "1,101,70,22,90,23,0.41,44,0\n2,121,80,26,80,25,0.35,48,1\n"
        # Use a file path because header detection may need a second read.
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            csv = Path(folder) / "data.csv"
            csv.write_text(data, encoding="utf-8")
            self.assertEqual(len(model.load_dataset(csv)), 2)


if __name__ == "__main__":
    unittest.main()
