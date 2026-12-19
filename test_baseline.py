import unittest

import pandas as pd
from sklearn.base import clone

from run_baseline import mask_terms, ratio_classifier


class RatioTests(unittest.TestCase):
    def test_words_and_weights_only_come_from_fitting_records(self):
        docs = ["rain clouds", "rain hail", "sunshine", "sunshine heat", "new word"]
        pipeline = ratio_classifier()
        model = clone(pipeline).fit(docs[:4], ["wet", "wet", "dry", "dry"])
        self.assertNotIn("new", model[0].vocabulary_)
        self.assertEqual(model.predict(["sunshine", "rain"]).tolist(), ["dry", "wet"])
        self.assertEqual(len(model[1].estimators_[0].ratio_), len(model[0].vocabulary_))

    def test_keyword_mask_covers_all_channels_and_preserves_other_words(self):
        papers = pd.DataFrame({"body": ["dengue DENV COVID19"], "title": ["Tuberculosis COVID-19 covid"]})
        result = mask_terms(papers)
        self.assertEqual(result.body[0].strip(), "DENV")
        self.assertFalse(result.title[0].strip())
