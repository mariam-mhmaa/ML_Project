"""Small synthetic tests. No project data or final holdout required."""
import unittest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
import joblib
from sklearn.base import clone
from src.classification.model_pipelines import (BookingCleanup,random_forest_pipeline,
    logistic_pipeline,logistic_grid,RF_SPACE)
from src.preprocessing.classification.preprocessing import (PREDICTOR_COLUMNS,NUMERIC_COLUMNS,OHE_CATEGORICAL_COLUMNS)


def example():
    rng=np.random.default_rng(42)
    n=40
    f=pd.DataFrame({c:rng.integers(0,5,n) for c in NUMERIC_COLUMNS})
    f['IsRepeatedGuest']=rng.integers(0,2,n)
    for c in OHE_CATEGORICAL_COLUMNS:
        f[c]=rng.choice(['A','B','C'],n)
    f['Country']=rng.choice(['PRT','CHN','TLS'],n)
    f['Agent']=rng.choice(['9','10','NULL'],n)
    f['Company']='NULL'
    f.loc[0,'Country']=' CN '
    f.loc[0,'Children']=np.nan
    y=np.tile([0,1],n//2)
    return f[PREDICTOR_COLUMNS],y


class TestClassificationMilestone2(unittest.TestCase):
    def test_cleanup(self):
        X,_=example()
        a=BookingCleanup().fit_transform(X)
        self.assertEqual(a.loc[0,'Country'],'CHN')
        self.assertTrue(pd.isna(a.loc[0,'Children']))
        self.assertEqual(a.loc[0,'Company'],'NotApplicable')
        self.assertEqual(list(a.columns),PREDICTOR_COLUMNS)
        pd.testing.assert_frame_equal(a,BookingCleanup().fit_transform(a))
        raw = X.copy()
        raw.loc[1, 'Country'] = 'NA'
        self.assertEqual(BookingCleanup().fit_transform(raw).loc[1, 'Country'], 'NA')
        with self.assertRaises(ValueError):
            BookingCleanup().fit_transform(X.drop(columns=['LeadTime']))

    def test_models_and_artifact_reload(self):
        X,y=example()
        unseen=X.iloc[:3].copy()
        unseen['Country']='UNSEEN'
        for rep in ['rf','original','pca','lda']:
            with self.subTest(rep=rep):
                est=random_forest_pipeline(1).set_params(model__n_estimators=3) if rep=='rf' else logistic_pipeline(rep)
                if rep=='pca':
                    est.set_params(reduction__n_components=5)
                m=clone(est).fit(X,y)
                prob=m.predict_proba(unseen)
                np.testing.assert_allclose(prob.sum(axis=1),1)
                if rep=='lda':
                    self.assertEqual(m.named_steps['model'].n_features_in_,1)
                if rep=='pca':
                    self.assertEqual(m.named_steps['model'].n_features_in_,5)
                with tempfile.TemporaryDirectory() as d:
                    p=Path(d)/'model.joblib'
                    joblib.dump(m,p)
                    np.testing.assert_allclose(joblib.load(p).predict_proba(unseen),prob)

    def test_training_median_precedes_scaling(self):
        X, y = example()
        X["Children"] = 2.0
        X.loc[0, "Children"] = np.nan
        for rep in ["rf", "original", "pca", "lda"]:
            with self.subTest(rep=rep):
                est = random_forest_pipeline(1) if rep == "rf" else logistic_pipeline(rep)
                fitted = est[:2].fit(X, y)
                numeric = fitted.named_steps["preprocessor"].named_transformers_["numeric"]
                self.assertIn("imputer", numeric.named_steps)
                cols = next(cols for name, _, cols in fitted.named_steps["preprocessor"].transformers_ if name == "numeric")
                index = list(cols).index("Children")
                self.assertEqual(numeric.named_steps["imputer"].statistics_[index], 2.0)
                if rep != "rf":
                    self.assertEqual(numeric.named_steps["scaler"].mean_[index], 2.0)
                fitted.transform(X.iloc[[0]])
                self.assertEqual(numeric.named_steps["imputer"].statistics_[index], 2.0)

    def test_search_parameters(self):
        self.assertTrue(set(RF_SPACE).issubset(random_forest_pipeline().get_params()))
        for rep in ['original','pca','lda']:
            est=logistic_pipeline(rep)
            self.assertTrue(set(logistic_grid(rep)).issubset(est.get_params()))
            est.set_params(model__l1_ratio=1.0)

if __name__=='__main__':
    unittest.main()
