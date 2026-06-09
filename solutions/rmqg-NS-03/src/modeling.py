from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from common import build_text
from rule_features import RuleFeatureExtractor


class TextSelector(BaseEstimator, TransformerMixin):
    def __init__(self, mode="all"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [build_text(row, self.mode) for row in X]


class RowTfidfFeatures(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.user_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        self.all_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)
        self.all_word = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b|[\u4e00-\u9fff]",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.rule = RuleFeatureExtractor()

    def fit(self, X, y=None):
        self.user_char.fit([build_text(row, "user") for row in X])
        self.all_char.fit([build_text(row, "all") for row in X])
        self.all_word.fit([build_text(row, "all") for row in X])
        self.rule.fit(X, y)
        return self

    def transform(self, X):
        mats = [
            self.user_char.transform([build_text(row, "user") for row in X]),
            self.all_char.transform([build_text(row, "all") for row in X]),
            self.all_word.transform([build_text(row, "all") for row in X]),
            self.rule.transform(X) * 0.8,
        ]
        return sparse.hstack(mats, format="csr")
