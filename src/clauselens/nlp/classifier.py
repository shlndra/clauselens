"""Supervised TF-IDF + LogisticRegression clause classifier and playbook alignment."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize

from clauselens.nlp.training_data import PLAYBOOK_CLAUSES, TRAINING_CLAUSES
from clauselens.schemas import ClauseClassification, PredictionScore


class ClauseClassifier:
    """Explainable supervised NLP classifier + TF-IDF playbook comparator."""

    def __init__(self) -> None:
        texts = [item[0] for item in TRAINING_CLAUSES]
        labels = [item[1] for item in TRAINING_CLAUSES]

        self.features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        stop_words="english",
                        max_features=4500,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(4, 5),
                        min_df=2,
                        sublinear_tf=True,
                        max_features=3500,
                    ),
                ),
            ],
            transformer_weights={"word_tfidf": 1.45, "char_tfidf": 0.55},
        )

        self.pipeline = Pipeline(
            [
                ("features", self.features),
                (
                    "clf",
                    LogisticRegression(
                        C=3.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

        # Compute genuine 5-fold stratified cross-validation metrics on the training dataset
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_preds = cross_val_predict(self.pipeline, texts, labels, cv=skf)
        self.cv_accuracy = round(float(accuracy_score(labels, oof_preds)), 4)
        self.cv_macro_f1 = round(float(f1_score(labels, oof_preds, average="macro")), 4)

        # Fit final model on full labeled dataset
        self.pipeline.fit(texts, labels)
        self.classes_: list[str] = list(self.pipeline.named_steps["clf"].classes_)

        # Build dedicated word TF-IDF matrix for human-readable playbook matching
        self.playbook_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        playbook_texts = [p["text"] for p in PLAYBOOK_CLAUSES]
        self.playbook_matrix = normalize(self.playbook_vectorizer.fit_transform(playbook_texts))

    def _explain_prediction(self, text: str, class_idx: int, top_k: int = 5) -> list[str]:
        """Return the top discriminative word n-grams driving the predicted category."""
        word_vec: TfidfVectorizer = self.features.transformer_list[0][1]  # type: ignore[assignment]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]

        word_matrix = word_vec.transform([text])
        word_feature_names = word_vec.get_feature_names_out()
        n_word = len(word_feature_names)

        # First n_word columns of clf.coef_ correspond to word_tfidf
        weights = clf.coef_[class_idx, :n_word]
        row = word_matrix.toarray()[0]
        contributions = row * weights

        top_indices = np.argsort(contributions)[::-1]
        terms: list[str] = []
        for idx in top_indices:
            if contributions[idx] <= 0:
                break
            terms.append(str(word_feature_names[idx]))
            if len(terms) >= top_k:
                break
        return terms

    def _match_playbook(self, text: str) -> tuple[float, str]:
        """Measure cosine similarity against curated balanced reference clauses."""
        vec = normalize(self.playbook_vectorizer.transform([text]))
        sims = (vec @ self.playbook_matrix.T).toarray()[0]
        best_idx = int(np.argmax(sims))
        best_score = round(float(sims[best_idx]), 3)
        return best_score, PLAYBOOK_CLAUSES[best_idx]["title"]

    def classify(self, text: str, top_k: int = 3) -> ClauseClassification:
        """Classify a clause, compute confidence + top-k alternatives, and explain features."""
        probs = self.pipeline.predict_proba([text])[0]
        ranked_indices = np.argsort(probs)[::-1]
        best_idx = int(ranked_indices[0])
        best_category = self.classes_[best_idx]
        best_conf = round(float(probs[best_idx]), 4)

        top_preds = [
            PredictionScore(
                category=self.classes_[int(i)],
                probability=round(float(probs[int(i)]), 4),
            )
            for i in ranked_indices[:top_k]
        ]

        discriminative = self._explain_prediction(text, best_idx, top_k=5)
        playbook_score, playbook_title = self._match_playbook(text)

        return ClauseClassification(
            category=best_category,
            confidence=best_conf,
            top_predictions=top_preds,
            discriminative_terms=discriminative,
            playbook_match_score=playbook_score,
            nearest_playbook_title=playbook_title,
        )


@lru_cache(maxsize=1)
def get_clause_classifier() -> ClauseClassifier:
    """Cached singleton ClauseClassifier so training happens once per process."""
    return ClauseClassifier()
