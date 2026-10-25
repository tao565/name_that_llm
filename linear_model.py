"""Linear SVM with normalized ranking scores for the local inference UI."""
import numpy as np
from scipy.special import softmax
from sklearn.svm import LinearSVC


class RankedLinearSVC(LinearSVC):
    def predict_proba(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        # This is a normalized ranking score, not a calibrated probability.
        return softmax(scores, axis=1)
