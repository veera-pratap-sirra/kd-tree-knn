from collections import Counter
from .kd_tree import build_kd_tree, knn_search

class KNNKDTree:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.tree = build_kd_tree(X, y)

    def predict_one(self, x):
        heap = []
        knn_search(self.tree, x, self.k, heap)
        labels = [label for _, label in heap]
        return Counter(labels).most_common(1)[0][0]

    def predict(self, X):
        return [self.predict_one(x) for x in X]
