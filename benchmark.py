import time
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from src.knn_kd_tree import KNNKDTree

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# KD-Tree kNN
kd = KNNKDTree(k=3)
start = time.perf_counter()
kd.fit(X_train, y_train)
preds_kd = kd.predict(X_test)
kd_time = time.perf_counter() - start
kd_acc = accuracy_score(y_test, preds_kd)

# sklearn brute-force
sk = KNeighborsClassifier(n_neighbors=3, algorithm="brute")
start = time.perf_counter()
sk.fit(X_train, y_train)
preds_sk = sk.predict(X_test)
sk_time = time.perf_counter() - start
sk_acc = accuracy_score(y_test, preds_sk)

print("KD-Tree kNN:")
print(" Accuracy:", kd_acc)
print(" Time:", kd_time)

print("\nBrute-force kNN:")
print(" Accuracy:", sk_acc)
print(" Time:", sk_time)
