# KD-Tree for k-Nearest Neighbors

## Objective
Implement a k-d tree from scratch to accelerate kNN classification and compare
its performance against brute-force kNN.

## Dataset
Iris dataset (150 samples, 4 features, 3 classes).

## Methodology
- Balanced k-d tree built using median split along rotating axes.
- kNN search using recursive backtracking with pruning.
- Majority voting for classification.

## Complexity
| Method | Build Time | Query Time |
|------|-----------|-----------|
| Brute-force | - | O(nd) |
| KD-Tree | O(n log n) | O(log n) average |

## Results
| Method | Accuracy | Time (s) |
|------|---------|---------|
| KD-Tree kNN | ~0.97 | X |
| Brute-force kNN | ~0.97 | Y |

## Observations
- Both methods achieve similar accuracy.
- For small, low-dimensional datasets like Iris, speedup is limited.
- KD-trees scale better for larger datasets.
  Note:Although the KD-tree implementation shows significantly lower query latency on the Iris dataset, this dataset is small and low-dimensional. In practice, KD-tree performance gains become more meaningful for larger datasets, while brute-force methods remain competitive for small inputs.

## Conclusion
KD-trees improve query efficiency without sacrificing accuracy, especially
for large datasets.
