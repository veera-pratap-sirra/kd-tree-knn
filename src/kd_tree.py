import numpy as np
import heapq

class KDNode:
    def __init__(self, point, label, axis):
        self.point = point
        self.label = label
        self.axis = axis
        self.left = None
        self.right = None


def build_kd_tree(X, y, depth=0):
    if len(X) == 0:
        return None

    k = X.shape[1]
    axis = depth % k

    idx = np.argsort(X[:, axis])
    X, y = X[idx], y[idx]

    mid = len(X) // 2
    node = KDNode(X[mid], y[mid], axis)

    node.left = build_kd_tree(X[:mid], y[:mid], depth + 1)
    node.right = build_kd_tree(X[mid + 1:], y[mid + 1:], depth + 1)

    return node


def knn_search(node, target, k, heap):
    if node is None:
        return

    dist = np.linalg.norm(node.point - target)

    if len(heap) < k:
        heapq.heappush(heap, (-dist, node.label))
    elif dist < -heap[0][0]:
        heapq.heapreplace(heap, (-dist, node.label))

    axis = node.axis
    diff = target[axis] - node.point[axis]

    near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)

    knn_search(near, target, k, heap)

    if len(heap) < k or abs(diff) < -heap[0][0]:
        knn_search(far, target, k, heap)
