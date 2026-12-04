from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    r"""
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух соседних (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    return _find_best_split(feature_vector, target_vector, min_samples_leaf=1)


def _find_best_split(feature_vector, target_vector, min_samples_leaf):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector)
    values = feature_vector[order]
    splits = np.flatnonzero(values[1:] != values[:-1]) + 1
    splits = splits[(splits >= min_samples_leaf) & (values.size - splits >= min_samples_leaf)]
    if splits.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower = values[splits - 1]
    upper = values[splits]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)

    positives = np.cumsum(target_vector[order] == 1)
    left_size = splits.astype(float)
    right_size = values.size - left_size
    left_positive = positives[splits - 1]
    right_positive = positives[-1] - left_positive
    left_pairs = left_positive * (left_size - left_positive)
    right_pairs = right_positive * (right_size - right_positive)
    weighted_pairs = left_pairs * right_size + right_pairs * left_size
    ginis = -2 * weighted_pairs / (values.size * left_size * right_size)

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_count(value, n_samples, minimum, name):
    if value is None:
        return minimum
    if isinstance(value, Integral):
        if value >= minimum:
            return value
    elif isinstance(value, Real) and 0 < value <= 1:
        if value < 1 or name == "min_samples_split":
            return max(minimum, ceil(value * n_samples))
    raise ValueError(f"Invalid {name}: {value!r}")


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth):
        self._depth = max(self._depth, depth)
        majority = np.bincount(sub_y).argmax()
        if (
            np.all(sub_y == sub_y[0])
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(sub_y) < self._min_samples_split
        ):
            node["type"] = "terminal"
            node["class"] = majority
            return

        feature_best = None
        gini_best = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if feature_type == "real":
                feature_vector = values.astype(float, copy=False)
            else:
                categories, codes, counts = np.unique(
                    values, return_inverse=True, return_counts=True
                )
                positive_counts = np.bincount(
                    codes[sub_y == 1], minlength=categories.size
                )
                order = np.argsort(positive_counts / counts, kind="stable")
                ranks = np.empty(categories.size, dtype=int)
                ranks[order] = np.arange(categories.size)
                feature_vector = ranks[codes]

            _, _, threshold, gini = _find_best_split(
                feature_vector, sub_y, self._min_samples_leaf
            )
            if gini is None or gini <= gini_best:
                continue

            feature_best = feature
            gini_best = gini
            split = feature_vector < threshold
            if feature_type == "real":
                split_rule = {"threshold": threshold}
            else:
                split_rule = {"categories_split": set(categories[ranks < threshold])}

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = majority
            return

        node.update(type="nonterminal", feature_split=feature_best, **split_rule)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must contain the same nonzero number of samples")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Specify one feature type per column")
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("Unknown feature type")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        classes, labels = np.unique(y, return_inverse=True)
        if classes.size > 2:
            raise ValueError("DecisionTree supports binary classification")
        self._min_samples_leaf = _sample_count(
            self.min_samples_leaf, len(y), 1, "min_samples_leaf"
        )
        self._min_samples_split = max(
            2 * self._min_samples_leaf,
            _sample_count(self.min_samples_split, len(y), 2, "min_samples_split"),
        )
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._depth = 0
        self._fit_node(X, labels, self._tree, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same columns as the training data")
        labels = np.array([self._predict_node(row, self._tree) for row in X], dtype=int)
        return self.classes_[labels]

    def get_depth(self):
        return self._depth
