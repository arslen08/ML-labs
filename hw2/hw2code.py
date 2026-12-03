import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin

def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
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
    order = np.argsort(feature_vector)
    x = np.asarray(feature_vector, dtype=float)[order]
    y = np.asarray(target_vector)[order]
    indices = np.where(x[:-1] != x[1:])[0]
    thresholds = (x[indices] + x[indices + 1]) / 2
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None

    n = len(y)
    n_left = indices + 1
    n_right = n - n_left
    ones = np.cumsum(y == 1)
    p_left = ones[indices] / n_left
    p_right = (ones[-1] - ones[indices]) / n_right
    h_left = 1 - p_left**2 - (1 - p_left)**2
    h_right = 1 - p_right**2 - (1 - p_right)**2
    ginis = -(n_left * h_left + n_right * h_right) / n
    best = np.where(np.isclose(ginis, ginis.max(), atol=1e-14, rtol=0))[0][0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(t not in ('real', 'categorical') for t in feature_types):
            raise ValueError('There is unknown feature type')
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node['type'] = 'terminal'
        node['class'] = Counter(sub_y).most_common(1)[0][0]
        if np.all(sub_y == sub_y[0]):
            return
        if self.max_depth is not None and depth >= self.max_depth:
            return
        min_split = self.min_samples_split if self.min_samples_split is not None else 2
        min_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1
        if len(sub_y) < min_split or len(sub_y) < 2 * min_leaf:
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}
            if feature_type == 'real':
                feature_vector = sub_X[:, feature].astype(float)
            else:
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key in counts:
                    ratio[key] = clicks[key] / counts[key]
                sorted_categories = sorted(sorted(counts), key=lambda key: ratio[key])
                categories_map = {key: i for i, key in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if len(thresholds) == 0:
                continue
            if min_leaf > 1:
                n_left = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (n_left >= min_leaf) & (len(sub_y) - n_left >= min_leaf)
                if not np.any(valid):
                    continue
                thresholds = thresholds[valid]
                ginis = ginis[valid]
                best = np.where(np.isclose(ginis, ginis.max(), atol=1e-14, rtol=0))[0][0]
                threshold = thresholds[best]
                gini = ginis[best]

            if gini_best is None or gini > gini_best + 1e-14:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold
                if feature_type == 'real':
                    threshold_best = threshold
                else:
                    threshold_best = [key for key in categories_map
                                      if categories_map[key] < threshold]
        if feature_best is None:
            return
        node['type'] = 'nonterminal'
        node['feature_split'] = feature_best
        if self.feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best
        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']
        feature = node['feature_split']
        if self.feature_types[feature] == 'real':
            go_left = float(x[feature]) < node['threshold']
        else:
            go_left = x[feature] in node['categories_split']
        if go_left:
            return self._predict_node(x, node['left_child'])
        return self._predict_node(x, node['right_child'])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError('Only binary classification is supported')
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in np.asarray(X):
            predicted.append(self._predict_node(x, self._tree))
        return self.classes_[np.array(predicted, dtype=int)]