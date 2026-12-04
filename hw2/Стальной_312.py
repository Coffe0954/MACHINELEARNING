import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector, min_samples_leaf=None):
    """
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)
    :param min_samples_leaf: (необязательный параметр, бонусное задание 8) минимальное число
     объектов в листе; пороги, у которых в одном из поддеревьев меньше объектов, не рассматриваются

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=np.float64)
    target_vector = np.asarray(target_vector)
    n_objects = feature_vector.shape[0]

    # сортируем объекты по значению признака
    order = np.argsort(feature_vector, kind="mergesort")
    fv_sorted = feature_vector[order]
    y_sorted = target_vector[order].astype(np.float64)

    # позиции, в которых соседние (после сортировки) значения признака различаются:
    # между ними можно поставить порог — тогда оба поддерева непусты
    change_idx = np.nonzero(np.diff(fv_sorted) != 0)[0]
    if change_idx.size == 0:
        # константный признак: порогов нет
        return np.array([]), np.array([]), None, None

    thresholds = (fv_sorted[change_idx] + fv_sorted[change_idx + 1]) / 2.0

    # префиксные суммы: число объектов класса 1 в левой части каждого потенциального сплита
    cum_ones = np.cumsum(y_sorted)
    total_ones = cum_ones[-1]

    left_sizes = (change_idx + 1).astype(np.float64)
    right_sizes = n_objects - left_sizes
    left_ones = cum_ones[change_idx]
    right_ones = total_ones - left_ones

    # бонусное задание 8: не берём пороги, дающие слишком маленькие листья
    if min_samples_leaf is not None:
        valid = (left_sizes >= min_samples_leaf) & (right_sizes >= min_samples_leaf)
        if not np.any(valid):
            return np.array([]), np.array([]), None, None
        thresholds = thresholds[valid]
        left_sizes = left_sizes[valid]
        right_sizes = right_sizes[valid]
        left_ones = left_ones[valid]
        right_ones = right_ones[valid]

    # критерий Джини Q(R) = -|R_l|/|R| H(R_l) - |R_r|/|R| H(R_r)
    p_left = left_ones / left_sizes
    p_right = right_ones / right_sizes
    h_left = 1.0 - p_left ** 2 - (1.0 - p_left) ** 2
    h_right = 1.0 - p_right ** 2 - (1.0 - p_right) ** 2
    ginis = -(left_sizes / n_objects) * h_left - (right_sizes / n_objects) * h_right

    # thresholds отсортированы по возрастанию, поэтому argmax при равных значениях
    # критерия вернёт минимальный порог
    best_idx = int(np.argmax(ginis))
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        # ОШИБКА 1 (исправлена): в исходном коде стояло np.all(sub_y != sub_y[0]) —
        # лист создавался, когда объекты в подвыборке имели РАЗНЫЕ классы.
        # Условие останова: все объекты подвыборки относятся к одному классу.
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        # бонусное задание 8: останов по глубине дерева и по минимальному числу объектов для сплита
        if (self._max_depth is not None and depth >= self._max_depth) or \
                (self._min_samples_split is not None and sub_y.shape[0] < self._min_samples_split):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        # ОШИБКА 2 (исправлена): было range(1, sub_X.shape[1]) — нулевой признак пропускался
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = np.asarray(sub_X[:, feature], dtype=np.float64)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    # ОШИБКА 3 (исправлена): было current_count / current_click.
                    # По лекции категории сортируются по доле объектов класса 1 в категории,
                    # то есть P(класс 1 | категория) = clicks / count
                    ratio[key] = current_click / current_count
                # ОШИБКА 9 (исправлена): было map(lambda x: x[1], ...) — брались значения
                # ratio, а не метки категорий (x[0]), из-за чего categories_map[x] падал с KeyError
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                # ОШИБКА 4 (исправлена): было np.array(map(...)) — в Python 3 объект map
                # не разворачивается автоматически, нужен list(...)
                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])),
                                          dtype=np.float64)
            else:
                raise ValueError

            # ОШИБКА 5 (исправлена): условие `if len(feature_vector) == 3: continue` не имело
            # смысла и случайно пропускало признаки; константные признаки (у которых нет
            # допустимых порогов) корректно отбрасываются проверкой ниже

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._min_samples_leaf)
            # у константного признака порогов нет — пропускаем его
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                # ОШИБКА 6 (исправлена): было "Categorical" (с большой буквы) — из-за опечатки
                # ветка никогда не выполнялась
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            # ОШИБКА 7 (исправлена): Counter(...).most_common(1) возвращает список пар
            # (класс, количество), нужен первый элемент первой пары
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        # ОШИБКА 8 (исправлена): правому поддереву передавались метки sub_y[split] —
        # метки объектов ЛЕВОГО поддерева; нужно брать объекты, не попавшие в левое
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            # в левое поддерево — объекты со значением признака меньше порога
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        # категориальный признак: в левое поддерево уходят категории из categories_split
        if x[feature] in node["categories_split"]:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self._fit_node(np.asarray(X), np.asarray(y), self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
