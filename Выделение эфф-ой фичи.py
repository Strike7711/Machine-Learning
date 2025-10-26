import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
np.random.seed(42)


class Model_template:
    def __init__(
            self,
            X_train,
            X_val,
            y_train,
            y_val,
            frozen_feature_set=None
    ):
        """
        Инициализация шаблона ML-модели.

        inputs:
            X_train (pd.DataFrame) - Датафрейм с фичами для обучения;
            X_val (pd.DataFrame) - Датафрейм с фичами для валидации;
            y_train (np.ndarray) - Вектор таргета для обучения;
            y_val (np.ndarray) - Вектор таргета для валидации;
            frozen_feature_set (List) - Фичи, которые нельзя исключать (по умолчанию пустой список).
        """
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val

        # Список всех признаков
        self.features = list(X_train.columns)

        # Фичи, которые нельзя удалять
        self.frozen_feature_set = frozen_feature_set if frozen_feature_set is not None else []

        # Проверка, что frozen_feature_set является подмножеством features
        if not set(self.frozen_feature_set).issubset(set(self.features)):
            raise ValueError("frozen_feature_set содержит признаки, отсутствующие в features")

        # Актуальный набор признаков (по умолчанию все признаки)
        self.feature_set = self.features.copy()

    def fit(self):
        """
        Обучение модели на выбранном наборе признаков.
        """
        X = self.X_train[self.feature_set]
        self.model = LinearRegression()
        self.model.fit(X, self.y_train)

    def predict(self):
        """
        Предсказание на тестовых данных.
        """
        if not hasattr(self, 'model'):
            raise RuntimeError("Модель не обучена. Вызовите fit() перед predict().")
        X = self.X_val[self.feature_set]
        return self.model.predict(X)


def leave_one_out(model, metric):
    # Проверка assert'ами
    assert hasattr(model, 'fit') and callable(model.fit), "Model must have fit method"
    assert hasattr(model, 'predict') and callable(model.predict), "Model must have predict method"
    assert callable(metric), "Metric must be callable"

    # Сохранили исходный набор фич
    orig_set = model.feature_set.copy()

    # Обучаем на исходных данных и считаем метрику
    model.feature_set = orig_set  # убедимся, что используем полный набор
    model.fit()
    y_pred = model.predict()
    metric_as_is = metric(model.y_val, y_pred)

    cond = [f for f in orig_set if f not in model.frozen_feature_set]
    metrics = {}

    for feature in cond:
        new_set = [f for f in orig_set if f != feature]
        model.feature_set = new_set
        model.fit()
        y_pred = model.predict()
        metrics[feature] = metric(model.y_val, y_pred)

    if not metrics:
        raise ValueError("No features available for exclusion (all features are frozen)")

    excluded_feature = min(metrics.keys(), key=lambda k: metrics[k])
    metric_to_be = metrics[excluded_feature]

    # Обучаем финальную модель без наименее значимого признака
    final_feature_set = [f for f in orig_set if f != excluded_feature]
    model.feature_set = final_feature_set
    model.fit()

    return model, metric_as_is, metric_to_be, excluded_feature


def leave_m_out(model, metric, m):
    """
    Leave-m-out тест.

    inputs:
        - model (Model_template) - класс с инициализированной ML-моделью;
        - metric (Callable) - функция расчёта метрики, получает на вход (y_true, y_pred);
        - m (int) - количество исключаемых фичей.

    return:
        - model (Model_template) - обученная модель после удаления самой незачимой фичи;
        - metric_as_is (float) - метрика до удаления фичи;
        - metric_to_be (float) - метрика после удаления фичи;
        - excluded_features (list) - список исключённых фичей.
    """

    # Проверка assert'ами
    assert hasattr(model, 'fit') and callable(model.fit), "Model must have fit method"
    assert hasattr(model, 'predict') and callable(model.predict), "Model must have predict method"
    assert callable(metric), "Metric must be callable"

    # Сохранили исходный набор фич
    orig_set = model.feature_set.copy()
    orig_iter_set = model.feature_set.copy()
    excluded_features = []

    # Обучаем на исходных данных и считаем метрику
    model.feature_set = orig_set  # убедимся, что используем полный набор
    model.fit()
    y_pred = model.predict()
    metric_as_is = metric(model.y_val, y_pred)

    to_delete = [f for f in orig_set if f not in model.frozen_feature_set]

    for i in range(m):
        metrics = {}
        for feature in to_delete:
            new_set = [f for f in orig_iter_set if f != feature]
            model.feature_set = new_set
            model.fit()
            y_pred = model.predict()
            metrics[feature] = metric(model.y_val, y_pred)

        if not metrics:
            raise ValueError("No features available for exclusion (all features are frozen)")

        excluded_features.append(min(metrics.keys(), key=lambda k: metrics[k]))
        to_delete.remove(min(metrics.keys(), key=lambda k: metrics[k]))
        orig_iter_set.remove(min(metrics.keys(), key=lambda k: metrics[k]))
    metric_to_be = metrics[excluded_features[-1]]

    model.feature_set = [f for f in orig_set if f not in excluded_features]
    model.fit()

    return model, metric_as_is, metric_to_be, excluded_features


# Это просто функция для дебага, её не нужно править и изменять
def gen_synth_data(n_features = 3, n_obs = 1000):

    X_train, X_val = pd.DataFrame(), pd.DataFrame()

    for i in range(n_features):
        X_train[f'X_{i}'], X_val[f'X_{i}'] = np.random.normal(0,1, n_obs), np.random.normal(0,1, n_obs)

    coeffs = np.linspace(1,0,n_features)
    y_train, y_val = X_train.to_numpy() @ coeffs, X_val.to_numpy() @ coeffs

    return X_train, y_train, X_val, y_val


X_train, y_train, X_val, y_val = gen_synth_data(4, 1000)
model = Model_template(X_train, X_val, y_train, y_val, ['X_3'])
metric = mean_squared_error

fitted_model, metric_as_is, metric_to_be, excluded_feature = leave_one_out(model, metric)

assert excluded_feature == 'X_2'
assert fitted_model.feature_set != fitted_model.features
assert 'X_3' in fitted_model.feature_set
print('Success_1!!!')


X_train, y_train, X_val, y_val = gen_synth_data(5, 1000)
model = Model_template(X_train, X_val, y_train, y_val, ['X_3', 'X_2'])
metric = mean_squared_error

fitted_model, metric_as_is, metric_to_be, excluded_features = leave_m_out(model, metric, 2)
assert excluded_features == ['X_4', 'X_1'] or excluded_features == ['X_1', 'X_4']
assert fitted_model.feature_set != fitted_model.features
assert 'X_3' in fitted_model.feature_set
assert 'X_2' in fitted_model.feature_set
print('Success_2!!!')
