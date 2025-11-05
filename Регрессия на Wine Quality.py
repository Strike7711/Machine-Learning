from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor

# Настройка визуализации
plt.style.use('default')  # возвращает к обычному matplotlib
sns.set_palette("husl")  # Равномерное распределение цветов по насыщенности и яркости
# Настройки отображения Pandas
pd.set_option('display.max_columns', None)   # Показать все столбцы
pd.set_option('display.width', None)         # Без ограничения ширины     таблицы показываются полностью, без сокращений
pd.set_option('display.max_colwidth', None)  # Без ограничения ширины столбцов

# ЗАДАНИЕ 1
print('Задание 1')
# fetch dataset
wine_quality = fetch_ucirepo(id=186)

# data (as pandas dataframes)
X = wine_quality.data.features
y = wine_quality.data.targets

# variable information
print('Типы данных в датасете:')
print(wine_quality.variables, '\n')
print('Размер итоговой матрицы X:', X.shape, '\n')
print('Первые 5 строк датасета:')
print(X.head(), '\n')
print('Первые 5 таргетов:')
print(y.head(), '\n')

# Проверка пропущенных значений
print('\n ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ:')
missing_values = X.isnull().sum()  # Series с количеством пропусков по каждому столбцу
print('Пропущенные значения по признакам:')
for col, missing in missing_values.items():
    # missing_values.items() возвращает пары (название_столбца, количество_пропусков)
    print(f'  {col}: {missing} пропущенных значений')

print(f'Всего признаков с пропущенными значениями: {sum(missing_values > 0)}')

# Анализ типов данных
print('\n ТИПЫ ДАННЫХ:')
print(X.dtypes)
categorical_features = X.select_dtypes(include=['object']).columns
# 'object' в pandas обычно означает строковые (text) данные или смешанные типы,
# которые часто соответствуют категориальным признакам
# .columns Возвращает только названия столбцов (индекс с именами признаков)
print(f'Категориальные признаки: {list(categorical_features)}')
print(f'Количество категориальных признаков: {len(categorical_features)}')

# Статистическое описание данных
print('\n СТАТИСТИЧЕСКОЕ ОПИСАНИЕ ПРИЗНАКОВ:')
print(X.describe())

print('\n СТАТИСТИЧЕСКОЕ ОПИСАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ:')
print(y.describe())

# Анализ распределения целевой переменной
print('\n РАСПРЕДЕЛЕНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ:')
target_counts = y['quality'].value_counts().sort_index()
# .sort_index() - сортирует результаты по возрастанию индекса (значения качества)
print(target_counts)

# ВИЗУАЛИЗАЦИЯ
# ГРАФИК 1: Распределение целевой переменной (отдельный график)
plt.figure(figsize=(10, 6))
plt.bar(target_counts.index, target_counts.values)
# target_counts.index - значения качества (3,4,5,6,7,8)
# target_counts.values - количество наблюдений для каждого качества
plt.title('Распределение качества вина')
plt.xlabel('Качество')
plt.ylabel('Количество')
for i, v in enumerate(target_counts.values):
    plt.text(target_counts.index[i], v + 10, str(v), ha='center')  # ha - выравнивание по центру (горизонтальное)
    # target_counts.index[i] - координата X (значение качества)
    # str(v) - текст для отображения (число); v + 10 - координата Y (высота столбца + 10 для отступа)
plt.grid(axis='y', alpha=0.3)  # Сетка только по оси Y с прозрачностью 30%
plt.tight_layout()
plt.show()

# ГРАФИК 2: Корреляционная матрица (отдельный график)
plt.figure(figsize=(12, 10))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f', linewidths=0.5)
plt.title('Корреляционная матрица признаков', fontsize=14)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ГРАФИК 3: 6 subplot - 3 гистограммы и 3 диаграммы рассеяния
# Выберем 3 наиболее интересных признака для анализа
numeric_columns = X.select_dtypes(include=[np.number]).columns
print(f'\nДоступные числовые признаки: {list(numeric_columns)}')

# Выбираем 3 признака для анализа (можно изменить на любые другие)
selected_features = []
selected_features.append('alcohol')  # содержание этанола в %
selected_features.append('volatile_acidity')  # содержимое летучих кислот (в основном уксусной)
selected_features.append('pH')   # водородный показатель

print(f'Выбранные признаки для анализа: {selected_features}')

plt.figure(figsize=(18, 12))

# Верхний ряд: гистограммы распределения признаков
for i, feature in enumerate(selected_features):
    plt.subplot(2, 3, i + 1)  # 2 строки, 3 столбца, позиции 1,2,3
    plt.hist(X[feature], bins=20, alpha=0.7, edgecolor='black', color=f'C{i}')
    plt.title(f'Распределение {feature}')
    plt.xlabel(feature)
    plt.ylabel('Частота')
    plt.grid(alpha=0.3)


# Нижний ряд: диаграммы рассеяния (зависимость от качества)
for i, feature in enumerate(selected_features):
    plt.subplot(2, 3, i + 4)  # 2 строки, 3 столбца, позиции 4,5,6
    plt.scatter(X[feature], y['quality'], alpha=0.6, color=f'C{i}')
    plt.title(f'Зависимость качества от {feature}')
    plt.xlabel(feature)
    plt.ylabel('Качество вина')
    plt.grid(alpha=0.3)
plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=3.0)
plt.show()

# Построение дерева решений
X_train, X_test, y_train, y_test = train_test_split(
    X, y['quality'], test_size=0.3, random_state=42, stratify=y['quality']
)
# stratify=y['quality'] гарантирует, что распределение целевой переменной (quality)
# в обучающей и тестовой выборках будет пропорционально одинаковым

# Дерево глубины 3 для хорошей визуализации
dt_regressor = DecisionTreeRegressor(
    max_depth=3,           # Ограничиваем глубину для визуализации
    random_state=42,       # Для воспроизводимости
    min_samples_split=20,  # Минимальное количество samples для разделения
    min_samples_leaf=10    # Минимальное количество samples в листе
)

# Обучение модели
dt_regressor.fit(X_train, y_train)
print(f"Глубина дерева: {dt_regressor.get_depth()}")
print(f"Количество листьев: {dt_regressor.get_n_leaves()}")

y_pred = dt_regressor.predict(X_test)
# y_pred_rounded = np.round(y_pred).astype(int)   # округляем и преобразуем в int
# y_pred_rounded = np.clip(y_pred_rounded, 3, 8)  # Ограничим предсказания в диапазоне 3-8 (как в исходных данных)

# Метрики регрессии
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")


plt.figure(figsize=(20, 12))
plot_tree(dt_regressor,
          feature_names=X.columns,
          filled=True,           # Заливка цветом по значению
          rounded=True,          # Закругленные углы
          fontsize=12,           # Размер шрифта
          proportion=True,       # Показывать пропорции
          precision=2)           # Количество знаков после запятой

plt.title('Дерево решений для предсказания качества вина (глубина = 3)', fontsize=16)
plt.tight_layout()
print('\n')
print('ВЫВОД 1: полученное дерево решений, несмотря на малую глубину, неполохо справляется с решением задачи регресии.'
      ' Средняя абсолютная ошибка прогноза составляет всего половину балла. \n')
plt.show()


# ЗАДАНИЕ 2
print('Задание 2')

# Параметры для исследования
max_leaves_range = range(4, 51, 2)  # Количество листьев от 4 до 50 с шагом 2
# criteria = ['squared_error', 'absolute_error']
criteria = ['squared_error', 'friedman_mse', 'poisson']  # Все быстрые! (это критерии ветвления (разделения дерева))
# squared_error - измеряет среднюю квадратичную ошибку - насколько значения в узле отклоняются от среднего
# friedman_mse - тот же MSE, но с учетом размера подвыборок
# poisson - Отклонение от пуассоновского распределения
# "Разделяем так, чтобы в каждой группе качество вин следовало пуассоновскому распределению"

# Словари для хранения результатов
train_scores = {criterion: [] for criterion in criteria}
cv_scores = {criterion: [] for criterion in criteria}

for criterion in criteria:
    print(f"\nКритерий: {criterion}")

    for max_leaves in max_leaves_range:
        # Создаем дерево с ограничением по количеству листьев
        tree = DecisionTreeRegressor(
            max_leaf_nodes=max_leaves,
            criterion=criterion,
            random_state=42
        )

        # Обучаем на всей тренировочной выборке
        tree.fit(X_train, y_train)  # гораздо сложнее для MAE !!!

        # Оценка на обучающей выборке
        train_pred = tree.predict(X_train)
        train_mae = mean_absolute_error(y_train, train_pred)
        train_scores[criterion].append(train_mae)

        # Кросс-валидация (скользящий контроль)
        cv_scores_fold = cross_val_score(tree, X_train, y_train,
                                         cv=5,  # Количество фолдов (разбиений)
                                         scoring='neg_mean_absolute_error')
        # В sklearn метрики ошибок возвращаются с минусом, то сделано для унификации: чем больше score, тем лучше модель
        # neg_mean_absolute_error = -MAE

        cv_mae = -cv_scores_fold.mean()  # cv_scores_fold содержит 5 значений (по одному на каждый фолд)
        # .mean() вычисляет среднее значение по всем фолдам
        # Минус перед выражением убирает отрицательный знак

        cv_scores[criterion].append(cv_mae)  # добавили в массив значений метрик

    print(f"Завершено для {len(max_leaves_range)} значений")

# Визуализация результатов
plt.figure(figsize=(15, 10))

# График для обучающей выборки
plt.subplot(2, 1, 1)
for criterion in criteria:
    plt.plot(max_leaves_range, train_scores[criterion],
             marker='o', linewidth=2, label=f'{criterion}')
    # marker='o' - рисует кружки в каждой точке данных; linewidth=2 - толщина линии

plt.title('Зависимость качества на ОБУЧАЮЩЕЙ выборке от числа листьев', fontsize=14)
plt.xlabel('Количество листьев в дереве')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(max_leaves_range[::2])  # Подписи через один для читаемости

# График для скользящего контроля
plt.subplot(2, 1, 2)
for criterion in criteria:
    plt.plot(max_leaves_range, cv_scores[criterion],
             marker='s', linewidth=2, label=f'{criterion}')

plt.title('Зависимость качества на СКОЛЬЗЯЩЕМ КОНТРОЛЕ от числа листьев', fontsize=14)
plt.xlabel('Количество листьев в дереве')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(max_leaves_range[::2])

plt.tight_layout()

# Анализ оптимальных параметров
print("\n" + "=" * 50)
print("АНАЛИЗ ОПТИМАЛЬНЫХ ПАРАМЕТРОВ")
print("=" * 50)

for criterion in criteria:
    # Находим оптимальное количество листьев для скользящего контроля
    best_cv_idx = np.argmin(cv_scores[criterion])  # Находим оптимальное количество листьев для скользящего контроля
    best_train_idx = np.argmin(train_scores[criterion])  # Находим оптимальное количество листьев для обучения
    best_leaves = max_leaves_range[best_cv_idx]  # Достаем из диапазона количество листьев, соответствующее этой позиции
    best_cv_score = cv_scores[criterion][best_cv_idx]
    appr_train_score = train_scores[criterion][best_cv_idx]  # ЭТО НЕ ЛУЧШИЙ MAE НА ОБУЧЕНИИ, ЭТО СООТВ-ИЙ ЛУЧШЕМУ НА CV
    best_train_score = train_scores[criterion][best_train_idx]  # А вот это лучший MAE на обучении

    print(f"\nКритерий: {criterion}")
    print(f"Оптимальное количество листьев для CV: {best_leaves}")
    print(f"Лучший MAE на скользящем контроле (CV): {best_cv_score:.4f}")
    print(f"Соответствующий MAE на обучающей выборке: {appr_train_score:.4f}")
    print(f"Лучший MAE на обучающей выборке: {best_train_score:.4f}")

print('\n')
print('ВЫВОД 2: для обучения увеличение числа листьев приводит к улучшению модели вне зависимости от критерия, однако'
      ' слишком большое число листьев может привести к переобучению. \n '
      'Для кросс-валидации такой подход эффективен лишь '
      'до определённого количества листьев, дальше модель начинает ухудшаться.')

plt.show()

# ЗАДАНИЕ 3
print('\n')
print('Задание 3')

# Создаем модель градиентного бустинга
gb_regressor = GradientBoostingRegressor(
    n_estimators=100,        # Количество деревьев
    learning_rate=0.1,       # Скорость обучения
    max_depth=3,             # Глубина каждого дерева
    random_state=42,
    subsample=0.8           # Доля samples для каждого дерева
)

# Обучаем модель
gb_regressor.fit(X_train, y_train)

y_pred_gb = gb_regressor.predict(X_test)
# Метрики
test_mae_gb = mean_absolute_error(y_test, y_pred_gb)
test_mse_gb = mean_squared_error(y_test, y_pred_gb)
print(f"MAE у бустинга на тестовой выборке: {test_mae_gb:.4f}")
print(f"MSE у бустинга на тестовой выборке: {test_mse_gb:.4f}")

print('\n')
print('Сравнение с деревом из задания 1:')
print(f' MAE для обычного дерева глубины 3: {mae:.4f}')
print(f' MSE для обычного дерева глубины 3: {mse:.4f}')
print('\n')

# Важность признаков из модели
feature_importance_gb = pd.DataFrame({
    'feature': X.columns,
    'importance': gb_regressor.feature_importances_  # Возвращает массив numpy с важностью каждого признака
    # Значения нормализованы: сумма всех важностей = 1
}).sort_values('importance', ascending=False)  # ascending=False - сортировка по убыванию

# Для каждого признака вычисляется:
# importance = (количество_разделений_с_признаком × улучшение_качества) / общее_количество_разделений
# Или более точно:
# importance = сумма(улучшение_ошибки_во_всех_разделениях_с_признаком)

print("Топ-5 самых важных признаков:")
print(feature_importance_gb.head())

# Визуализация важности признаков
plt.figure(figsize=(12, 8))
sns.barplot(data=feature_importance_gb, x='importance', y='feature')
plt.title('Важность признаков в градиентном бустинге', fontsize=16)
plt.xlabel('Важность')
plt.ylabel('Признаки')
plt.tight_layout()
plt.show()

# Визуализация первых 3-х деревьев
# Создаем подграфики для первых 3 деревьев
# fig, axes = plt.subplots(1, 3, figsize=(24, 8))
#
# for i in range(3):
#     # Визуализируем i-ое дерево
#     plot_tree(gb_regressor.estimators_[i, 0],
#               feature_names=X.columns,
#               filled=True,
#               rounded=True,
#               ax=axes[i],
#               fontsize=8,
#               proportion=True)
#     axes[i].set_title(f'Дерево {i+1} в ансамбле бустинга', fontsize=12)
#
# plt.tight_layout()
# plt.show()

print('\n')
print('ВЫВОД 3: признак alcohol (содержание этанола в %) является самым важным в датасете.\n'
      'По сравнению с обычным деревом, модель градиентного бустинга лучше справляется с решением задачи '
      '(метрики MAE и MSE у неё меньше).')

for i in range(3):
    # Создаем отдельный график для каждого дерева
    plt.figure(figsize=(20, 12))

    # Визуализируем i-ое дерево
    plot_tree(gb_regressor.estimators_[i, 0],
              feature_names=X.columns,
              filled=True,  # Заливает узлы цветом в зависимости от значения/класса
              rounded=True,  # Скругляет углы узлов для более красивого вида
              fontsize=10,  # Увеличили шрифт для читаемости
              proportion=True,  # Показывает проценты вместо абсолютных количеств
              precision=2)  # Количество знаков после запятой для числовых значений
    # gb_regressor.estimators_ - это массив всех деревьев в бустинге
    # [i, 0] означает:
    #   i - номер дерева (0, 1, 2...)
    #   0 - для GradientBoostingRegressor всегда 0 (у классификатора может быть несколько)

    plt.title(f'Дерево {i + 1} в ансамбле градиентного бустинга',
              fontsize=16)  # увеличенный текст
    plt.tight_layout()
    plt.show()


# ЗАДАНИЕ 4
print('\n')
print('Задание 4')

# Параметры для исследования
n_estimators_range = range(10, 201, 10)  # Количество деревьев от 10 до 200 с шагом 10

# Словари для хранения результатов
train_scores_gb = []
cv_scores_gb = []

print("Исследуем зависимость качества градиентного бустинга от количества деревьев...")

for n_estimators in n_estimators_range:
    # Создаем модель градиентного бустинга с текущим количеством деревьев
    gb_current = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        subsample=0.8
    )

    # Обучаем модель
    gb_current.fit(X_train, y_train)

    # Оценка на обучающей выборке
    train_pred_gb = gb_current.predict(X_train)
    train_mae_gb = mean_absolute_error(y_train, train_pred_gb)
    train_scores_gb.append(train_mae_gb)

    # Кросс-валидация (скользящий контроль)
    cv_scores_fold_gb = cross_val_score(gb_current, X_train, y_train,
                                        cv=5, scoring='neg_mean_absolute_error')
    cv_mae_gb = -cv_scores_fold_gb.mean()
    cv_scores_gb.append(cv_mae_gb)

    if n_estimators % 50 == 0:  # Прогресс каждые 50 деревьев
        print(f"Завершено для {n_estimators} деревьев")

print(f"Завершено для {len(n_estimators_range)} значений")

# Визуализация результатов
plt.figure(figsize=(15, 10))

# График для обучающей выборки
plt.subplot(2, 1, 1)
plt.plot(n_estimators_range, train_scores_gb,
         marker='o', linewidth=2, color='blue', label='Обучающая выборка')
plt.title('Зависимость качества на ОБУЧАЮЩЕЙ выборке от количества деревьев', fontsize=14)
plt.xlabel('Количество деревьев в ансамбле')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(n_estimators_range[::2])

# График для скользящего контроля
plt.subplot(2, 1, 2)
plt.plot(n_estimators_range, cv_scores_gb,
         marker='s', linewidth=2, color='red', label='Скользящий контроль')
plt.title('Зависимость качества на СКОЛЬЗЯЩЕМ КОНТРОЛЕ от количества деревьев', fontsize=14)
plt.xlabel('Количество деревьев в ансамбле')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(n_estimators_range[::2])

plt.tight_layout()
print('\n')
print('ВЫВОД 4: на графиках видно, что на обучении качество градиентного бустинга всегда лучше (MAE меньше),\n '
      'чем у градиентного бустинга на кросс-валидации, с ростом числа деревьев тенденция не меняется.')

plt.show()


# ЗАДАНИЕ 3 (Случайный лес)
print('\n')
print('Задание 3 (Случайный лес)')

# Создаем модель случайного леса
rf_regressor = RandomForestRegressor(
    n_estimators=100,        # Количество деревьев
    max_depth=3,             # Глубина каждого дерева
    random_state=42,
    max_samples=0.8          # Доля samples для каждого дерева
)

# Обучаем модель
rf_regressor.fit(X_train, y_train)

y_pred_rf = rf_regressor.predict(X_test)
# Метрики
test_mae_rf = mean_absolute_error(y_test, y_pred_rf)
test_mse_rf = mean_squared_error(y_test, y_pred_rf)
print(f"MAE у случайного леса на тестовой выборке: {test_mae_rf:.4f}")
print(f"MSE у случайного леса на тестовой выборке: {test_mse_rf:.4f}")

print('\n')
print('Сравнение с деревом из задания 1:')
print(f' MAE для обычного дерева глубины 3: {mae:.4f}')
print(f' MSE для обычного дерева глубины 3: {mse:.4f}')
print('\n')

# Важность признаков из модели
feature_importance_rf = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_regressor.feature_importances_
}).sort_values('importance', ascending=False)

print("Топ-5 самых важных признаков:")
print(feature_importance_rf.head())

# Визуализация важности признаков
plt.figure(figsize=(12, 8))
sns.barplot(data=feature_importance_rf, x='importance', y='feature')
plt.title('Важность признаков в случайном лесу', fontsize=16)
plt.xlabel('Важность')
plt.ylabel('Признаки')
plt.tight_layout()
plt.show()

# Визуализация первых 3-х деревьев
for i in range(3):
    # Создаем отдельный график для каждого дерева
    plt.figure(figsize=(20, 12))

    # Визуализируем i-ое дерево
    plot_tree(rf_regressor.estimators_[i],
              feature_names=X.columns,
              filled=True,
              rounded=True,
              fontsize=10,
              proportion=True,
              precision=2)

    plt.title(f'Дерево {i + 1} в случайном лесу',
              fontsize=16)
    plt.tight_layout()
    plt.show()

print('\n')
print('ВЫВОД 5: признак alcohol (содержание этанола в %) является самым важным в датасете.\n'
      'По сравнению с обычным деревом, модель случайного леса лучше справляется с решением задачи '
      '(метрики MAE и MSE у неё меньше).\n'
      'Однако, по сравнению с бустингом, результаты хуже.')


# ЗАДАНИЕ 4 (Случайный лес)
print('\n')
print('Задание 4 (Случайный лес)')

# Параметры для исследования
n_estimators_range = range(10, 201, 10)  # Количество деревьев от 10 до 200 с шагом 10

# Словари для хранения результатов
train_scores_rf = []
cv_scores_rf = []

print("Исследуем зависимость качества случайного леса от количества деревьев...")

for n_estimators in n_estimators_range:
    # Создаем модель случайного леса с текущим количеством деревьев
    rf_current = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=3,
        random_state=42,
        max_samples=0.8
    )

    # Обучаем модель
    rf_current.fit(X_train, y_train)

    # Оценка на обучающей выборке
    train_pred_rf = rf_current.predict(X_train)
    train_mae_rf = mean_absolute_error(y_train, train_pred_rf)
    train_scores_rf.append(train_mae_rf)

    # Кросс-валидация (скользящий контроль)
    cv_scores_fold_rf = cross_val_score(rf_current, X_train, y_train,
                                        cv=5, scoring='neg_mean_absolute_error')
    cv_mae_rf = -cv_scores_fold_rf.mean()
    cv_scores_rf.append(cv_mae_rf)

    if n_estimators % 50 == 0:  # Прогресс каждые 50 деревьев
        print(f"Завершено для {n_estimators} деревьев")

print(f"Завершено для {len(n_estimators_range)} значений")

# Визуализация результатов
plt.figure(figsize=(15, 10))

# График для обучающей выборки
plt.subplot(2, 1, 1)
plt.plot(n_estimators_range, train_scores_rf,
         marker='o', linewidth=2, color='blue', label='Обучающая выборка')
plt.title('Зависимость качества на ОБУЧАЮЩЕЙ выборке от количества деревьев', fontsize=14)
plt.xlabel('Количество деревьев в ансамбле')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(n_estimators_range[::2])

# График для скользящего контроля
plt.subplot(2, 1, 2)
plt.plot(n_estimators_range, cv_scores_rf,
         marker='s', linewidth=2, color='red', label='Скользящий контроль')
plt.title('Зависимость качества на СКОЛЬЗЯЩЕМ КОНТРОЛЕ от количества деревьев', fontsize=14)
plt.xlabel('Количество деревьев в ансамбле')
plt.ylabel('MAE (Mean Absolute Error)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(n_estimators_range[::2])

plt.tight_layout()
print('\n')
print('ВЫВОД 6: на графиках видно, что на обучении качество случайного леса всегда чуть лучше (MAE меньше),\n '
      'чем у случайного леса на кросс-валидации.\n'
      'Однако, на графиках видно, что с ростом кол-ва деревьев модель на кросс-валидации постепенно улучшается, '
      'а модель на обучении практически не меняется.')

plt.show()
