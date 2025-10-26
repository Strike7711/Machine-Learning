import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.naive_bayes import BernoulliNB


# import kagglehub
#
# path = kagglehub.dataset_download("uciml/mushroom-classification")
#
# print("Path to dataset files:", path)

# Настройки отображения Pandas
pd.set_option('display.max_columns', None)   # Показать все столбцы
pd.set_option('display.width', None)         # Без ограничения ширины     таблицы показываются полностью, без сокращений
pd.set_option('display.max_colwidth', None)  # Без ограничения ширины столбцов


mushrooms = pd.read_csv(r"C:\Users\Ткачев Михаил\.cache\kagglehub\datasets\uciml\mushroom-classification\versions\1\mushrooms.csv")

# print(mushrooms.head())
print("Общий размер датасета:", mushrooms.shape)

# ЗАДАНИЕ 1
print('Задание 1')

X = mushrooms.iloc[:, 10:15]   # взяли 5 признаков
# stalk-surface-above-ring - поверхность ножки над кольцом
# stalk-surface-below-ring - поверхность ножки под кольцом
# stalk-color-above-ring - цвет ножки над кольцом
# stalk-color-below-ring - цвет ножки под кольцом
# veil-type - тип покрывала

y = mushrooms.loc[:, 'class']
columns = X.columns.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print('Итоговый датасет с 5 признаками:')
print(X.head(), '\n')
print('Таргет:')
print(y.head(), '\n')

# Создаем объединенный датафрейм для визуализации
train_data = X_train.copy()
train_data['class'] = y_train.values

# Настройка стиля
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 10

# ВИЗУАЛИЗАЦИЯ В ВИДЕ 5 ГИСТОГРАММ
print('\n--- РАСПРЕДЕЛЕНИЕ ПРИЗНАКОВ ПО КЛАССАМ ---')

# Создаем фигуру с 5 подграфиками
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()  # Преобразуем в плоский массив

# Визуализация для каждого из 5 признаков
for i, column in enumerate(columns):
    # Строим countplot (столбчатую диаграмму для категориальных данных)
    sns.countplot(data=train_data, x=column, hue='class',
                  palette={'e': 'lightgreen', 'p': 'lightcoral'},
                  ax=axes[i])

    # axes[i].set_title(f'Распределение признака: {column}\n(e=съедобный, p=ядовитый)',
    #                  fontsize=12, fontweight='bold')
    axes[i].set_xlabel(column, fontweight='bold', labelpad=1)
    axes[i].set_ylabel('Количество образцов', fontweight='bold')

    # Добавляем легенду с понятными labels
    axes[i].legend(title='Класс гриба',
                   labels=['Съедобный (e)', 'Ядовитый (p)'],
                   loc='upper right')

    # Наклон подписей по оси X для лучшей читаемости
    axes[i].tick_params(axis='x', rotation=45)

    # Добавляем сетку для лучшей читаемости
    axes[i].grid(axis='y', alpha=0.3)

    print(f"Признак {i + 1}: {column} - уникальные значения: {sorted(train_data[column].unique())}")

# Скрываем 6-й пустой subplot
axes[5].set_visible(False)

plt.tight_layout()

print('\n ВЫВОД 1: на обучающей выборке в большей части значений категориальных признаков преобладают безвредные грибы,'
      ' в остальных случаях преобладают вредные грибы.')

plt.show()


# ЗАДАНИЕ 2
print('\n')
print('Задание 2')


def build_decision_function_and_evaluate(X_train, X_test, y_train, y_test, columns):
    """
    Строит решающие функции для каждой переменной и вычисляет точность классификации
    """
    results = {}

    for col in columns:
        print(f"\n=== Анализ признака: {col} ===")

        # Вычисляем частоты классов для каждого уникального значения признака
        value_probs = {}   # вероятность класса e для конкретного значения признака
        train_accuracy_per_value = {}  # Точность для каждого значения на train
        test_accuracy_per_value = {}  # Точность для каждого значения на test

        # Обучающая выборка: вычисляем P(class='e' | value)
        for value in X_train[col].unique():
            mask = X_train[col] == value
            if mask.sum() > 0:  # если есть образцы с таким значением (избегаем деления на 0)
                e_count = (y_train[mask] == 'e').sum()
                p_count = (y_train[mask] == 'p').sum()
                total = e_count + p_count  # Общее количество грибов с этим значением
                prob_e = e_count / total  # Вероятность что гриб съедобный при данном значении признака
                value_probs[value] = prob_e

                # Решающая функция: если P(e) >= 0.5, предсказываем 'e', иначе 'p'
                pred_class = 'e' if prob_e >= 0.5 else 'p'

                # Точность на обучающей выборке для этого значения
                correct = (y_train[mask] == pred_class).sum()  # Считаем правильные предсказания
                train_accuracy = correct / total  # Вычисляем точность для этого значения признака
                train_accuracy_per_value[value] = train_accuracy

                print(f"  {value}: P(e) = {prob_e:.3f}, предсказание: {pred_class}, "
                      f"точность на train: {train_accuracy:.3f}")

        # Применяем решающую функцию ко всей обучающей выборке
        y_train_pred = X_train[col].map(value_probs)  # Заменяем значения признака на вероятности P(e), заменяет каждое
        # категориальное значение на соответствующую вероятность из словаря
        y_train_pred_class = y_train_pred.apply(lambda x: 'e' if x >= 0.5 else 'p') # Преобразуем вероятности в классы
        # apply применяет ф-ию к каждому элементу
        train_accuracy = (y_train_pred_class == y_train).mean()  # Считаем общую точность на обучающей выборке
        # фактически подсчет accuracy

        # Применяем решающую функцию к тестовой выборке
        # Для значений, не встречавшихся в обучении, используем наиболее частый класс
        default_prob = (y_train == 'e').mean()  # общая частота класса 'e'
        y_test_pred = X_test[col].map(value_probs).fillna(default_prob)
        y_test_pred_class = y_test_pred.apply(lambda x: 'e' if x >= 0.5 else 'p')
        test_accuracy = (y_test_pred_class == y_test).mean()

        # Точность по каждому значению на тестовой выборке
        for value in X_test[col].unique():
            mask = X_test[col] == value
            if mask.sum() > 0:
                if value in value_probs:  # если в train считали для этого значения
                    pred_class = 'e' if value_probs[value] >= 0.5 else 'p'
                else:
                    pred_class = 'e' if default_prob >= 0.5 else 'p'

                correct = (y_test[mask] == pred_class).sum()
                test_accuracy_per_value[value] = correct / mask.sum()

        # Вычисляем количество ошибок
        train_errors = (y_train_pred_class != y_train).sum()
        test_errors = (y_test_pred_class != y_test).sum()

        results[col] = {
            'value_probs': value_probs,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_errors': train_errors,
            'test_errors': test_errors,
            'train_accuracy_per_value': train_accuracy_per_value,
            'test_accuracy_per_value': test_accuracy_per_value
        }

        print(f"\nОбщая точность на обучающей выборке: {train_accuracy:.3f}")
        print(f"Общая точность на тестовой выборке: {test_accuracy:.3f}")
        print(f"Количество ошибок на обучающей выборке: {train_errors}")
        print(f"Количество ошибок на тестовой выборке: {test_errors}")

    return results


# Выполняем анализ
results = build_decision_function_and_evaluate(X_train, X_test, y_train, y_test, columns)

# Находим наиболее информативную переменную
print("\n" + "=" * 60)
print("СРАВНЕНИЕ ПЕРЕМЕННЫХ")
print("=" * 60)

best_feature_train = None
best_feature_test = None
best_accuracy_train = 0
best_accuracy_test = 0
min_errors_train = float('inf')
min_errors_test = float('inf')

print("\nСводная таблица точности:")
print("-" * 80)
print(f"{'Признак':<25} {'Точность train':<15} {'Точность test':<15} {'Ошибки train':<15} {'Ошибки test':<15}")
print("-" * 80)

for col in columns:
    train_acc = results[col]['train_accuracy']
    test_acc = results[col]['test_accuracy']
    train_errors = results[col]['train_errors']
    test_errors = results[col]['test_errors']

    print(f"{col:<25} {train_acc:<15.3f} {test_acc:<15.3f} {train_errors:<15} {test_errors:<15}")

    # Ищем лучшую переменную по минимальному числу ошибок на тестовой выборке
    if test_errors < min_errors_test:
        min_errors_test = test_errors
        best_feature_test = col
        best_accuracy_test = test_acc

    if train_errors < min_errors_train:
        min_errors_train = train_errors
        best_feature_train = col
        best_accuracy_train = train_acc

print("-" * 80)
print(f"\nНАИБОЛЕЕ ИНФОРМАТИВНАЯ ПЕРЕМЕННАЯ:")
print(f"По обучающей выборке: {best_feature_train} (ошибок: {min_errors_train}, точность: {best_accuracy_train:.3f})")
print(f"По тестовой выборке:  {best_feature_test} (ошибок: {min_errors_test}, точность: {best_accuracy_test:.3f})")

# ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# print("\n--- ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ---")

# График точности по признакам
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Точность
train_accuracies = [results[col]['train_accuracy'] for col in columns]
test_accuracies = [results[col]['test_accuracy'] for col in columns]

x_pos = np.arange(len(columns))
ax1.bar(x_pos - 0.2, train_accuracies, 0.4, label='Обучающая выборка', alpha=0.7)
ax1.bar(x_pos + 0.2, test_accuracies, 0.4, label='Тестовая выборка', alpha=0.7)
ax1.set_xlabel('Признаки')
ax1.set_ylabel('Точность')
ax1.set_title('Точность классификации по признакам')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(columns, rotation=45)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Добавляем значения на столбцы
for i, v in enumerate(train_accuracies):
    ax1.text(i - 0.2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
for i, v in enumerate(test_accuracies):
    ax1.text(i + 0.2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=8)

# Количество ошибок
train_errors = [results[col]['train_errors'] for col in columns]
test_errors = [results[col]['test_errors'] for col in columns]

ax2.bar(x_pos - 0.2, train_errors, 0.4, label='Обучающая выборка', alpha=0.7, color='red')
ax2.bar(x_pos + 0.2, test_errors, 0.4, label='Тестовая выборка', alpha=0.7, color='darkred')
ax2.set_xlabel('Признаки')
ax2.set_ylabel('Количество ошибок')
ax2.set_title('Количество ошибок по признакам')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(columns, rotation=45)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# Добавляем значения на столбцы
for i, v in enumerate(train_errors):
    ax2.text(i - 0.2, v + 5, str(v), ha='center', va='bottom', fontsize=8)
for i, v in enumerate(test_errors):
    ax2.text(i + 0.2, v + 5, str(v), ha='center', va='bottom', fontsize=8)

plt.tight_layout()

print(f'\n ВЫВОД 2: наиболее информативная переменная на train и test (с наименьшим числом ошибок) - '
      f'это {best_feature_train} (поверхность ножки над кольцом), '
      f'\n однако её показатели не очень значительно отличаются от показателей некоторых других признаков.')

plt.show()


# Задание 3
print('\n')
print('Задание 3')

X_train_encoded = pd.get_dummies(X_train)  # создаем one-hot encoding, каждая категория превращается в отдельный
# бинарный столбец (0 или 1)например признак "цвет" со значениями
# ["красный", "синий", "зеленый"] превратится в три столбца
X_test_encoded = pd.get_dummies(X_test)
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0)
# align обеспечивает, чтобы train и test имели одинаковые столбцы
# join='left' - использует столбцы из train набора как эталон
# fill_value=0 - для отсутствующих в test наборе столбцов заполняет нулями
# предотвращает ошибки при разном количестве признаков после кодирования

NB = BernoulliNB(alpha=1, binarize=None)  # alpha=1 предотвращает нулевые вероятности, binarize=None - уже бинаризованы
NB.fit(X_train_encoded, y_train)
y_test_pred = NB.predict(X_test_encoded)
print(f'Accuracy score on test: {accuracy_score(y_test, y_test_pred):.3f}')
print(f'Precision score on test: {precision_score(y_test, y_test_pred, pos_label="p"):.3f}')
print(f'Recall score on test: {recall_score(y_test, y_test_pred, pos_label="p"):.3f}')
print('\n ВЫВОД 3: наивный байесовский классификатор хорошо справляется с данной задачей классификации '
      '(высокий accuracy). \n При этом precision > recall, значит, больше ошибок второго рода '
      '(чаще неверно распознаем positive класс как negative).')

# Задание 4
print('\n')
print('Задание 4')


def naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, alpha=1) -> np.ndarray:
    """
    Наивный Байесовский классификатор для бинарных признаков
    X_train, X_test already one hot encoded
    """
    # Преобразуем целевые переменные в числовой формат
    y_train_numeric = np.where(y_train == 'e', 0, 1)
    # np.where(condition, x, y) если усл. True -> возвращает x, False -> y

    # Вычисляем априорные вероятности классов
    n_samples = len(y_train_numeric)
    n_classes = 2
    class_probs = np.zeros(n_classes)

    for c in range(n_classes):
        class_count = np.sum(y_train_numeric == c)  # считаем число элементов каждого класса в train
        class_probs[c] = (class_count + alpha) / (n_samples + n_classes * alpha)  # вычислили априорную вероятность
        # это формула сглаживания Лапласа P(класс) = (count + alpha) / (n + n_classes * alpha)

    # Вычисляем условные вероятности P(признак=1|класс)
    n_features = X_train.shape[1]
    feature_probs = np.zeros((n_classes, n_features))  # матрица условных вероятностей P(признак=1|класс)

    for c in range(n_classes):
        class_mask = (y_train_numeric == c)
        class_samples = np.sum(class_mask)

        for feature in range(n_features):
            feature_count = np.sum(X_train[class_mask, feature] == 1)  # суммируем булев массив подходящих элементов
            feature_probs[c, feature] = (feature_count + alpha) / (
                        class_samples + 2 * alpha)  # 2 для бинарных признаков

    # Предсказание для тестовой выборки
    n_test = X_test.shape[0]  # количество тестовых примеров
    log_probs = np.zeros((n_test, n_classes))  # матрица для хранения логарифмов вероятностей

    for c in range(n_classes):
        # Логарифм априорной вероятности
        log_probs[:, c] = np.log(class_probs[c])  # логарифм априорной вероятности

        # Сумма логарифмов условных вероятностей
        for i in range(n_test):
            for feature in range(n_features):
                if X_test[i, feature] == 1:
                    log_probs[i, c] += np.log(feature_probs[c, feature])
                else:
                    log_probs[i, c] += np.log(1 - feature_probs[c, feature])

    # Выбираем класс с максимальной вероятностью
    predictions_numeric = np.argmax(log_probs, axis=1)  # выбирается класс с максимальной вероятностью (0 или 1)
    predictions = np.where(predictions_numeric == 0, 'e', 'p')  # преобразует числовые предсказания обратно
    # в текстовые метки

    return predictions


# Преобразуем данные в numpy arrays
X_train_array = X_train_encoded.values
X_test_array = X_test_encoded.values
y_train_array = y_train.values

# Тестируем функцию
y_test_pred_custom = naive_bayes(X_train_array, y_train_array, X_test_array)
print(f'Accuracy score on test: {accuracy_score(y_test, y_test_pred_custom):.3f}')
print(f'Precision score on test: {precision_score(y_test, y_test_pred_custom, pos_label="p"):.3f}')
print(f'Recall score on test: {recall_score(y_test, y_test_pred_custom, pos_label="p"):.3f}')

print('\n ВЫВОД 4: результат кастомного классификатора аналогичен библиотечному.')
