from sklearn import datasets
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score

# Настройки отображения Pandas
pd.set_option('display.max_columns', None)   # Показать все столбцы
pd.set_option('display.width', None)         # Без ограничения ширины     таблицы показываются полностью, без сокращений
pd.set_option('display.max_colwidth', None)  # Без ограничения ширины столбцов

# Задание 1
print('ЗАДАНИЕ 1')
iris = datasets.load_iris(as_frame=True)
df = iris.data
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})  # добавление названий классов
print('Первые 5 строк DataFrame:', df.head(), sep='\n')
print('\n')

# Корреляция по всей таблице (только числовые признаки)
numeric_columns = iris.feature_names
correlation_matrix = df[numeric_columns].corr()  # расчет матрицы корелляций Пирсона между всеми парами признаков
print("Корреляция по всей таблице:")
print(correlation_matrix)

# Корреляция отдельно для каждого класса
for species_name in df['species'].unique():    # цикл по видам ирисов
    species_data = df[df['species'] == species_name][numeric_columns]
    species_corr = species_data.corr()
    print(f"\nКорреляция для класса {species_name}:")
    print(species_corr)

# Тепловая карта корреляций для всей таблицы
# plt.figure(figsize=(10, 8))
# sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
# plt.title('Матрица корреляций (вся таблица)')
# plt.tight_layout()
# plt.show()

# Тепловые карты для каждого класса отдельно
# fig, axes = plt.subplots(1, 3, figsize=(18, 6))
# for i, species_name in enumerate(df['species'].unique()):
#     species_data = df[df['species'] == species_name][numeric_columns]
#     species_corr = species_data.corr()
#     sns.heatmap(species_corr, annot=True, cmap='coolwarm', center=0,
#                 ax=axes[i], cbar=False)
#     axes[i].set_title(f'Корреляции для {species_name}')
# plt.tight_layout()
# plt.show()

# Pairplot - показывает распределения для всех пар признаков (как признаки соотносятся друг с другом и разделяются
# по классам)
# Диагональные графики показывают распределение каждого признака по классам, X-значение признака, Y-плотность вер-ти
# Недиагональные показывают взаимосвязь между двумя признаками
# plt.figure(figsize=(12, 10))  # размер всего графика
pairplot = sns.pairplot(df, hue='species',  # разбивает данные по цветам согласно столбцу species
                        palette='viridis',  # цветовая палитра зелено-фиолетовые оттенки
                        vars=iris.feature_names,  # указывает, какие брать столбцы для анализа
                        diag_kind='kde',  # линейные графики на диагонали
                        plot_kws={'alpha': 0.7, 's': 60})  # прозрачность и размер точек
pairplot.fig.suptitle('Распределение классов для всех пар признаков', y=1.02)  # общий заголовок,
# y поднимает заголовок выше
plt.show()

print('\n')
print('Вывод: из графиков видно, что класс setosa практически во всех подпространствах признаков линейно отделим от'
      ' других классов, следовательно, его всегда можно безошибочно классифицировать.')


# Задание 2
print('\n')
print('ЗАДАНИЕ 2')
df_new = df.drop(columns=['sepal length (cm)', 'petal length (cm)'])  # удалили два признака
print('Первые 5 строк нового DataFrame:', df_new.head(), sep='\n')
print('\n')

X = datasets.load_iris().data[:, [1, 3]]  # берем только столбцы 1 и 3 - sepal width и petal width
# X = df[['sepal width (cm)', 'petal width (cm)']].values
# print(X)

# Линейный дискриминант
clf = LinearDiscriminantAnalysis(solver='lsqr').fit(X, df_new.target)   # least squares solution
disp = DecisionBoundaryDisplay.from_estimator(  # создает сетку точек по всему пр-ву признаков
     clf, X, response_method="predict",   # для каждой точки предсказывается класс согласно модели
     alpha=0.5, grid_resolution=1000)  # закрашивает области разными цветами согласно предиктам; grid - плотность сетки
# 1000x1000 точек
disp.ax_.scatter(X[:, 0], X[:, 1], c=df_new.target, edgecolor="k")  # добавление реальных точек на график; c-цвет
# согласно реальным классам, edgecolor - черная обврдка вокруг точек
plt.xlabel('sepal width (cm)', fontsize=15)
plt.ylabel('petal width (cm)', fontsize=15)    # fjntsize - увеличение шрифта
plt.title('Линейный дискриминант', fontsize=18)
# plt.show()
acc = accuracy_score(df_new.target, clf.predict(X))
balanced_acc = balanced_accuracy_score(df_new.target, clf.predict(X))
print('Линейный дискриминант:')
print('Accuracy = ', acc)
print('Balanced accuracy = ', balanced_acc, '\n')
plt.show()


# Квадр-ый дискриминант
clf = QuadraticDiscriminantAnalysis().fit(X, df_new.target)
disp = DecisionBoundaryDisplay.from_estimator(
     clf, X, response_method="predict",
     alpha=0.5, grid_resolution=1000)
disp.ax_.scatter(X[:, 0], X[:, 1], c=df_new.target, edgecolor="k")
plt.xlabel('sepal width (cm)', fontsize=15)
plt.ylabel('petal width (cm)', fontsize=15)
plt.title('Квадратичный дискриминант', fontsize=18)
# plt.show()
acc = accuracy_score(df_new.target, clf.predict(X))
balanced_acc = balanced_accuracy_score(df_new.target, clf.predict(X))
print('Квадратичный дискриминант:')
print('Accuracy = ', acc)
print('Balanced accuracy = ', balanced_acc, '\n')
plt.show()


# Логистическая регрессия
clf = LogisticRegression().fit(X, df_new.target)
disp = DecisionBoundaryDisplay.from_estimator(
     clf, X, response_method="predict",
     alpha=0.5, grid_resolution=1000)
disp.ax_.scatter(X[:, 0], X[:, 1], c=df_new.target, edgecolor="k")
plt.xlabel('sepal width (cm)', fontsize=15)
plt.ylabel('petal width (cm)', fontsize=15)
plt.title('Логистическая регрессия', fontsize=18)
# plt.show()
acc = accuracy_score(df_new.target, clf.predict(X))
balanced_acc = balanced_accuracy_score(df_new.target, clf.predict(X))
print('Логистическая регрессия:')
print('Accuracy = ', acc)
print('Balanced accuracy = ', balanced_acc, '\n')
plt.show()


# Метод опорных векторов, линейное ядро
clf = SVC(kernel='linear').fit(X, df_new.target)
disp = DecisionBoundaryDisplay.from_estimator(
     clf, X, response_method="predict",
     alpha=0.5, grid_resolution=1000)
disp.ax_.scatter(X[:, 0], X[:, 1], c=df_new.target, edgecolor="k")
plt.xlabel('sepal width (cm)', fontsize=15)
plt.ylabel('petal width (cm)', fontsize=15)
plt.title('Метод опорных векторов, линейное ядро', fontsize=18)
# plt.show()
acc = accuracy_score(df_new.target, clf.predict(X))
balanced_acc = balanced_accuracy_score(df_new.target, clf.predict(X))
print('Метод опорных векторов, линейное ядро:')
print('Accuracy = ', acc)
print('Balanced accuracy = ', balanced_acc, '\n')
plt.show()

# Метод опорных векторов, квадратичное ядро
clf = SVC(kernel='poly', degree=2).fit(X, df_new.target)
disp = DecisionBoundaryDisplay.from_estimator(
     clf, X, response_method="predict",
     alpha=0.5, grid_resolution=1000)
disp.ax_.scatter(X[:, 0], X[:, 1], c=df_new.target, edgecolor="k")
plt.xlabel('sepal width (cm)', fontsize=15)
plt.ylabel('petal width (cm)', fontsize=15)
plt.title('Метод опорных векторов, квадратичное ядро', fontsize=18)
# plt.show()
acc = accuracy_score(df_new.target, clf.predict(X))
balanced_acc = balanced_accuracy_score(df_new.target, clf.predict(X))
print('Метод опорных векторов, квадратичное ядро:')
print('Accuracy = ', acc)
print('Balanced accuracy = ', balanced_acc)
plt.show()

print('\n')
print('Вывод: все классификаторы хорошо справляются с решением задачи, '
      'так как Accuracy и Balanced Accuracy везде высокие')


# Задание 3
print('\n')
print('ЗАДАНИЕ 3')
# Оставляем только классы 1 (versicolor) и 2 (virginica)
mask = df['target'].isin([1, 2])  # Создаем маску для фильтрации
df_3 = df[mask]  # Применяем маску
print('Первые 5 строк DataFrame:', df_3.head(), sep='\n')
print('\n')
print(f'Размерность отфильтрованного датасета: {df_3.shape}')
print('\n')

# Все возможные пары признаков
feature_pairs = [
    ('sepal length (cm)', 'sepal width (cm)'),
    ('sepal length (cm)', 'petal length (cm)'),
    ('sepal length (cm)', 'petal width (cm)'),
    ('sepal width (cm)', 'petal length (cm)'),
    ('sepal width (cm)', 'petal width (cm)'),
    ('petal length (cm)', 'petal width (cm)')
]

# Создаем subplot для всех комбинаций признаков
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()  # Преобразуем в одномерный массив для удобства

for i, (feature1, feature2) in enumerate(feature_pairs):
    # Берем два признака для текущего подпространства из df_3
    X_pair = df_3[[feature1, feature2]].values
    y = df_3['target'].values

    # Обучаем линейный дискриминант
    clf = LinearDiscriminantAnalysis(solver='lsqr').fit(X_pair, y)

    # Визуализируем границы решений
    disp = DecisionBoundaryDisplay.from_estimator(
        clf, X_pair, response_method="predict",
        alpha=0.3, grid_resolution=1000, ax=axes[i])

    # Отображаем реальные точки
    axes[i].scatter(X_pair[:, 0], X_pair[:, 1], c=y, edgecolor="k", s=50)
    axes[i].set_xlabel(feature1, fontsize=10)
    axes[i].set_ylabel(feature2, fontsize=10)
    # axes[i].set_title(f'LDA: {feature1} vs {feature2}', fontsize=14)

    # Вычисляем точность для этой пары признаков
    acc = accuracy_score(y, clf.predict(X_pair))
    balanced_acc = balanced_accuracy_score(y, clf.predict(X_pair))

    print(f'Пара признаков: {feature1} и {feature2}')
    print(f'Accuracy = {acc:.3f}, Balanced Accuracy = {balanced_acc:.3f}')

plt.tight_layout()  # отступы между графиками
plt.show()

print('\n')
print('Вывод: после удаления легко разделимого класса setosa качество классификации ухудшилось,')
print('так как классы versicolor и virginica сильно перекрываются в большинстве подпространств признаков.')

# Задание 4
print('\n')
print('ЗАДАНИЕ 4')

# Оставляем только два наименее разделимых класса (versicolor и virginica)
mask = df['target'].isin([1, 2])
df_4 = df[mask]
X_4 = df_4[['sepal width (cm)', 'petal width (cm)']].values
y_4 = df_4['target'].values

# print(f'Размерность данных для задания 4: {X_4.shape}')
# print(f'Классы: {np.unique(y_4)}')
# print('\n')

# Разделяем данные по классам
class_1_mask = y_4 == 1  # versicolor  (получается массив [True, False, True, ...] и затем исп-ся для выделения данных)
class_2_mask = y_4 == 2  # virginica

X_1 = X_4[class_1_mask]  # Данные класса 1 (versicolor)
X_2 = X_4[class_2_mask]  # Данные класса 2 (virginica)

# print(f'Количество объектов класса versicolor: {len(X_1)}')
# print(f'Количество объектов класса virginica: {len(X_2)}')
# print('\n')

# Вычисляем параметры для каждого класса
# Класс 1 (versicolor)
mu_1 = np.mean(X_1, axis=0)  # среднее (axis - вычисление среднее по столбцам (возвращает массив с средними
# sepal width (cm) и petal width (cm))
Sigma_1 = np.cov(X_1.T)  # ковариационная матрица (транспонируем, чтобы фичи были в строках, а объекты в столб-ах)
pi_1 = len(X_1) / len(X_4)  # априорная вероятность

# Класс 2 (virginica)
mu_2 = np.mean(X_2, axis=0)  # среднее
Sigma_2 = np.cov(X_2.T)  # ковариационная матрица
pi_2 = len(X_2) / len(X_4)  # априорная вероятность

print('Параметры класса versicolor:')
print(f'Среднее: {mu_1}')
print(f'Ковариационная матрица:\n{Sigma_1}')
print(f'Априорная вероятность: {pi_1:.3f}')
print('\n')

print('Параметры класса virginica:')
print(f'Среднее: {mu_2}')
print(f'Ковариационная матрица:\n{Sigma_2}')
print(f'Априорная вероятность: {pi_2:.3f}')
print('\n')


# Реализация квадратичной дискриминантной функции
def Q(x, Sigma, mu):
    """
    Квадратичная форма для класса (уравнение эллипса в 2D или эллипсойда в многомерном пр-ве)
    Q(x) = -0.5 * (x - mu)^T * Sigma^(-1) * (x - mu) - 0.5 * log(det(Sigma)) + log(pi)
    """
    """
    Квадратичная дискриминантная функция для одного класса

    Parameters:
    x - точка для классификации (вектор)
    Sigma - ковариационная матрица класса
    mu - среднее вектора класса  
    pi - априорная вероятность класса (по умолчанию 1.0)

    Returns:
    Значение дискриминантной функции
    """
    x_centered = x - mu
    Sigma_inv = np.linalg.inv(Sigma)
    log_det_Sigma = np.log(np.linalg.det(Sigma))

    quadratic_form = -0.5 * x_centered.T @ Sigma_inv @ x_centered
    constant_term = -0.5 * log_det_Sigma

    return quadratic_form + constant_term


def l_0(x, X_1, X_2):
    """
    Разделяющая функция: l(x) = Q_1(x) - Q_2(x)
    Если l(x) > 0, то класс 1, иначе класс 2
    """
    # Пересчитываем параметры на основе переданных данных
    mu_1 = np.mean(X_1, axis=0)
    Sigma_1 = np.cov(X_1.T)
    pi_1 = len(X_1) / (len(X_1) + len(X_2))

    mu_2 = np.mean(X_2, axis=0)
    Sigma_2 = np.cov(X_2.T)
    pi_2 = len(X_2) / (len(X_1) + len(X_2))

    q1 = Q(x, Sigma_1, mu_1) + np.log(pi_1)
    q2 = Q(x, Sigma_2, mu_2) + np.log(pi_2)

    return q1 - q2


def predict_qda(x, X_1, X_2):
    """
    Предсказание класса для точки x
    """
    l_value = l_0(x, X_1, X_2)
    return 1 if l_value > 0 else 2  # 1 - versicolor, 2 - virginica


# Функция для визуализации и сравнения
def plot_decision_curve_comparison(X, y, h=0.01):
    """
    Визуализация разделяющей кривой собственной реализации QDA
    и сравнении с реализацией из sklearn
    """
    # Собственная реализация QDA
    X_1 = X[y == 1]
    X_2 = X[y == 2]

    # Создаем сетку для визуализации
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))  # сделали двумерную сетку

    # Предсказания собственной реализации
    Z_custom = np.zeros(xx.shape)
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            point = np.array([xx[i, j], yy[i, j]])
            Z_custom[i, j] = predict_qda(point, X_1, X_2)

    # QDA из sklearn для сравнения
    qda_sklearn = QuadraticDiscriminantAnalysis()
    qda_sklearn.fit(X, y)
    Z_sklearn = qda_sklearn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    # Создаем subplot для сравнения
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6)) # создает два субплота рядом 1 строка, 2 столбца, ax1 и ax2 -
    # оси левого и правого графиков

    # Собственная реализация
    contour1 = ax1.contourf(xx, yy, Z_custom, alpha=0.3, cmap='viridis')  # заливает области цветом (alpha - прозр-сть)
    ax1.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='blue', label='versicolor', edgecolor='k', s=50)  # реальные точки
    ax1.scatter(X[y == 2][:, 0], X[y == 2][:, 1], c='red', label='virginica', edgecolor='k', s=50)  # реальные точки
    ax1.set_xlabel('sepal width (cm)', fontsize=12)
    ax1.set_ylabel('petal width (cm)', fontsize=12)
    ax1.set_title('Собственная реализация QDA', fontsize=14)
    ax1.legend()

    # Реализация sklearn
    contour2 = ax2.contourf(xx, yy, Z_sklearn, alpha=0.3, cmap='viridis')
    ax2.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='blue', label='versicolor', edgecolor='k', s=50)
    ax2.scatter(X[y == 2][:, 0], X[y == 2][:, 1], c='red', label='virginica', edgecolor='k', s=50)
    ax2.set_xlabel('sepal width (cm)', fontsize=12)
    ax2.set_ylabel('petal width (cm)', fontsize=12)
    ax2.set_title('QDA из sklearn', fontsize=14)
    ax2.legend()

    plt.tight_layout()  # отступы между графиками
    plt.show()

    # Вычисляем точность для обеих реализаций
    # Собственная реализация
    y_pred_custom = np.array([predict_qda(x, X_1, X_2) for x in X])
    acc_custom = accuracy_score(y, y_pred_custom)
    balanced_acc_custom = balanced_accuracy_score(y, y_pred_custom)

    # Sklearn реализация
    y_pred_sklearn = qda_sklearn.predict(X)
    acc_sklearn = accuracy_score(y, y_pred_sklearn)
    balanced_acc_sklearn = balanced_accuracy_score(y, y_pred_sklearn)

    print('Сравнение реализаций QDA:')
    print(f'Собственная реализация - Accuracy: {acc_custom:.3f}, Balanced Accuracy: {balanced_acc_custom:.3f}')
    print(f'Sklearn реализация - Accuracy: {acc_sklearn:.3f}, Balanced Accuracy: {balanced_acc_sklearn:.3f}')

    return acc_custom, acc_sklearn


# Запускаем сравнение
print('Визуализация и сравнение квадратичного дискриминантного анализа:')
acc_custom, acc_sklearn = plot_decision_curve_comparison(X_4, y_4, h=0.01)

print('\n')
print('Вывод: собственная реализация квадратичного дискриминантного анализа')
print('показывает результаты, близкие к реализации из библиотеки sklearn.')
print('Небольшие различия могут быть связаны с численной стабильностью вычислений')
print('и способами обработки вырожденных матриц.')
