"""
Ejercicio de KNN (K Nearest Neighbors) con un dataset de 10,000 registros.
"""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Cargar los datos
adult = fetch_openml('adult', version=2, as_frame=True)
df = adult.frame.dropna()  # quitar filas con valores faltantes

# Quitar columnas redundantes o con demasiadas categorías
df = df.drop(columns=['fnlwgt', 'education', 'native-country'])

print(f"Registros: {len(df)}")
print(df.head(), "\n")

# 2. Preprocesamiento
y = (df['class'] == '>50K').astype(int)
X = pd.get_dummies(df.drop(columns='class'), dtype=int)

num_cols = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']

# 3. Dividir en entrenamiento y prueba (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_test = X_train.copy(), X_test.copy()

# El scaler se ajusta SOLO con train y luego se aplica a test
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}\n")


# 4. Referencia mínima:
baseline = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline (siempre la clase mayoritaria): {baseline:.4f}\n")

# 5. Entrenar KNN con k = 5 y distancia euclidiana
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
print(f"Accuracy con k=5: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=['<=50K', '>50K']))

# 6. Probar distintos parámetros (k, pesos, métrica)
print("Comparación de parámetros:")
resultados = []
for k in [3, 5, 7, 11, 15, 21, 31]:
    for weights in ['uniform', 'distance']:
        for metric in ['euclidean', 'manhattan']:
            m = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)
            m.fit(X_train, y_train)
            acc = accuracy_score(y_test, m.predict(X_test))
            resultados.append({'k': k, 'weights': weights, 'metric': metric, 'accuracy': acc})

res = pd.DataFrame(resultados).sort_values('accuracy', ascending=False)
print(res.head(10).to_string(index=False))

mejor = res.iloc[0]
print(f"\nMejor combinación: k={int(mejor['k'])}, weights={mejor['weights']}, "
      f"metric={mejor['metric']} -> accuracy {mejor['accuracy']:.4f}")