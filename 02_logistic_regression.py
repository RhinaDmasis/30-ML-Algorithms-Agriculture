# ============================================
# ALGORITMO 02: LOGISTIC REGRESSION
'''Predice un valor numérico continuo basado en relaciones lineales entre variables.
¿Cuándo usarlo? 
Predecir rendimiento de cosecha, precio, temperatura. Cuando la relación entre variables es aproximadamente lineal.'''
# Dataset: crop_data_agrícola.csv
# Objetivo: Predecir el tipo de cultivo

''' 
Variable        Descripción
N, P, K         Niveles de nitrógeno, fósforo, potasio en suelo
temperature     Temperatura °C
humidity        Humedad %
ph              pH del suelo
rainfall        luvia mm
label           Cultivo recomendado ← variable a predecir 
'''
# ============================================

import pandas as pd  # para cargar y manipular datos
import numpy as np   # para cálculos numéricos
import matplotlib.pyplot as plt # para visualización
import seaborn as sns # para visualización avanzada usa como base matplotlib
from sklearn.linear_model import LogisticRegression # para el modelo de regresión logística
from sklearn.model_selection import train_test_split # para dividir datos en entrenamiento y prueba
from sklearn.preprocessing import LabelEncoder, StandardScaler # para codificar etiquetas y escalar features
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report) # para evaluar el modelo

# *** 1. CARGAR DATOS ***
df = pd.read_csv(r'C:\MisProyectos\Study 2026\Algorithms\crop_data_agricola.csv')


print("Shape:", df.shape)
print(df.head())

# *** 2. PREPARAR DATOS *** para entrenar el modelo, necesitamos separar las features (X) de la variable objetivo (y). Además, como la variable objetivo es categórica (nombres de cultivos), debemos codificarla numéricamente. También es importante escalar las features para que el modelo de regresión logística funcione mejor.
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# Codificar etiquetas (texto → número) para que el modelo pueda procesarlas. El LabelEncoder asigna un número a cada clase única en la variable objetivo.
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\nCultivos:", le.classes_)

# Escalar features (IMPORTANTE para Logistic Regression) para que todas las features tengan la misma escala y el modelo no se vea sesgado por diferencias de magnitud entre ellas. El StandardScaler transforma los datos para que tengan media 0 y desviación estándar 1.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# *** 3. DIVIDIR TRAIN / TEST *** para evaluar el rendimiento del modelo, es importante dividir los datos en un conjunto de entrenamiento (train) y un conjunto de prueba (test). El modelo se entrenará con el conjunto de entrenamiento y se evaluará con el conjunto de prueba para ver qué tan bien generaliza a datos no vistos.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)
print(f"\nTrain: {X_train.shape[0]} filas | Test: {X_test.shape[0]} filas")

# *** 4. ENTRENAR MODELO *** para entrenar el modelo de regresión logística, creamos una instancia de LogisticRegression y luego llamamos al método fit() con los datos de entrenamiento. El parámetro max_iter=1000 se establece para asegurarnos de que el algoritmo tenga suficiente iteraciones para converger, especialmente si el dataset es grande o complejo. El random_state=42 se utiliza para garantizar la reproducibilidad del resultado.
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# *** 5. EVALUAR MODELO *** para evaluar el rendimiento del modelo, hacemos predicciones con el conjunto de prueba y luego calculamos métricas como la precisión (accuracy) y el informe de clasificación (classification report). La precisión nos dice qué porcentaje de las predicciones fueron correctas, mientras que el informe de clasificación proporciona detalles sobre la precisión, recall y F1-score para cada clase.
y_pred = model.predict(X_test)

print("\n Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# *** 6. MATRIZ DE CONFUSIÓN ***
# Visualizar la matriz de confusión, es decir, cuántas predicciones fueron correctas e incorrectas para cada clase. Si el modelo es bueno, la mayoría de los valores estarán en la diagonal principal (predicciones correctas).
cm = confusion_matrix(y_test, y_pred) 
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title('Matriz de Confusión — Logistic Regression')
plt.xlabel('Predicho')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig('logistic_regression_confusion.png')
plt.show()
print("\n Gráfica guardada: logistic_regression_confusion.png")