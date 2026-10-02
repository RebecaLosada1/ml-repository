

#recordar inciar entorno virtual comando source .venv/bin/activate


from src.preparar_datos import preparar_datos
from src.modelos import (entrenar_y_evaluar_rf, obtener_importancia_caracteristicas, predecir_pasajero, entrenar_logistic_regresssion)

#cargar y preparar los datos
X, y = preparar_datos('data/archive/train.csv')

#entrenar y evaluar el modelo
modelo, precision = entrenar_y_evaluar_rf(X,y)

print(f"Precision del modelo: {precision * 100:.2f}%\n")

#analizar el feature importance
importancias = obtener_importancia_caracteristicas(modelo, X.columns)

print("--- IMPORTANCIA DE CADA VARIABLE (FEATURE IMPORTANCE) ---")
for columna, valor in importancias.items():
    print(f"- {columna}: {valor * 100:.2f}%")


print("Forma de X:", X.shape)
print("Forma de y:", y.shape)
print("Precisión del modelo:", precision)



pasajero_1 = {
    'Pclass': 1,      # 1ª clase
    'Sex': 1,         # Mujer
    'Age': 22.0,      # 22 años
    'SibSp': 0,       # Sin hermanos/cónyuges
    'Parch': 0,       # Sin padres/hijos
    'Fare': 85.0      # Billete caro
}

pasajero_2 = {
    'Pclass': 3,      # 3ª clase
    'Sex': 0,         # Hombre
    'Age': 30.0,      # 30 años
    'SibSp': 0,       # Viaja solo
    'Parch': 0,
    'Fare': 7.5       # Billete económico
}

#probar las predicciones
for i, pasajero in enumerate([pasajero_1, pasajero_2],1):
    resultado, proba = predecir_pasajero(modelo, pasajero, X.columns)

    estado = "Sobrevivió !" if resultado == 1 else "No sobrevivió"

    print(f"--- PASAJERO {i} ---")
    print(f"Resultado: {estado}")
    print(f"Probabilidad de supervivencia: {proba:.2f}%\n")



######################################logistic regression
X, y = preparar_datos('data/archive/train.csv')

print("comparativa de modelos en el titanic")

#modelo 1 random forest classifier
modelo_rf, precision_rf = entrenar_y_evaluar_rf(X,y)
print(f"Random Forest - precisión: {precision_rf*100:.2f}%")

#modelo 2 regresion logística
modelo_lr, escalador_lr, precision_lr = entrenar_logistic_regresssion(X,y)
print(f"Regresión logística - precisión: {precision_lr*100:.2f}%\n")

#evaluacion comparativa
if precision_lr > precision_rf:
    print("regresión logística es mayor que random forest")
elif precision_rf > precision_lr:
    print("random forest es mayor que regresión logística")
else:
    print("empate entre ambos modelos")
