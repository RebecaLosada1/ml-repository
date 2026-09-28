from src.preparar_datos import preparar_datos
from src.modelos import (entrenar_y_evaluar, obtener_importancia_caracteristicas, predecir_pasajero)

#cargar y preparar los datos
X, y = preparar_datos('data/archive/train.csv')

#entrenar y evaluar el modelo
modelo, precision = entrenar_y_evaluar(X,y)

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