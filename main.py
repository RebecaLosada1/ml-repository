from src.preparar_datos import preparar_datos
from src.modelos import entrenar_y_evaluar

X, y = preparar_datos('data/archive/train.csv')
modelo, precision = entrenar_y_evaluar(X,y)

print("Forma de X:", X.shape)
print("Forma de y:", y.shape)
print("Precisión del modelo:", precision)