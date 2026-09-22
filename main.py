from src.preparar_datos import preparar_datos

X, y = preparar_datos('data/archive/train.csv')

print("Forma de X:", X.shape)
print("Forma de y:", y.shape)