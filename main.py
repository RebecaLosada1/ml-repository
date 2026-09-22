import pandas as pd

#cargo el dataset desde la carpeta data
data = pd.read_csv('data/archive/train.csv')

#muestro las columnas del dataset
print("las columnas del dataset son: ")
print(data.columns.tolist())

