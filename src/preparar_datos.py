import pandas as pd

def preparar_datos(ruta_dataset):   #ruta dataset es la ruta del dataset que se va a cargar no la ruta tal cual

    #cargo el dataset desde la carpeta data
    data = pd.read_csv(ruta_dataset)
    
    y = data['Survived']
    caracteristicas = ['Pclass', 'SibSp', 'Parch', 'Fare']
    X = data[caracteristicas]
    
    return X, y