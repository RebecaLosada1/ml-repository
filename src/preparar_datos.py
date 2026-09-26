import pandas as pd

def preparar_datos(ruta_dataset):   #ruta dataset es la ruta del dataset que se va a cargar no la ruta tal cual
    
    #cargo el dataset desde la carpeta data
    data = pd.read_csv(ruta_dataset)
    
    #añado el sexo pero tomo 1 female y 0 male para que entienda valores no numericos
    data['Sex'] = data['Sex'].map({'female': 1, 'male': 0})

    #calculo la edad media de las edades y si hay alguna edad no registrada pongo ese valor
    edad_media = data['Age'].median()
    data['Age'] = data['Age'].fillna(edad_media)

    y = data['Survived']
    caracteristicas = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
    X = data[caracteristicas]
    
    return X, y