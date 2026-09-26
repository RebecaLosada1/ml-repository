"""
este primer import es para poder usar el modelo de regresion lineal, en python las mates no vienen por defecto
train_test_split es para poder separar los datos en entrenamiento y prueba, para poder evaluar el modelo  
"""
from sklearn.model_selection import train_test_split 

#RandomForestClassifier es un modelo de arboles de decision, modelo de aprendizaje supervisado y se puede usar para clasificacion y regresion
from sklearn.ensemble import RandomForestClassifier

#accuracy_score es para poder evaluar el modelo, cuantas predicciones fueron correctas en probabilidad
from sklearn.metrics import accuracy_score 

def entrenar_y_evaluar(X,Y):
    """
    Divido los datos, entreno un modelo Random Forest y calculo su precisión.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    #instanciar y entrenar el modelo
    modelo = RandomForestClassifier(random_state=42)
    modelo.fit(X_train, y_train)

    #realizar predicciones y evaluar
    predicciones = modelo.predict(X_test)
    precision = accuracy_score(y_test, predicciones)
    return modelo, precision
