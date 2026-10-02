import pandas as pd
"""
este primer import es para poder usar el modelo de regresion lineal, en python las mates no vienen por defecto
train_test_split es para poder separar los datos en entrenamiento y prueba, para poder evaluar el modelo  
"""
from sklearn.model_selection import train_test_split 

#RandomForestClassifier es un modelo de arboles de decision, modelo de aprendizaje supervisado y se puede usar para clasificacion y regresion
from sklearn.ensemble import RandomForestClassifier

#accuracy_score es para poder evaluar el modelo, cuantas predicciones fueron correctas en probabilidad
from sklearn.metrics import accuracy_score 

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler    

def predecir_pasajero(modelo, datos_pasajero, columnas):
    """
    Recibe un diccionario con los datos de un pasajero nuevo,
    lo convierte al formato del modelo y devuelve la predicción.
    """
    # 1. Convertir el diccionario a un DataFrame de Pandas
    df_pasajero = pd.DataFrame([datos_pasajero])

    # 2. Asegurar que las columnas mantengan exactamente el mismo orden que en X
    df_pasajero = df_pasajero[columnas]

    # 3. Predecir la clase (1: Sobrevivió, 0: No sobrevivió)
    prediccion = modelo.predict(df_pasajero)[0]

    # 4. Calcular la probabilidad porcentual
    probabilidades = modelo.predict_proba(df_pasajero)[0]
    prob_supervivencia = probabilidades[1]*100

    return prediccion, prob_supervivencia


def obtener_importancia_caracteristicas(modelo, nombres_columnas):
    """
    Devuelve una serie de Pandas ordenada con la importancia relativa de cada variable
    calculada por el Random Forest
    """
    importancias = pd.Series(modelo.feature_importances_,index=nombres_columnas)
    return importancias.sort_values(ascending = False)

def entrenar_y_evaluar_rf(X,Y):
    """
    Divido los datos, entreno un modelo Random Forest y calculo su precisión.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    #instanciar y entrenar el modelo
    modelo = RandomForestClassifier(random_state=42)    #semilla aleatoria  
    modelo.fit(X_train, y_train)

    #realizar predicciones y evaluar
    predicciones = modelo.predict(X_test)
    precision = accuracy_score(y_test, predicciones)
    return modelo, precision


def entrenar_logistic_regresssion(X,y):
    """
    Escala las variables y entrena un modelo de Regresión Logística.
    Devuelve el modelo entrenado, el escalador y la precisión en el test.
    """
    #1.dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split( X, y, test_size = 0.2, random_state=42)

    #2.escalar las características (standard scaler)
    #transforma cada variable a una distribución normal
    escalador = StandardScaler()
    X_train_scaled = escalador.fit_transform(X_train)
    X_test_scaled = escalador.transform(X_test)

    #3.instanciar y entrenar la regresión logística
    modelo_lr = LogisticRegression(random_state = 42)
    modelo_lr.fit(X_train_scaled, y_train)

    #4.predecir y calcular la precision
    predicciones = modelo_lr.predict(X_test_scaled)
    precision = accuracy_score(y_test, predicciones)

    return modelo_lr, escalador, precision