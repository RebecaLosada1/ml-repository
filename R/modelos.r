library(ranger) #cargo la libreria del random forest de r

entrenar_random_forest <- function(X, y) {
  
  datos_completos <- cbind(X, Survived = as.factor(y)) #Uno X e y en un solo dataframe 
  
  set.seed(42)  #Divido en entrenamiento (80%) y test (20%) con la misma semilla
  indices <- sample(1:nrow(datos_completos), size = 0.8 * nrow(datos_completos))
  
  train_data <- datos_completos[indices, ]
  test_data  <- datos_completos[-indices, ]
  
  #Entreno el modelo de Random Forest
  modelo <- ranger(Survived ~ ., data = train_data, classification = TRUE)
  
  #Predecir sobre el conjunto de prueba
  predicciones <- predict(modelo, data = test_data)$predictions
  
  #Calculo la precisión
  precision <- mean(predicciones == test_data$Survived)
  
  return(list(modelo = modelo, precision = precision))
}