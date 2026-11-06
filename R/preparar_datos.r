library(dplyr) #cargo la libreria necesaria para utilizar datos

preparar_datos <- function(ruta_csv){
    datos <- read.csv(ruta_csv) #cargo el dataset

    datos <- datos %>% mutate(Sex = ifelse(Sex == "female",1 , 0)) #transformar sex a valores numéricos

    mediana_edad <- median(datos$Age, na.rm = TRUE) #pongo los valores nulos de age como la mediana
    datos$Age[is.na(datos$Age)] <- mediana_edad

    caracteristicas <- c("Pclass", "Sex", "Age", "SibSp", "Parch", "Fare")  #selecciono la variable objetivo y las caracteristicas

    X <- datos[, caracteristicas]
    y <- datos$Survived

    return(list(X=X, y=y))  #devuelvo una lista con x e y
}
