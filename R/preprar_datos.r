#comenzado pero no hecho
#cargo la librería necesaria para manipular los datos
library(dplyr)
preparar_datos <- function(ruta_csv){
    #1.cargar el dataset
    datos <- read.csv(ruta_csv)

    #2.transformar sex female a 1 y male a 0
    #...
}