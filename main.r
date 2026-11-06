.libPaths(c(path.expand("~/R/site-library"), .libPaths()))
 #cargo las funciones creadas en la carpeta R/
source("R/preparar_datos.r")
source("R/modelos.r")

cat("   EJECUCIÓN DEL MODELO EN R (TITANIC)    \n")

#cargo y preparo los datos compartidos
res_datos <- preparar_datos("data/archive/train.csv")
X <- res_datos$X
y <- res_datos$y

cat("Datos cargados y procesados correctamente en R.\n")

#entrenar y evaluar el modelo de Random Forest
res_modelo <- entrenar_random_forest(X, y)

cat(sprintf("Random Forest en R . Precisión: %.2f%%\n", res_modelo$precision * 100))