# Análisis de Sentimientos de las Reviews de IMDb


![imdb](https://static.amazon.jobs/teams/53/images/IMDb_Header_Page.jpg?1501027252) 

## Dataset
El dataset **"IMDB Dataset of 50K Movie Reviews"** consiste en 50.000 reseñas de películas extraídas de IMDb, diseñadas para tareas de procesamiento de lenguaje natural (NLP) o análisis de texto.  
Está dividido en 25.000 reseñas positivas y 25.000 negativas, con cada entrada que incluye el texto de la reseña y una etiqueta de sentimiento binario (positivo o negativo).  
Es un conjunto de datos equilibrado, comúnmente usado para entrenamiento y prueba en modelos de machine learning, y proviene de fuentes públicas de reseñas de películas.  

Fuente: [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

## Problema
El problema principal es el **análisis de sentimiento binario**, una tarea de clasificación de texto en NLP donde el objetivo es predecir si una reseña de película es positiva o negativa basado en su contenido.  
Esto implica procesar el texto para capturar patrones semánticos y emocionales, y se resuelve con algoritmos de machine learning como redes neuronales (por ejemplo, LSTM, CNN o BERT).  
Es útil para aplicaciones como recomendación de contenido o monitoreo de opiniones de usuarios.

## Posibles Soluciones

### LSTM (Long Short-Term Memory)
#### Definición
Una red LSTM es un tipo de red neuronal recurrente (RNN) diseñada para procesar secuencias de datos y capaz de "recordar" información relevante a lo largo de varios pasos de tiempo, superando problemas como el desvanecimiento del gradiente.  
Se utiliza en tareas que requieren memoria a largo plazo como NLP, reconocimiento de voz y predicción de series temporales.  

#### Arquitectura
La arquitectura de una LSTM se basa en celdas con tres puertas principales:  
- **Input gate**: decide qué nueva información agregar.  
- **Forget gate**: determina qué información descartar.  
- **Output gate**: controla qué información se envía a la salida.  

Estas puertas usan funciones sigmoide y tanh para regular el flujo de información, permitiendo que la red mantenga un **cell state** a lo largo de la secuencia.  
La estructura se puede apilar en capas múltiples y a menudo se combina con capas de *embedding*.

---

### CNN (Convolutional Neural Network)
#### Definición
Una CNN es una arquitectura de deep learning especializada en procesar datos con estructura de rejilla, como imágenes, pero también aplicable a texto o series temporales.  
Aprende patrones locales directamente de los datos mediante operaciones de convolución, lo que la hace eficiente para tareas de clasificación.  

#### Arquitectura
La arquitectura típica consta de:  
- **Capas convolucionales**: extraen características locales.  
- **Capas de pooling**: reducen dimensionalidad.  
- **Capas fully connected**: realizan la clasificación.  

En NLP, se usan convoluciones 1D sobre secuencias de palabras, junto con activaciones ReLU, batch normalization y dropout.

---

### BERT (Bidirectional Encoder Representations from Transformers)
#### Definición
BERT es un modelo de lenguaje basado en *transformers* desarrollado por Google, diseñado para entender el contexto **bidireccional** de las palabras en una oración.  
Es ideal para tareas de NLP como clasificación de texto, traducción y respuesta a preguntas.  

#### Arquitectura
BERT se basa en **transformers** compuestos por encoders bidireccionales. Incluye:  
- Capas de *multi-head attention* para capturar relaciones entre palabras.  
- Capas *feed-forward*.  
- Preentrenamiento en tareas como *Masked Language Modeling* y *Next Sentence Prediction*.  

Versiones como **BERT-base** tienen 12 capas, 768 dimensiones ocultas y 12 cabezas de atención.

---

## Comparaciones
De acuerdo con estudios que comparan CNN, LSTM y BERT en el análisis de sentimiento sobre IMDb, **BERT resulta ser el mejor** en términos de precisión y otras métricas.  

- **BERT**: 92-93%  
- **LSTM**: 86-90%  
- **CNN**: 80-87%  

BERT supera a los demás gracias a su capacidad de capturar contextos bidireccionales y semánticos complejos.

---

## Implementaciones

### BERT
La arquitectura implementada en este notebook es **BERT-base-uncased** para clasificación de secuencias (`TFBertForSequenceClassification`).  
- 12 capas de encoders transformers.  
- 12 cabezas de atención.  
- Tamaño oculto de 768 dimensiones.  
- Fine-tuning para clasificación binaria (positivo/negativo).  

Se agrega una capa lineal con 2 neuronas de salida y se aplica **softmax** para convertir en probabilidades.

### LSTM

La arquitectura implementada en este notebook es una red **Sequential** compuesta por las siguientes capas:

- **Embedding Layer**: Convierte los índices de palabras en vectores densos de tamaño 64.  
- **LSTM Layer**: Capa recurrente con 64 unidades para capturar dependencias a largo plazo en el texto.  
- **Dense Layer**: Capa final con 1 neurona y activación **sigmoid** para la clasificación binaria (positivo/negativo).  

El modelo se compila con:  
- **Loss**: `binary_crossentropy`  
- **Optimizer**: `adam`  
- **Métrica**: `accuracy`  
