"""
Proyecto 2 - Pregunta 2: Clasificacion de imagenes
=================================================
Entrena un clasificador CNN con las fotos de DATASET_ENTRENAMIENTO/GATOS y
DATASET_ENTRENAMIENTO/PERROS, y clasifica las 10 fotos nuevas de DATASET_PREDICCION.

Estructura de carpetas:
  DATASET_ENTRENAMIENTO/
    GATOS/    (100 fotos de gatos)
    PERROS/   (100 fotos de perros)
  DATASET_PREDICCION/
    (10 fotos nuevas: 5 gatos + 5 perros)
"""

import os
import cv2
import numpy as np
import random

# Configuracion
DIRECTORIO_ENTRENAMIENTO = "DATASET_ENTRENAMIENTO"
DIRECTORIO_PREDICCION = "DATASET_PREDICCION"
CATEGORIAS = ["GATOS", "PERROS"]
TAMANO_IMG = 150  # redimensionar todas las imagenes a 150x150
EPOCHS = 10
BATCH_SIZE = 32


def cargar_datos_entrenamiento():
    """Carga las imagenes de entrenamiento y devuelve X, Y."""
    conjunto = []
    for categoria in CATEGORIAS:
        indice = CATEGORIAS.index(categoria)
        ruta = os.path.join(DIRECTORIO_ENTRENAMIENTO, categoria)
        if not os.path.exists(ruta):
            print(f"Advertencia: no existe la carpeta '{ruta}'")
            continue
        for img in os.listdir(ruta):
            if not img.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img_array = cv2.imread(os.path.join(ruta, img), cv2.IMREAD_COLOR)
            if img_array is None:
                continue
            new_array = cv2.resize(img_array, (TAMANO_IMG, TAMANO_IMG))
            conjunto.append([new_array, indice])

    print(f"Total de imagenes de entrenamiento cargadas: {len(conjunto)}")
    random.shuffle(conjunto)

    X = []
    Y = []
    for matriz, etiqueta in conjunto:
        X.append(matriz)
        Y.append(etiqueta)

    X = np.array(X).reshape(-1, TAMANO_IMG, TAMANO_IMG, 3)
    Y = np.array(Y)
    return X, Y


def entrenar_modelo(X, Y):
    """Entrena el modelo CNN y lo devuelve."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense

    X = X / 255.0  # normalizar a [0,1]

    model = Sequential()
    model.add(Conv2D(32, (3, 3), input_shape=X.shape[1:], activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dense(len(CATEGORIAS), activation='softmax'))

    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    print(f"\nEntrenando modelo con {len(X)} imagenes, {EPOCHS} epochs...")
    model.fit(X, Y, batch_size=BATCH_SIZE, epochs=EPOCHS,
              validation_split=0.2, verbose=1)
    return model


def preparar_imagen(ruta):
    """Prepara una imagen para prediccion: lee, redimensiona y normaliza."""
    img_array = cv2.imread(ruta, cv2.IMREAD_COLOR)
    if img_array is None:
        return None
    new_array = cv2.resize(img_array, (TAMANO_IMG, TAMANO_IMG))
    new_array = new_array / 255.0
    return new_array.reshape(-1, TAMANO_IMG, TAMANO_IMG, 3)


def clasificar_fotos(model):
    """Clasifica las 10 fotos de DATASET_PREDICCION."""
    print(f"\n{'='*60}")
    print(f"CLASIFICANDO FOTOS DE {DIRECTORIO_PREDICCION}")
    print(f"{'='*60}")

    if not os.path.exists(DIRECTORIO_PREDICCION):
        print(f"Error: no existe la carpeta '{DIRECTORIO_PREDICCION}'")
        return

    archivos = sorted([f for f in os.listdir(DIRECTORIO_PREDICCION)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    if not archivos:
        print("No hay imagenes en la carpeta de prediccion.")
        return

    print(f"Se encontraron {len(archivos)} imagenes para clasificar.\n")

    for archivo in archivos:
        ruta = os.path.join(DIRECTORIO_PREDICCION, archivo)
        img_preparada = preparar_imagen(ruta)
        if img_preparada is None:
            print(f"  {archivo}: no se pudo leer la imagen")
            continue

        prediccion = model.predict(img_preparada, verbose=0)
        clase_idx = int(np.argmax(prediccion))
        confianza = float(np.max(prediccion))
        clase = CATEGORIAS[clase_idx]

        print(f"  {archivo:30s} -> {clase:10s} (confianza: {confianza*100:.1f}%)")


def main():
    print("=" * 60)
    print("PROYECTO 2 - PREGUNTA 2: CLASIFICACION DE IMAGENES")
    print("=" * 60)
    print(f"Categorias: {CATEGORIAS}")
    print(f"Tamano de imagen: {TAMANO_IMG}x{TAMANO_IMG}")
    print(f"Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}")
    print()

    # 1. Cargar datos de entrenamiento
    X, Y = cargar_datos_entrenamiento()
    if len(X) == 0:
        print("No se cargaron imagenes. Verifique la estructura de carpetas.")
        return

    # 2. Entrenar modelo
    model = entrenar_modelo(X, Y)

    # 3. Clasificar fotos de prediccion
    clasificar_fotos(model)

    print(f"\n{'='*60}")
    print("FIN DEL PROGRAMA")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
