"""
Proyecto 2 - Pregunta 1: Digitos manuscritos
============================================
1. Genera la matriz promedio 8x8 de cada uno de los 10 digitos del dataset digits de sklearn.
2. Muestra las 10 matrices con colores (0=negro, 16=blanco, intermedios=grises).
3. Lee un nuevo digito (desde imagen o por teclado con 64 valores).
4. Busca los 3 digitos mas cercanos por distancia euclidiana.
5. Concluye si 2 o mas targets coinciden.
6. Compara con los 10 promedios y concluye cual es el mas cercano.
"""

import numpy as np
from sklearn import datasets
import cv2
import os

# Escala de fondos ANSI para valores 0-16
# 0 = negro, 16 = blanco, intermedios = grises claros
COLORES_FONDO = [
    "\033[40m",   # 0  negro
    "\033[100m",  # 1
    "\033[100m",  # 2
    "\033[100m",  # 3
    "\033[100m",  # 4
    "\033[100m",  # 5
    "\033[100m",  # 6
    "\033[100m",  # 7
    "\033[100m",  # 8
    "\033[100m",  # 9
    "\033[100m",  # 10
    "\033[100m",  # 11
    "\033[100m",  # 12
    "\033[100m",  # 13
    "\033[100m",  # 14
    "\033[100m",  # 15
    "\033[47m",   # 16 blanco
]
RESET = "\033[0m"


def color_valor(v):
    """Devuelve el codigo ANSI de fondo segun el valor 0-16."""
    v = max(0, min(16, int(v)))
    return COLORES_FONDO[v]


def imprimir_matriz_colores(matriz, titulo=""):
    """Imprime una matriz 8x8 con colores de fondo segun valores 0-16."""
    if titulo:
        print(f"\n{titulo}")
    for fila in matriz:
        linea = ""
        for valor in fila:
            v = int(round(float(valor)))
            v = max(0, min(16, v))
            linea += f"{color_valor(v)}  {RESET}"
        print(linea)
    print(RESET)


def generar_promedios():
    """Genera las 10 matrices promedio 8x8, una por cada digito 0-9."""
    digits = datasets.load_digits()
    promedios = []
    for digito in range(10):
        imagenes = digits.images[digits.target == digito]
        promedio = np.mean(imagenes, axis=0)  # shape (8,8)
        promedios.append(promedio)
    return promedios, digits


def mostrar_todas_las_matrices(promedios):
    """Muestra las 10 matrices promedio con colores."""
    print("=" * 60)
    print("MATRICES PROMEDIO 8x8 DE CADA DIGITO (0-9)")
    print("0 = negro, 16 = blanco, valores intermedios = grises")
    print("=" * 60)
    for i, prom in enumerate(promedios):
        imprimir_matriz_colores(prom, titulo=f"Digito promedio: {i}")


def leer_digito_desde_imagen(ruta):
    """Lee una imagen, la convierte a 8x8 con valores 0-16 (0=blanco, 16=negro)."""
    if not os.path.exists(ruta):
        print(f"Error: no existe el archivo '{ruta}'")
        return None
    img = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: no se pudo leer la imagen '{ruta}'")
        return None
    img_8x8 = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA)
    # 255 (blanco) -> 0, 0 (negro) -> 16
    invertida = 255 - img_8x8
    matriz = (invertida / 255.0 * 16).astype(int)
    return matriz.astype(float)


def leer_digito_por_teclado():
    """Lee 64 valores por teclado (8 filas de 8 valores, rango 0-16)."""
    print("\nIngrese los 64 valores del digito (8 filas de 8 valores).")
    print("Cada valor debe estar entre 0 (blanco) y 16 (negro).")
    matriz = []
    for fila in range(8):
        while True:
            try:
                valores = input(f"Fila {fila+1}/8 (8 valores separados por espacio): ").split()
                if len(valores) != 8:
                    print("  Debe ingresar exactamente 8 valores.")
                    continue
                fila_vals = [int(v) for v in valores]
                if any(v < 0 or v > 16 for v in fila_vals):
                    print("  Los valores deben estar entre 0 y 16.")
                    continue
                matriz.append(fila_vals)
                break
            except ValueError:
                print("  Ingrese solo numeros enteros.")
    return np.array(matriz, dtype=float)


def distancia_euclidiana(a, b):
    """Calcula la distancia euclidiana entre dos matrices del mismo tamano."""
    return float(np.sqrt(np.sum((a - b) ** 2)))


def encontrar_3_mas_cercanos(digito_nuevo, digits):
    """Recorre todo el dataset y encuentra los 3 digitos con menor distancia euclidiana."""
    distancias = []
    for i in range(len(digits.images)):
        d = distancia_euclidiana(digito_nuevo, digits.images[i].astype(float))
        distancias.append((d, int(digits.target[i]), i))
    distancias.sort(key=lambda x: x[0])
    return distancias[:3]


def concluir_por_vecinos(tres_cercanos):
    """Si 2 o mas de los 3 targets coinciden, concluye ese numero."""
    targets = [t[1] for t in tres_cercanos]
    conteo = {}
    for t in targets:
        conteo[t] = conteo.get(t, 0) + 1
    for numero, veces in conteo.items():
        if veces >= 2:
            return numero
    return None


def concluir_por_promedios(digito_nuevo, promedios):
    """Calcula distancia a los 10 promedios y devuelve lista ordenada."""
    distancias = []
    for i, prom in enumerate(promedios):
        d = distancia_euclidiana(digito_nuevo, prom)
        distancias.append((d, i))
    distancias.sort(key=lambda x: x[0])
    return distancias


def main():
    print("=" * 60)
    print("PROYECTO 2 - PREGUNTA 1: DIGITOS MANUSCRITOS")
    print("=" * 60)

    print("\nGenerando matrices promedio de los 10 digitos...")
    promedios, digits = generar_promedios()
    print("Listo. Se generaron 10 matrices promedio 8x8.")

    while True:
        print("\n--- MENU ---")
        print("1. Mostrar las 10 matrices promedio con colores")
        print("2. Mostrar la matriz promedio de un digito especifico")
        print("3. Ingresar un nuevo digito y clasificarlo")
        print("4. Salir")
        opcion = input("Seleccione una opcion: ").strip()

        if opcion == "1":
            mostrar_todas_las_matrices(promedios)

        elif opcion == "2":
            while True:
                try:
                    num = int(input("Ingrese el digito (0-9): "))
                    if 0 <= num <= 9:
                        break
                    print("  Debe ser un numero entre 0 y 9.")
                except ValueError:
                    print("  Ingrese un numero entero.")
            imprimir_matriz_colores(promedios[num], titulo=f"Matriz promedio del digito {num}")

        elif opcion == "3":
            print("\n--- INGRESO DE NUEVO DIGITO ---")
            print("¿Como desea ingresar el digito?")
            print("  a) Desde una imagen (PNG/JPG) - se convertira a 8x8 con valores 0-16")
            print("  b) Por teclado - ingresando los 64 valores (8 filas de 8)")
            metodo = input("Seleccione (a/b): ").strip().lower()

            if metodo == "a":
                ruta = input("Ingrese la ruta de la imagen: ").strip()
                digito_nuevo = leer_digito_desde_imagen(ruta)
                if digito_nuevo is None:
                    continue
            elif metodo == "b":
                digito_nuevo = leer_digito_por_teclado()
            else:
                print("Opcion no valida.")
                continue

            imprimir_matriz_colores(digito_nuevo, titulo="Digito ingresado (8x8, valores 0-16)")

            # 3. Buscar 3 mas cercanos
            print("\nBuscando los 3 digitos mas cercanos en el dataset...")
            tres_cercanos = encontrar_3_mas_cercanos(digito_nuevo, digits)
            print("\nLos 3 digitos mas cercanos son:")
            for idx, (dist, target, img_idx) in enumerate(tres_cercanos, 1):
                print(f"  {idx}. Distancia euclidiana = {dist:.4f}  ->  target = {target}  (imagen #{img_idx})")

            # 4. Concluir por vecinos
            resultado_vecinos = concluir_por_vecinos(tres_cercanos)
            if resultado_vecinos is not None:
                print(f"\n>>> El digito ingresado corresponde al numero {resultado_vecinos} (por los 3 vecinos mas cercanos)")
            else:
                print("\n>>> No hay 2 o mas targets coincidentes entre los 3 vecinos mas cercanos.")

            # 5. Comparar con los 10 promedios
            print("\nComparando con los 10 digitos promedio...")
            dist_promedios = concluir_por_promedios(digito_nuevo, promedios)
            print("Distancias a los promedios (ordenadas):")
            for dist, dig in dist_promedios:
                print(f"  Digito {dig}: distancia = {dist:.4f}")
            mejor_dist, mejor_digito = dist_promedios[0]
            print(f"\n>>> El digito ingresado corresponde al numero {mejor_digito} (por el promedio mas cercano, distancia = {mejor_dist:.4f})")

        elif opcion == "4":
            print("\nFin del programa.")
            break
        else:
            print("Opcion no valida. Intente de nuevo.")


if __name__ == "__main__":
    main()
