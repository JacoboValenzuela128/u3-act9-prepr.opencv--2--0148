import cv2
import numpy as np
from pathlib import Path

# Arath valenzuela (NC:0148)

# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# --------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales"
CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img"

RUTA_ORIGINAL = CARPETA_PROYECTO / "Viola-Davis.jpg"
RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0148.jpg"

# Crear la carpeta de resultados si no existe
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES
# --------------------------------------------------

imagen = cv2.imread(str(RUTA_ORIGINAL))

if imagen is None:
    raise FileNotFoundError(
        f"No se pudo leer la imagen principal: {RUTA_ORIGINAL}. "
        "Verifica que 'Viola-Davis.jpg' esté en la carpeta del proyecto."
    )

alto, ancho = imagen.shape[:2]

# Intentar leer una imagen secundaria desde 'imagenes-originales';
# si no existe, generar una automáticamente a partir de Viola-Davis.jpg
imagen_b = cv2.imread(str(RUTA_SECUNDARIA))

if imagen_b is None:
    print("No se encontró imagen secundaria. Generando versión alternativa automática para aritmética...")
    imagen_b = cv2.flip(imagen, 1)
    imagen_b[:, :, 0] = np.clip(imagen_b[:, :, 0] + 50, 0, 255)
else:
    if imagen.shape != imagen_b.shape:
        print("Redimensionando imagen secundaria para que coincida con Viola-Davis.jpg...")
        imagen_b = cv2.resize(imagen_b, (ancho, alto))

print("Imagen principal (Viola-Davis.jpg) leída correctamente.")
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")

# --------------------------------------------------
# 3. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS
# --------------------------------------------------

def guardar_mostrar(nombre, resultado):
    ruta = CARPETA_RESULTADOS / nombre

    guardado = cv2.imwrite(str(ruta), resultado)

    if not guardado:
        raise OSError(f"No se pudo guardar el archivo: {ruta}")

    print("Imagen guardada:", ruta.name)

    # Mostrar el resultado en una ventana de OpenCV (presiona cualquier tecla para avanzar)
    cv2.imshow(nombre, resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Mostrar y guardar una copia de la imagen original
guardar_mostrar("00-Viola-Davis-original.jpg", imagen)

# --------------------------------------------------
# 4. TRASLACIÓN
# --------------------------------------------------

# Mover 100 píxeles a la derecha y 50 hacia abajo.
matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("01-traslacion.jpg", imagen_trasladada)


# --------------------------------------------------
# 5. ROTACIÓN: 30, 45 Y 75 GRADOS
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados.jpg",
        imagen_rotada
    )


# --------------------------------------------------
# 6. VOLTEAR: HORIZONTAL Y VERTICAL
# --------------------------------------------------

# 1 = horizontal
imagen_horizontal = cv2.flip(imagen, 1)
guardar_mostrar("03-volteo-horizontal.jpg", imagen_horizontal)

# 0 = vertical
imagen_vertical = cv2.flip(imagen, 0)
guardar_mostrar("04-volteo-vertical.jpg", imagen_vertical)


# --------------------------------------------------
# 7. CIZALLAMIENTO: HORIZONTAL Y VERTICAL
# --------------------------------------------------

# Cizallamiento horizontal
factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto)
)

guardar_mostrar(
    "05-cizallamiento-horizontal.jpg",
    imagen_cizallada_h
)

# Cizallamiento vertical
factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto)
)

guardar_mostrar(
    "06-cizallamiento-vertical.jpg",
    imagen_cizallada_v
)


# --------------------------------------------------
# 8. ESCALADO: ACERCAR Y ALEJAR
# --------------------------------------------------

# Acercar: 1.5 significa 150 % del tamaño original.
imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar_mostrar("07-escalado-acercar.jpg", imagen_acercada)

# Alejar: 0.5 significa 50 % del tamaño original.
imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar_mostrar("08-escalado-alejar.jpg", imagen_alejada)


# --------------------------------------------------
# 9. ARITMÉTICA DE IMÁGENES: PÍXEL A PÍXEL
# --------------------------------------------------

# SUMAR: combina los valores de ambas imágenes.
suma = cv2.add(imagen, imagen_b)
guardar_mostrar("09-suma.jpg", suma)

# RESTAR: calcula la diferencia entre los píxeles.
resta = cv2.subtract(imagen, imagen_b)
guardar_mostrar("10-resta.jpg", resta)

# MULTIPLICAR: multiplica los valores de los píxeles.
multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)
guardar_mostrar("11-multiplicacion.jpg", multiplicacion)

# DIVIDIR: evita la división entre cero.
divisor = np.where(imagen_b == 0, 1, imagen_b).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar_mostrar("12-division.jpg", division)


# --------------------------------------------------
# 10. ENMASCARAMIENTO
# --------------------------------------------------

# Crear una máscara negra del mismo tamaño.
mascara = np.zeros((alto, ancho), dtype=np.uint8)

# Dibujar un círculo blanco en la máscara.
centro_mascara = (ancho // 2, alto // 2)
radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

# Aplicar la máscara a la imagen original.
imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar_mostrar("13-enmascaramiento.jpg", imagen_enmascarada)


# --------------------------------------------------
# 11. FUSIÓN DE IMÁGENES
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar_mostrar("14-fusion.jpg", imagen_fusionada)


# --------------------------------------------------
# 12. FINALIZAR
# --------------------------------------------------

print("\n¡Práctica terminada! Realizada por Arath Valenzuela NC:0148.")
print("Todos los resultados están en:")
print(CARPETA_RESULTADOS)
