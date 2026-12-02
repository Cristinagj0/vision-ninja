# Vision Ninja

Juego de realidad aumentada tipo *Fruit Ninja* controlado con visión por ordenador clásica (OpenCV, sin deep learning). Proyecto final de **Visión por Ordenador I**, 3º Ingeniería Matemática, Universidad Pontificia Comillas ICAI (curso 2026/27).

**Autoras:** Paula Fernández Flores y Cristina González Jiménez (Grupo A).

El jugador corta frutas virtuales moviendo la mano con un guante de color vivo delante de la cámara; el punto de corte es la punta del dedo índice. Antes de jugar hay que desbloquear el sistema mostrando una secuencia de 4 tarjetas codificadas de diseño propio.

## Cómo funciona

Cada imagen de la cámara pasa por estos pasos:

1. **Preparar la imagen:** se corrige la distorsión de la lente con la calibración y se reduce a 960 px de ancho.
2. **Sistema de seguridad** (mientras está bloqueado): se lee la tarjeta que se enseña y se comprueba si las 4 tarjetas van en el orden correcto.
3. **Sistema propuesto** (después de desbloquear): se elige el modo con una tarjeta, se aprende el color del guante, se sigue la punta del dedo y se cortan las frutas.
4. **Salida de vídeo:** se muestra todo en pantalla con los FPS y se puede grabar.

La pantalla se muestra en espejo para que el jugador se mueva de forma natural, pero las tarjetas se leen en la imagen original: reflejada, la cuadrícula saldría al revés y se leería otro número.

### Tarjetas codificadas (diseño propio)

Cada tarjeta tiene un marco negro y una cuadrícula interior de 3×3 celdas:

```
[O  d0 C]   O = marca de orientación (siempre negra)
[d1 d2 d3]  C = esquinas siempre blancas
[C  d4 C]   d0..d4 = 5 bits de datos
```

Solo se usan los 16 códigos de paridad par (0 3 5 6 9 10 12 15 17 18 20 23 24 27 29 30): si una celda se lee mal, la paridad falla y la lectura se descarta. El diseño se inspira en los marcadores fiduciales ArUco [2], pero se implementa desde cero sin `cv2.aruco`.

- Contraseña por defecto: **#6 → #17 → #6 → #27** (se cambia en `src/config.py`).
- Modo 1 jugador: **#15**. Modo 2 jugadores: **#24**.

## Estructura

```
src/
  config.py          parámetros (cámara, contraseña, umbrales, juego)
  camera.py          apertura de cámara o vídeo
  calibration.py     calibración offline + Undistorter (initUndistortRectifyMap + remap)
  cards.py           codificación de las tarjetas
  card_detector.py   detector de tarjetas
  decoder.py         máquina de estados de la secuencia + lector estable para el modo
  tracker.py         tracker por color + calibrado automático
  game.py            lógica y dibujo del juego
  video.py           FPS, textos, grabación y secuencia de depuración
  make_cards.py      genera tarjetas imprimibles y el tablero de calibración
  main.py            programa principal
tests/
  test_synthetic.py  pruebas sin cámara con imágenes sintéticas
cards/               tarjetas y hojas listas para imprimir
data/                calibración (calibration.npz/.txt), imágenes de calibración, récord
output/              grabaciones y secuencias de depuración
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

1. **Imprimir** en folios A4 normales, una imagen por folio: las tarjetas de la contraseña (`cards/card_06.png`, `cards/card_17.png`, `cards/card_27.png`), las de modo (`cards/card_15.png`, `cards/card_24.png`) y el tablero `cards/tablero_calibracion.png`. Al enseñarlas a la cámara, solo debe verse una tarjeta a la vez.
2. **Calibración de la cámara.** Ya está hecha: la hicimos una vez con la webcam del portátil (1280×720) y el tablero impreso (cuadrados de 22,5 mm), y los resultados están en `data/calibration.npz` y `data/calibration.txt` (23 fotos, RMS 0,51 px). El programa la carga solo al arrancar. Solo hay que repetirla si se usa otra cámara u otra resolución (en ese caso en pantalla sale "SIN CALIBRAR"):
   ```bash
   python src/calibration.py capture   # hacer las fotos del tablero (ESPACIO guarda, q sale)
   python src/calibration.py run       # calcular la calibración
   ```
3. **Jugar**
   ```bash
   python src/main.py                  # cámara por defecto (CAMERA_INDEX en config.py)
   ```

### Controles

| Tecla | Acción |
|---|---|
| `q` / `ESC` | salir |
| `r` | reset manual: bloquea el sistema y olvida la secuencia |
| `g` | empezar/parar grabación (el vídeo incluye los FPS) |
| `d` | guardar la secuencia de transformación de la imagen en `output/debug_*/` |
| `m` | ver la máscara del tracker |
| `1` / `2` | elegir modo con teclado (respaldo de la tarjeta) |
| `ESPACIO` | volver a jugar tras el fin de partida |

Para la figura del informe: pulsar `d` con una tarjeta delante (bloque de seguridad) y otra vez durante la partida (tracker).

### Ajustes útiles (`src/config.py`)

| Parámetro | Para qué sirve |
|---|---|
| `CAMERA_INDEX` | Número de la cámara (0 suele ser la integrada) |
| `PASSWORD`, `MODE_1P_CODE`, `MODE_2P_CODE` | Contraseña y tarjetas de modo (después ejecutar `python src/make_cards.py`) |
| `USE_FINGERTIP` | `True`: corta la punta del dedo índice · `False`: el centro del guante |
| `SLICE_MIN_SPEED` | Velocidad mínima (px/s) para que un movimiento corte |
| `BLADE_MARGIN` | Margen en píxeles alrededor de cada fruta |
| `WORK_WIDTH` | Ancho de la imagen de trabajo (bajarlo a 640 si los FPS son bajos) |

### Flujo de una partida

1. **Bloqueado.** Mostrar las 4 tarjetas en orden. Cada tarjeta debe verse quieta ~8 frames; después hay que retirarla para que se acepte la siguiente (por eso la contraseña puede repetir códigos). El progreso se ve en pantalla. Secuencia incorrecta o más de 12 s entre tarjetas → *ACCESO DENEGADO* y reinicio automático.
2. **Modo.** Mostrar la tarjeta #15 (1 jugador) o #24 (2 jugadores).
3. **Calibrado de color.** Cada jugador coloca su objeto en el recuadro; tras la cuenta atrás se fijan los umbrales HSV a partir del histograma de tono.
4. **Partida.** Se corta con la punta del dedo índice (guante de color). **1 jugador**, como el Fruit Ninja clásico: sin límite de tiempo, cada fruta que cae sin cortar es un fallo (X), con 3 fallos se acaba y cortar una bomba acaba la partida; el récord se guarda en `data/highscore.json`. **2 jugadores:** partida de 60 s, cada bomba resta 10 puntos a quien la corta y gana quien más puntos tenga.

## Pruebas sin cámara

```bash
python tests/test_synthetic.py      # codificación, detector, decodificador, tracker, geometría, calibración
```

Resultados en imágenes sintéticas (no sustituyen a las pruebas con la cámara real): 320/320 tarjetas leídas con giro, perspectiva, desenfoque y ruido; 0 lecturas erróneas; 0 falsos positivos en 100 fondos; error medio del tracker < 1 px; calibración sintética con RMS 0,08 px.

## Ampliaciones implementadas

- **Visión:** calibrado automático del color, modo 2 jugadores (dos trackers simultáneos), selección de modo con tarjetas.
- **Tracker:** punto de corte en la punta del dedo índice (punto de la envolvente convexa más alejado del centroide, con continuidad temporal y suavizado).
- **Juego:** reglas del Fruit Ninja clásico en 1 jugador (3 fallos o bomba = fin), partida cronometrada en 2 jugadores, bombas, combos (3+ frutas en 0,4 s), dificultad creciente, fruta partida según el ángulo real del corte con salpicadura, récord en archivo.
- **Robustez:** predicción lineal de la posición durante 2 frames perdidos, mapas de distorsión precalculados, tracker a media resolución.

## Bibliografía

1. Z. Zhang, "A flexible new technique for camera calibration", *IEEE TPAMI*, 22(11), 2000.
2. S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial markers under occlusion", *Pattern Recognition*, 47(6), 2014.
3. N. Otsu, "A threshold selection method from gray-level histograms", *IEEE Trans. SMC*, 9(1), 1979.
4. S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following", *CVGIP*, 30(1), 1985.
5. D. Douglas, T. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line", *Cartographica*, 10(2), 1973.
6. G. Bradski, "The OpenCV Library", *Dr. Dobb's Journal*, 2000.

## Uso de asistentes de IA

Se ha utilizado un asistente de IA (Claude, de Anthropic) como apoyo en la redacción de la propuesta y en la implementación del código. *(Completar con el detalle exacto, tal como pide el enunciado.)*
