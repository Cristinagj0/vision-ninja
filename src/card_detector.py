# Detector de las tarjetas codificadas
#
# 1. Gris + suavizado + umbral adaptativo (lo negro pasa a blanco)
# 2. Contornos -> approxPolyDP -> nos quedamos con los cuadriláteros
# 3. Homografía: enderezamos la tarjeta a un cuadrado de 100x100 px (5x5 celdas de 20 px)
# 4. Otsu y lectura de cada celda (¿es negra o blanca?)
# 5. Se prueban las 4 rotaciones y se comprueba la paridad -> código
import numpy as np
import cv2

from cards import grid_to_code

CELL = 20          # tamaño de cada celda en la tarjeta enderezada
SIZE = 5 * CELL    # la tarjeta tiene 5x5 celdas (marco + cuadrícula de 3x3)
DST = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])


def order_corners(pts):
    # Ordena las 4 esquinas en sentido horario según su ángulo respecto al centro.
    # (Da igual cuál sea la primera: la orientación real la da la marca de la tarjeta)
    pts = pts.reshape(4, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    first = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -first, axis=0)


def read_grid(warped):
    # Devuelve la cuadrícula 3x3 (1 = negro) o None si la tarjeta no es válida
    _, binary = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    black = (binary == 0)

    # Fracción de negro en el centro de cada una de las 5x5 celdas
    frac = np.zeros((5, 5))
    m = CELL // 4
    for r in range(5):
        for c in range(5):
            cell = black[r * CELL + m:(r + 1) * CELL - m, c * CELL + m:(c + 1) * CELL - m]
            frac[r, c] = cell.mean()

    # El marco exterior tiene que ser negro
    border = np.concatenate([frac[0, :], frac[4, :], frac[:, 0], frac[:, 4]])
    if border.min() < 0.6:
        return None

    # Si alguna celda está "a medias" no nos fiamos de la lectura
    inner = frac[1:4, 1:4]
    if np.any((inner > 0.3) & (inner < 0.7)):
        return None
    return (inner >= 0.5).astype(np.uint8)


def detect_cards(frame, debug=None):
    # Devuelve una lista de (código, esquinas) con las tarjetas encontradas
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    block = max(31, (gray.shape[1] // 8) | 1)   # bloque grande porque el marco es grueso
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 7)

    if debug is not None:
        debug["gray"] = gray
        debug["binary"] = binary

    h, w = gray.shape
    min_area, max_area = 0.0015 * w * h, 0.5 * w * h
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    cards = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        corners = order_corners(approx)
        sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        if sides.min() / sides.max() < 0.35:      # demasiado alargado para ser una tarjeta
            continue

        M = cv2.getPerspectiveTransform(corners, DST)
        warped = cv2.warpPerspective(gray, M, (SIZE, SIZE))
        grid = read_grid(warped)
        if grid is None:
            continue
        code = grid_to_code(grid)
        if code is None:
            continue

        # La misma tarjeta puede salir dos veces (borde exterior e interior): nos quedamos con una
        center = corners.mean(axis=0)
        if all(np.linalg.norm(center - c.mean(axis=0)) > 20 for _, c in cards):
            cards.append((code, corners))
            if debug is not None:
                debug["card_warped"] = warped

    return cards
