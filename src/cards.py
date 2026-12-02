# Diseño de nuestras tarjetas codificadas
#
# Una tarjeta son 5x5 celdas: un marco negro y dentro una cuadrícula de 3x3 (1 = negro).
#
#     [O  d0 C]     O  = marca de orientación (siempre negra)
#     [d1 d2 d3]    C  = esquinas siempre blancas
#     [C  d4 C]     d0..d4 = los 5 bits del código
#
# Solo valen los códigos con un número par de unos (16 de los 32 posibles).
# Así, si se lee mal una sola celda, la paridad falla y la lectura se descarta.
import numpy as np
import cv2

DATA_POS = [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]   # posición de d0..d4


def is_valid_code(code):
    return 0 <= code < 32 and bin(code).count("1") % 2 == 0


VALID_CODES = [c for c in range(32) if is_valid_code(c)]


def code_to_grid(code):
    grid = np.zeros((3, 3), np.uint8)
    grid[0, 0] = 1                                   # marca de orientación
    for i, (r, c) in enumerate(DATA_POS):
        grid[r, c] = (code >> (4 - i)) & 1           # bit i del código
    return grid


def grid_to_code(grid):
    # Probamos las 4 rotaciones hasta que la marca quede arriba a la izquierda
    for k in range(4):
        g = np.rot90(grid, k)
        if g[0, 0] == 1 and g[0, 2] == 0 and g[2, 0] == 0 and g[2, 2] == 0:
            code = 0
            for (r, c) in DATA_POS:
                code = code * 2 + int(g[r, c])
            if is_valid_code(code):
                return code
            return None
    return None


def render_card(code, cell_px=80, margin=1.0, label=True):
    # Dibuja la tarjeta para imprimirla (con margen blanco y el número debajo)
    full = np.ones((5, 5), np.uint8)       # marco negro
    full[1:4, 1:4] = code_to_grid(code)

    m = int(margin * cell_px)
    size = 5 * cell_px + 2 * m
    extra = int(0.6 * cell_px) if label else 0
    img = np.full((size + extra, size), 255, np.uint8)
    for r in range(5):
        for c in range(5):
            if full[r, c] == 1:
                y, x = m + r * cell_px, m + c * cell_px
                img[y:y + cell_px, x:x + cell_px] = 0
    if label:
        cv2.putText(img, f"#{code}", (m, size + extra // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    cell_px / 80, 120, 2, cv2.LINE_AA)
    return img
