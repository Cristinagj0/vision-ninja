# Genera las tarjetas para imprimir y el tablero de calibración en la carpeta cards/
#   python src/make_cards.py
# Las hojas son A4 a 150 ppp: hay que imprimirlas al 100 %.
import numpy as np
import cv2

import config
from cards import VALID_CODES, render_card

A4 = (1754, 1240)   # alto y ancho en píxeles


def make_sheet(codes, labels, title):
    page = np.full(A4, 255, np.uint8)
    cv2.putText(page, title, (80, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3, cv2.LINE_AA)
    for i, (code, label) in enumerate(zip(codes, labels)):
        card = render_card(code, cell_px=80, margin=0.5)
        row, col = i // 2, i % 2
        y, x = 200 + row * (card.shape[0] + 110), 120 + col * 560
        if y + card.shape[0] > A4[0]:
            break
        page[y:y + card.shape[0], x:x + card.shape[1]] = card
        cv2.putText(page, label, (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
    return page


def make_chessboard(square=150):
    cols, rows = config.CHESS_COLS + 1, config.CHESS_ROWS + 1     # cuadrados = esquinas + 1
    board = np.full(((rows + 2) * square, (cols + 2) * square), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[(r + 1) * square:(r + 2) * square, (c + 1) * square:(c + 2) * square] = 0
    return board


if __name__ == "__main__":
    out = config.CARDS_DIR
    out.mkdir(exist_ok=True)

    for code in VALID_CODES:
        cv2.imwrite(str(out / f"card_{code:02d}.png"), render_card(code, cell_px=120))

    pw = config.PASSWORD
    cv2.imwrite(str(out / "hoja_contrasena.png"),
                make_sheet(pw, [f"Paso {i + 1}  (#{c})" for i, c in enumerate(pw)], "Vision Ninja - contrasena"))
    cv2.imwrite(str(out / "hoja_modos.png"),
                make_sheet([config.MODE_1P_CODE, config.MODE_2P_CODE], ["1 JUGADOR", "2 JUGADORES"], "Vision Ninja - modos"))
    others = [c for c in VALID_CODES if c not in pw + [config.MODE_1P_CODE, config.MODE_2P_CODE]][:6]
    cv2.imwrite(str(out / "hoja_incorrectas.png"),
                make_sheet(others, [f"#{c}" for c in others], "Tarjetas para la demo de error"))
    cv2.imwrite(str(out / "tablero_calibracion.png"), make_chessboard())
    print("Tarjetas generadas en", out)
