# Parámetros del proyecto (todo lo que se puede ajustar está aquí)
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
CARDS_DIR = ROOT / "cards"

# Cámara
CAMERA_INDEX = 0
CAPTURE_W, CAPTURE_H = 1280, 720
WORK_WIDTH = 960                    # ancho al que trabajamos después de corregir la distorsión

# Calibración
CALIB_FILE = DATA_DIR / "calibration.npz"
CHESS_COLS, CHESS_ROWS = 9, 6       # esquinas interiores del tablero
CHESS_SQUARE_MM = 22.5              # lado de un cuadrado del tablero impreso

# Sistema de seguridad
# Códigos válidos: 0 3 5 6 9 10 12 15 17 18 20 23 24 27 29 30
PASSWORD = [6, 17, 6, 27]
MODE_1P_CODE = 15
MODE_2P_CODE = 24
CONFIRM_FRAMES = 8                  # frames seguidos viendo la tarjeta para aceptarla
CLEAR_FRAMES = 6                    # frames sin tarjeta antes de aceptar la siguiente
SEQUENCE_TIMEOUT = 12.0             # segundos máximos entre tarjetas
DENIED_TIME = 2.5                   # segundos que se muestra "ACCESO DENEGADO"

# Tracker
TRACK_SCALE = 0.5                   # el tracker trabaja a media resolución
USE_FINGERTIP = True                # True: corta la punta del dedo | False: el centro del guante
CALIB_BOX = 90                      # lado del recuadro para calibrar el color (px)
CALIB_TIME = 4.0                    # segundos de cuenta atrás

# Juego
SLICE_MIN_SPEED = 60.0             # velocidad mínima (px/s) para que el movimiento corte
BLADE_MARGIN = 35                 # px de margen alrededor de la fruta (perdona pequeños errores del tracker)
LIVES_1P = 3                        # 1 jugador: 3 fallos o una bomba = fin
DURATION_2P = 60.0                  # 2 jugadores: partida de 60 s
HIGHSCORE_FILE = DATA_DIR / "highscore.json"
PLAYER_COLORS = [(255, 200, 0), (255, 0, 255)]   # color de la estela de J1 y J2 (BGR)
