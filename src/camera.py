# Abrir la cámara (basado en el test.py del profesor)
import cv2

import config


def open_camera(index=config.CAMERA_INDEX):
    # En Windows usamos DSHOW, como en test.py. Si no funciona, probamos el modo por defecto
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_H)
    return cap
