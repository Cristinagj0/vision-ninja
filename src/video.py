# Salida de vídeo: FPS, textos en pantalla, grabación e imágenes de depuración
import os
import time
import cv2


class FPSCounter:
    # FPS suavizados (media exponencial) para que el número no baile tanto
    def __init__(self):
        self.fps = 0.0
        self.last = None

    def tick(self):
        now = time.time()
        if self.last is not None:
            current = 1.0 / max(now - self.last, 1e-6)
            self.fps = current if self.fps == 0 else 0.9 * self.fps + 0.1 * current
        self.last = now
        return self.fps


def put_text(img, text, pos, scale=0.7, color=(255, 255, 255), thick=2):
    # Texto con un rectángulo oscuro detrás para que se lea bien
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = pos
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def put_center(img, text, y, scale=1.2, color=(255, 255, 255), thick=3):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(img, text, ((img.shape[1] - w) // 2, y), scale, color, thick)


def draw_fps(img, fps):
    text = f"FPS: {fps:5.1f}"
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    put_text(img, text, (img.shape[1] - w - 12, 30), 0.7, (0, 255, 0))


class Recorder:
    # Graba lo que se ve en pantalla (FPS incluidos) en output/
    def __init__(self, folder):
        self.folder = folder
        self.writer = None

    def toggle(self, frame):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            return "Grabación guardada"
        os.makedirs(self.folder, exist_ok=True)
        path = os.path.join(self.folder, time.strftime("demo_%Y%m%d_%H%M%S.mp4"))
        h, w = frame.shape[:2]
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        return f"Grabando en {path}"

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)

    def close(self):
        if self.writer is not None:
            self.writer.release()


def save_debug_images(folder, images):
    # Guarda las imágenes intermedias numeradas (para la figura del informe)
    out = os.path.join(folder, time.strftime("debug_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    for i, (name, img) in enumerate(images.items(), 1):
        if img is not None:
            cv2.imwrite(os.path.join(out, f"{i:02d}_{name}.png"), img)
    return out
