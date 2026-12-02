# Tracker por color (el guante del jugador)
#
# - calibrate_color(): calcula el rango HSV del guante a partir de un recuadro
# - ColorTracker.update(): máscara HSV -> apertura y cierre -> contorno más grande
#   -> bounding box y punta del dedo
from collections import deque
import numpy as np
import cv2

HUE_RANGE = 12     # margen de tono alrededor del color calibrado


def calibrate_color(hsv_roi):
    # Usamos solo el centro del recuadro, que es donde está el guante
    h, w = hsv_roi.shape[:2]
    roi = hsv_roi[h // 4:3 * h // 4, w // 4:3 * w // 4]
    H = roi[:, :, 0].ravel().astype(int)
    S = roi[:, :, 1].ravel().astype(int)
    V = roi[:, :, 2].ravel().astype(int)

    colorful = (S > 80) & (V > 60)            # píxeles con color vivo
    if colorful.mean() < 0.08:
        return None                            # no hay ningún objeto de color en el recuadro

    # Tono más frecuente (pico del histograma)
    hist = np.bincount(H[colorful], minlength=180)
    h0 = int(np.argmax(np.convolve(hist, np.ones(7), "same")))

    # Umbrales mínimos de S y V según el propio guante
    dist = np.minimum(abs(H - h0), 180 - abs(H - h0))
    sel = colorful & (dist <= HUE_RANGE)
    s_min = int(max(70, np.percentile(S[sel], 5) - 30))
    v_min = int(max(50, np.percentile(V[sel], 5) - 50))

    # Si el rango pasa de 179 a 0 (rojos) hay que partirlo en dos
    lo, hi = h0 - HUE_RANGE, h0 + HUE_RANGE
    if lo < 0:
        return [((0, s_min, v_min), (hi, 255, 255)), ((180 + lo, s_min, v_min), (179, 255, 255))]
    if hi > 179:
        return [((lo, s_min, v_min), (179, 255, 255)), ((0, s_min, v_min), (hi - 180, 255, 255))]
    return [((lo, s_min, v_min), (hi, 255, 255))]


class ColorTracker:
    def __init__(self, name, color, scale=0.5, use_fingertip=True):
        self.name = name
        self.color = color                 # color de la estela en pantalla
        self.scale = scale                 # trabajamos a media resolución para ir más rápido
        self.use_fingertip = use_fingertip
        self.ranges = None
        self.trail = deque(maxlen=10)      # últimas posiciones (x, y, t)
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.point = None                  # punto que corta (punta del dedo o centro)
        self.bbox = None
        self.tip = None
        self.lost = 0
        self.mask = None
        self.mask_raw = None

    def update(self, hsv_small, now):
        # 1. Máscara del color del guante
        mask = np.zeros(hsv_small.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            mask = mask | cv2.inRange(hsv_small, np.array(lo, np.uint8), np.array(hi, np.uint8))
        self.mask_raw = mask

        # 2. Apertura (quita ruido) y cierre (rellena huecos)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        self.mask = mask

        # 3. Contorno más grande dentro de un rango de tamaño
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = 0.25 * mask.shape[0] * mask.shape[1]
        best, best_area = None, 0
        for c in contours:
            a = cv2.contourArea(c)
            if 120 <= a <= max_area and a > best_area:
                best, best_area = c, a

        k = 1 / self.scale       # para pasar de media resolución a la imagen completa
        if best is not None:
            x, y, w, h = cv2.boundingRect(best)
            self.bbox = (int(x * k), int(y * k), int(w * k), int(h * k))
            m = cv2.moments(best)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]       # centroide
            if self.use_fingertip:
                cx, cy = self.fingertip(best, best_area, cx, cy)
            self.point = (cx * k, cy * k)
            self.trail.append((self.point[0], self.point[1], now))
            self.lost = 0

        else:
            # Si lo perdemos, durante 2 frames suponemos que sigue moviéndose igual
            self.lost += 1
            self.bbox = None
            if self.lost <= 2 and len(self.trail) >= 2:
                (x1, y1, _), (x2, y2, _) = self.trail[-2], self.trail[-1]
                self.point = (2 * x2 - x1, 2 * y2 - y1)
                self.trail.append((self.point[0], self.point[1], now))
            else:
                self.point = None
                self.tip = None
                self.trail.clear()
        return self.point

    def fingertip(self, contour, area, cx, cy):
        # La punta del dedo es el punto de la envolvente convexa más lejano al centro de la mano
        hull = cv2.convexHull(contour).reshape(-1, 2).astype(float)
        d = np.hypot(hull[:, 0] - cx, hull[:, 1] - cy)
        radius = np.sqrt(area / np.pi)      # radio de un círculo con la misma área

        if d.max() < 1.3 * radius:          # no sobresale ningún dedo (puño cerrado)
            self.tip = None
            return cx, cy

        tip = hull[np.argmax(d)]
        if self.tip is not None:
            # Si hay varios puntos casi igual de lejos (p. ej. el puño del guante),
            # cogemos el que está cerca de la punta anterior para que no salte
            dist_prev = np.hypot(hull[:, 0] - self.tip[0], hull[:, 1] - self.tip[1])
            near = (d >= 0.85 * d.max()) & (dist_prev < 2.5 * radius)
            if near.any():
                idx = np.flatnonzero(near)
                tip = hull[idx[np.argmax(d[idx])]]
            tip = 0.7 * tip + 0.3 * self.tip    # suavizado para que la estela no tiemble
        self.tip = tip
        return tip[0], tip[1]

    def last_segments(self, n=3):
        # Últimos tramos de la estela (hasta n) con su velocidad en px/s.
        # Miramos varios tramos y no solo el último para no perder cortes si un frame va mal.
        segments = []
        if self.point is None:
            return segments
        pts = list(self.trail)[-(n + 1):]
        for (x1, y1, t1), (x2, y2, t2) in zip(pts[:-1], pts[1:]):
            speed = np.hypot(x2 - x1, y2 - y1) / max(t2 - t1, 0.001)
            segments.append(((x1, y1), (x2, y2), speed))
        return segments

    def draw(self, img):
        pts = [(int(x), int(y)) for x, y, _ in self.trail]
        for i in range(1, len(pts)):
            thick = max(2, int(14 * i / len(pts)))
            cv2.line(img, pts[i - 1], pts[i], self.color, thick, cv2.LINE_AA)
            cv2.line(img, pts[i - 1], pts[i], (255, 255, 255), max(1, thick // 3), cv2.LINE_AA)
        if self.bbox is not None:
            x, y, w, h = self.bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), self.color, 2)
            cv2.putText(img, self.name, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 1)
        if self.point is not None:
            p = (int(self.point[0]), int(self.point[1]))
            cv2.circle(img, p, 7, (255, 255, 255), -1)
            cv2.circle(img, p, 7, self.color, 2)
