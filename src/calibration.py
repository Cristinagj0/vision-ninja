# Calibración de la cámara con un tablero de ajedrez (se hace una vez, antes de jugar)
#
#   python src/calibration.py capture   -> hacer fotos del tablero (ESPACIO guarda, q sale)
#   python src/calibration.py run       -> calcular la calibración y guardarla en data/
import glob
import os
import sys
import numpy as np
import cv2

import config
from camera import open_camera

IMG_DIR = config.DATA_DIR / "calib_images"
PATTERN = (config.CHESS_COLS, config.CHESS_ROWS)   # esquinas interiores del tablero


def capture():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    cap = open_camera()
    n = len(glob.glob(str(IMG_DIR / "*.png")))   # seguimos numerando si ya había fotos
    print("ESPACIO: guardar foto | q: salir")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)

        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, PATTERN, corners, found)
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)
        cv2.putText(view, f"Guardadas: {n}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.imshow("Calibracion", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            cv2.imwrite(str(IMG_DIR / f"calib_{n:02d}.png"), frame)
            n += 1
            print(f"Foto {n} guardada")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def calibrate(img_dir=IMG_DIR, out_file=config.CALIB_FILE, square=config.CHESS_SQUARE_MM):
    # Coordenadas 3D de las esquinas del tablero (en el plano Z = 0)
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square

    obj_points, img_points, names = [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for f in sorted(glob.glob(str(img_dir / "*.png"))):
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        found, corners = cv2.findChessboardCorners(gray, PATTERN)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners)
            names.append(f)
            size = gray.shape[::-1]

    if len(names) < 5:
        sys.exit(f"Solo hay {len(names)} imágenes válidas; hacen falta al menos 5")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None)

    # Error de cada imagen, para poder descartar las malas
    lines = [f"Imágenes usadas: {len(names)}", f"Resolución: {size[0]}x{size[1]}", f"RMS: {rms:.4f} px",
             "Matriz intrínseca K:", str(np.round(K, 3)),
             "Coeficientes de distorsión (k1 k2 p1 p2 k3):", str(np.round(dist.ravel(), 5)),
             "Error por imagen (px):"]
    for i in range(len(names)):
        proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], K, dist)
        err = np.sqrt(np.mean(np.sum((proj - img_points[i]) ** 2, axis=2)))
        lines.append(f"  {os.path.basename(names[i])}: {err:.3f}")

    np.savez(out_file, K=K, dist=dist, rms=rms, size=np.array(size))
    open(str(out_file).replace(".npz", ".txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    return rms, K, dist


class Undistorter:
    # Corrige la distorsión en tiempo real. Los mapas se calculan una sola vez
    # (initUndistortRectifyMap) y luego cada frame se corrige con remap, que es rápido.
    def __init__(self):
        self.ok = config.CALIB_FILE.exists()
        self.maps = None
        if self.ok:
            data = np.load(config.CALIB_FILE)
            self.K, self.dist = data["K"], data["dist"]
            self.size = tuple(int(v) for v in data["size"])     # resolución con la que se calibró

    def __call__(self, frame):
        if not self.ok:
            return frame
        if self.maps is None:
            h, w = frame.shape[:2]
            # La calibración solo vale para la resolución con la que se hizo
            if (w, h) != self.size:
                print(f"AVISO: la cámara da {w}x{h} pero se calibró a {self.size[0]}x{self.size[1]}. "
                      "No se corrige la distorsión: repite la calibración con esta cámara.")
                self.ok = False                   # en pantalla saldrá "SIN CALIBRAR"
                return frame
            newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, (w, h), 0)
            self.maps = cv2.initUndistortRectifyMap(self.K, self.dist, None, newK, (w, h), cv2.CV_16SC2)
        return cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("capture", "run"):
        sys.exit("Uso: python src/calibration.py capture | run")
    if sys.argv[1] == "capture":
        capture()
    else:
        calibrate()
