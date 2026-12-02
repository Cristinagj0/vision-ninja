# Vision Ninja - programa principal
#
# Estados: BLOQUEADO -> (4 tarjetas correctas) -> MODO -> (tarjeta de modo) -> COLOR
#          (calibrar el guante) -> JUEGO -> FIN -> (ESPACIO) -> MODO
#
# Teclas: q salir | r bloquear y resetear | g grabar | d guardar imágenes de depuración
#         m ver la máscara | 1/2 elegir modo con el teclado | ESPACIO volver a jugar
import time
import cv2

import config
from camera import open_camera
from calibration import Undistorter
from card_detector import detect_cards
from decoder import SequenceDecoder
from tracker import ColorTracker, calibrate_color
from game import Game
from video import FPSCounter, Recorder, draw_fps, put_text, put_center, save_debug_images


class App:
    def __init__(self):
        self.cap = open_camera()
        self.undistort = Undistorter()
        self.decoder = SequenceDecoder(config.PASSWORD, config.CONFIRM_FRAMES, config.CLEAR_FRAMES,
                                       config.SEQUENCE_TIMEOUT, config.DENIED_TIME)
        self.fps = FPSCounter()
        self.recorder = Recorder(str(config.OUTPUT_DIR))
        self.state = "BLOQUEADO"
        self.t_state = time.time()        # cuándo entramos en el estado actual
        self.t_granted = None
        self.mode_code, self.mode_count = None, 0
        self.players = 1
        self.trackers = []
        self.game = None
        self.calib_player = 0
        self.message, self.message_until = "", 0
        self.show_mask = False
        self.debug = {}                   # imágenes intermedias para la tecla d

    def set_state(self, state):
        self.state = state
        self.t_state = time.time()

    def say(self, text, seconds=2.5):
        self.message = text
        self.message_until = time.time() + seconds
        print(text)

    # ---------------- BLOQUEADO: sistema de seguridad ----------------
    def step_locked(self, frame, screen):
        # Las tarjetas se buscan en la imagen SIN espejo (si no, se leerían al revés)
        cards = detect_cards(frame, self.debug)
        state = self.decoder.update([code for code, _ in cards], time.time())

        w = frame.shape[1]
        for code, corners in cards:
            pts = corners.copy()
            pts[:, 0] = w - 1 - pts[:, 0]           # pasamos las esquinas a la imagen espejo
            cv2.polylines(screen, [pts.astype(int)], True, (0, 255, 255), 3)
            put_text(screen, f"#{code}", (int(pts[:, 0].min()), int(pts[:, 1].min()) - 8), 0.6, (0, 255, 255))

        put_center(screen, "SISTEMA BLOQUEADO - muestra la secuencia de tarjetas", 60, 0.8, thick=2)
        n, total = len(self.decoder.entered), len(config.PASSWORD)
        for i in range(total):                       # puntos de progreso
            center = (w // 2 - 45 * (total - 1) // 2 + 45 * i, 100)
            if i < n:
                cv2.circle(screen, center, 14, (0, 220, 0), -1)
            else:
                cv2.circle(screen, center, 14, (120, 120, 120), 2)
        put_text(screen, f"{n}/{total}", (w // 2 + 45 * total // 2 + 10, 108))

        h = screen.shape[0]
        if state == "CONFIRMANDO":
            put_center(screen, "Leyendo tarjeta... mantenla quieta", h - 40, 0.8, (0, 255, 255), 2)
        elif state == "RETIRAR":
            put_center(screen, "Retira la tarjeta", h - 40, 0.8, (0, 255, 255), 2)
        elif state == "DENEGADO":
            put_center(screen, "ACCESO DENEGADO", h // 2, 1.6, (0, 0, 255), 4)
            put_center(screen, f"({self.decoder.reason}) - reiniciando", h // 2 + 45, 0.8, (0, 0, 255), 2)
        elif state == "CONCEDIDO":
            put_center(screen, "ACCESO CONCEDIDO", h // 2, 1.6, (0, 255, 0), 4)
            if self.t_granted is None:
                self.t_granted = time.time()
            if time.time() - self.t_granted > 1.2:   # lo dejamos ver un momento
                self.set_state("MODO")

    # ---------------- MODO: elegir 1 o 2 jugadores con una tarjeta ----------------
    def step_mode(self, frame, screen):
        cards = detect_cards(frame)
        codes = [code for code, _ in cards if code in (config.MODE_1P_CODE, config.MODE_2P_CODE)]
        code = codes[0] if len(codes) == 1 else None

        # Igual que con la contraseña: la tarjeta tiene que verse varios frames seguidos
        if code is not None and code == self.mode_code:
            self.mode_count += 1
        else:
            self.mode_code, self.mode_count = code, 1

        put_center(screen, "Elige modo: tarjeta 1 JUGADOR o 2 JUGADORES", 60, 0.8, thick=2)
        put_center(screen, f"(#{config.MODE_1P_CODE} = 1 jugador   #{config.MODE_2P_CODE} = 2 jugadores)", 95, 0.6, thick=2)
        if code is not None and self.mode_count >= config.CONFIRM_FRAMES:
            self.start_color(1 if code == config.MODE_1P_CODE else 2)

    def start_color(self, players):
        self.players = players
        self.trackers = [ColorTracker(f"J{i + 1}", config.PLAYER_COLORS[i], config.TRACK_SCALE, config.USE_FINGERTIP)
                         for i in range(players)]
        self.calib_player = 0
        self.mode_code, self.mode_count = None, 0
        self.say(f"Modo {players} jugador" + ("es" if players > 1 else ""))
        self.set_state("COLOR")

    # ---------------- COLOR: calibrar el guante de cada jugador ----------------
    def step_color(self, screen):
        h, w = screen.shape[:2]
        s = config.CALIB_BOX
        if self.players == 1:
            cx = w // 2
        else:
            cx = w // 4 if self.calib_player == 0 else 3 * w // 4    # J1 a la izquierda, J2 a la derecha
        x, y = cx - s // 2, h // 2 - s // 2

        hsv_box = cv2.cvtColor(screen[y:y + s, x:x + s], cv2.COLOR_BGR2HSV)   # antes de dibujar encima
        left = config.CALIB_TIME - (time.time() - self.t_state)
        color = config.PLAYER_COLORS[self.calib_player]
        cv2.rectangle(screen, (x, y), (x + s, y + s), color, 3)
        put_center(screen, f"Jugador {self.calib_player + 1}: coloca tu guante en el recuadro", 60, 0.8, color, 2)
        put_center(screen, f"{max(0, left):.0f}", y - 20, 1.5, color, 4)

        if left > 0:
            return
        ranges = calibrate_color(hsv_box)
        if ranges is None:
            self.say("No se detecta un objeto de color vivo. Reintentando...")
            self.t_state = time.time()
            return
        self.trackers[self.calib_player].ranges = ranges
        self.say(f"Jugador {self.calib_player + 1} calibrado")
        self.calib_player += 1
        self.t_state = time.time()
        if self.calib_player == self.players:
            self.game = Game(w, h, self.players, config.LIVES_1P, config.DURATION_2P,
                             config.SLICE_MIN_SPEED, config.HIGHSCORE_FILE,
                             blade_margin=config.BLADE_MARGIN)
            self.set_state("JUEGO")

    # ---------------- JUEGO ----------------
    def step_game(self, screen, dt):
        # Tracker a media resolución
        small = cv2.resize(screen, None, fx=config.TRACK_SCALE, fy=config.TRACK_SCALE)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self.debug["hsv"] = hsv

        now = time.time()
        segments = []
        for i, t in enumerate(self.trackers):
            t.update(hsv, now)
            for p0, p1, speed in t.last_segments():
                segments.append((i, p0, p1, speed))
            self.debug[f"J{i + 1}_mask_raw"] = t.mask_raw
            self.debug[f"J{i + 1}_mask_morph"] = t.mask

        g = self.game
        g.update(dt, segments, now)
        g.draw(screen)
        for t in self.trackers:
            t.draw(screen)

        if self.players == 1:
            put_text(screen, f"Puntos: {g.scores[0]}   Record: {g.highscore}", (12, 30))
            fails = config.LIVES_1P - max(g.lives, 0)
            for i in range(config.LIVES_1P):                    # las X de los fallos
                x0 = screen.shape[1] - 40 * (config.LIVES_1P - i) - 40
                color = (0, 0, 255) if i < fails else (180, 180, 180)
                cv2.line(screen, (x0, 48), (x0 + 24, 72), color, 5)
                cv2.line(screen, (x0 + 24, 48), (x0, 72), color, 5)
        else:
            put_text(screen, f"J1: {g.scores[0]}", (12, 30), 0.9, config.PLAYER_COLORS[0])
            put_text(screen, f"J2: {g.scores[1]}", (12, 65), 0.9, config.PLAYER_COLORS[1])
            put_center(screen, f"{max(0, g.duration - g.elapsed):.0f} s", 40, 1.0, thick=2)

        if g.over:
            self.set_state("FIN")

    def step_end(self, screen):
        g = self.game
        g.draw(screen)
        h = screen.shape[0]
        put_center(screen, "FIN DE LA PARTIDA", h // 2 - 40, 1.6, (0, 255, 255), 4)
        if self.players == 1:
            if g.new_record:
                text = f"Puntos: {g.scores[0]}  - NUEVO RECORD!"
            else:
                text = f"Puntos: {g.scores[0]}  (record {g.highscore})"
        else:
            a, b = g.scores
            winner = "Empate" if a == b else f"Gana J{1 if a > b else 2}"
            text = f"J1 {a} - {b} J2   {winner}"
        put_center(screen, text, h // 2 + 10, 1.0, thick=2)
        put_center(screen, "ESPACIO: volver a jugar   r: bloquear", h // 2 + 55, 0.7, (200, 200, 200), 2)

    # ---------------- teclado ----------------
    def handle_key(self, key, screen):
        if key == ord("q") or key == 27:
            return False
        if key == ord("r"):
            self.decoder.reset()
            self.t_granted = None
            self.trackers, self.game = [], None
            self.set_state("BLOQUEADO")
            self.say("Reset: sistema bloqueado")
        elif key == ord("g"):
            self.say(self.recorder.toggle(screen))
        elif key == ord("d"):
            self.debug["final"] = screen
            if "hsv" in self.debug:                       # los 3 canales H, S y V uno al lado del otro
                self.debug["hsv"] = cv2.hconcat(list(cv2.split(self.debug["hsv"])))
            self.say("Imágenes guardadas en " + save_debug_images(str(config.OUTPUT_DIR), self.debug))
        elif key == ord("m"):
            self.show_mask = not self.show_mask
            if not self.show_mask:
                cv2.destroyWindow("Mascara")
        elif self.state == "MODO" and key in (ord("1"), ord("2")):
            self.start_color(int(chr(key)))
        elif self.state == "FIN" and key == ord(" "):
            self.set_state("MODO")
        return True

    # ---------------- bucle principal ----------------
    def run(self):
        last = time.time()
        while True:
            ok, raw = self.cap.read()
            if not ok:
                break
            now = time.time()
            dt = min(now - last, 0.1)
            last = now

            # Corregimos la distorsión y reducimos la imagen
            frame = self.undistort(raw)
            k = config.WORK_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            screen = cv2.flip(frame, 1)                  # modo espejo para el jugador

            # Imágenes para la tecla d (secuencia de transformación del informe)
            self.debug = {"raw": raw, "undistorted": frame}

            if self.state == "BLOQUEADO":
                self.step_locked(frame, screen)
            elif self.state == "MODO":
                self.step_mode(frame, screen)
            elif self.state == "COLOR":
                self.step_color(screen)
            elif self.state == "JUEGO":
                self.step_game(screen, dt)
            elif self.state == "FIN":
                self.step_end(screen)

            if now < self.message_until:
                put_center(screen, self.message, screen.shape[0] - 80, 0.7, (255, 255, 0), 2)
            if not self.undistort.ok:
                put_text(screen, "SIN CALIBRAR", (12, screen.shape[0] - 15), 0.5, (0, 0, 255), 1)
            if self.recorder.writer is not None:
                cv2.circle(screen, (screen.shape[1] - 20, 55), 8, (0, 0, 255), -1)
            draw_fps(screen, self.fps.tick())
            self.recorder.write(screen)

            cv2.imshow("Vision Ninja", screen)
            if self.show_mask and self.trackers and self.trackers[0].mask is not None:
                cv2.imshow("Mascara", self.trackers[0].mask)
            if not self.handle_key(cv2.waitKey(1) & 0xFF, screen):
                break

        self.recorder.close()
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    App().run()
