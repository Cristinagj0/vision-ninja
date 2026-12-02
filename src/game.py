# Lógica del juego: frutas con tiro parabólico y corte por intersección segmento-círculo
#
# 1 jugador: sin límite de tiempo. Cada fruta que cae sin cortar es un fallo (X);
#            con 3 fallos o al cortar una bomba se acaba la partida.
# 2 jugadores: partida de 60 s; cada bomba resta 10 puntos a quien la corta.
import json
import math
import random
import numpy as np
import cv2

FRUITS = [  # nombre, color BGR, radio base
    ("manzana", (40, 40, 220), 34), ("naranja", (0, 140, 255), 36),
    ("limon", (0, 225, 240), 30), ("sandia", (60, 170, 40), 46),
    ("ciruela", (140, 40, 120), 28), ("kiwi", (40, 160, 120), 30),
]


def segment_hits_circle(p0, p1, c, r):
    # ¿El segmento p0-p1 toca el círculo de centro c y radio r?
    p0, p1, c = np.asarray(p0, float), np.asarray(p1, float), np.asarray(c, float)
    d = p1 - p0
    L2 = d @ d
    t = 0.0 if L2 == 0 else float(np.clip((c - p0) @ d / L2, 0.0, 1.0))
    closest = p0 + t * d
    return float(np.linalg.norm(c - closest)) <= r


class Body:
    def __init__(self, x, y, vx, vy, r, color, kind, name=""):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.r, self.color, self.kind, self.name = r, color, kind, name
        self.alive = True
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-180, 180)


class Half:
    def __init__(self, x, y, vx, vy, r, color, cut_angle, side):
        self.x, self.y, self.vx, self.vy, self.r = x, y, vx, vy, r
        self.color, self.cut_angle, self.side = color, cut_angle, side
        self.ttl = 1.5


class Particle:
    def __init__(self, x, y, vx, vy, color):
        self.x, self.y, self.vx, self.vy, self.color = x, y, vx, vy, color
        self.ttl = random.uniform(0.3, 0.7)


class Game:
    def __init__(self, w, h, players=1, lives=3, duration=60.0, min_speed=120.0,
                 highscore_file=None, seed=None, blade_margin=20):
        self.w, self.h, self.players = w, h, players
        self.g = 900.0 * h / 540
        self.min_speed = min_speed
        self.blade_margin = blade_margin   # la "espada" tiene un grosor: cuenta un poco de margen
        self.lives = lives
        self.duration = duration          # solo se usa en 2 jugadores
        self.highscore_file = highscore_file
        self.highscore = self._load_highscore()
        self.rng = random.Random(seed)
        self.scores = [0] * players
        self.bodies, self.halves, self.particles = [], [], []
        self.elapsed, self.next_spawn = 0.0, 0.8
        self.recent_cuts = [[] for _ in range(players)]
        self.messages = []          # (texto, x, y, ttl, color)
        self.over = False
        self.new_record = False

    # ---------------- récord ----------------
    def _load_highscore(self):
        try:
            return int(json.loads(self.highscore_file.read_text())["best_1p"])
        except Exception:
            return 0

    def _save_highscore(self):
        if self.highscore_file is None:
            return
        try:
            self.highscore_file.parent.mkdir(parents=True, exist_ok=True)
            self.highscore_file.write_text(json.dumps({"best_1p": self.highscore}))
        except OSError:
            pass

    # ---------------- lógica ----------------
    def _spawn(self):
        rng = self.rng
        bomb_p = min(0.25, 0.10 + self.elapsed / 600)
        x = rng.uniform(0.15, 0.85) * self.w
        rise = rng.uniform(0.55, 0.85) * self.h
        vy = -math.sqrt(2 * self.g * rise)
        t_flight = 2 * -vy / self.g
        vx = (self.w / 2 - x) / t_flight * rng.uniform(0.3, 1.0)
        scale = self.h / 540
        if rng.random() < bomb_p:
            self.bodies.append(Body(x, self.h + 40, vx, vy, 30 * scale, (30, 30, 30), "bomb", "bomba"))
        else:
            name, color, r = rng.choice(FRUITS)
            self.bodies.append(Body(x, self.h + 40, vx, vy, r * scale, color, "fruit", name))

    def _cut(self, b, p0, p1, player, now):
        b.alive = False
        if b.kind == "bomb":
            if self.players == 1:
                self.lives = 0                        # tocar una bomba = fin de la partida
                self.messages.append(("BOMBA!", b.x, b.y, 1.5, (0, 0, 255)))
            else:
                self.scores[player] = max(0, self.scores[player] - 10)
                self.messages.append(("-10", b.x, b.y, 1.0, (0, 0, 255)))
            for _ in range(25):
                a = self.rng.uniform(0, 2 * math.pi)
                sp = self.rng.uniform(100, 400)
                self.particles.append(Particle(b.x, b.y, sp * math.cos(a), sp * math.sin(a), (0, 120, 255)))
            return
        self.scores[player] += 1
        # combo: 3 o más frutas en 0.4 s
        rc = [t for t in self.recent_cuts[player] if now - t < 0.4] + [now]
        self.recent_cuts[player] = rc
        if len(rc) >= 3:
            self.scores[player] += 1
            self.messages.append((f"COMBO x{len(rc)}", b.x, b.y - 30, 0.8, (0, 255, 255)))
        # la fruta se parte según la dirección real del corte
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        n = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / n, dx / n                      # normal al corte
        ang = math.degrees(math.atan2(dy, dx))
        for side in (1, -1):
            self.halves.append(Half(b.x, b.y, b.vx + side * nx * 160, b.vy + side * ny * 160,
                                    b.r, b.color, ang, side))
        for _ in range(14):
            a = self.rng.uniform(0, 2 * math.pi)
            sp = self.rng.uniform(80, 320)
            self.particles.append(Particle(b.x, b.y, sp * math.cos(a), sp * math.sin(a), b.color))

    def update(self, dt, segments, now):
        # segments: lista de (jugador, p0, p1, velocidad) con el último tramo de cada estela
        if self.over:
            return
        self.elapsed += dt
        self.next_spawn -= dt
        if self.next_spawn <= 0:
            n = 1 + (self.rng.random() < min(0.5, self.elapsed / 120))
            for _ in range(n):
                self._spawn()
            self.next_spawn = max(0.35, 1.2 - 0.015 * self.elapsed)

        for b in self.bodies:
            b.vy += self.g * dt
            b.x += b.vx * dt
            b.y += b.vy * dt
            b.angle += b.spin * dt
            for player, p0, p1, speed in segments:
                if b.alive and speed >= self.min_speed and segment_hits_circle(p0, p1, (b.x, b.y), b.r + self.blade_margin):
                    self._cut(b, p0, p1, player, now)
            if b.alive and b.vy > 0 and b.y - b.r > self.h:
                b.alive = False
                if b.kind == "fruit" and self.players == 1:   # fruta que cae sin cortar: -1 vida
                    self.lives -= 1
                    self.messages.append(("X", b.x, self.h - 30, 1.0, (0, 0, 255)))
        self.bodies = [b for b in self.bodies if b.alive]

        for o in self.halves + self.particles:
            o.vy += self.g * dt
            o.x += o.vx * dt
            o.y += o.vy * dt
            o.ttl -= dt
        self.halves = [o for o in self.halves if o.ttl > 0 and o.y < self.h + 100]
        self.particles = [o for o in self.particles if o.ttl > 0]
        self.messages = [(t, x, y - 40 * dt, ttl - dt, c) for t, x, y, ttl, c in self.messages if ttl > dt]

        if (self.players == 1 and self.lives <= 0) or (self.players == 2 and self.elapsed >= self.duration):
            self.over = True
            if self.players == 1 and self.scores[0] > self.highscore:
                self.highscore, self.new_record = self.scores[0], True
                self._save_highscore()

    # ---------------- dibujo ----------------
    def draw(self, img):
        for b in self.bodies:
            c = (int(b.x), int(b.y))
            r = int(b.r)
            cv2.circle(img, c, r, b.color, -1, cv2.LINE_AA)
            if b.kind == "bomb":
                cv2.circle(img, c, r, (0, 0, 255), 3, cv2.LINE_AA)
                cv2.line(img, c, (c[0] + r // 2, c[1] - r - 10), (200, 200, 200), 3)
                cv2.circle(img, (c[0] + r // 2, c[1] - r - 12), 5, (0, 200, 255), -1)
            else:
                cv2.circle(img, (c[0] - r // 3, c[1] - r // 3), max(3, r // 4), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, c, r, (20, 20, 20), 2, cv2.LINE_AA)
        for hf in self.halves:
            start = hf.cut_angle if hf.side > 0 else hf.cut_angle + 180
            cv2.ellipse(img, (int(hf.x), int(hf.y)), (int(hf.r), int(hf.r)), 0, start, start + 180,
                        hf.color, -1, cv2.LINE_AA)
        for p in self.particles:
            cv2.circle(img, (int(p.x), int(p.y)), 3, p.color, -1)
        for t, x, y, ttl, c in self.messages:
            cv2.putText(img, t, (int(x) - 30, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
