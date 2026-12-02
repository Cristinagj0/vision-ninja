"""Pruebas sin cámara con imágenes sintéticas.  Ejecutar:  python tests/test_synthetic.py"""
import sys
import random
import tempfile
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config                                             # noqa: E402
from cards import VALID_CODES, code_to_grid, grid_to_code, render_card, DATA_POS   # noqa: E402
from card_detector import detect_cards                    # noqa: E402
from decoder import SequenceDecoder                       # noqa: E402
CONCEDIDO, DENEGADO = "CONCEDIDO", "DENEGADO"
from tracker import ColorTracker, calibrate_color         # noqa: E402
from game import segment_hits_circle                      # noqa: E402

W, H = 960, 540
rng = np.random.default_rng(0)
random.seed(0)


def background():
    bg = rng.integers(60, 200, (H // 20, W // 20, 3), dtype=np.uint8)
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_CUBIC)
    grad = np.linspace(0.6, 1.2, W)[None, :, None]                       # iluminación no uniforme
    gray = bg.mean(axis=2, keepdims=True)
    bg = 0.45 * bg + 0.55 * gray                                          # fondo de aula: poco saturado
    return np.clip(bg * grad, 0, 255).astype(np.uint8)


def place_card(img, code, size=None, angle=None, tilt=None):
    card = cv2.cvtColor(render_card(code, cell_px=60, margin=0.6, label=False), cv2.COLOR_GRAY2BGR)
    ch, cw = card.shape[:2]
    size = size or rng.uniform(110, 260)
    angle = np.deg2rad(angle if angle is not None else rng.uniform(0, 360))
    tilt = tilt if tilt is not None else rng.uniform(0, 0.25)
    m = 0.75 * size
    cx, cy = rng.uniform(m, W - m), rng.uniform(m, H - m)
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * size / 2
    sq[:2, 0] *= 1 - tilt                                                 # perspectiva (trapecio)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst = (sq @ R.T + [cx, cy]).astype(np.float32)
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, M, (W, H), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), M, (W, H))
    img[mask > 0] = warped[mask > 0]
    return img


def degrade(img):
    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(float) * rng.uniform(0.7, 1.1) + noise, 0, 255).astype(np.uint8)


def test_codes():
    for c in VALID_CODES:
        for k in range(4):
            assert grid_to_code(np.rot90(code_to_grid(c), k)) == c
        for (r, cc) in DATA_POS:                       # cualquier celda errónea se rechaza
            g = code_to_grid(c).copy()
            g[r, cc] ^= 1
            assert grid_to_code(g) is None
    print(f"[OK] codificación: {len(VALID_CODES)} códigos, 4 rotaciones, errores de 1 celda detectados")


def test_detector(trials=320):
    ok = wrong = 0
    for i in range(trials):
        code = VALID_CODES[i % len(VALID_CODES)]
        img = degrade(place_card(background(), code))
        codes = [code for code, _ in detect_cards(img)]
        ok += codes == [code]
        wrong += any(c != code for c in codes)
    fp = sum(len(detect_cards(degrade(background()))) for _ in range(100))
    print(f"[{'OK' if ok / trials > 0.95 and wrong == 0 and fp == 0 else 'FALLO'}] detector: "
          f"{ok}/{trials} correctas, {wrong} lecturas erróneas, {fp} falsos positivos en 100 fondos")
    assert ok / trials > 0.95 and wrong == 0 and fp == 0


def test_decoder():
    cf, cl = config.CONFIRM_FRAMES, config.CLEAR_FRAMES
    pw = config.PASSWORD

    def feed(dec, seq, t0=0.0, flicker=False):
        t = t0
        for code in seq:
            for f in range(cf + 2):
                vis = [] if (flicker and f == 3) else [code]
                dec.update(vis, t)
                t += 1 / 30
            for _ in range(cl + 2):
                dec.update([], t)
                t += 1 / 30
        return t

    d = SequenceDecoder(pw, cf, cl)
    feed(d, pw, flicker=True)
    assert d.state == CONCEDIDO, d.state
    d = SequenceDecoder(pw, cf, cl)
    feed(d, [pw[1], pw[0], pw[2], pw[3]])
    assert d.state == DENEGADO and d.entered == [pw[1], pw[0], pw[2], pw[3]]
    d.update([], 100.0)
    assert d.state == "ESPERANDO" and d.entered == []           # se reinicia solo
    d = SequenceDecoder(pw, cf, cl, timeout=5)
    t = feed(d, pw[:2])
    d.update([], t + 6)
    assert d.state == DENEGADO and d.reason == "tiempo agotado"
    d = SequenceDecoder(pw, cf, cl)                              # sin retirar la tarjeta no cuenta 2 veces
    for i in range(200):
        d.update([pw[0]], i / 30)
    assert d.entered == [pw[0]]
    print("[OK] decodificador: correcta (con parpadeo), incorrecta+reset, tiempo agotado, no duplica")


def test_tracker():
    bg = background()
    orange = (0, 120, 255)
    s = config.CALIB_BOX
    frame = bg.copy()
    cv2.circle(frame, (W // 2, H // 2), 30, orange, -1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ranges = calibrate_color(hsv[H // 2 - s // 2:H // 2 + s // 2, W // 2 - s // 2:W // 2 + s // 2])
    assert ranges is not None
    tr = ColorTracker("J1", (255, 0, 0), scale=0.5, use_fingertip=False)
    tr.ranges = ranges
    errs = []
    for i in range(60):
        x, y = int(100 + i * 13), int(270 + 150 * np.sin(i / 8))
        f = bg.copy()
        cv2.circle(f, (x, y), 30, orange, -1)
        small = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        c = tr.update(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), i / 30)
        errs.append(np.hypot(c[0] - x, c[1] - y))
    tr.update(cv2.cvtColor(cv2.resize(bg, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2HSV), 2.0)
    assert tr.point is not None and tr.bbox is None             # predicción con 1 frame perdido
    print(f"[OK] tracker: error medio {np.mean(errs):.2f} px, máx {np.max(errs):.2f} px")
    assert np.max(errs) < 4


def draw_hand(img, cx, cy, ang_deg, color, finger=True):
    """Mano con guante: palma, dedo índice estirado y puño del guante en el lado opuesto."""
    a = np.deg2rad(ang_deg)
    u = np.array([np.cos(a), np.sin(a)])
    n = np.array([-u[1], u[0]])
    c = np.array([cx, cy], float)
    cv2.circle(img, (int(cx), int(cy)), 40, color, -1)
    if finger:
        base, tip = c + 30 * u, c + 110 * u
        poly = np.array([base + 9 * n, tip + 9 * n, tip - 9 * n, base - 9 * n], np.int32)
        cv2.fillPoly(img, [poly], color)
        cv2.circle(img, tuple(int(v) for v in tip), 9, color, -1)
    cuff0, cuff1 = c - 30 * u, c - 70 * u          # puño del guante (más corto que el dedo)
    poly = np.array([cuff0 + 32 * n, cuff1 + 32 * n, cuff1 - 32 * n, cuff0 - 32 * n], np.int32)
    cv2.fillPoly(img, [poly], color)
    return c + 119 * u                             # punta real del dedo


def test_fingertip():
    bg = background()
    green = (40, 230, 60)
    s = config.CALIB_BOX
    f = bg.copy()
    cv2.circle(f, (W // 2, H // 2), 45, green, -1)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    ranges = calibrate_color(hsv[H // 2 - s // 2:H // 2 + s // 2, W // 2 - s // 2:W // 2 + s // 2])
    tr = ColorTracker("J1", (255, 0, 0), scale=0.5, use_fingertip=True)
    tr.ranges = ranges
    errs = []
    for i in range(90):
        cx, cy = 250 + i * 5, 280 + 60 * np.sin(i / 10)
        ang = -90 + 70 * np.sin(i / 15)            # el dedo apunta hacia arriba y gira
        f = bg.copy()
        tip = draw_hand(f, cx, cy, ang, green)
        small = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        c = tr.update(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), i / 30)
        errs.append(np.hypot(c[0] - tip[0], c[1] - tip[1]))
    f = bg.copy()                                  # puño cerrado: sin dedo -> centroide
    draw_hand(f, 480, 270, -90, green, finger=False)
    small = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    tr.tip = None
    c = tr.update(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), 5.0)
    fist_ok = np.hypot(c[0] - 480, c[1] - 270) < 45
    print(f"[{'OK' if np.median(errs) < 12 and fist_ok else 'FALLO'}] punta del dedo: error mediano "
          f"{np.median(errs):.1f} px, p90 {np.percentile(errs, 90):.1f} px; puño cerrado -> centro: {fist_ok}")
    assert np.median(errs) < 12 and fist_ok


def test_game_geometry():
    assert segment_hits_circle((0, 0), (100, 0), (50, 10), 12)
    assert not segment_hits_circle((0, 0), (100, 0), (50, 20), 12)
    assert segment_hits_circle((0, 0), (100, 0), (105, 0), 6)
    assert not segment_hits_circle((0, 0), (100, 0), (120, 0), 6)
    print("[OK] intersección segmento-círculo")


def test_calibration():
    from calibration import calibrate
    board = np.full((900, 1200), 255, np.uint8)
    sq = 100
    for r in range(config.CHESS_ROWS + 1):
        for c in range(config.CHESS_COLS + 1):
            if (r + c) % 2 == 0:
                board[100 + r * sq:100 + (r + 1) * sq, 100 + c * sq:100 + (c + 1) * sq] = 0
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]], float)
    tmp = Path(tempfile.mkdtemp())
    for i in range(12):
        rvec = rng.uniform(-0.35, 0.35, 3)
        tvec = np.array([rng.uniform(-150, 150), rng.uniform(-100, 100), rng.uniform(1100, 1500)])
        Rm, _ = cv2.Rodrigues(rvec)
        Hm = K @ np.column_stack([Rm[:, 0], Rm[:, 1], tvec]) @ np.array([[1, 0, -600], [0, 1, -450], [0, 0, 1]])
        img = cv2.warpPerspective(board, Hm, (1280, 720), borderValue=128)
        cv2.imwrite(str(tmp / f"v{i:02d}.png"), img)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        rms, Kest, dist = calibrate(tmp, tmp / "calib.npz", square=1.0)
    print(f"[OK] calibración sintética: RMS {rms:.3f} px, fx={Kest[0, 0]:.1f} (real 800), cx={Kest[0, 2]:.1f} (real 640)")
    assert rms < 0.5 and abs(Kest[0, 0] - 800) < 25


if __name__ == "__main__":
    test_codes()
    test_detector()
    test_decoder()
    test_tracker()
    test_fingertip()
    test_game_geometry()
    test_calibration()
    print("Todas las pruebas superadas.")
