
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import time
import csv
import os
import math
import urllib.request
from collections import deque
from datetime import datetime

# all configurations
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = "face_landmarker.task"
LOG_FILE   = "drowsiness_log.csv"

EAR_THRESH        = 0.22
EAR_CONSEC_FRAMES = 20
SLEEP_FRAMES      = 50
YAWN_THRESH       = 0.55
HEAD_TILT_THRESH  = 15.0   

GRAPH_HISTORY = 180

# ─────────────────────────────────────────────────────────────
# UI DESIGN 
# ─────────────────────────────────────────────────────────────
C_BG     = (10,  12,  18)
C_PANEL  = (18,  22,  32)
C_ACCENT = (0,  200, 255)
C_GREEN  = (0,  230, 120)
C_RED    = (40,  40, 220)
C_ORANGE = (30, 140, 255)
C_GRID   = (30,  38,  55)
C_DIM    = (80,  95, 110)
C_WHITE  = (240, 245, 255)

# ─────────────────────────────────────────────────────────────
# LANDMARK INDICES
# ─────────────────────────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT   = 78
MOUTH_RIGHT  = 308

# Head tilt landmarks (structural, minimally affected by gaze)
LEFT_INNER_EYE  = 362
RIGHT_INNER_EYE = 133
CHIN_LM         = 152


# ─────────────────────────────────────────────────────────────
# GEOMETRY
# ─────────────────────────────────────────────────────────────
def lm_xy(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def eye_aspect_ratio(landmarks, indices, w, h):
    pts = [lm_xy(landmarks[i], w, h) for i in indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h1 = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h1 + 1e-6)


def mouth_ratio(landmarks, w, h):
    top    = lm_xy(landmarks[MOUTH_TOP],    w, h)
    bottom = lm_xy(landmarks[MOUTH_BOTTOM], w, h)
    left   = lm_xy(landmarks[MOUTH_LEFT],   w, h)
    right  = lm_xy(landmarks[MOUTH_RIGHT],  w, h)
    return np.linalg.norm(bottom - top) / (np.linalg.norm(right - left) + 1e-6)


def head_roll_angle(landmarks, w, h):
    
    left_in  = lm_xy(landmarks[LEFT_INNER_EYE],  w, h)
    right_in = lm_xy(landmarks[RIGHT_INNER_EYE], w, h)
    mid_eye  = (left_in + right_in) / 2.0
    chin     = lm_xy(landmarks[CHIN_LM], w, h)

    dx = chin[0] - mid_eye[0]
    dy = chin[1] - mid_eye[1]   # positive = downward in image coords


    return math.degrees(math.atan2(dx, dy))


def face_bbox(landmarks, w, h):
    xs  = [lm.x * w for lm in landmarks]
    ys  = [lm.y * h for lm in landmarks]
    pad = 20
    return (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
            min(w, int(max(xs)) + pad), min(h, int(max(ys)) + pad))


def filled_rect(img, x1, y1, x2, y2, color, alpha=1.0):
    if alpha >= 1.0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    else:
        ov = img.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def put_text(img, text, x, y, scale=0.5, color=C_WHITE, thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, color, thickness, cv2.LINE_AA)


def put_text_c(img, text, cx, y, scale=0.5, color=C_WHITE, thickness=1):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    cv2.putText(img, text, (cx - tw // 2, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, color, thickness, cv2.LINE_AA)


def state_color(state):
    return {"ACTIVE": C_GREEN, "DROWSY": C_ORANGE, "SLEEP": C_RED}.get(state, C_DIM)


def pulsing_ring(img, cx, cy, r, color, frame_idx):
    alpha = 0.3 + 0.3 * math.sin(frame_idx * 0.18)
    ov = img.copy()
    cv2.circle(ov, (cx, cy), r, color, 2)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)



def draw_tilt_gauge(img, cx, cy, tilt_deg):
    """
    Semicircle gauge spanning -HEAD_TILT_THRESH .. 0 .. +HEAD_TILT_THRESH.
    Left end = tilted left, centre = straight, right end = tilted right.
    Needle points UP when straight ahead (tilt=0).
    """
    R = 38

    # colour gradient arc: green at centre, red at edges
    for ang in range(0, 181, 2):
        deviation = abs(ang - 90)
        t = min(1.0, deviation / 90.0)
        col = (
            int(C_GREEN[0] * (1 - t) + C_RED[0] * t),
            int(C_GREEN[1] * (1 - t) + C_RED[1] * t),
            int(C_GREEN[2] * (1 - t) + C_RED[2] * t),
        )
        # arc drawn above cx,cy: angle 0=right, 90=up, 180=left
        rad = math.radians(ang)
        ox = cx + int(R * math.cos(math.pi - rad))
        oy = cy - int(R * math.sin(rad))
        cv2.circle(img, (ox, oy), 2, col, -1)

    # threshold tick marks
    for side in [90 - HEAD_TILT_THRESH, 90 + HEAD_TILT_THRESH]:
        rad = math.radians(side)
        mx = cx + int(R * math.cos(math.pi - rad))
        my = cy - int(R * math.sin(rad))
        cv2.circle(img, (mx, my), 3, C_RED, -1)

    # needle:  tilt=0 -> arc_angle=90 (straight up)
    #          tilt>0 (right) -> arc_angle < 90
    #          tilt<0 (left)  -> arc_angle > 90
    clamped   = max(-HEAD_TILT_THRESH * 1.5, min(HEAD_TILT_THRESH * 1.5, tilt_deg))
    arc_angle = 90.0 - clamped
    arc_angle = max(0.0, min(180.0, arc_angle))
    rad_n = math.radians(arc_angle)
    nx = cx + int(R * math.cos(math.pi - rad_n))
    ny = cy - int(R * math.sin(rad_n))

    n_col = C_RED if abs(tilt_deg) > HEAD_TILT_THRESH else C_ACCENT
    cv2.line(img, (cx, cy), (nx, ny), n_col, 2)
    cv2.circle(img, (cx, cy), 4, C_WHITE, -1)

    sign  = "+" if tilt_deg >= 0 else ""
    label = f"{sign}{tilt_deg:.1f}d"
    put_text_c(img, label, cx, cy + 16, 0.34, n_col)


# ─────────────────────────────────────────────────────────────
# ECG GRAPH
# ─────────────────────────────────────────────────────────────
def draw_ecg_graph(img, ear_history, x, y, w, h):
    filled_rect(img, x, y, x + w, y + h, C_PANEL)
    cv2.rectangle(img, (x, y), (x + w, y + h), C_GRID, 1)

    for i in range(1, 4):
        gy = y + i * h // 4
        cv2.line(img, (x + 1, gy), (x + w - 1, gy), C_GRID, 1)
    for i in range(1, 7):
        gx = x + i * w // 7
        cv2.line(img, (gx, y + 1), (gx, y + h - 1), C_GRID, 1)

    ear_min, ear_max = 0.0, 0.45
    ty = int(y + h - (EAR_THRESH - ear_min) / (ear_max - ear_min) * h)
    cv2.line(img, (x, ty), (x + w, ty), C_RED, 1)
    put_text(img, "THRESH", x + 4, ty - 3, 0.30, C_RED)

    if len(ear_history) > 1:
        pts = []
        for i, val in enumerate(ear_history):
            px = x + int(i * w / GRAPH_HISTORY)
            norm = (val - ear_min) / (ear_max - ear_min)
            py = max(y + 1, min(y + h - 1, int(y + h - norm * h)))
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], C_ACCENT, 1)

    put_text(img, "EAR MONITOR", x + 6, y + 14, 0.38, C_ACCENT)
    cur = f"{ear_history[-1]:.3f}" if ear_history else "---"
    put_text(img, cur, x + w - 62, y + 14, 0.38, C_WHITE)


# ─────────────────────────────────────────────────────────────
# ALERTS & RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────
def build_alerts(state, ear, yawn, tilt, sleep_ctr):
    alerts = []
    if state == "SLEEP":
        alerts.append(("CRIT", "EYES CLOSED!"))
        alerts.append(("CRIT", f"Ctr: {sleep_ctr}"))
    elif state == "DROWSY":
        alerts.append(("WARN", "DROWSY"))
    else:
        alerts.append(("INFO", "ACTIVE"))

    if yawn > YAWN_THRESH:
        alerts.append(("WARN", "YAWNING"))
    if abs(tilt) > HEAD_TILT_THRESH:
        side = "RIGHT" if tilt > 0 else "LEFT"
        alerts.append(("WARN", f"TILT {side}"))
    if ear < EAR_THRESH:
        alerts.append(("WARN", f"EAR {ear:.3f}"))
    return alerts


def recommendation(state):
    return {
        "ACTIVE": "All clear.",
        "DROWSY": "Take a break soon.",
        "SLEEP":  "STOP! Rest now.",
    }.get(state, "")


# ─────────────────────────────────────────────────────────────
# CANVAS LAYOUT
# ─────────────────────────────────────────────────────────────
CANVAS_W  = 1200
CANVAS_H  = 700
CAM_W     = 640
CAM_H     = 470
CAM_X     = 280
CAM_Y     = 28
PANEL_L_W = 276
PANEL_R_X = 924
PANEL_R_W = 276
GRAPH_Y   = 510
GRAPH_H   = 176


def build_canvas(frame, state, ear, yawn, tilt,
                 sleep_ctr, frame_idx, ear_history,
                 fps, face_detected, bbox):

    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = C_BG
    canvas[::4, :] = tuple(max(0, c - 6) for c in C_BG)   # scanlines

    # top bar
    filled_rect(canvas, 0, 0, CANVAS_W, 24, C_PANEL)
    put_text_c(canvas, "DRIVER MONITORING SYSTEM  v2.1",
               CANVAS_W // 2, 17, 0.42, C_ACCENT)
    put_text(canvas, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
             CANVAS_W - 205, 17, 0.35, C_DIM)
    put_text(canvas, f"FPS {fps:4.1f}", 8, 17, 0.35, C_DIM)

    # camera
    sc  = state_color(state)
    cam = cv2.resize(frame, (CAM_W, CAM_H))
    for t in (6, 3, 1):
        cv2.rectangle(canvas,
                      (CAM_X - t, CAM_Y - t),
                      (CAM_X + CAM_W + t, CAM_Y + CAM_H + t),
                      sc, t)
    canvas[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = cam

    if face_detected and bbox:
        x1, y1, x2, y2 = bbox
        sx = CAM_W / frame.shape[1];  sy = CAM_H / frame.shape[0]
        bx1 = CAM_X + int(x1 * sx);  by1 = CAM_Y + int(y1 * sy)
        bx2 = CAM_X + int(x2 * sx);  by2 = CAM_Y + int(y2 * sy)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), sc, 1)
        cl = 14
        for px, py, ddx, ddy in [
            (bx1, by1,  1,  1), (bx2, by1, -1,  1),
            (bx1, by2,  1, -1), (bx2, by2, -1, -1)
        ]:
            cv2.line(canvas, (px, py), (px + ddx * cl, py), sc, 2)
            cv2.line(canvas, (px, py), (px, py + ddy * cl), sc, 2)

    if not face_detected:
        put_text_c(canvas, "NO FACE DETECTED",
                   CAM_X + CAM_W // 2, CAM_Y + CAM_H // 2, 0.7, C_RED, 2)

    # ── LEFT PANEL ───────────────────────────────────────────
    lx, lw = 0, PANEL_L_W
    filled_rect(canvas, lx, 24, lx + lw, GRAPH_Y, C_PANEL)
    cv2.line(canvas, (lx + lw, 24), (lx + lw, GRAPH_Y), C_GRID, 1)

    put_text_c(canvas, "DRIVER STATUS", lx + lw // 2, 44, 0.42, C_ACCENT)
    cv2.line(canvas, (lx + 8, 50), (lx + lw - 8, 50), C_GRID, 1)

    s_col   = state_color(state)
    s_scale = {"ACTIVE": 1.0, "DROWSY": 0.88, "SLEEP": 1.1}.get(state, 1.0)
    (sw, _), _ = cv2.getTextSize(state, cv2.FONT_HERSHEY_DUPLEX, s_scale, 2)
    cv2.putText(canvas, state, (lx + lw // 2 - sw // 2, 105),
                cv2.FONT_HERSHEY_DUPLEX, s_scale, s_col, 2, cv2.LINE_AA)

    if state in ("DROWSY", "SLEEP"):
        pulsing_ring(canvas, lx + lw // 2, 80, 65, s_col, frame_idx)

    metrics = [
        ("EAR",       f"{ear:.3f}",        ear < EAR_THRESH),
        ("YAWN",      f"{yawn:.3f}",        yawn > YAWN_THRESH),
        ("TILT",      f"{tilt:+.1f}d",      abs(tilt) > HEAD_TILT_THRESH),
        ("SLEEP CTR", str(sleep_ctr),       sleep_ctr > 10),
    ]
    my = 140
    for label, val, alert in metrics:
        lc = C_RED if alert else C_DIM
        vc = C_RED if alert else C_WHITE
        put_text(canvas, label, lx + 8,       my, 0.36, lc)
        put_text(canvas, val,   lx + lw - 72, my, 0.40, vc)
        cv2.line(canvas, (lx + 8, my + 7), (lx + lw - 8, my + 7), C_GRID, 1)
        my += 30

    # eye indicators
    ey  = my + 18
    put_text_c(canvas, "EYE STATUS", lx + lw // 2, ey, 0.34, C_DIM)
    ey += 22
    ec = C_RED if ear < EAR_THRESH else C_GREEN
    for ex in (lx + 65, lx + lw - 65):
        cv2.circle(canvas, (ex, ey + 10), 10, ec, -1 if ear >= EAR_THRESH else 1)

    # yawn bar
    by = ey + 42
    put_text(canvas, "YAWN", lx + 8, by, 0.33, C_DIM)
    bw = lw - 20
    cv2.rectangle(canvas, (lx + 8, by + 5), (lx + 8 + bw, by + 15), C_GRID, -1)
    fw = int(min(1.0, yawn / 0.8) * bw)
    if fw > 0:
        yc = C_RED if yawn > YAWN_THRESH else C_ACCENT
        cv2.rectangle(canvas, (lx + 8, by + 5), (lx + 8 + fw, by + 15), yc, -1)

    # tilt gauge
    gy = by + 60
    put_text_c(canvas, "HEAD TILT", lx + lw // 2, gy - 14, 0.34, C_DIM)
    draw_tilt_gauge(canvas, lx + lw // 2, gy + 14, tilt)

    # ── RIGHT PANEL ──────────────────────────────────────────
    rx = PANEL_R_X
    filled_rect(canvas, rx, 24, rx + PANEL_R_W, GRAPH_Y, C_PANEL)
    cv2.line(canvas, (rx, 24), (rx, GRAPH_Y), C_GRID, 1)

    put_text_c(canvas, "ALERT SYSTEM", rx + PANEL_R_W // 2, 44, 0.42, C_ACCENT)
    cv2.line(canvas, (rx + 8, 50), (rx + PANEL_R_W - 8, 50), C_GRID, 1)

    alerts = build_alerts(state, ear, yawn, tilt, sleep_ctr)
    ay = 76
    SEV_COL = {"CRIT": C_RED, "WARN": C_ORANGE, "INFO": C_ACCENT}
    for sev, msg in alerts:
        sc2 = SEV_COL.get(sev, C_DIM)
        filled_rect(canvas, rx + 8, ay - 12, rx + 52, ay + 4, sc2)
        put_text(canvas, sev, rx + 10, ay, 0.30, C_BG, 1)
        put_text(canvas, msg, rx + 58,  ay, 0.38, sc2)
        ay += 38
        if ay > GRAPH_Y - 90:
            break

    rec = recommendation(state)
    filled_rect(canvas, rx + 6, GRAPH_Y - 78, rx + PANEL_R_W - 6, GRAPH_Y - 6, C_GRID)
    put_text_c(canvas, "RECOMMENDATION", rx + PANEL_R_W // 2, GRAPH_Y - 62, 0.34, C_DIM)
    words, line, lines = rec.split(), [], []
    for word in words:
        line.append(word)
        if len(" ".join(line)) > 18:
            lines.append(" ".join(line[:-1]))
            line = [word]
    lines.append(" ".join(line))
    for i, ln in enumerate(lines[:3]):
        put_text_c(canvas, ln, rx + PANEL_R_W // 2,
                   GRAPH_Y - 44 + i * 16, 0.37, C_WHITE)

    # bottom graph
    draw_ecg_graph(canvas, ear_history, 0, GRAPH_Y, CANVAS_W, GRAPH_H)

    cv2.line(canvas, (0, CANVAS_H - 16), (CANVAS_W, CANVAS_H - 16), C_GRID, 1)
    put_text(canvas,
             "MEDIAPIPE FACE LANDMARKER  |  EAR FATIGUE ENGINE  |  REAL-TIME",
             8, CANVAS_H - 4, 0.30, C_DIM)

    return canvas


# ─────────────────────────────────────────────────────────────
# CSV LOGGER
# ─────────────────────────────────────────────────────────────
class DrowsinessLogger:
    def __init__(self, path):
        self.path      = path
        self._last_log = 0.0
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "status", "ear", "yawn_ratio",
                     "head_tilt_deg", "sleep_counter"])

    def log(self, state, ear, yawn, tilt, sleep_ctr):
        if state not in ("DROWSY", "SLEEP"):
            return
        now = time.time()
        if now - self._last_log < 2.0:
            return
        self._last_log = now
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([ts, state, f"{ear:.4f}", f"{yawn:.4f}",
                        f"{tilt:.2f}", sleep_ctr])
            f.flush()


# ─────────────────────────────────────────────────────────────
# STATE MACHINE
# ─────────────────────────────────────────────────────────────
class DriverStateMachine:
    def __init__(self):
        self.closed_frames = 0
        self.sleep_counter = 0
        self.state         = "ACTIVE"
        self._ear_buf      = deque(maxlen=5)

    def update(self, ear, face_detected):
        if not face_detected:
            return self.state, self.sleep_counter

        self._ear_buf.append(ear)
        smooth = sum(self._ear_buf) / len(self._ear_buf)

        if smooth < EAR_THRESH:
            self.closed_frames += 1
        else:
            self.closed_frames = max(0, self.closed_frames - 2)

        if self.closed_frames >= SLEEP_FRAMES:
            self.state = "SLEEP"
            self.sleep_counter += 1
        elif self.closed_frames >= EAR_CONSEC_FRAMES:
            self.state = "DROWSY"
            self.sleep_counter = 0
        else:
            self.state = "ACTIVE"
            self.sleep_counter = 0

        return self.state, self.sleep_counter


# ─────────────────────────────────────────────────────────────
# MODEL DOWNLOAD
# ─────────────────────────────────────────────────────────────
def download_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading Face Landmarker model (~30 MB) ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Download complete.")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    download_model()

    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        landmarker.close()
        return

    sm          = DriverStateMachine()
    logger      = DrowsinessLogger(LOG_FILE)
    ear_history = deque([0.25] * GRAPH_HISTORY, maxlen=GRAPH_HISTORY)
    fps_buf     = deque(maxlen=30)
    tilt_buf    = deque(maxlen=8)   # 8-frame rolling average for tilt
    prev_t      = time.time()
    frame_idx   = 0

    ear   = 0.30
    yawn  = 0.0
    tilt  = 0.0
    bbox  = None

    print("[INFO] Running. Press Q or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        h, w = frame.shape[:2]

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        face_detected = bool(result.face_landmarks)

        if face_detected:
            lms  = result.face_landmarks[0]
            ear  = (eye_aspect_ratio(lms, LEFT_EYE,  w, h) +
                    eye_aspect_ratio(lms, RIGHT_EYE, w, h)) / 2.0
            yawn = mouth_ratio(lms, w, h)

            tilt_buf.append(head_roll_angle(lms, w, h))
            tilt = sum(tilt_buf) / len(tilt_buf)

            bbox = face_bbox(lms, w, h)
        else:
            ear = 0.30   # hold last yawn/tilt values

        ear_history.append(ear)
        state, sleep_ctr = sm.update(ear, face_detected)
        logger.log(state, ear, yawn, tilt, sleep_ctr)

        now = time.time()
        fps_buf.append(1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        fps    = sum(fps_buf) / len(fps_buf)

        canvas = build_canvas(
            frame, state, ear, yawn, tilt,
            sleep_ctr, frame_idx, ear_history,
            fps, face_detected, bbox
        )

        cv2.imshow("Driver Monitoring System", canvas)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print(f"[INFO] Session ended. Log: {LOG_FILE}")


if __name__ == "__main__":
    main()