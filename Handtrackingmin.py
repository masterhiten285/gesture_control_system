import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from collections import deque
import socket
import struct
import pickle

# ==============================
# CONFIGURATION
# ==============================
HOST = '127.0.0.1'
PORT = 5000

CANVAS_SIZE          = 224
BUFFER_MAXLEN        = 10
BUFFER_MIN           = 6
CONFIDENCE_MIN       = 0.60

# Cursor
CURSOR_SENSITIVITY   = 1
CURSOR_DEADZONE      = 1
CURSOR_WARMUP_FRAMES = 3

# Scroll
SCROLL_THRESHOLD     = 5
SCROLL_SPEED         = 0.8

# Hand loss

HAND_TIMEOUT         = 0.4

# PiP camera window (bottom-right corner)
PIP_W    = 320          # width of camera preview box
PIP_H    = 240          # height of camera preview box
PIP_PAD  = 20           # padding from screen edge

class_names = ['fist', 'ok', 'one', 'palm', 'three', 'two']

# ==============================
# PYAUTOGUI SETUP
# ==============================
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0
screen_w, screen_h = pyautogui.size()

# ==============================
# SOCKET SETUP
# ==============================
client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((HOST, PORT))
client.settimeout(2.0)

# ==============================
# MEDIAPIPE SETUP
# ==============================
cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# ==============================
# KALMAN FILTER SETUP
# Smooths cursor movement by predicting position
# and rejecting noisy outlier readings
# ==============================
class KalmanCursor:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)

        # State: [x, y, vx, vy]
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)

        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)

        # Process noise — higher = trusts measurements more (more responsive)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        # Measurement noise — higher = smoother but more lag
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

        self.initialized = False

    def update(self, x, y):
        measurement = np.array([[np.float32(x)], [np.float32(y)]])

        if not self.initialized:
            # Seed the filter with first real measurement
            self.kf.statePre = np.array([[x], [y], [0], [0]], np.float32)
            self.kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
            self.initialized = True

        self.kf.correct(measurement)
        predicted = self.kf.predict()
        # predicted shape is (4, 1) — must use [0][0] and [1][0]
        return float(predicted[0][0]), float(predicted[1][0])

    def reset(self):
        self.initialized = False

kalman = KalmanCursor()

# ==============================
# STATE VARIABLES
# ==============================
prev_x, prev_y    = None, None
re_entry_frames   = 0

# Smoothed cursor position (screen coords)
smooth_x, smooth_y = None, None

hand_present      = False
lost_time         = 0.0

buffer            = deque(maxlen=BUFFER_MAXLEN)
prev_gesture      = None
action_done       = False

prev_scroll_y     = None

# ==============================
# HELPER: receive exact N bytes
# ==============================
def recv_exact(sock, n):
    data = b''
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            raise ConnectionError("Socket closed by server")
        data += packet
    return data

# ==============================
# HELPER: exponential acceleration
# ==============================
def get_accel(dx, dy):
    speed = (abs(dx) + abs(dy)) / 2.0
    if speed < 5:
        return 1.0
    elif speed < 15:
        return 2.0
    else:
        return 3.5

# ==============================
# WINDOW — normal window (not fullscreen)
# We overlay a PiP on the actual desktop
# ==============================
WINDOW_NAME = "Gesture Mouse AI"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, PIP_W, PIP_H)

# Position window at bottom-right corner
win_x = screen_w - PIP_W - PIP_PAD
win_y = screen_h - PIP_H - PIP_PAD - 40   # 40px offset for taskbar
cv2.moveWindow(WINDOW_NAME, win_x, win_y)

# ==============================
# MAIN LOOP
# ==============================
while True:

    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        hand_present = True
        lost_time    = time.time()

        for handLms in results.multi_hand_landmarks:

            # --------------------------------------------------
            # Step 1: Extract landmarks
            # --------------------------------------------------
            lmList = []
            for lm in handLms.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((cx, cy))

            # --------------------------------------------------
            # Step 2: Bounding box normalization → canvas
            # --------------------------------------------------
            x_list = [p[0] for p in lmList]
            y_list = [p[1] for p in lmList]

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            box_w = xmax - xmin
            box_h = ymax - ymin

            if box_w == 0 or box_h == 0:
                continue

            scale = 180 / max(box_w, box_h)

            canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)

            for connection in mpHands.HAND_CONNECTIONS:
                p1 = lmList[connection[0]]
                p2 = lmList[connection[1]]

                x1_c = int((p1[0] - xmin) * scale + 20)
                y1_c = int((p1[1] - ymin) * scale + 20)
                x2_c = int((p2[0] - xmin) * scale + 20)
                y2_c = int((p2[1] - ymin) * scale + 20)

                cv2.line(canvas, (x1_c, y1_c), (x2_c, y2_c), (255, 255, 255), 2)

            for p in lmList:
                xp = int((p[0] - xmin) * scale + 20)
                yp = int((p[1] - ymin) * scale + 20)
                cv2.circle(canvas, (xp, yp), 3, (255, 255, 255), -1)

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            # --------------------------------------------------
            # Step 3: Send to model server
            # --------------------------------------------------
            input_img = (canvas / 255.0).astype('float32')
            input_img = np.expand_dims(input_img, axis=0)

            try:
                data = pickle.dumps(input_img)
                client.sendall(struct.pack(">I", len(data)) + data)

                packed_size = recv_exact(client, 4)
                size        = struct.unpack(">I", packed_size)[0]
                result_data = recv_exact(client, size)

                class_id, confidence = pickle.loads(result_data)

            except Exception as e:
                print(f"[Socket Error] {e}")
                break

            if confidence < CONFIDENCE_MIN:
                continue

            # --------------------------------------------------
            # Step 4: Gesture smoothing
            # --------------------------------------------------
            buffer.append(class_id)

            if len(buffer) < BUFFER_MIN:
                continue

            gesture = class_names[max(set(buffer), key=buffer.count)]

            if gesture != prev_gesture:
                action_done = False

            # ==================================================
            # GESTURE ACTIONS
            # ==================================================

            # ---- ONE FINGER → Move cursor ----
            if gesture == "one":

                # Wrist (landmark 0) — most stable point on hand
                x1, y1 = lmList[0]

                # Anchor on first frame after re-entry
                if prev_x is None or prev_y is None:
                    prev_x, prev_y  = x1, y1
                    re_entry_frames = 0
                    kalman.reset()
                    continue

                # Skip warmup frames to avoid jump
                re_entry_frames += 1
                if re_entry_frames <= CURSOR_WARMUP_FRAMES:
                    prev_x, prev_y = x1, y1
                    continue

                dx = x1 - prev_x
                dy = y1 - prev_y

                # Deadzone
                if abs(dx) < CURSOR_DEADZONE and abs(dy) < CURSOR_DEADZONE:
                    continue

                # Acceleration
                accel  = get_accel(dx, dy)
                move_x = dx * CURSOR_SENSITIVITY * accel
                move_y = dy * CURSOR_SENSITIVITY * accel

                curr_x, curr_y = pyautogui.position()

                raw_x = max(0, min(screen_w - 1, curr_x + move_x))
                raw_y = max(0, min(screen_h - 1, curr_y + move_y))

                # ---- KALMAN FILTER ----
                # Feed raw target into Kalman, get smoothed position
                # This removes tremor and socket latency spikes
                kx, ky = kalman.update(raw_x, raw_y)

                kx = max(0, min(screen_w - 1, kx))
                ky = max(0, min(screen_h - 1, ky))

                pyautogui.moveTo(kx, ky)

                prev_x, prev_y = x1, y1

            # ---- TWO FINGERS → Left click ----
            elif gesture == "two" and not action_done:
                pyautogui.click()
                action_done = True

            # ---- THREE FINGERS → Double click ----
            elif gesture == "three" and not action_done:
                pyautogui.doubleClick()
                action_done = True

            # ---- OK → Right click ----
            elif gesture == "ok" and not action_done:
                pyautogui.rightClick()
                action_done = True

            # ---- PALM → Scroll ----
            elif gesture == "palm":
                y_current = lmList[8][1]

                if prev_gesture != "palm" or prev_scroll_y is None:
                    prev_scroll_y = y_current

                dy = y_current - prev_scroll_y

                if abs(dy) > SCROLL_THRESHOLD:
                    pyautogui.scroll(-int(dy * SCROLL_SPEED))

                prev_scroll_y = y_current

            # ---- FIST → Idle ----

            prev_gesture = gesture

            # --------------------------------------------------
            # HUD overlay on PiP preview
            # --------------------------------------------------
            cv2.putText(img, f"{gesture} {confidence:.2f}",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)

    else:
        # --------------------------------------------------
        # Hand lost
        # --------------------------------------------------
        if hand_present and (time.time() - lost_time > HAND_TIMEOUT):
            prev_x, prev_y  = None, None
            re_entry_frames = 0
            buffer.clear()
            prev_gesture    = None
            action_done     = False
            prev_scroll_y   = None
            hand_present    = False
            kalman.reset()

        cv2.putText(img, "No hand",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)

    # ==============================
    # RESIZE + DISPLAY AS PiP
    # Shrink full camera frame to PIP_W x PIP_H
    # ==============================
    pip_frame = cv2.resize(img, (PIP_W, PIP_H))

    # Thin border around PiP so it's visible on any background
    cv2.rectangle(pip_frame, (0, 0), (PIP_W - 1, PIP_H - 1), (255, 255, 255), 1)

    cv2.imshow(WINDOW_NAME, pip_frame)

    if cv2.waitKey(1) == 27:   # ESC to quit
        break

# ==============================
# CLEANUP
# ==============================
cap.release()
client.close()
cv2.destroyAllWindows()