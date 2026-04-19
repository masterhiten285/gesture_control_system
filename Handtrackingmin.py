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

CANVAS_SIZE        = 224
CONFIDENCE_MIN     = 0.60

# ---- HOLD SYSTEM (core new logic) ----
# Gesture must be detected consecutively for this many frames to ACTIVATE
# At ~30fps, 24 frames = ~0.8 seconds
HOLD_FRAMES_REQUIRED = 24

# ---- CURSOR ----
CURSOR_SENSITIVITY = 2.5
CURSOR_DEADZONE    = 2
CURSOR_WARMUP      = 3     # frames to skip after cursor activates

# ---- SCROLL ----
SCROLL_THRESHOLD   = 5
SCROLL_SPEED       = 0.8

# ---- HAND LOSS ----
HAND_TIMEOUT       = 0.4

# ---- PiP WINDOW ----
PIP_W   = 320
PIP_H   = 240
PIP_PAD = 20

class_names = ['fist', 'ok', 'one', 'palm', 'three', 'two']

# ==============================
# PYAUTOGUI
# ==============================
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0
screen_w, screen_h = pyautogui.size()

# ==============================
# SOCKET
# ==============================
client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((HOST, PORT))
client.settimeout(2.0)

# ==============================
# MEDIAPIPE
# ==============================
cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands   = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# ==============================
# KALMAN FILTER
# ==============================
class KalmanCursor:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([
            [1,0,0,0],[0,1,0,0]
        ], np.float32)
        self.kf.transitionMatrix = np.array([
            [1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]
        ], np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.initialized = False

    def update(self, x, y):
        m = np.array([[np.float32(x)],[np.float32(y)]])
        if not self.initialized:
            self.kf.statePre  = np.array([[x],[y],[0],[0]], np.float32)
            self.kf.statePost = np.array([[x],[y],[0],[0]], np.float32)
            self.initialized  = True
        self.kf.correct(m)
        p = self.kf.predict()
        return float(p[0][0]), float(p[1][0])

    def reset(self):
        self.initialized = False

kalman = KalmanCursor()

# ==============================
# HOLD GESTURE SYSTEM
# ==============================
# This is the core of v6.
#
# How it works:
#   - Every frame the model outputs a raw gesture label
#   - We count how many CONSECUTIVE frames that same label appears
#   - Only when count >= HOLD_FRAMES_REQUIRED does it ACTIVATE
#   - The moment the label changes even by 1 frame:
#       → active_gesture is cleared instantly
#       → cursor freezes instantly
#       → counter resets to 0
#       → user must hold new gesture again from scratch
#
# This means:
#   - Transition frames (hand mid-change) break the streak → nothing happens
#   - Accidental single-frame misdetections → ignored completely
#   - Deliberate held gesture → activates reliably after 0.8s

class HoldGestureSystem:
    def __init__(self):
        self.candidate        = None   # gesture being accumulated
        self.consecutive      = 0      # how many frames in a row
        self.active_gesture   = None   # currently ACTIVATED gesture
        self.action_done      = False  # for one-shot actions (click etc)

    def update(self, raw_gesture):
        """
        Feed one frame's raw gesture label.
        Returns the currently active gesture or None.
        """

        if raw_gesture == self.candidate:
            # Same gesture as last frame — increment streak
            self.consecutive += 1
        else:
            # Gesture changed — INSTANT freeze
            # Reset everything, start accumulating new gesture
            self.candidate      = raw_gesture
            self.consecutive    = 1
            self.active_gesture = None   # cursor freezes here
            self.action_done    = False

        # Check if streak is long enough to activate
        if self.consecutive >= HOLD_FRAMES_REQUIRED:
            if raw_gesture != self.active_gesture:
                # Newly activated — reset action flag
                self.active_gesture = raw_gesture
                self.action_done    = False

        return self.active_gesture

    def reset(self):
        self.candidate      = None
        self.consecutive    = 0
        self.active_gesture = None
        self.action_done    = False

hold_sys = HoldGestureSystem()

# ==============================
# STATE VARIABLES
# ==============================
prev_x, prev_y  = None, None
warmup_frames   = 0

hand_present    = False
lost_time       = 0.0

prev_scroll_y   = None

# Raw model buffer — lightweight, just for noise rejection
# NOT for gesture activation (that's hold_sys's job)
raw_buffer      = deque(maxlen=5)

# ==============================
# HELPER: recv exact N bytes
# ==============================
def recv_exact(sock, n):
    data = b''
    while len(data) < n:
        pkt = sock.recv(n - len(data))
        if not pkt:
            raise ConnectionError("Socket closed")
        data += pkt
    return data

# ==============================
# HELPER: draw hold progress bar
# Shows user how long they've held current gesture
# ==============================
def draw_hold_bar(frame, gesture, count, active):
    progress = min(count / HOLD_FRAMES_REQUIRED, 1.0)
    bar_x, bar_y, bar_w, bar_h = 8, PIP_H - 28, PIP_W - 16, 10

    # Background
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)

    # Fill — green when active, yellow while accumulating
    color = (0, 255, 80) if active else (0, 200, 255)
    fill  = int(bar_w * progress)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + fill, bar_y + bar_h), color, -1)

    # Label
    label = f"{gesture or '---'}  {'ACTIVE' if active else f'{int(progress*100)}%'}"
    cv2.putText(frame, label,
                (bar_x, bar_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255), 1)

    return frame

# ==============================
# WINDOW — PiP bottom-right
# ==============================
WINDOW_NAME = "Gesture Mouse AI"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, PIP_W, PIP_H)
win_x = screen_w - PIP_W - PIP_PAD
win_y = screen_h - PIP_H - PIP_PAD - 40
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
            # Extract landmarks
            # --------------------------------------------------
            lmList = []
            for lm in handLms.landmark:
                lmList.append((int(lm.x * w), int(lm.y * h)))

            # --------------------------------------------------
            # Bounding box normalization → canvas
            # --------------------------------------------------
            xs = [p[0] for p in lmList]
            ys = [p[1] for p in lmList]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            box_w = xmax - xmin
            box_h = ymax - ymin

            if box_w == 0 or box_h == 0:
                continue

            scale  = 180 / max(box_w, box_h)
            canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)

            for conn in mpHands.HAND_CONNECTIONS:
                p1 = lmList[conn[0]]
                p2 = lmList[conn[1]]
                x1c = int((p1[0]-xmin)*scale+20)
                y1c = int((p1[1]-ymin)*scale+20)
                x2c = int((p2[0]-xmin)*scale+20)
                y2c = int((p2[1]-ymin)*scale+20)
                cv2.line(canvas,(x1c,y1c),(x2c,y2c),(255,255,255),2)

            for p in lmList:
                xp = int((p[0]-xmin)*scale+20)
                yp = int((p[1]-ymin)*scale+20)
                cv2.circle(canvas,(xp,yp),3,(255,255,255),-1)

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            # --------------------------------------------------
            # Send to model server
            # --------------------------------------------------
            input_img = (canvas/255.0).astype('float32')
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
            # Minimal raw buffer — just smooths single-frame spikes
            # Does NOT control activation (hold_sys does that)
            # --------------------------------------------------
            raw_buffer.append(class_id)
            raw_gesture = class_names[max(set(raw_buffer),
                                         key=raw_buffer.count)]

            # --------------------------------------------------
            # HOLD SYSTEM — the core of v6
            # Feed raw gesture every frame
            # Returns activated gesture or None
            # --------------------------------------------------
            gesture = hold_sys.update(raw_gesture)

            # ==================================================
            # GESTURE ACTIONS
            # Only runs if gesture is not None (i.e. activated)
            # ==================================================

            # ---- ONE → Cursor movement ----
            if gesture == "one":

                x1, y1 = lmList[0]   # wrist — stable anchor

                if prev_x is None or prev_y is None:
                    prev_x, prev_y = x1, y1
                    warmup_frames  = 0
                    kalman.reset()
                    continue

                # Warmup frames after activation — anchor but don't move
                warmup_frames += 1
                if warmup_frames <= CURSOR_WARMUP:
                    prev_x, prev_y = x1, y1
                    continue

                dx = x1 - prev_x
                dy = y1 - prev_y

                if abs(dx) < CURSOR_DEADZONE and abs(dy) < CURSOR_DEADZONE:
                    prev_x, prev_y = x1, y1
                    continue

                # Speed-based acceleration
                speed = (abs(dx) + abs(dy)) / 2.0
                if speed < 5:
                    accel = 1.0
                elif speed < 15:
                    accel = 2.0
                else:
                    accel = 3.5

                move_x = dx * CURSOR_SENSITIVITY * accel
                move_y = dy * CURSOR_SENSITIVITY * accel

                curr_x, curr_y = pyautogui.position()
                raw_x = max(0, min(screen_w-1, curr_x + move_x))
                raw_y = max(0, min(screen_h-1, curr_y + move_y))

                kx, ky = kalman.update(raw_x, raw_y)
                kx = max(0, min(screen_w-1, kx))
                ky = max(0, min(screen_h-1, ky))

                pyautogui.moveTo(kx, ky)
                prev_x, prev_y = x1, y1

            else:
                # Any gesture other than "one" — cursor freezes
                # Reset position anchor so no jump when "one" resumes
                prev_x, prev_y = None, None
                warmup_frames  = 0
                kalman.reset()

            # ---- TWO → Left click ----
            if gesture == "two" and not hold_sys.action_done:
                pyautogui.click()
                hold_sys.action_done = True

            # ---- THREE → Double click ----
            elif gesture == "three" and not hold_sys.action_done:
                pyautogui.doubleClick()
                hold_sys.action_done = True

            # ---- OK → Right click ----
            elif gesture == "ok" and not hold_sys.action_done:
                pyautogui.rightClick()
                hold_sys.action_done = True

            # ---- PALM → Scroll ----
            elif gesture == "palm":
                y_current = lmList[8][1]
                if prev_scroll_y is None:
                    prev_scroll_y = y_current
                dy = y_current - prev_scroll_y
                if abs(dy) > SCROLL_THRESHOLD:
                    pyautogui.scroll(-int(dy * SCROLL_SPEED))
                prev_scroll_y = y_current

            # ---- FIST / None → Everything frozen ----

            # HUD — show raw detection + hold progress
            cv2.putText(img,
                        f"raw:{raw_gesture}  conf:{confidence:.2f}",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (180, 180, 180), 1)

    else:
        # Hand lost
        if hand_present and (time.time() - lost_time > HAND_TIMEOUT):
            hold_sys.reset()
            kalman.reset()
            prev_x, prev_y  = None, None
            warmup_frames   = 0
            prev_scroll_y   = None
            hand_present    = False
            raw_buffer.clear()

        cv2.putText(img, "No hand detected",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 255), 1)

    # ==============================
    # PiP DISPLAY
    # ==============================
    pip_frame = cv2.resize(img, (PIP_W, PIP_H))

    # Draw hold progress bar at bottom of PiP
    pip_frame = draw_hold_bar(
        pip_frame,
        hold_sys.candidate,
        hold_sys.consecutive,
        hold_sys.active_gesture is not None
    )

    cv2.rectangle(pip_frame, (0,0), (PIP_W-1,PIP_H-1), (255,255,255), 1)
    cv2.imshow(WINDOW_NAME, pip_frame)

    if cv2.waitKey(1) == 27:
        break

# ==============================
# CLEANUP
# ==============================
cap.release()
client.close()
cv2.destroyAllWindows()