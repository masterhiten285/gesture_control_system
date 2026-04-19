import cv2
import mediapipe as mp
import numpy as np
import socket
import struct
import pickle
import time

# -------- SOCKET --------
HOST = '127.0.0.1'
PORT = 5000

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((HOST, PORT))

# ⚠️ MUST MATCH TRAINING ORDER
class_names = ['fist', 'ok', 'one', 'palm', 'three', 'two']

# -------- CAMERA --------
cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.85
)
mpDraw = mp.solutions.drawing_utils

# -------- STABILITY --------
current_gesture = None
gesture_start_time = 0
confirmed_gesture = None

HOLD_TIME = 0.6

while True:

    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # -------- CANVAS --------
    canvas = np.zeros((224, 224, 3), dtype=np.uint8)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList = []
            for lm in handLms.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((cx, cy))

            # -------- BOUNDING BOX --------
            x_list = [p[0] for p in lmList]
            y_list = [p[1] for p in lmList]

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            box_w = xmax - xmin
            box_h = ymax - ymin

            if box_w == 0 or box_h == 0:
                continue

            # -------- SCALE NORMALIZATION --------
            scale = 180 / max(box_w, box_h)

            # 🔥 ADAPTIVE THICKNESS (IMPORTANT)
            thickness = max(2, int(6 / scale))   # inverse scaling
            radius = max(2, int(5 / scale))

            # -------- DRAW SKELETON --------
            for connection in mpHands.HAND_CONNECTIONS:

                p1 = lmList[connection[0]]
                p2 = lmList[connection[1]]

                x1 = int((p1[0] - xmin) * scale + 20)
                y1 = int((p1[1] - ymin) * scale + 20)

                x2 = int((p2[0] - xmin) * scale + 20)
                y2 = int((p2[1] - ymin) * scale + 20)

                cv2.line(canvas, (x1, y1), (x2, y2), (255,255,255), thickness)

            for p in lmList:
                x = int((p[0] - xmin) * scale + 20)
                y = int((p[1] - ymin) * scale + 20)

                cv2.circle(canvas, (x, y), radius, (255,255,255), -1)

            # -------- DRAW ON LIVE --------
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            # -------- MODEL INPUT --------
            input_img = canvas / 255.0
            input_img = np.expand_dims(input_img, axis=0).astype('float32')

            try:
                # SEND
                data = pickle.dumps(input_img)
                client.sendall(struct.pack(">I", len(data)) + data)

                # RECEIVE SIZE
                packed_size = client.recv(4)
                if not packed_size:
                    print("Server disconnected")
                    break

                size = struct.unpack(">I", packed_size)[0]

                result_data = b''
                while len(result_data) < size:
                    packet = client.recv(size - len(result_data))
                    if not packet:
                        break
                    result_data += packet

                class_id, confidence = pickle.loads(result_data)

                if confidence < 0.8:
                    continue

                gesture = class_names[class_id]
                current_time = time.time()

                # -------- STABILITY --------
                if gesture != current_gesture:
                    current_gesture = gesture
                    gesture_start_time = current_time
                    confirmed_gesture = None
                else:
                    if (current_time - gesture_start_time) > HOLD_TIME:
                        confirmed_gesture = gesture

                # -------- DISPLAY --------
                cv2.putText(img, f"Raw: {gesture}", (20,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

                if confirmed_gesture:
                    cv2.putText(img, f"Confirmed: {confirmed_gesture}", (20,90),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)

            except Exception as e:
                print("Connection error:", e)
                break

    # -------- WINDOWS --------
    cv2.imshow("Live Feed", img)
    cv2.imshow("Skeleton Input (Normalized)", canvas)

    if cv2.waitKey(1) == 27:
        break

cap.release()
client.close()
cv2.destroyAllWindows()