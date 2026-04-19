import cv2
import mediapipe as mp
import numpy as np
import os

# -------- SETTINGS --------
gesture_name = "one"   # change manually
save_path = f"D:\\projects\\hand tracking\\dataset\\custom\\{gesture_name}"

os.makedirs(save_path, exist_ok=True)

# -------- CAMERA --------
cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

count = 0
recording = False

while True:

    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    canvas = np.zeros((224,224,3), dtype=np.uint8)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList = []
            for lm in handLms.landmark:
                cx, cy = int(lm.x*w), int(lm.y*h)
                lmList.append((cx,cy))

            x_list = [p[0] for p in lmList]
            y_list = [p[1] for p in lmList]

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            box_w = xmax - xmin
            box_h = ymax - ymin

            if box_w == 0 or box_h == 0:
                continue

            scale = 180 / max(box_w, box_h)

            for connection in mpHands.HAND_CONNECTIONS:
                p1 = lmList[connection[0]]
                p2 = lmList[connection[1]]

                x1 = int((p1[0] - xmin) * scale + 20)
                y1 = int((p1[1] - ymin) * scale + 20)

                x2 = int((p2[0] - xmin) * scale + 20)
                y2 = int((p2[1] - ymin) * scale + 20)

                cv2.line(canvas, (x1,y1), (x2,y2), (255,255,255), 3)

            for p in lmList:
                x = int((p[0] - xmin) * scale + 20)
                y = int((p[1] - ymin) * scale + 20)
                cv2.circle(canvas, (x,y), 3, (255,255,255), -1)

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            if recording:
                cv2.imwrite(f"{save_path}\\img_{count}.png", canvas)
                count += 1

    cv2.putText(img, f"Recording: {recording}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(img, f"Count: {count}", (10,80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Live", img)
    cv2.imshow("Skeleton", canvas)

    key = cv2.waitKey(1)

    if key == ord('r'):
        recording = True

    if key == ord('s'):
        recording = False

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()