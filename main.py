import cv2
import mediapipe as mp
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)

# Hand detector
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Drawing canvas
canvas = None

# Previous coordinates
prev_x, prev_y = 0, 0

# Brush settings
brush_thickness = 7
eraser_thickness = 40

# Colors
BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
ERASER = (0, 0, 0)

draw_color = BLUE

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    # ================= TOOLBAR =================

    cv2.rectangle(img, (0, 0), (100, 80), BLUE, -1)
    cv2.rectangle(img, (100, 0), (200, 80), GREEN, -1)
    cv2.rectangle(img, (200, 0), (300, 80), RED, -1)
    cv2.rectangle(img, (300, 0), (400, 80), (50, 50, 50), -1)
    cv2.rectangle(img, (400, 0), (520, 80), (0, 0, 0), -1)

    cv2.putText(img, "BLUE", (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.putText(img, "GREEN", (105, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.putText(img, "RED", (225, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.putText(img, "ERASER", (305, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.putText(img, "CLEAR", (425, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    # Current active color indicator
    cv2.rectangle(img, (540, 15), (620, 65), draw_color, -1)
    cv2.putText(img, "ACTIVE", (540, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 2)

    # ===========================================

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        h, w, c = img.shape

        # Index finger tip
        x1 = int(hand_landmarks.landmark[8].x * w)
        y1 = int(hand_landmarks.landmark[8].y * h)

        # Middle finger tip
        x2 = int(hand_landmarks.landmark[12].x * w)
        y2 = int(hand_landmarks.landmark[12].y * h)

        # Finger states
        fingers = []

        tip_ids = [4, 8, 12, 16, 20]

        # Thumb
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)

        # Other fingers
        for tip in tip_ids[1:]:
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                fingers.append(1)
            else:
                fingers.append(0)

        total_fingers = fingers.count(1)

        # ========= SELECTION MODE =========
        # Two fingers up

        if fingers[1] and fingers[2]:

            prev_x, prev_y = 0, 0

            # Finger hover circle
            cv2.circle(img, (x1, y1), 20, (255, 255, 255), 3)

            if y1 < 80:

                if 0 < x1 < 100:
                    draw_color = BLUE

                elif 100 < x1 < 200:
                    draw_color = GREEN

                elif 200 < x1 < 300:
                    draw_color = RED

                elif 300 < x1 < 400:
                    draw_color = ERASER

                elif 400 < x1 < 520:
                    canvas = np.zeros_like(img)

        # ========= DRAWING MODE =========
        # Only index finger up

        elif fingers[1] and not fingers[2]:

            cv2.circle(img, (x1, y1), 15, draw_color, -1)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x1, y1

            thickness = eraser_thickness if draw_color == ERASER else brush_thickness

            # Smooth drawing
            cv2.line(canvas,
                     (prev_x, prev_y),
                     (x1, y1),
                     draw_color,
                     thickness)

            prev_x, prev_y = x1, y1

        # ========= FIST MODE =========

        else:
            prev_x, prev_y = 0, 0

    # Merge webcam and canvas

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    inv = cv2.bitwise_not(inv)

    img = cv2.bitwise_and(img, img, mask=inv)

    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("AI Air Canvas", img)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()