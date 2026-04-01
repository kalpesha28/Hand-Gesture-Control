import cv2
import mediapipe as mp
import pyautogui
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0
last_action_time = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            index_tip = hand_landmarks[8]
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            current_time = time.time()

            # 👉 cooldown (important)
            if current_time - last_action_time > 1:

                if prev_x != 0 and prev_y != 0:

                    if x - prev_x > 50:
                        pyautogui.press('right')
                        print("➡️ RIGHT")
                        last_action_time = current_time

                    elif prev_x - x > 50:
                        pyautogui.press('left')
                        print("⬅️ LEFT")
                        last_action_time = current_time

                    if y - prev_y > 50:
                        pyautogui.scroll(-100)
                        print("⬇️ DOWN")
                        last_action_time = current_time

                    elif prev_y - y > 50:
                        pyautogui.scroll(100)
                        print("⬆️ UP")
                        last_action_time = current_time

            prev_x, prev_y = x, y

    cv2.imshow("Hand Control System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()