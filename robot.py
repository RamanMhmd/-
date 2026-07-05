import cv2
import mediapipe as mp
import numpy as np
from pyfirmata2 import Arduino
import time

# 1. إعداد الاتصال بالأردوينو
try:
    board = Arduino('COM3')
    print("تم الاتصال بالأردوينو بنجاح!")
except:
    print("فشل الاتصال! تأكد من توصيل الأردوينو ومنفذ الـ COM")
    exit()

# إعداد دبابيس السيرفو (7 محركات)
# التوصيل: 3=معصم، 5=إبهام(خيط)، 6=سبابة، 9=وسطى، 10=بنصر، 11=خنصر، 4=قاعدة الإبهام
servos = [
    board.get_pin('d:3:s'),  # 0: Wrist
    board.get_pin('d:5:s'),  # 1: Thumb (خيط)
    board.get_pin('d:6:s'),  # 2: Index
    board.get_pin('d:9:s'),  # 3: Middle
    board.get_pin('d:10:s'),  # 4: Ring
    board.get_pin('d:11:s'),  # 5: Pinky
    board.get_pin('d:4:s')  # 6: Thumb Base Rotation
]

# 2. إعداد MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# 3. إعداد الكاميرا والمتغيرات
cap = cv2.VideoCapture(0)
prev_angles = [90, 90, 90, 90, 90, 90, 90]
smooth_factor = 0.2  # لتنعيم حركة المحركات

print("بدء التتبع.. حرك يدك أمام الكاميرا!")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)  # مرآة
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    current_angles = [90, 90, 90, 90, 90, 90, 90]

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark

            # --- منطق الزوايا ---

            # 1. المعصم (Wrist) - عكس الاتجاه
            wrist_val = lm[0].x - lm[5].x
            current_angles[0] = int(np.interp(wrist_val, [-0.1, 0.1], [180, 0]))

            # 2. الإبهام (Thumb) - محسوب بالنسبة لمركز الكف لتقليل تأثره بدوران الرسغ
            thumb_tip = np.array([lm[4].x, lm[4].y])
            palm_center = np.array([lm[9].x, lm[9].y])
            dist_thumb = np.linalg.norm(thumb_tip - palm_center)
            current_angles[1] = int(np.interp(dist_thumb, [0.05, 0.2], [180, 0]))

            # 3. الأصابع (السبابة، الوسطى معكوسة، البنصر، الخنصر)
            current_angles[2] = int(np.interp(lm[8].y, [lm[5].y - 0.2, lm[5].y], [0, 180]))  # السبابة
            current_angles[3] = int(np.interp(lm[12].y, [lm[9].y - 0.2, lm[9].y], [180, 0]))  # الوسطى (معكوسة)
            current_angles[4] = int(np.interp(lm[16].y, [lm[13].y - 0.2, lm[13].y], [0, 180]))  # البنصر
            current_angles[5] = int(np.interp(lm[20].y, [lm[17].y - 0.2, lm[17].y], [0, 180]))  # الخنصر

            # 4. المحرك السابع (قاعدة الإبهام على D4)
            dist_to_pinky_base = np.linalg.norm(np.array([lm[4].x, lm[4].y]) - np.array([lm[17].x, lm[17].y]))
            current_angles[6] = int(np.interp(dist_to_pinky_base, [0.05, 0.3], [0, 180]))

    # 4. إرسال الأوامر للأردوينو مع التنعيم
    for i in range(7):
        angle = int(prev_angles[i] * (1 - smooth_factor) + current_angles[i] * smooth_factor)
        angle = max(0, min(180, angle))
        servos[i].write(angle)
        prev_angles[i] = angle

    cv2.imshow("Robot Hand Control", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

board.exit()
cap.release()
cv2.destroyAllWindows()