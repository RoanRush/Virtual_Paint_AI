# import cv2
# import numpy as np
# import mediapipe as mp

# mp_hands = mp.solutions.hands
# mp_draw = mp.solutions.drawing_utils

# hands = mp_hands.Hands( max_num_hands=1, min_detection_confidence=0.85)

# cap = cv2.VideoCapture(0)
# cap.set(3, 1280) # Width
# cap.set(4, 720)  # Height

# # Create a blank black canvas (720p)
# canvas = np.zeros((720, 1280, 3), np.uint8)
# px, py = 0, 0 # Previous X and Y coordinates

# print("AI Hand Tracker Started... Press 'q' to quit.")

# while cap.isOpened():
#     success, img = cap.read()
#     if not success: break

#     img = cv2.flip(img, 1)

#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     results = hands.process(img_rgb)

#     if results.multi_hand_landmarks:
#         for hand_lms in results.multi_hand_landmarks:
#             mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

#             for id, lm in enumerate(hand_lms.landmark):
#                 h, w, c = img.shape
#                 cx, cy = int(lm.x * w), int(lm.y * h)

#                 if id == 8:
#                     cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
    
#     cv2.imshow("Hand Landmarks", img)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
import mediapipe as mp

# 1. Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.85)
mp_draw = mp.solutions.drawing_utils

# 2. Setup Windows & Canvas
cap = cv2.VideoCapture(0)
cap.set(3, 1280) # Width
cap.set(4, 720)  # Height

# Create a blank black canvas (720p)
canvas = np.zeros((720, 1280, 3), np.uint8)
px, py = 0, 0 # Previous X and Y coordinates

print("Painting Started! Index finger = Draw | Two fingers = Hover | 'q' = Quit")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1) # Mirror for natural feel
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            # Get landmarks for tips (8=Index, 12=Middle)
            lms = hand_lms.landmark
            h, w, _ = img.shape
            x1, y1 = int(lms[8].x * w), int(lms[8].y * h)
            x2, y2 = int(lms[12].x * w), int(lms[12].y * h)

            # GESTURE LOGIC: Check which fingers are up
            # (If the tip is higher/lower on screen than the middle joint)
            index_up = lms[8].y < lms[6].y
            middle_up = lms[12].y < lms[10].y

            # MODE 1: Selection/Hover (Two fingers up)
            if index_up and middle_up:
                px, py = 0, 0 # Reset drawing line
                cv2.rectangle(img, (x1, y1-25), (x2, y2+25), (255, 0, 255), cv2.FILLED)
                cv2.putText(img, "HOVER MODE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

            # MODE 2: Drawing (Only Index up)
            elif index_up and not middle_up:
                cv2.circle(img, (x1, y1), 10, (0, 255, 0), cv2.FILLED)
                
                if px == 0 and py == 0:
                    px, py = x1, y1 # Start of a new line

                # Draw a line on the CANVAS (not the camera frame)
                cv2.line(canvas, (px, py), (x1, y1), (0, 255, 0), 10)
                px, py = x1, y1 # Update previous position
                cv2.putText(img, "DRAWING...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                canvas = cv2.GaussianBlur(canvas, (3,3), 0)

    # 3. MERGE STAGE: Overlay the canvas on the webcam frame
    # We turn the canvas into a mask so we can "burn" it onto the live feed
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
    
    
    # Use bitwise logic to combine the two images
    img = cv2.bitwise_and(img, img, mask=img_inv)
    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("RTX 5060 Air Canvas", img)
    
    # Key commands
    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'): break
    if key & 0xFF == ord('c'): canvas = np.zeros((720, 1280, 3), np.uint8) # Clear

cap.release()
cv2.destroyAllWindows()