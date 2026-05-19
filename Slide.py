import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
from collections import deque

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Open webcam
cap = cv2.VideoCapture(0)

prev_x = None
gesture = None
last_action_time = 0   # cooldown timer
trail_points = deque(maxlen=20)  # store last 20 hand positions for swipe trail

def count_fingers(hand_landmarks, frame_w, frame_h):
    """Simple finger counting logic using landmark positions"""
    tips_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
    fingers = []

    # Convert normalized coordinates to pixel positions
    landmarks = [(int(lm.x * frame_w), int(lm.y * frame_h)) for lm in hand_landmarks.landmark]

    # Thumb: check x position instead of y
    if landmarks[tips_ids[0]][0] > landmarks[tips_ids[0] - 1][0]:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other 4 fingers
    for id in range(1, 5):
        if landmarks[tips_ids[id]][1] < landmarks[tips_ids[id] - 2][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

def estimate_distance(hand_landmarks, frame_w, frame_h):
    """Estimate hand distance based on wrist to middle fingertip"""
    wrist = hand_landmarks.landmark[0]
    middle_tip = hand_landmarks.landmark[12]

    # Convert to pixel coordinates
    x1, y1 = int(wrist.x * frame_w), int(wrist.y * frame_h)
    x2, y2 = int(middle_tip.x * frame_w), int(middle_tip.y * frame_h)

    # Euclidean distance
    dist = np.linalg.norm([x2 - x1, y2 - y1])
    return dist

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Estimate distance
            distance = estimate_distance(hand_landmarks, w, h)

            # Count raised fingers
            finger_count = count_fingers(hand_landmarks, w, h)
            now = time.time()

            # Open Palm = 5 fingers → Start slideshow (F5)
            if finger_count == 5 and now - last_action_time > 2:
                gesture = "Start Slideshow"
                pyautogui.press("f5")
                last_action_time = now

            # Fist = 0 fingers → Exit slideshow (Esc)
            elif finger_count == 0 and now - last_action_time > 2:
                gesture = "Exit Slideshow"
                pyautogui.press("esc")
                last_action_time = now

            # -------- Swipe Detection --------
            cx = int(np.mean([lm.x for lm in hand_landmarks.landmark]) * w)
            cy = int(np.mean([lm.y for lm in hand_landmarks.landmark]) * h)

            trail_points.append((cx, cy))  # save trail point

            if prev_x is not None:
                diff = cx - prev_x
                if diff > 60 and now - last_action_time > 1:  # Swipe Right
                    gesture = "Next Slide"
                    pyautogui.press("right")
                    last_action_time = now
                elif diff < -60 and now - last_action_time > 1:  # Swipe Left
                    gesture = "Previous Slide"
                    pyautogui.press("left")
                    last_action_time = now

            prev_x = cx

            # Show distance on screen
            cv2.putText(frame, f"Distance: {int(distance)} px", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    else:
        prev_x = None
        gesture = None
        trail_points.clear()

    # Show gesture on screen
    if gesture:
        cv2.putText(frame, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        gesture = None  # reset after showing

    # Draw swipe trail (white lines)
    for i in range(1, len(trail_points)):
        cv2.line(frame, trail_points[i-1], trail_points[i], (255, 255, 255), 3)

    cv2.imshow("Slide Controller", frame)

    # Exit with ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
