import cv2
import mediapipe as mp
import numpy as np
import time
import pyautogui # For controlling keyboard/mouse

# --- PyAutoGUI Setup (IMPORTANT: Read Safety) ---
# PyAutoGUI has a fail-safe. If you move your mouse to the top-left corner
# of the screen very quickly, it will raise an exception and exit.
# This is useful if the script goes haywire.
# pyautogui.FAILSAFE = True # Uncomment to enable fail-safe (default is True)
pyautogui.PAUSE = 0.05 # Small pause between pyautogui commands

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)

# --- Gesture Definitions ---
# These are simplified and based on relative positions of landmarks.
# For more robustness, consider actual angles, distances, or an ML model.

# Function to get 2D distance between two landmarks
def dist(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def classify_gesture(landmarks):
    # Get relevant landmark coordinates for clarity
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    thumb_mcp = landmarks[mp_hands.HandLandmark.THUMB_MCP]
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_mcp = landmarks[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_mcp = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_mcp = landmarks[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]
    pinky_mcp = landmarks[mp_hands.HandLandmark.PINKY_MCP]
    wrist = landmarks[mp_hands.HandLandmark.WRIST]

    # Check if a finger is extended (tip is significantly higher than its MCP joint)
    def is_finger_extended(tip, mcp):
        # Using Y-coordinate (assuming vertical orientation for "up")
        # And also check that tip is not too close to MCP horizontally (straight)
        return tip.y < mcp.y and dist(tip, mcp) > 0.1 # Threshold can be tuned

    # Check if a finger is curled (tip is below or very close to its MCP joint)
    def is_finger_curled(tip, mcp):
        return tip.y > mcp.y or dist(tip, mcp) < 0.1 # Threshold can be tuned


    # --- Gesture 1: "Next Slide" (Index finger pointing right, other fingers curled) ---
    # Simplified: Index finger extended, others mostly curled, and hand orientation right
    if is_finger_extended(index_tip, index_mcp) and \
       is_finger_curled(middle_tip, middle_mcp) and \
       is_finger_curled(ring_tip, ring_mcp) and \
       is_finger_curled(pinky_tip, pinky_mcp) and \
       (index_tip.x > index_mcp.x and index_tip.x > thumb_tip.x): # Index tip right of base and thumb
        return 'NEXT_SLIDE'

    # --- Gesture 2: "Previous Slide" (Index finger pointing left, other fingers curled) ---
    # Simplified: Index finger extended, others mostly curled, and hand orientation left
    if is_finger_extended(index_tip, index_mcp) and \
       is_finger_curled(middle_tip, middle_mcp) and \
       is_finger_curled(ring_tip, ring_mcp) and \
       is_finger_curled(pinky_tip, pinky_mcp) and \
       (index_tip.x < index_mcp.x and index_tip.x < thumb_tip.x): # Index tip left of base and thumb
        return 'PREVIOUS_SLIDE'

    # --- Gesture 3: "Play/Pause/Toggle Pointer" (Open Palm - all fingers extended, thumb up) ---
    # Simplified: All four fingers extended, thumb also up
    if is_finger_extended(index_tip, index_mcp) and \
       is_finger_extended(middle_tip, middle_mcp) and \
       is_finger_extended(ring_tip, ring_mcp) and \
       is_finger_extended(pinky_tip, pinky_mcp) and \
       thumb_tip.y < thumb_mcp.y: # Thumb is also extended upwards
        return 'OPEN_PALM'

    # --- Gesture 4: "Stop Presentation" (Closed Fist - all fingers curled, thumb tucked) ---
    # Simplified: All four fingers curled, thumb also curled
    if is_finger_curled(index_tip, index_mcp) and \
       is_finger_curled(middle_tip, middle_mcp) and \
       is_finger_curled(ring_tip, ring_mcp) and \
       is_finger_curled(pinky_tip, pinky_mcp) and \
       thumb_tip.x > thumb_mcp.x: # Thumb appears tucked (horizontally)
        return 'CLOSED_FIST'

    return 'UNKNOWN'

# --- Debouncing and State Management ---
last_gesture = 'NONE'
last_gesture_time = time.time()
DEBOUNCE_TIME = 1.0 # seconds to wait before repeating a command for the same gesture

# Mapping gestures to pyautogui commands
GESTURE_COMMANDS = {
    'NEXT_SLIDE': 'right',     # Right arrow key for next slide
    'PREVIOUS_SLIDE': 'left',  # Left arrow key for previous slide
    'OPEN_PALM': 'space',      # Spacebar for play/pause or toggle pointer in some apps
    'CLOSED_FIST': 'esc'       # Escape key to end slideshow
}

# Start webcam
cap = cv2.VideoCapture(0)

# Variables for on-screen feedback
current_gesture_text = "No hand detected"
last_command_sent_text = ""
command_display_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip frame for mirror effect and convert to RGB
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process hand landmarks
    result = hands.process(rgb)
    
    current_gesture = 'UNKNOWN' # Default if no hand or no recognized gesture

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Classify the gesture
            current_gesture = classify_gesture(hand_landmarks.landmark)

            # --- Debouncing Logic ---
            if current_gesture != 'UNKNOWN' and current_gesture != 'NONE':
                if current_gesture != last_gesture or \
                   (time.time() - last_gesture_time > DEBOUNCE_TIME):
                    
                    # If the gesture is different OR enough time has passed for the same gesture
                    if current_gesture in GESTURE_COMMANDS:
                        command = GESTURE_COMMANDS[current_gesture]
                        print(f"Detected gesture: {current_gesture}, Sending command: {command}")
                        
                        try:
                            pyautogui.press(command)
                            last_command_sent_text = f"CMD: {command.upper()}"
                            command_display_time = time.time()
                        except pyautogui.FailSafeException:
                            print("PyAutoGUI Fail-Safe triggered. Exiting.")
                            break # Exit main loop
                        except Exception as e:
                            print(f"Error sending command: {e}")
                            last_command_sent_text = f"CMD Error: {command.upper()}"
                            command_display_time = time.time()
                        
                        last_gesture = current_gesture
                        last_gesture_time = time.time()
                else:
                    # Same gesture detected, but within debounce time, so don't re-send
                    pass
            else:
                last_gesture = 'UNKNOWN' # Reset if no specific gesture is held

    # --- UI Feedback ---
    # Update gesture text
    current_gesture_text = f"Gesture: {current_gesture}"
    cv2.putText(frame, current_gesture_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # Display last command sent (fades out after a few seconds)
    if time.time() - command_display_time < 3: # Display for 3 seconds
        cv2.putText(frame, last_command_sent_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    else:
        last_command_sent_text = "" # Clear after time out

    cv2.imshow('SignDeck - Gesture Controller', frame)
    
    # Exit on 'ESC' key
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
hands.close()