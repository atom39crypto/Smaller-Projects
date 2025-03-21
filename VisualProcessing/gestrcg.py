import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Get screen size
screen_width, screen_height = pyautogui.size()

# Initialize webcam
cap = cv2.VideoCapture(0)

clicking = False
smoothing_factor = 5
mouse_x, mouse_y = 0, 0
mouse_positions = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame horizontally for natural movement
    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    
    # Convert the frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    # Process the hand landmarks
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Get finger tip positions
            index_finger = hand_landmarks.landmark[8]
            middle_finger = hand_landmarks.landmark[12]
            ring_finger = hand_landmarks.landmark[16]
            pinky_finger = hand_landmarks.landmark[20]
            thumb = hand_landmarks.landmark[4]
            
            # Check if only the index finger is pointing up
            if (index_finger.y < middle_finger.y and
                index_finger.y < ring_finger.y and
                index_finger.y < pinky_finger.y and
                thumb.y > index_finger.y):
                
                x = int(index_finger.x * frame_width)
                y = int(index_finger.y * frame_height)
                
                # Convert to screen coordinates with increased sensitivity
                screen_x = int(index_finger.x * screen_width * 2)
                screen_y = int(index_finger.y * screen_height * 2)
                
                # Apply smoothing filter
                mouse_positions.append((screen_x, screen_y))
                if len(mouse_positions) > smoothing_factor:
                    mouse_positions.pop(0)
                smoothed_x = int(np.mean([pos[0] for pos in mouse_positions]))
                smoothed_y = int(np.mean([pos[1] for pos in mouse_positions]))
                
                # Move mouse cursor smoothly
                pyautogui.moveTo(smoothed_x, smoothed_y)
            
            # Check if index finger and thumb are close together (click gesture)
            distance = abs(index_finger.x - thumb.x) + abs(index_finger.y - thumb.y)
            if distance < 0.05:
                if not clicking:
                    pyautogui.click()
                    clicking = True
            else:
                clicking = False

    # Display the frame
    cv2.imshow('Hand Tracking Mouse', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

