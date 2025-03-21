import cv2
import dlib
import pyautogui
import numpy as np
from PIL import ImageGrab
import time

# Initialize dlib's face detector and predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Start the video capture
cap = cv2.VideoCapture(0)

# Get screen size
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False  # Disable fail-safe

def midpoint(p1, p2):
    return int((p1.x + p2.x) / 2), int((p1.y + p2.y) / 2)

# Smoothing factor
smoothing = 0.5
last_x, last_y = screen_w/2, screen_h/2

# Click detection parameters
click_threshold = 0.05  # Movement threshold for clicking
click_wait_time = 2  # Time to hold gaze before clicking
last_click_time = time.time()
fixed_x, fixed_y = None, None

def get_screen_elements():
    return [(100, 100), (200, 200), (500, 500)]  # Example attraction points

def apply_gravity(x, y, elements, gravity_strength=50):
    for elem_x, elem_y in elements:
        distance = np.sqrt((x - elem_x)**2 + (y - elem_y)**2)
        if distance < gravity_strength:
            pull = (gravity_strength - distance) / gravity_strength
            x = x + (elem_x - x) * pull * 0.1
            y = y + (elem_y - y) * pull * 0.1
    return x, y

def check_and_click(x, y):
    global fixed_x, fixed_y, last_click_time
    current_time = time.time()
    if fixed_x is None or fixed_y is None:
        fixed_x, fixed_y = x, y
        last_click_time = current_time
    elif abs(fixed_x - x) < click_threshold * screen_w and abs(fixed_y - y) < click_threshold * screen_h:
        if current_time - last_click_time > click_wait_time:
            pyautogui.click(x, y)
            last_click_time = current_time
            fixed_x, fixed_y = None, None
    else:
        fixed_x, fixed_y = x, y
        last_click_time = current_time

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror the frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    
    for face in faces:
        landmarks = predictor(gray, face)
        
        left_eye_center = midpoint(landmarks.part(36), landmarks.part(39))
        right_eye_center = midpoint(landmarks.part(42), landmarks.part(45))
        
        eye_x = (left_eye_center[0] + right_eye_center[0]) / 2
        eye_y = (left_eye_center[1] + right_eye_center[1]) / 2
        
        screen_x = np.interp(eye_x, [250, 540], [0, screen_w*2.2])
        screen_y = np.interp(eye_y, [220, 380], [0, screen_h*2.5])
        
        curr_x = last_x + (screen_x - last_x) * smoothing
        curr_y = last_y + (screen_y - last_y) * smoothing
        
        screen_elements = get_screen_elements()
        curr_x, curr_y = apply_gravity(curr_x, curr_y, screen_elements)
        
        pyautogui.moveTo(curr_x, curr_y)
        
        check_and_click(curr_x, curr_y)
        
        last_x, last_y = curr_x, curr_y
        
        cv2.circle(frame, left_eye_center, 3, (0, 255, 0), -1)
        cv2.circle(frame, right_eye_center, 3, (0, 255, 0), -1)
    
    cv2.imshow("Eye Tracking", frame)
    
    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
