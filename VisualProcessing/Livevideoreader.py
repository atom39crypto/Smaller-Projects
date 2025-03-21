import os
import json
import cv2
import pytesseract
import torch
import numpy as np
import time
import face_recognition
from collections import deque
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Cache and output files
CACHE_FILE = "cache.json"
OUTPUT_FILE = "output.txt"

# Face recognition setup
known_faces_dir = r"VisualInteligence/FaceRecognition/known_faces/"
recognized_faces_queue = deque(maxlen=5)

if not os.path.exists(known_faces_dir):
    os.makedirs(known_faces_dir)

def load_known_faces():
    """Load known face encodings and names from the known_faces directory."""
    known_face_encodings = []
    known_face_names = []
    try:
        for image_name in os.listdir(known_faces_dir):
            if image_name.endswith(('jpg', 'jpeg', 'png')):
                image_path = os.path.join(known_faces_dir, image_name)
                image = face_recognition.load_image_file(image_path)
                face_encodings_in_image = face_recognition.face_encodings(image)

                if face_encodings_in_image:
                    known_face_encodings.append(face_encodings_in_image[0])
                    known_face_names.append(os.path.splitext(image_name)[0])
    except Exception as e:
        print(f"Error loading known faces: {e}")

    return known_face_encodings, known_face_names

known_face_encodings, known_face_names = load_known_faces()

def recognize_faces(frame):
    """Recognize faces in the frame and update the recognized faces queue."""
    global known_face_encodings, known_face_names
    try:
        face_locations = face_recognition.face_locations(frame)
        face_encodings = face_recognition.face_encodings(frame, face_locations)
        recognized_names = []

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            if True in matches:
                first_match_index = matches.index(True)
                name = known_face_names[first_match_index]

            recognized_faces_queue.append(name)
            recognized_names.append(name)

        # Save recognized names to file
        with open('VisualInteligence/FaceRecognition/currentface.txt', 'w') as file:
            for name in recognized_faces_queue:
                file.write(f"{name}\n")

        if all(name == "Unknown" for name in recognized_faces_queue):
            snapshot_filename = os.path.join(known_faces_dir, "stranger.jpg")
            cv2.imwrite(snapshot_filename, frame)
            print(f"All faces unknown. Snapshot saved as {snapshot_filename}")
            known_face_encodings, known_face_names = load_known_faces()
            recognized_faces_queue.clear()
            return recognized_names

        return recognized_names

    except Exception as e:
        print(f"Error in face recognition: {e}")
        return []

# Load OCR and BLIP model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

# Preprocess image for better OCR accuracy
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return thresh

# Extract text from image using OCR
def extract_text(image):
    processed_image = preprocess_image(image)
    custom_config = r'--oem 3 --psm 6'  
    text = pytesseract.image_to_string(processed_image, config=custom_config)
    return text.strip()

# Generate a natural language description of an image
def describe_image(image, recognized_names):
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    inputs = processor(pil_image, return_tensors="pt")
    
    with torch.no_grad():
        output = model.generate(**inputs, max_length=75)

    description = processor.batch_decode(output, skip_special_tokens=True)[0]

    if recognized_names:
        names_list = ", ".join(set(recognized_names))
        description += f" The people in the image include: {names_list}."

    return description

# Save results to a text file
def save_to_text_file(frame_key, text, description):
    with open(OUTPUT_FILE, "a") as f:
        f.write(f"Frame: {frame_key}\n")
        f.write(f"Extracted Text: {text}\n")
        f.write(f"Image Description: {description}\n")
        f.write("-" * 50 + "\n")

# Process live video feed at 5 FPS and save results
def analyze_live_video():
    cap = cv2.VideoCapture(0)  # Use webcam (0) or replace with external camera index
    last_capture_time = 0  
    interval = 1 / 5  # 5 FPS = every 0.2 seconds

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        if current_time - last_capture_time >= interval:  # Capture frame every 0.2 seconds
            last_capture_time = current_time
            frame_key = f"frame_{int(current_time * 1000)}"  # Unique key using milliseconds
            
            print(f"Processing frame {frame_key}...")
            recognized_names = recognize_faces(frame)
            text = extract_text(frame)
            description = describe_image(frame, recognized_names)

            # Save to text file
            save_to_text_file(frame_key, text, description)

            print(f"\nExtracted Text: {text}")
            print(f"Image Description: {description}")
            print("-" * 50)

            # Display processed frame with extracted text
            cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Live Video Feed (5 FPS)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):  
            break

    cap.release()
    cv2.destroyAllWindows()

# Run live video processing at 5 FPS
if __name__ == "__main__":
    analyze_live_video()
