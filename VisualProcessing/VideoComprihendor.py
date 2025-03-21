import os
import json
import cv2
import pytesseract
import torch
import numpy as np
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Cache file to store processed frame results
CACHE_FILE = "cache.json"

# Load cache if exists
def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return {}

# Save cache to file
def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=4)

# Extract frames from video every `interval` seconds
def extract_frames(video_path, output_folder="frames", interval=1):  # Now takes a frame every 1 second
    os.makedirs(output_folder, exist_ok=True)
    vidcap = cv2.VideoCapture(video_path)
    fps = int(vidcap.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    saved_frames = []

    while vidcap.isOpened():
        success, frame = vidcap.read()
        if not success:
            break
        if frame_count % (fps * interval) == 0:  # Capture every 1 second
            frame_path = os.path.join(output_folder, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_frames.append(frame_path)
        frame_count += 1

    vidcap.release()
    return saved_frames

# Preprocess image for better OCR accuracy
def preprocess_image(image_path):
    image = cv2.imread(image_path)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove noise using Gaussian blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive thresholding for better contrast
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Save preprocessed image (for debugging)
    cv2.imwrite("processed_" + image_path.split("/")[-1], thresh)

    return thresh

# Extract text from image using Tesseract OCR
def extract_text(image_path):
    processed_image = preprocess_image(image_path)

    # Tesseract OCR with optimized settings
    custom_config = r'--oem 3 --psm 6'  # Use LSTM OCR and assume dense text
    text = pytesseract.image_to_string(processed_image, config=custom_config)

    return text.strip()

# Load BLIP model for detailed image description
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")  # Use larger, more detailed model
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

# Generate a natural language description of an image
def describe_image(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    
    with torch.no_grad():
        output = model.generate(**inputs, max_length=75)  # Generate more detailed descriptions

    return processor.batch_decode(output, skip_special_tokens=True)[0]

# Process video: extract frames, run OCR, and describe images
def analyze_video(video_path):
    output_folder = "frames"
    frames = extract_frames(video_path, output_folder)

    cache = load_cache()  # Load previous results

    results = []
    for frame in frames:
        if frame in cache:
            print(f"Using cached data for {frame}")
            results.append(cache[frame])  # Use cached data
        else:
            print(f"Processing {frame}...")
            text = extract_text(frame)
            description = describe_image(frame)
            cache[frame] = {"Extracted Text": text, "Image Description": description}
            results.append(cache[frame])
    
    save_cache(cache)  # Save updated results
    return results

# Run the script
if __name__ == "__main__":
    video_path = "WhatsApp Video 2025-03-10 at 12.00.23 PM.mp4"  # Replace with your actual video file path
    output = analyze_video(video_path)

    for frame_data in output:
        print(f"\nFrame: {frame_data}")
        print(f"Extracted Text: {frame_data['Extracted Text']}")
        print(f"Image Description: {frame_data['Image Description']}")
        print("-" * 50)
