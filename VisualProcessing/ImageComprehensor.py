import os
import pytesseract
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# Set the cache directory to a different drive
os.environ['TRANSFORMERS_CACHE'] = '/E:/python/AI/Experiment/cache'

# Function to extract text from image
def extract_text(image_path):
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image)
    return text.strip()

# Function to generate image description
def describe_image(image_path):
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    
    with torch.no_grad():
        output = model.generate(**inputs)

    description = processor.batch_decode(output, skip_special_tokens=True)[0]
    return description

# Main function
def analyze_image(image_path):
    text = extract_text(image_path)
    description = describe_image(image_path)
    
    result = {
        "Extracted Text": text,
        "Image Description": description
    }
    
    return result

# Example usage
image_path = "Machine learning 1.jpg"  # Replace with your image path
output = analyze_image(image_path)
print(output)
