def generate_image(prompt, model_id="CompVis/stable-diffusion-v1-4", device="cpu"):
    import os
    from diffusers import StableDiffusionPipeline
    os.environ["HF_HOME"] = "E:/image/huggingface_cache"
    os.environ["TORCH_HOME"] = "E:/image/torch_cache"
    
    pipe = StableDiffusionPipeline.from_pretrained(model_id).to(device)
    image = pipe(prompt).images[0]
    image.show()

def extract_text_from_image(image_path, lang='en'):
    import os
    import easyocr
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"The file {image_path} does not exist.")
    reader = easyocr.Reader([lang])  
    result = reader.readtext(image_path, detail=0)
    return "\n".join(result)

if __name__ == "__main__":
    # generate_image("CyberPunk styled man")
    extracted_text = extract_text_from_image("Machine learning 1.jpg")
    with open("text.txt", "w", encoding="utf-8") as file:
        file.write(extracted_text)
    print("Extracted Text:\n", extracted_text)

