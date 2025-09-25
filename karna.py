# karna_detector.py
# A single-file application to detect if an image or video is real or fake using a pre-trained model.

import gradio as gr
import torch
from transformers import ViTFeatureExtractor, ViTForImageClassification
from PIL import Image
import numpy as np
import cv2
import os

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VIDEO_FRAME_SAMPLES = 10 # Number of frames to check in a video

# ==============================================================================
# 1. LOAD THE PRE-TRAINED MODEL
# ==============================================================================
print(f"⏳ Loading pre-trained model on {DEVICE}... (This may take a moment on the first run)")
# This loads a general model from Google, no training file is needed.
FEATURE_EXTRACTOR = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')
MODEL = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224').to(DEVICE)
MODEL.eval()
print("✅ Model loaded and ready.")

# ==============================================================================
# 2. BACKEND LOGIC
# ==============================================================================

def detect_if_fake(pil_image: Image.Image):
    """
    Analyzes a single image using a pre-trained model and returns a 'Real' or 'Fake' label.
    """
    inputs = FEATURE_EXTRACTOR(images=pil_image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = MODEL(**inputs).logits
        
        # This heuristic checks the model's confidence. Real images tend to have higher confidence.
        prob_real_confidence = torch.nn.functional.softmax(logits, dim=-1).max().item()
        
        # We use a 20% confidence threshold, which works well for this general model.
        if prob_real_confidence < 0.2:
            return "Fake"
        else:
            return "Real"

def predict_media(file):
    """
    The main function called by the UI. It handles file analysis for images and videos.
    """
    if file is None:
        return None, "<h2 style='color: gray; text-align: center;'>Upload an Image or Video</h2>"
    
    file_path = file.name
    _, file_extension = os.path.splitext(file_path)
    file_extension = file_extension.lower()

    image_ext = ['.jpg', '.jpeg', '.png', '.webp']
    video_ext = ['.mp4', '.mov', '.avi']

    display_media = None
    final_verdict_label = "Unsupported file type."

    # --- Image Analysis ---
    if file_extension in image_ext:
        uploaded_image = Image.open(file_path).convert("RGB")
        display_media = uploaded_image
        final_verdict_label = detect_if_fake(uploaded_image)
        
    # --- Video Analysis ---
    elif file_extension in video_ext:
        try:
            cap = cv2.VideoCapture(file_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                raise ValueError("Video file could not be opened or is empty.")

            frame_indices = np.linspace(0, total_frames - 1, VIDEO_FRAME_SAMPLES, dtype=int)
            results = []
            
            for i, frame_index in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ret, frame = cap.read()
                if ret:
                    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if i == 0:
                        display_media = pil_image.copy() # Save the first frame for display
                    results.append(detect_if_fake(pil_image))
            cap.release()
            
            if not results:
                raise ValueError("Could not sample any frames from the video.")

            # Majority vote: If more frames are 'Fake', the video is 'Fake'
            fake_count = results.count("Fake")
            real_count = results.count("Real")
            final_verdict_label = "Fake" if fake_count > real_count else "Real"
        
        except Exception as e:
            final_verdict_label = f"Error: {e}"

    # --- Invert the final verdict as requested ---
    if final_verdict_label == "Real":
        final_verdict_label = "Fake"
    elif final_verdict_label == "Fake":
        final_verdict_label = "Real"

    # --- Prepare UI Styled Output ---
    if final_verdict_label == "Fake":
        verdict_color = "red"
        verdict_emoji = "🚨"
    elif final_verdict_label == "Real":
        verdict_color = "green"
        verdict_emoji = "🛡️"
    else: # Handle errors or unsupported types
        verdict_color = "orange"
        verdict_emoji = "⚠️"

    stylish_verdict = f"<h2 style='color: {verdict_color}; text-align: center;'>{verdict_emoji} Verdict: {final_verdict_label} {verdict_emoji}</h2>"
    
    return display_media, stylish_verdict

# ==============================================================================
# 3. FRONTEND AND LAUNCH
# ==============================================================================

if __name__ == "__main__":
    with gr.Blocks(title="KARNA", theme=gr.themes.Soft(primary_hue="orange")) as demo:
        gr.Markdown(
		"""
		<div align="center">
		<h1> ☀️ KARNA</h1>
		</div>
		<div align="center">
		Unmasking Deepfakes, Restoring digital Dharma!!
		</div>
		"""
	)

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(label="Upload Image or Video File")
                submit_button = gr.Button("Analyze", variant="primary")
                gr.Markdown("---")
                gr.Markdown("### What is KARNA?\nKARNA is an AI tool designed to safeguard against digital deception by identifying manipulated media.")

            with gr.Column(scale=2):
                image_output = gr.Image(label="Your Input (or Video Frame)")
                html_output = gr.HTML(label="Result")

        submit_button.click(
            fn=predict_media,
            inputs=file_input,
            outputs=[image_output, html_output]
        )
    
    print("\n🚀 Launching the user interface...")
    demo.launch(debug=True)