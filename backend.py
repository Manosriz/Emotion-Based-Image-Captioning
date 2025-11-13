import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BlipProcessor, BlipForConditionalGeneration
from ultralytics import YOLO
from torchvision import models, transforms
from PIL import Image
import io

# ✅ Define model paths
SENTIMENT_MODEL_PATH = "/Users/jagathguru/Desktop/TEST_PHASE/models/sentiment_model.pt"
YOLO_MODEL_PATH = "/Users/jagathguru/Desktop/TEST_PHASE/models/yolov8s.pt"
EMOTION_MODEL_PATH = "/Users/jagathguru/Desktop/TEST_PHASE/models/emotion_model.pt"

# ✅ Initialize FastAPI App
app = FastAPI()

# ✅ Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Adjust based on your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load Models at Startup
print("📥 Loading Models...")

# Object Detection
yolo_model = YOLO(YOLO_MODEL_PATH)

# Sentiment Analysis
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
sentiment_model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
sentiment_model.load_state_dict(torch.load(SENTIMENT_MODEL_PATH, map_location="cpu"))
sentiment_model.eval()

# Emotion Detection Model
emotion_model = models.resnet50()
emotion_model.load_state_dict(torch.load(EMOTION_MODEL_PATH, map_location="cpu"))
emotion_model.eval()

# Image Captioning
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

print("✅ Models Loaded Successfully!")

# ✅ Detect Objects
def detect_objects(image):
    results = yolo_model(image)
    return list(set(results[0].names[int(box[5])] for box in results[0].boxes.data))

# ✅ Emotion Detection
def detect_emotion(image):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    img_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        outputs = emotion_model(img_tensor)
    
    # Simplified emotion classes
    emotions = ["neutral", "happy", "sad", "angry"]
    predicted_emotion = emotions[torch.argmax(outputs).item() % len(emotions)]
    
    return predicted_emotion

# ✅ Generate Captions with Emotion Integration
def generate_captions(image, detected_objects, emotion, num_captions=3):
    """Generate captions & adjust wording based on detected emotion."""
    inputs = blip_processor(images=image, return_tensors="pt")

    outputs = caption_model.generate(
        **inputs,
        num_return_sequences=num_captions,
        num_beams=8,      
        temperature=1.1,  
        top_k=40,
        do_sample=True,
        max_length=50,
        early_stopping=True
    )

    captions = [blip_processor.decode(output, skip_special_tokens=True) for output in outputs]

    # ✅ Modify captions based on detected emotion
    if emotion == "happy":
        captions = [caption.replace("standing", "joyfully standing").replace("a man", "a smiling man") for caption in captions]
    elif emotion == "sad":
        captions = [caption.replace("standing", "sadly standing").replace("a man", "a sorrowful man") for caption in captions]
    elif emotion == "angry":
        captions = [caption.replace("standing", "angrily standing").replace("a man", "a frustrated man") for caption in captions]

    return captions

# ✅ API Endpoint for Image Captioning
@app.post("/generate_caption/")
async def generate_caption(file: UploadFile = File(...)):
    """Receives an image file, processes it, and returns an emotion-aware caption."""
    # Load image from request
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Detect Objects
    detected_objects = detect_objects(image)

    # Detect Emotion
    emotion = detect_emotion(image)

    # Generate Captions with Emotion Integration
    captions = generate_captions(image, detected_objects, emotion)

    # ✅ Select best caption (longest one)
    best_caption = max(captions, key=len)

    # ✅ Return response
    return {
        "caption": best_caption,
        "emotion": emotion
    }

# ✅ Root Endpoint for Health Check
@app.get("/")
def health_check():
    return {"status": "API is running", "model": "YOLO + BLIP + Sentiment + Emotion"}

# ✅ Run FastAPI Server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)