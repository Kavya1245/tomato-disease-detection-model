import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json

with open("class_names.json") as f:
    class_names = json.load(f)

display_names = {
    "Tomato_Bacterial_spot": "Bacterial Spot",
    "Tomato_Early_blight": "Early Blight",
    "Tomato_Late_blight": "Late Blight",
    "Tomato_Leaf_Mold": "Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider Mites",
    "Tomato__Target_Spot": "Target Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Mosaic Virus",
    "Tomato_healthy": "Healthy",
}

ADVISORY = {
    "Tomato_Bacterial_spot": ("Bacterial spot is caused by Xanthomonas bacteria creating dark spots on leaves and fruits.", ["Warm wet weather", "Contaminated seeds", "Splashing water"], ["Use disease-free seeds", "Avoid overhead watering", "Rotate crops"], ["Apply copper bactericide", "Remove infected leaves", "Improve plant spacing"]),
    "Tomato_Early_blight": ("Early blight is caused by Alternaria solani fungus appearing as brown spots with yellow rings.", ["Warm humid temperatures 24-29C", "Infected soil debris", "Nutrient-deficient plants"], ["Remove plant debris after season", "Mulch around plants", "Maintain nitrogen fertilization"], ["Apply chlorothalonil fungicide", "Remove infected lower leaves", "Spray neem oil weekly"]),
    "Tomato_Late_blight": ("Late blight by Phytophthora infestans spreads rapidly in cool wet conditions destroying crops.", ["Cool temperatures 10-20C", "Wind spreading spores", "Infected plants nearby"], ["Plant resistant varieties", "Avoid evening irrigation", "Space plants for airflow"], ["Apply metalaxyl fungicide", "Remove infected parts", "Spray every 5-7 days"]),
    "Tomato_Leaf_Mold": ("Leaf mold by Passalora fulva causes yellow patches and grey mold on leaf undersides.", ["Humidity above 85%", "Poor air circulation", "Wet foliage at 20-25C"], ["Keep humidity below 85%", "Remove lower leaves", "Avoid wetting leaves"], ["Apply mancozeb fungicide", "Prune infected leaves", "Increase ventilation"]),
    "Tomato_Septoria_leaf_spot": ("Septoria leaf spot causes circular grey-centred spots making leaves yellow and drop.", ["Warm wet weather 20-25C", "Soil spores splashing up", "Infected plant debris"], ["Mulch to prevent splashing", "Stake plants off ground", "Practice crop rotation"], ["Apply copper fungicide weekly", "Remove leaves bottom-up", "Avoid working when wet"]),
    "Tomato_Spider_mites_Two_spotted_spider_mite": ("Spider mites cause stippled bronze leaves and webbing, leading to leaf drop.", ["Hot dry weather", "Dusty field conditions", "Pesticide overuse killing predators"], ["Keep plants well watered", "Spray water on leaf undersides", "Encourage natural predators"], ["Apply miticide or insecticidal soap", "Spray neem oil every 5-7 days", "Introduce predatory mites"]),
    "Tomato__Target_Spot": ("Target spot by Corynespora cassiicola creates circular lesions with concentric rings.", ["Warm humid conditions above 20C", "High plant density", "Infected seeds or transplants"], ["Use wider plant spacing", "Avoid overhead irrigation", "Use certified disease-free seeds"], ["Apply azoxystrobin fungicide", "Remove infected material", "Spray at first signs"]),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": ("Yellow Leaf Curl Virus spread by whiteflies causes curling yellowing and stunted growth.", ["Whiteflies transmitting virus", "Infected transplants nearby", "Warm weather increasing whiteflies"], ["Use yellow sticky traps", "Cover plants with mesh", "Plant resistant varieties"], ["Remove infected plants immediately", "Apply insecticide for whiteflies", "No cure - control the vector"]),
    "Tomato__Tomato_mosaic_virus": ("Mosaic Virus causes mosaic green patterns leaf distortion and stunted growth.", ["Contact through infected tools", "Infected seeds", "Aphids spreading virus"], ["Disinfect tools with bleach", "Wash hands before handling", "Remove infected plants"], ["No chemical cure available", "Control aphids with soap spray", "Plant resistant varieties next season"]),
    "Tomato_healthy": ("Your tomato plant is healthy with deep green firm leaves and no signs of disease.", ["No disease detected", "Good growing conditions", "Proper care maintained"], ["Continue regular watering", "Monitor weekly for signs", "Maintain fertilization schedule"], ["No treatment needed", "Continue current care", "Keep area weed-free"]),
}

def get_advisory(disease):
    if disease not in ADVISORY:
        return "Advisory not available."
    desc, causes, prev, treat = ADVISORY[disease]
    return f"""**Description:** {desc}

**Causes:**
- {causes[0]}
- {causes[1]}
- {causes[2]}

**Prevention:**
- {prev[0]}
- {prev[1]}
- {prev[2]}

**Treatment:**
- {treat[0]}
- {treat[1]}
- {treat[2]}"""

device = torch.device("cpu")

def build_model(num_classes=10):
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    return model

model = build_model()
checkpoint = torch.load("best_model.pth", map_location="cpu")
model.load_state_dict(checkpoint["model_state"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(image):
    if image is None:
        return "Please upload an image.", "No advisory.", {}
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = probs.max(1)
    predicted = class_names[pred_idx.item()]
    confidence = conf.item()
    top3_probs, top3_idx = probs.topk(3, dim=1)
    top3 = {display_names[class_names[i]]: float(p) for i, p in zip(top3_idx[0], top3_probs[0])}
    result = f"## {display_names[predicted]}\nConfidence: {confidence:.1%}"
    return result, get_advisory(predicted), top3

with gr.Blocks(title="Tomato Disease Detector") as demo:
    gr.Markdown("# Tomato Plant Disease Detector\nUpload a tomato leaf image to detect disease and get farming advice.\n**Accuracy: 98.42% | F1 Score: 0.9796**")
    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload Leaf Image")
            btn = gr.Button("Analyze Leaf", variant="primary")
        with gr.Column(scale=2):
            result_out = gr.Markdown(label="Result")
            advisory_out = gr.Markdown(label="Advisory")
            conf_out = gr.Label(label="Top 3 Predictions", num_top_classes=3)
    btn.click(fn=predict, inputs=img_input, outputs=[result_out, advisory_out, conf_out])

demo.launch()
