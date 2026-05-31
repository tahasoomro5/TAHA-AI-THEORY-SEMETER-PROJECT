from flask import Flask, request, jsonify
from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn

app = Flask(__name__)

classes = ['Cat', 'Dog'] 

model = models.resnet50(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    img = Image.open(file).convert('RGB') 

    img_tensor = transform(img).unsqueeze(0)

    output = model(img_tensor)
    _, pred = torch.max(output, 1)

    return jsonify({
        "prediction": classes[pred.item()]
    })

app.run(host="0.0.0.0", port=5000)
