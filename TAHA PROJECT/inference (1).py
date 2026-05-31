import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

classes = ['Cat', 'Dog']  
model = models.resnet50(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


img_folder = "/content/PetImages/PetImages/Cat"  # Corrected folder path, using 'Cat' as an example
images = os.listdir(img_folder)[:4]

for img_name in images:
    img_path = os.path.join(img_folder, img_name)

    img = Image.open(img_path).convert('RGB') # Ensure image is RGB
    img_tensor = transform(img).unsqueeze(0)

    output = model(img_tensor)
    _, pred = torch.max(output, 1)

    print(img_name, "→", classes[pred.item()])
