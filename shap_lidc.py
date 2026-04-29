import torch
import shap
import os
import numpy as np
from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt

model_path = r"E:\XAI_MED_PROJECT\models\lidc_resnet50.pth"
image_folder = r"E:\XAI_MED_PROJECT\processed_data\lidc_dataset\cancer"
output_folder = r"E:\XAI_MED_PROJECT\results\shap_lidc"

os.makedirs(output_folder, exist_ok=True)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

image_files = os.listdir(image_folder)[:3]

images = []
raw_images = []

for img in image_files:

    path = os.path.join(image_folder, img)

    image = Image.open(path).convert("RGB")
    image = image.resize((128,128))

    raw_images.append(np.array(image))
    images.append(transform(image))

images = torch.stack(images)

background = images[:1]

explainer = shap.GradientExplainer(model, background)

shap_values = explainer.shap_values(images)

for i in range(len(image_files)):

    plt.figure()

    shap.image_plot([shap_values[1][i]], raw_images[i], show=False)

    save_path = os.path.join(output_folder, f"shap_{i}.png")

    plt.savefig(save_path)

    plt.close()

print("SHAP LIDC images saved.")