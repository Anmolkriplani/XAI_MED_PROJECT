import torch
import cv2
import numpy as np
from torchvision import models, transforms
from PIL import Image
import os

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# paths
model_path = r"E:\XAI_MED_PROJECT\models\dr_resnet50.pth"
image_folder = r"E:\XAI_MED_PROJECT\processed_data\dr_images\dr"
output_folder = r"E:\XAI_MED_PROJECT\results\gradcam_dr"

os.makedirs(output_folder, exist_ok=True)

# load model
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

target_layers = [model.layer4[-1]]

cam = GradCAM(model=model, target_layers=target_layers)

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

image_files = os.listdir(image_folder)

for img_name in image_files[:5]:

    img_path = os.path.join(image_folder, img_name)

    image = Image.open(img_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0)

    grayscale_cam = cam(input_tensor=input_tensor,
                        targets=[ClassifierOutputTarget(1)])

    grayscale_cam = grayscale_cam[0]

    rgb_img = np.array(image.resize((128,128))) / 255.0

    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    output_path = os.path.join(output_folder, f"gradcam_{img_name}")

    cv2.imwrite(output_path, visualization)

print("GradCAM DR images saved.")