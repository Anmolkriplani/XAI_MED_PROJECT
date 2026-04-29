import torch
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import models, transforms
from lime import lime_image
from skimage.segmentation import mark_boundaries

# paths
model_path = r"E:\XAI_MED_PROJECT\models\brats_resnet50.pth"
image_folder = r"E:\XAI_MED_PROJECT\processed_data\brats_subset\tumor"
output_folder = r"E:\XAI_MED_PROJECT\results\lime"

os.makedirs(output_folder, exist_ok=True)

# load model
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

def predict(images):
    model.eval()
    batch = torch.stack([transform(Image.fromarray(img)) for img in images])
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.nn.functional.softmax(outputs, dim=1)
    return probs.numpy()

# select images
image_files = os.listdir(image_folder)[:3]

explainer = lime_image.LimeImageExplainer()

for i, img_name in enumerate(image_files):

    img_path = os.path.join(image_folder, img_name)

    image = np.array(Image.open(img_path).convert("RGB").resize((128,128)))

    explanation = explainer.explain_instance(
        image,
        predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    lime_result = mark_boundaries(temp / 255.0, mask)

    save_path = os.path.join(output_folder, f"lime_{i}.png")

    plt.imsave(save_path, lime_result)

print("LIME explanations saved.")