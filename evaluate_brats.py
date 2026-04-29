import torch
import random
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =====================
# PATHS
# =====================

data_dir = r"E:\XAI_MED_PROJECT\processed_data\brats_dataset\test"
model_path = r"E:\XAI_MED_PROJECT\models\brats_resnet50.pth"

# =====================
# TRANSFORM
# =====================

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# =====================
# LOAD DATASET
# =====================

dataset = datasets.ImageFolder(data_dir, transform=transform)

# Random sample for faster evaluation
sample_size = min(2000, len(dataset))
indices = random.sample(range(len(dataset)), sample_size)

dataset = Subset(dataset, indices)

loader = DataLoader(dataset, batch_size=32, shuffle=False)

# =====================
# LOAD MODEL
# =====================

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# =====================
# EVALUATION
# =====================

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in loader:

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.numpy())

# =====================
# METRICS
# =====================

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print("\n===== BraTS MODEL RESULTS =====")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1 Score :", f1)

print("\nConfusion Matrix:")
print(cm)