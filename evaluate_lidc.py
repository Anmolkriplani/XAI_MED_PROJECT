import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

data_dir = r"E:\XAI_MED_PROJECT\processed_data\lidc_dataset"
model_path = r"E:\XAI_MED_PROJECT\models\lidc_resnet50.pth"

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(data_dir, transform=transform)

loader = DataLoader(dataset, batch_size=16, shuffle=False)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in loader:

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.numpy())

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print("\n===== LIDC MODEL RESULTS =====")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1 Score :", f1)

print("\nConfusion Matrix:")
print(cm)