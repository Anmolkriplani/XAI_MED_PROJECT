import os
import shutil
import pandas as pd

csv_path = r"E:\XAI_MED_PROJECT\datasets\dr_raw\train.csv"
image_folder = r"E:\XAI_MED_PROJECT\datasets\dr_raw\train_images"
output_folder = r"E:\XAI_MED_PROJECT\processed_data\dr_dataset"

dr_folder = os.path.join(output_folder, "dr")
healthy_folder = os.path.join(output_folder, "healthy")

os.makedirs(dr_folder, exist_ok=True)
os.makedirs(healthy_folder, exist_ok=True)

df = pd.read_csv(csv_path)

for index, row in df.iterrows():

    img_name = row["id_code"] + ".png"
    label = row["diagnosis"]

    src = os.path.join(image_folder, img_name)

    if not os.path.exists(src):
        continue

    if label == 0:
        dst = os.path.join(healthy_folder, img_name)
    else:
        dst = os.path.join(dr_folder, img_name)

    shutil.copy(src, dst)

print("DR dataset prepared.")