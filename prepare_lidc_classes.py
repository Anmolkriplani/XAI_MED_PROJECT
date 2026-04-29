import os
import random
import shutil

src = r"E:\XAI_MED_PROJECT\processed_data\lidc_images"
dst = r"E:\XAI_MED_PROJECT\processed_data\lidc_dataset"

cancer_folder = os.path.join(dst,"cancer")
normal_folder = os.path.join(dst,"normal")

os.makedirs(cancer_folder, exist_ok=True)
os.makedirs(normal_folder, exist_ok=True)

files = os.listdir(src)

random.shuffle(files)

half = len(files) // 2

cancer = files[:half]
normal = files[half:]

for f in cancer:
    shutil.copy(os.path.join(src,f), os.path.join(cancer_folder,f))

for f in normal:
    shutil.copy(os.path.join(src,f), os.path.join(normal_folder,f))

print("LIDC dataset prepared")
print("Cancer images:", len(cancer))
print("Normal images:", len(normal))