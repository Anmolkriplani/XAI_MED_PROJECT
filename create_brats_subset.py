import os
import random
import shutil

tumor_src = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\tumor"
notumor_src = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\no_tumor"

tumor_dst = r"E:\XAI_MED_PROJECT\processed_data\brats_subset\tumor"
notumor_dst = r"E:\XAI_MED_PROJECT\processed_data\brats_subset\no_tumor"

os.makedirs(tumor_dst, exist_ok=True)
os.makedirs(notumor_dst, exist_ok=True)

tumor_files = os.listdir(tumor_src)
notumor_files = os.listdir(notumor_src)

tumor_sample = random.sample(tumor_files, 3000)
notumor_sample = random.sample(notumor_files, 3000)

for f in tumor_sample:
    shutil.copy(os.path.join(tumor_src, f), os.path.join(tumor_dst, f))

for f in notumor_sample:
    shutil.copy(os.path.join(notumor_src, f), os.path.join(notumor_dst, f))

print("Subset created successfully")