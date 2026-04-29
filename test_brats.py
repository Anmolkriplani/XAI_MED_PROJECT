import os
import nibabel as nib
import numpy as np
import cv2

dataset_path = r"E:\XAI_MED_PROJECT\datasets\BraTS_raw\BraTS2021_Training_Data"

output_tumor = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\tumor"
output_no_tumor = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\no_tumor"

os.makedirs(output_tumor, exist_ok=True)
os.makedirs(output_no_tumor, exist_ok=True)

patients = []

for item in os.listdir(dataset_path):
    full_path = os.path.join(dataset_path, item)
    if os.path.isdir(full_path) and item.startswith("BraTS"):
        patients.append(item)

print("Total patients:", len(patients))

for patient_id in patients:

    patient_path = os.path.join(dataset_path, patient_id)

    files = os.listdir(patient_path)

    flair_file = [f for f in files if "flair" in f][0]
    seg_file = [f for f in files if "seg" in f][0]

    flair_path = os.path.join(patient_path, flair_file)
    seg_path = os.path.join(patient_path, seg_file)

    mri = nib.load(flair_path).get_fdata()
    mask = nib.load(seg_path).get_fdata()

    for i in range(mri.shape[2]):

        slice_img = mri[:, :, i]
        slice_mask = mask[:, :, i]

        slice_img = (slice_img - np.min(slice_img)) / (np.max(slice_img) - np.min(slice_img))
        slice_img = (slice_img * 255).astype(np.uint8)

        if np.sum(slice_mask) > 0:
            save_path = os.path.join(output_tumor, f"{patient_id}_slice_{i}.png")
        else:
            save_path = os.path.join(output_no_tumor, f"{patient_id}_slice_{i}.png")

        cv2.imwrite(save_path, slice_img)

    print("Processed:", patient_id)

print("All patients processed.")