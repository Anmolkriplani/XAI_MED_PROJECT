import os
import pydicom
import cv2

lidc_root = r"E:\XAI_MED_PROJECT\datasets\lidc_raw\manifest-1600709154662\LIDC-IDRI"
output_dir = r"E:\XAI_MED_PROJECT\processed_data\lidc_images"

os.makedirs(output_dir, exist_ok=True)

count = 0

print("Starting LIDC preprocessing...")

for root, dirs, files in os.walk(lidc_root):

    for file in files:

        if not file.endswith(".dcm"):
            continue

        file_path = os.path.join(root, file)

        try:
            ds = pydicom.dcmread(file_path)
            img = ds.pixel_array
        except:
            continue

        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = img.astype("uint8")
        img = cv2.resize(img, (128,128))

        save_path = os.path.join(output_dir, f"ct_{count}.png")
        cv2.imwrite(save_path, img)

        count += 1

        if count % 1000 == 0:
            print("Processed", count, "images")

print("LIDC preprocessing completed.")
print("Total CT slices saved:", count)