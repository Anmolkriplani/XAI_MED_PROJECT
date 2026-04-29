import os
import random
import shutil

tumor_dir = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\tumor"
no_tumor_dir = r"E:\XAI_MED_PROJECT\processed_data\brats_slices\no_tumor"

output_base = r"E:\XAI_MED_PROJECT\processed_data\brats_dataset"

splits = ["train", "val", "test"]
classes = ["tumor", "no_tumor"]

for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(output_base, split, cls), exist_ok=True)

tumor_images = os.listdir(tumor_dir)
no_tumor_images = os.listdir(no_tumor_dir)

random.shuffle(tumor_images)
random.shuffle(no_tumor_images)

# balance dataset
no_tumor_images = no_tumor_images[:len(tumor_images)]

def split_data(images):

    n = len(images)

    train = images[:int(0.7*n)]
    val = images[int(0.7*n):int(0.85*n)]
    test = images[int(0.85*n):]

    return train, val, test

tumor_train, tumor_val, tumor_test = split_data(tumor_images)
no_train, no_val, no_test = split_data(no_tumor_images)

def copy_files(file_list, src, dst):

    for f in file_list:
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))

copy_files(tumor_train, tumor_dir, os.path.join(output_base,"train","tumor"))
copy_files(tumor_val, tumor_dir, os.path.join(output_base,"val","tumor"))
copy_files(tumor_test, tumor_dir, os.path.join(output_base,"test","tumor"))

copy_files(no_train, no_tumor_dir, os.path.join(output_base,"train","no_tumor"))
copy_files(no_val, no_tumor_dir, os.path.join(output_base,"val","no_tumor"))
copy_files(no_test, no_tumor_dir, os.path.join(output_base,"test","no_tumor"))

print("Dataset split completed.")