import os
import shutil
import random

# -------- PATHS --------
source_dir = r"D:\projects\hand tracking\dataset\custom"

train_dir = r"D:\projects\hand tracking\dataset\train"
val_dir   = r"D:\projects\hand tracking\dataset\val"
test_dir  = r"D:\projects\hand tracking\dataset\test"

# -------- RATIOS --------
train_ratio = 0.7
val_ratio   = 0.15
test_ratio  = 0.15

# -------- CLEAN OLD SPLITS --------
for folder in [train_dir, val_dir, test_dir]:
    if os.path.exists(folder):
        shutil.rmtree(folder)

# -------- SPLIT --------
for cls in os.listdir(source_dir):

    class_path = os.path.join(source_dir, cls)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)

    train_end = int(train_ratio * total)
    val_end = train_end + int(val_ratio * total)

    train_imgs = images[:train_end]
    val_imgs   = images[train_end:val_end]
    test_imgs  = images[val_end:]

    # create folders
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

    # copy files (NOT move)
    for img in train_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(train_dir, cls, img)
        )

    for img in val_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(val_dir, cls, img)
        )

    for img in test_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(test_dir, cls, img)
        )

    print(f"{cls} → Train:{len(train_imgs)} Val:{len(val_imgs)} Test:{len(test_imgs)}")

print("✅ Dataset split complete")