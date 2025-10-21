# organize_dataset.py
import os, shutil, re

def organize(root):
    cats_dir = os.path.join(root, "cats")
    dogs_dir = os.path.join(root, "dogs")
    os.makedirs(cats_dir, exist_ok=True)
    os.makedirs(dogs_dir, exist_ok=True)

    for f in os.listdir(root):
        src = os.path.join(root, f)
        if not os.path.isfile(src):
            continue
        if re.match(r"^cat", f, re.IGNORECASE):
            shutil.move(src, os.path.join(cats_dir, f))
        elif re.match(r"^dog", f, re.IGNORECASE):
            shutil.move(src, os.path.join(dogs_dir, f))

# ajustează după cum ai folderele
organize("training_set")
# dacă ai și test_set etichetat, poți rula și:
# organize("test_set")
print("Gata!")
