"""Download the Kaggle 'Cats and Dogs image classification' dataset into ./cats_and_dogs.

Result layout (what train.py expects):
    cats_and_dogs/train/cats/*.jpg   cats_and_dogs/train/dogs/*.jpg
    cats_and_dogs/test/cats/*.jpg    cats_and_dogs/test/dogs/*.jpg

Also removes unreadable / zero-byte images, as described in the report (Section 3).
"""
import os
import shutil

import kagglehub
import tensorflow as tf

DATA_DIR = "cats_and_dogs"


def find_root(path):
    for root, dirs, _ in os.walk(path):
        if "train" in dirs and "test" in dirs:
            return root
    raise FileNotFoundError("Could not find train/ and test/ folders in the download")


def remove_corrupt(folder):
    removed = 0
    for root, _, files in os.walk(folder):
        for name in files:
            fp = os.path.join(root, name)
            try:
                if os.path.getsize(fp) == 0:
                    raise ValueError("empty file")
                tf.io.decode_image(tf.io.read_file(fp), channels=3, expand_animations=False)
            except Exception:
                os.remove(fp)
                removed += 1
    return removed


if __name__ == "__main__":
    src = kagglehub.dataset_download("samuelcortinhas/cats-and-dogs-image-classification")
    root = find_root(src)
    for split in ("train", "test"):
        shutil.copytree(os.path.join(root, split), os.path.join(DATA_DIR, split), dirs_exist_ok=True)
    print("Removed corrupt images:", remove_corrupt(DATA_DIR))
    for split in ("train", "test"):
        for cls in sorted(os.listdir(os.path.join(DATA_DIR, split))):
            n = len(os.listdir(os.path.join(DATA_DIR, split, cls)))
            print(f"{split:5s} / {cls:5s}: {n} images")
