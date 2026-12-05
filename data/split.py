"""Stratified train/validation split for an ImageFolder-style classification dataset."""

import os
import json
import random


def read_split_data(root: str, val_rate: float = 0.2, json_path: str = 'class_indices.json'):
    """
    Split an ImageFolder-style dataset (one sub-folder per class) into training and validation sets.

    Class indices follow the sorted folder names. ``val_rate`` of the images of every class
    are sampled for validation with a fixed ``random.seed(0)``, so the split is reproducible.
    The mapping {index: class name} is written to ``json_path`` for use at prediction time.

    Returns:
        train_images_path, train_images_label, val_images_path, val_images_label
    """
    random.seed(0)
    assert os.path.exists(root), "dataset root: {} does not exist.".format(root)

    class_names = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    class_names.sort()
    class_indices = dict((k, v) for v, k in enumerate(class_names))
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=4)
    with open(json_path, 'w', encoding='utf-8') as json_file:
        json_file.write(json_str)

    train_images_path = []
    train_images_label = []
    val_images_path = []
    val_images_label = []
    every_class_num = []
    supported = [".jpg", ".JPG", ".png", ".PNG",".jpeg",".JPEG"]
    for cla in class_names:
        cla_path = os.path.join(root, cla)
        images = [os.path.join(root, cla, i) for i in os.listdir(cla_path)
                  if os.path.splitext(i)[-1] in supported]
        images.sort()
        image_class = class_indices[cla]
        every_class_num.append(len(images))
        val_path = random.sample(images, k=int(len(images) * val_rate))

        for img_path in images:
            if img_path in val_path:
                val_images_path.append(img_path)
                val_images_label.append(image_class)
            else:
                train_images_path.append(img_path)
                train_images_label.append(image_class)

    print("{} images were found in the dataset.".format(sum(every_class_num)))
    print("{} images for training.".format(len(train_images_path)))
    print("{} images for validation.".format(len(val_images_path)))
    assert len(train_images_path) > 0, "number of training images must greater than 0."
    assert len(val_images_path) > 0, "number of validation images must greater than 0."

    return train_images_path, train_images_label, val_images_path, val_images_label
