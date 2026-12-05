"""
Dataset over a list of image paths and labels (produced by ``data.split.read_split_data``).

Every image is converted to RGB, so grayscale or RGBA files can be mixed with RGB ones
and the model always receives 3-channel input.
"""

import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageListDataset(Dataset):
    """
    Args:
        images_path (list): image file paths
        images_class (list): class index of each image
        transform: torchvision transform, or None
    """

    def __init__(self, images_path, images_class, transform=None):
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __getitem__(self, index):
        img_path = self.images_path[index]
        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)
        label = self.images_class[index]
        return img, label

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        """Stack a batch into a [B, 3, H, W] image tensor and an int64 label tensor."""
        images, labels = zip(*batch)
        images = torch.stack(images, dim=0)
        labels = torch.tensor(labels, dtype=torch.int64)
        return images, labels
