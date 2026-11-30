from torch.utils.data import Dataset
import cv2
import torch
import numpy as np
import os
from torchvision import transforms
from torchvision.transforms import InterpolationMode

class myDataSet(Dataset):
    def __init__(self, dataset, augment=False):
        self.dataset = dataset
        self.augmentation = (
            transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(
                    degrees=10,
                    interpolation=InterpolationMode.BILINEAR,
                ),
            ])
            if augment
            else None
        )
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        path = self.dataset["path"].iloc[idx]

        # Load PNG as a grayscale image
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise ValueError(f"Image could not be loaded: {path}")

        # Convert grayscale to 3 channels: (H, W) -> (H, W, 3)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Change axis order: (H, W, C) -> (C, H, W)
        img = np.transpose(img, (2, 0, 1))

        # 1. Convert image to a float tensor
        img = torch.tensor(img, dtype=torch.float32)

        # 2. Scale pixel values to [0, 1]
        img = img / 255.0
        if self.augmentation is not None:
            img = self.augmentation(img)
        img = self.normalize(img)

        target = int(self.dataset["label"].iloc[idx])
        
        name = self.dataset["name"].iloc[idx]

        return {
            "xray": img,
            "name": name,
            "target": torch.tensor(target, dtype=torch.long),
        }