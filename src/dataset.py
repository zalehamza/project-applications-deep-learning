"""
Dataset PyTorch pour les donnees de conduite autonome.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(img_height=66, img_width=200):
    return A.Compose([
        A.Resize(img_height, img_width),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(std_range=(0.04, 0.2), p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(img_height=66, img_width=200):
    return A.Compose([
        A.Resize(img_height, img_width),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


class DrivingDataset(Dataset):
    """Dataset chargeant images + labels depuis un CSV CARLA."""
    
    def __init__(self, csv_path, root_dir, transform=None,
                 use_side_cameras=False, steering_correction=0.2):
        self.data = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform
        self.use_side_cameras = use_side_cameras
        self.steering_correction = steering_correction
        self.samples = self._build_samples()
    
    def _build_samples(self):
        samples = []
        for _, row in self.data.iterrows():
            center_path = os.path.join(self.root_dir, row['center_image'].strip())
            steering = float(row['steering'])
            throttle = float(row['throttle'])
            samples.append((center_path, steering, throttle))
            if self.use_side_cameras and 'left_image' in row and 'right_image' in row:
                left_path = os.path.join(self.root_dir, row['left_image'].strip())
                right_path = os.path.join(self.root_dir, row['right_image'].strip())
                samples.append((left_path, steering + self.steering_correction, throttle))
                samples.append((right_path, steering - self.steering_correction, throttle))
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, steering, throttle = self.samples[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image non trouvee: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height = image.shape[0]
        image = image[int(height * 0.35):int(height * 0.875), :]
        if self.transform:
            image = self.transform(image=image)['image']
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        labels = torch.tensor([steering, throttle], dtype=torch.float32)
        return image, labels


class SimulatedDrivingDataset(Dataset):
    """Dataset simule pour tester le pipeline sans CARLA."""
    
    def __init__(self, num_samples=1000, img_height=66, img_width=200, transform=None):
        self.num_samples = num_samples
        self.img_height = img_height
        self.img_width = img_width
        self.transform = transform
        np.random.seed(42)
        self.steerings = np.random.normal(0, 0.3, num_samples).clip(-1, 1)
        self.throttles = np.random.beta(5, 3, num_samples)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        image = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
        image[:, :] = [100, 100, 100]
        steering = self.steerings[idx]
        center_x = self.img_width // 2 + int(steering * 50)
        cv2.line(image, (center_x - 30, self.img_height),
                 (self.img_width // 2 - 20, 0), (255, 255, 255), 2)
        cv2.line(image, (center_x + 30, self.img_height),
                 (self.img_width // 2 + 20, 0), (255, 255, 255), 2)
        noise = np.random.randint(0, 30, image.shape, dtype=np.uint8)
        image = cv2.add(image, noise)
        if self.transform:
            image = self.transform(image=image)['image']
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        labels = torch.tensor([self.steerings[idx], self.throttles[idx]], dtype=torch.float32)
        return image, labels


def create_simulated_dataloaders(num_samples=5000, batch_size=32,
                                  train_ratio=0.7, val_ratio=0.15):
    train_size = int(num_samples * train_ratio)
    val_size = int(num_samples * val_ratio)
    test_size = num_samples - train_size - val_size
    train_ds = SimulatedDrivingDataset(train_size, transform=get_train_transforms())
    val_ds = SimulatedDrivingDataset(val_size, transform=get_val_transforms())
    test_ds = SimulatedDrivingDataset(test_size, transform=get_val_transforms())
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    )
