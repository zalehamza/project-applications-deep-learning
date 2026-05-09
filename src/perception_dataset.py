import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pycocotools.coco import COCO
import albumentations as A
from albumentations.pytorch import ToTensorV2

class PerceptionDataset(Dataset):
    """
    Dataset pour la detection d'objets au format COCO.
    Utilise pour le module de perception du projet.
    """
    def __init__(self, annotation_file, img_dir, transform=None):
        self.coco = COCO(annotation_file)
        self.img_dir = img_dir
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transform = transform
        
        # Mapping des categories
        self.cat_ids = self.coco.getCatIds()
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}

    def __getitem__(self, index):
        coco = self.coco
        img_id = self.ids[index]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        coco_annotation = coco.loadAnns(ann_ids)
        path = coco.loadImgs(img_id)[0]['file_name']
        img_path = os.path.join(self.img_dir, path)
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        num_objs = len(coco_annotation)
        boxes = []
        labels = []
        
        for i in range(num_objs):
            xmin = coco_annotation[i]['bbox'][0]
            ymin = coco_annotation[i]['bbox'][1]
            width = coco_annotation[i]['bbox'][2]
            height = coco_annotation[i]['bbox'][3]
            xmax = xmin + width
            ymax = ymin + height
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.cat2label[coco_annotation[i]['category_id']])

        if self.transform:
            transformed = self.transform(image=img, bboxes=boxes, labels=labels)
            img = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['labels']

        # Conversion en tenseurs
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        img_id = torch.tensor([img_id])
        
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = img_id

        return img, target

    def __len__(self):
        return len(self.ids)

def get_perception_transforms(train=True):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    else:
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

if __name__ == '__main__':
    # Test rapide
    ann_file = r'c:\Users\1\Documents\Deep Learning Training M2\TP5\data\export\_annotations.coco.json'
    img_dir = r'c:\Users\1\Documents\Deep Learning Training M2\TP5\data\export'
    
    dataset = PerceptionDataset(ann_file, img_dir, transform=get_perception_transforms(train=False))
    print(f"Dataset charge avec {len(dataset)} images.")
    
    img, target = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Bboxes found: {target['boxes'].shape[0]}")
