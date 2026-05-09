import os
import torch
import cv2
import matplotlib.pyplot as plt
from model import get_model
from perception_dataset import PerceptionDataset, get_perception_transforms

def run_inference(num_images=3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Charger le modele
    model = get_model('perception', num_classes=12)
    model.to(device)
    model.eval()

    # Charger le dataset
    ann_file = r'c:\Users\1\Documents\Deep Learning Training M2\TP5\data\export\_annotations.coco.json'
    img_dir = r'c:\Users\1\Documents\Deep Learning Training M2\TP5\data\export'
    dataset = PerceptionDataset(ann_file, img_dir, transform=get_perception_transforms(train=False))

    # Classes (labels)
    classes = [
        'obstacles', 'biker', 'car', 'pedestrian', 'trafficLight', 
        'trafficLight-Green', 'trafficLight-GreenLeft', 'trafficLight-Red', 
        'trafficLight-RedLeft', 'trafficLight-Yellow', 'trafficLight-YellowLeft', 'truck'
    ]

    # Inference
    fig, axes = plt.subplots(1, num_images, figsize=(15, 5))
    
    for i in range(num_images):
        img_tensor, target = dataset[i]
        
        with torch.no_grad():
            prediction = model([img_tensor.to(device)])[0]

        # Convertir pour affichage
        img = img_tensor.permute(1, 2, 0).cpu().numpy()
        # Denormalize
        img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        img = (img * 255).clip(0, 255).astype('uint8')

        ax = axes[i]
        ax.imshow(img)
        
        # Afficher les bboxes predites (avec un seuil de confiance)
        boxes = prediction['boxes'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        
        count = 0
        for box, label, score in zip(boxes, labels, scores):
            if score > 0.3: # Seuil
                count += 1
                x1, y1, x2, y2 = box
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                ax.text(x1, y1, f"{classes[label]} {score:.2f}", color='white', fontsize=8, backgroundcolor='green')

        ax.set_title(f"Image {i} - {count} detections")
        ax.axis('off')

    plt.tight_layout()
    output_path = r'c:\Users\1\Documents\Deep Learning Training M2\TP5\results\figures\first_results_perception.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    print(f"Resultats sauvegardes dans {output_path}")

if __name__ == '__main__':
    run_inference()
