# 📄 FICHE DE CONCEPTION — Conduite Autonome (Sujet F)
**Projet Intégrateur — Deep Learning M2**
**Étudiant :** [Votre Nom]

## 1. Problème et Contexte métier
L'objectif est de développer un système de conduite autonome dans le simulateur CARLA capable de naviguer de manière sécurisée. Contrairement aux approches purement "boîte noire", ce projet adopte une **architecture modulaire** combinant perception et pilotage pour une meilleure interprétabilité et robustesse face aux obstacles urbains.

## 2. Type de tâche
Le projet est divisé en deux tâches principales :
1. **Perception (Détection d'objets)** : Localisation et classification (voitures, piétons, feux) via des boîtes englobantes (Bounding Boxes).
2. **Contrôle (Imitation Learning)** : Régression multi-sorties pour prédire l'angle de braquage (`steering`) et l'accélération (`throttle`).

## 3. Données (Option A)
- **Dataset Perception** : Utilisation du dataset Udacity/Roboflow (format COCO) situé dans `data/export`.
  - Volume : 29 800 images (512x512).
  - Classes : Car, Pedestrian, Biker, TrafficLight (Red/Green/Yellow), Truck.
- **Dataset Pilotage** : Collecte de données réelles via CARLA (**Option A**) en utilisant le pilote automatique pour enregistrer les commandes correspondantes aux flux vidéo.

## 4. Métriques
### Métriques Qualité (DL)
- **Perception** : mean Average Precision (mAP) à IoU=0.5.
- **Contrôle** : Mean Squared Error (MSE) et R² Score sur les commandes.
### Métriques Métier & Système
- **Métier** : Distance moyenne entre deux collisions, respect des feux de signalisation.
- **Système** : Latence d'inférence (FPS) et consommation mémoire GPU (critères d'embarquabilité).

## 5. Architecture & Stratégie
- **Modèle Perception** : Architecture légère (ex: SSD-MobileNet ou YOLO-lite) pour garantir le temps réel.
- **Modèle Contrôle** : CNN **NVIDIA End-to-End** avec couches de normalisation et attention spatiale.
- **Baseline** : Modèle simple à 3 couches convolutives sans détection d'objets.

## 6. Stratégie d'entraînement
- **Transfer Learning** : Utilisation de poids pré-entraînés sur ImageNet pour le backbone de perception.
- **Augmentation** : Pipeline `Albumentations` (bruit, luminosité, flou) pour simuler des conditions météorologiques variées.
- **Optimisation** : Quantization INT8 (Post-Training) pour le déploiement final.
