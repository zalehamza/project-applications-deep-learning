# 🚗 Conduite Autonome en Simulation — Deep Learning M2

**Cours** : Deep Learning — M2 Data Science & IA  
**Professeur** : Dr Julie Thiombiano  
**Simulateur** : CARLA 0.9.15  
**Approche** : Behavioral Cloning (apprentissage par imitation)

---

## 📋 Description

Ce projet implémente un pipeline complet de **conduite autonome** par Behavioral Cloning :
un réseau CNN (architecture NVIDIA End-to-End) apprend à conduire en imitant un pilote
automatique dans le simulateur CARLA.

**Pipeline** : `Image caméra (RGB) → CNN → [steering, throttle]`

---

## 📂 Structure du projet

```
TP5/
├── notebooks/                              # 8 notebooks pédagogiques
│   ├── 01_setup_environnement.ipynb        # Installation & vérification
│   ├── 02_collecte_donnees_carla.ipynb     # Collecte depuis CARLA
│   ├── 03_exploration_donnees.ipynb        # EDA (distributions, corrélations)
│   ├── 04_pretraitement_augmentation.ipynb # Prétraitement & augmentation
│   ├── 05_architecture_modele.ipynb        # Architecture CNN détaillée
│   ├── 06_entrainement.ipynb               # Entraînement & learning curves
│   ├── 07_evaluation_performances.ipynb    # Métriques & analyse d'erreurs
│   └── 08_simulation_carla.ipynb           # Déploiement dans CARLA
├── src/                                    # Code source Python
│   ├── model.py            # CNN NVIDIA E2E + version améliorée
│   ├── dataset.py          # Dataset PyTorch + augmentations
│   ├── train.py            # Boucle d'entraînement
│   ├── evaluate.py         # Métriques & visualisations
│   ├── data_collector.py   # Collecte CARLA
│   └── carla_driver.py     # Agent autonome
├── data/
│   ├── raw/                # Images brutes collectées
│   └── processed/          # Images prétraitées
├── models/
│   └── checkpoints/        # Poids sauvegardés du modèle
├── results/
│   ├── figures/            # Graphiques générés
│   └── metrics/            # Métriques exportées
├── requirements.txt        # Dépendances Python
└── README.md               # Ce fichier
```

---

## ⚙️ Prérequis système

| Composant | Minimum | Recommandé |
|-----------|---------|------------|
| OS | Windows 10 | Windows 11 |
| Python | 3.8 | 3.10 |
| GPU | - | NVIDIA ≥ 4 Go VRAM |
| RAM | 8 Go | 16 Go |
| Espace disque | 5 Go | 20 Go (avec CARLA) |

---

## 🚀 Installation et déploiement

### Étape 1 : Cloner / accéder au projet

```bash
cd "C:\Users\1\Documents\Deep Learning Training M2\TP5"
```

### Étape 2 : Créer un environnement virtuel (recommandé)

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Étape 3 : Installer les dépendances

```bash
pip install torch torchvision torchsummary
pip install numpy pandas matplotlib seaborn plotly
pip install opencv-python Pillow albumentations
pip install scikit-learn tqdm
pip install jupyter jupyterlab ipywidgets
```

Ou en une seule commande :

```bash
pip install -r requirements.txt
```

### Étape 4 : Installer CARLA (optionnel)

CARLA n'est nécessaire que pour les notebooks 02 et 08. Les notebooks 03 à 07
fonctionnent avec des données simulées.

```bash
# Installer le client Python CARLA
pip install carla==0.9.15

# Télécharger le simulateur CARLA depuis :
# https://github.com/carla-simulator/carla/releases/tag/0.9.15
# Extraire dans C:\CARLA (ou un dossier de votre choix)
```

### Étape 5 : Vérifier l'installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__} - CUDA: {torch.cuda.is_available()}')"
python -c "import albumentations; print(f'Albumentations {albumentations.__version__}')"
python -c "import cv2; print(f'OpenCV {cv2.__version__}')"
```

---

## 📓 Guide d'utilisation des notebooks

### Lancer Jupyter Lab

```bash
cd notebooks
jupyter lab
```

Jupyter Lab s'ouvre dans le navigateur. Les notebooks sont dans le panneau de gauche.

### Ordre d'exécution

Les notebooks doivent être exécutés **dans l'ordre** car chaque notebook
dépend des résultats du précédent :

#### 📘 Notebook 01 — Setup Environnement
- **But** : Vérifier que tout est installé (Python, PyTorch, GPU, CARLA)
- **Action** : Exécuter toutes les cellules (`Shift+Enter` ou menu `Run > Run All Cells`)
- **Résultat attendu** : Tableau récapitulatif avec tous les ✅

#### 📘 Notebook 02 — Collecte de données
- **But** : Générer les données d'entraînement
- **Deux options** :
  - **Option A** (avec CARLA) : Lancer `CarlaUE4.exe`, puis exécuter les cellules CARLA
  - **Option B** (sans CARLA) : Exécuter la cellule `generate_simulated_data()` pour créer 3000 images simulées
- **Résultat attendu** : Dossier `data/raw/` contenant les images et `driving_log.csv`

#### 📘 Notebook 03 — Exploration des données (EDA)
- **But** : Analyser les distributions, détecter les déséquilibres
- **Prérequis** : Avoir exécuté le Notebook 02 (données générées)
- **Résultat attendu** : Graphiques dans `results/figures/` (histogrammes, corrélations)

#### 📘 Notebook 04 — Prétraitement et augmentation
- **But** : Préparer les données pour l'entraînement (crop, resize, augmentation)
- **Résultat attendu** : DataLoaders PyTorch prêts, visualisation des augmentations

#### 📘 Notebook 05 — Architecture du modèle
- **But** : Comprendre le CNN NVIDIA E2E couche par couche
- **Résultat attendu** : Résumé du modèle, feature maps visualisées

#### 📘 Notebook 06 — Entraînement
- **But** : Entraîner le modèle (30 époques par défaut)
- **Durée** : ~5 min (GPU) ou ~30 min (CPU) avec données simulées
- **Résultat attendu** : Modèle sauvegardé dans `models/checkpoints/best_model.pth`

#### 📘 Notebook 07 — Évaluation des performances
- **But** : Mesurer MSE, RMSE, MAE, R² sur le jeu de test
- **Prérequis** : Avoir exécuté le Notebook 06 (modèle entraîné)
- **Résultat attendu** : Tableau de métriques, scatter plots, distribution d'erreurs

#### 📘 Notebook 08 — Simulation CARLA
- **But** : Déployer le modèle entraîné dans CARLA
- **Prérequis** : CARLA en cours d'exécution + modèle entraîné
- **Résultat attendu** : Le véhicule conduit de manière autonome dans le simulateur

---

## 🧪 Tests et vérification

### Test rapide du pipeline (sans notebook)

```bash
cd "C:\Users\1\Documents\Deep Learning Training M2\TP5"

# Test 1 : Vérifier les imports
python -c "import sys; sys.path.insert(0,'src'); from model import get_model; print('Imports OK')"

# Test 2 : Vérifier le modèle
python -c "
import sys; sys.path.insert(0,'src')
import torch
from model import get_model
model = get_model('nvidia')
x = torch.randn(1, 3, 66, 200)
out = model(x)
print(f'Model OK - Input: {x.shape} -> Output: {out.shape}')
print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
"

# Test 3 : Vérifier le dataset simulé
python -c "
import sys; sys.path.insert(0,'src')
from dataset import create_simulated_dataloaders
train_loader, val_loader, test_loader = create_simulated_dataloaders(100, 8)
images, labels = next(iter(train_loader))
print(f'Dataset OK - Batch: {images.shape}, Labels: {labels.shape}')
"

# Test 4 : Mini-entraînement (2 époques)
python -c "
import sys; sys.path.insert(0,'src')
import torch
from model import get_model
from dataset import create_simulated_dataloaders
from train import train_model
model = get_model('nvidia')
train_loader, val_loader, _ = create_simulated_dataloaders(100, 8)
config = {'device':'cpu','epochs':2,'lr':1e-3,'patience':5,'save_dir':'models/checkpoints'}
history = train_model(model, train_loader, val_loader, config)
print(f'Training OK - Final loss: {history[\"val_loss\"][-1]:.4f}')
"
```

### Résultats attendus des tests

```
Test 1 : Imports OK
Test 2 : Model OK - Input: torch.Size([1, 3, 66, 200]) -> Output: torch.Size([1, 2])
         Params: 252,702
Test 3 : Dataset OK - Batch: torch.Size([8, 3, 66, 200]), Labels: torch.Size([8, 2])
Test 4 : Training OK - Final val loss: ~0.07-0.10
```

> **Tous les tests ont été validés le 09/05/2026.**

---

## 🔧 Dépannage

| Problème | Solution |
|----------|----------|
| `ModuleNotFoundError: albumentations` | `pip install albumentations` |
| `CUDA not available` | Installer les drivers NVIDIA + CUDA Toolkit |
| CARLA ne se connecte pas | Vérifier que `CarlaUE4.exe` tourne sur le port 2000 |
| `UserWarning: var_limit` | Warning bénin d'Albumentations, ignorable |
| Images trop sombres/claires | Ajuster les paramètres d'augmentation dans `dataset.py` |

---

## 📚 Références

1. Bojarski et al. (2016). *End to End Learning for Self-Driving Cars.* NVIDIA. arXiv:1604.07316
2. Dosovitskiy et al. (2017). *CARLA: An Open Urban Driving Simulator.* CoRL.
3. Codevilla et al. (2018). *End-to-End Driving via Conditional Imitation Learning.* ICRA.
4. He et al. (2015). *Delving Deep into Rectifiers (Kaiming Init).* ICCV.
