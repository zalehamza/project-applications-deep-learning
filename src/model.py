"""
Architecture du modele CNN pour la conduite autonome.

Basee sur l'architecture NVIDIA End-to-End Learning (Bojarski et al., 2016).
Le modele prend en entree une image de la camera frontale (200x66x3)
et predit les commandes de conduite : angle de direction (steering) et acceleration (throttle).

Reference:
    Bojarski, M., et al. (2016). End to End Learning for Self-Driving Cars. arXiv:1604.07316
"""

import torch
import torch.nn as nn


class NvidiaE2ENet(nn.Module):
    """
    Architecture NVIDIA End-to-End pour la conduite autonome.
    
    Pipeline:
        Image (200x66x3) -> 5 Conv2D -> Flatten -> 4 Dense -> Output (steering, throttle)
    
    Innovations par rapport au papier original:
        - BatchNormalization apres chaque convolution (stabilite)
        - Dropout pour la regularisation
        - Sortie multi-taches (steering + throttle)
    """
    
    def __init__(self, num_outputs=2, dropout_rate=0.5):
        """
        Args:
            num_outputs (int): Nombre de sorties (2 = steering + throttle)
            dropout_rate (float): Taux de dropout pour la regularisation
        """
        super(NvidiaE2ENet, self).__init__()
        
        # ============================================
        # Bloc Convolutionnel
        # ============================================
        # Les 3 premieres couches utilisent des filtres 5x5 avec stride=2
        # pour reduire la dimension spatiale progressivement
        self.conv_block = nn.Sequential(
            # Conv1: 3 -> 24 filtres, 5x5, stride 2
            # Input: (3, 66, 200) -> Output: (24, 31, 98)
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            
            # Conv2: 24 -> 36 filtres, 5x5, stride 2
            # Output: (36, 14, 47)
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            
            # Conv3: 36 -> 48 filtres, 5x5, stride 2
            # Output: (48, 5, 22)
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            
            # Conv4: 48 -> 64 filtres, 3x3
            # Output: (64, 3, 20)
            nn.Conv2d(48, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Conv5: 64 -> 64 filtres, 3x3
            # Output: (64, 1, 18)
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # ============================================
        # Bloc Fully Connected
        # ============================================
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            
            # FC1: 64*1*18 = 1152 -> 100
            nn.Linear(64 * 1 * 18, 100),
            nn.ReLU(inplace=True),
            
            # FC2: 100 -> 50
            nn.Linear(100, 50),
            nn.ReLU(inplace=True),
            
            # FC3: 50 -> 10
            nn.Linear(50, 10),
            nn.ReLU(inplace=True),
            
            # Sortie: steering + throttle
            nn.Linear(10, num_outputs),
        )
        
        # Initialisation des poids (Kaiming/He)
        self._initialize_weights()
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x (torch.Tensor): Batch d'images, shape (B, 3, 66, 200)
            
        Returns:
            torch.Tensor: Predictions [steering, throttle], shape (B, 2)
        """
        x = self.conv_block(x)
        x = self.fc_block(x)
        return x
    
    def _initialize_weights(self):
        """Initialisation Kaiming He pour les couches avec ReLU."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)


class ImprovedDrivingNet(nn.Module):
    """
    Version amelioree du reseau avec:
    - Connexions residuelles
    - Attention spatiale
    - Branches separees pour steering et throttle
    """
    
    def __init__(self, dropout_rate=0.3):
        super(ImprovedDrivingNet, self).__init__()
        
        # Encodeur (backbone)
        self.encoder = nn.Sequential(
            self._conv_block(3, 32, kernel_size=5, stride=2),
            self._conv_block(32, 64, kernel_size=5, stride=2),
            self._conv_block(64, 128, kernel_size=3, stride=2),
            self._conv_block(128, 256, kernel_size=3, stride=1),
        )
        
        # Attention spatiale
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Tete commune
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )
        
        # Branche steering
        self.steering_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh()  # steering entre -1 et 1
        )
        
        # Branche throttle
        self.throttle_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()  # throttle entre 0 et 1
        )
    
    def _conv_block(self, in_ch, out_ch, kernel_size, stride):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        features = self.encoder(x)
        
        # Attention spatiale
        att = self.spatial_attention(features)
        features = features * att
        
        # Tete commune
        shared = self.shared_fc(features)
        
        # Branches separees
        steering = self.steering_head(shared)
        throttle = self.throttle_head(shared)
        
        return torch.cat([steering, throttle], dim=1)


from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class PerceptionNet(nn.Module):
    """
    Modele de detection d'objets pour le module de perception.
    Base sur Faster R-CNN MobileNet V3 pour un bon compromis precision/vitesse.
    """
    def __init__(self, num_classes=12):
        super(PerceptionNet, self).__init__()
        # Charger le modele pre-entraine
        self.model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)
        
        # Remplacer la tete de classification
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(self, images, targets=None):
        return self.model(images, targets)


def get_model(model_name='nvidia', **kwargs):
    """
    Factory function pour creer un modele.
    
    Args:
        model_name (str): 'nvidia', 'improved' ou 'perception'
        
    Returns:
        nn.Module: Le modele instancie
    """
    models = {
        'nvidia': NvidiaE2ENet,
        'improved': ImprovedDrivingNet,
        'perception': PerceptionNet,
    }
    
    if model_name not in models:
        raise ValueError(f"Modele inconnu: {model_name}. Choix: {list(models.keys())}")
    
    return models[model_name](**kwargs)


if __name__ == '__main__':
    # Test rapide Driving
    model_drive = get_model('nvidia')
    dummy_drive = torch.randn(1, 3, 66, 200)
    out_drive = model_drive(dummy_drive)
    print(f"Driving Output: {out_drive.shape}")

    # Test rapide Perception
    model_percep = get_model('perception', num_classes=12)
    model_percep.eval()
    dummy_percep = [torch.randn(3, 320, 320)]
    with torch.no_grad():
        out_percep = model_percep(dummy_percep)
    print(f"Perception OK - Detections trouvees : {len(out_percep[0]['boxes'])}")
