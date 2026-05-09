"""
Fonctions d'entrainement pour le modele de conduite autonome.
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


class EarlyStopping:
    """Arrete l'entrainement si la validation ne s'ameliore plus."""
    
    def __init__(self, patience=10, min_delta=1e-4, save_path='best_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self._save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self._save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
    
    def _save_checkpoint(self, model):
        torch.save(model.state_dict(), self.save_path)


def train_one_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    """Entraine le modele pour une epoque."""
    model.train()
    running_loss = 0.0
    steering_loss_sum = 0.0
    throttle_loss_sum = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Losses individuelles pour le monitoring
        with torch.no_grad():
            s_loss = nn.MSELoss()(outputs[:, 0], labels[:, 0]).item()
            t_loss = nn.MSELoss()(outputs[:, 1], labels[:, 1]).item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        running_loss += loss.item()
        steering_loss_sum += s_loss
        throttle_loss_sum += t_loss
        num_batches += 1
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    if scheduler is not None:
        scheduler.step()
    
    return {
        'loss': running_loss / num_batches,
        'steering_loss': steering_loss_sum / num_batches,
        'throttle_loss': throttle_loss_sum / num_batches,
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Evalue le modele sur le jeu de validation."""
    model.eval()
    running_loss = 0.0
    steering_loss_sum = 0.0
    throttle_loss_sum = 0.0
    all_preds = []
    all_labels = []
    num_batches = 0
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        s_loss = nn.MSELoss()(outputs[:, 0], labels[:, 0]).item()
        t_loss = nn.MSELoss()(outputs[:, 1], labels[:, 1]).item()
        
        running_loss += loss.item()
        steering_loss_sum += s_loss
        throttle_loss_sum += t_loss
        num_batches += 1
        
        all_preds.append(outputs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # MAE par composante
    steering_mae = np.mean(np.abs(all_preds[:, 0] - all_labels[:, 0]))
    throttle_mae = np.mean(np.abs(all_preds[:, 1] - all_labels[:, 1]))
    
    return {
        'loss': running_loss / num_batches,
        'steering_loss': steering_loss_sum / num_batches,
        'throttle_loss': throttle_loss_sum / num_batches,
        'steering_mae': steering_mae,
        'throttle_mae': throttle_mae,
        'predictions': all_preds,
        'labels': all_labels,
    }


def train_model(model, train_loader, val_loader, config):
    """
    Boucle d'entrainement complete.
    
    Args:
        model: Le modele PyTorch
        train_loader: DataLoader d'entrainement
        val_loader: DataLoader de validation
        config: dict avec les hyperparametres
    
    Returns:
        dict: Historique d'entrainement
    """
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    epochs = config.get('epochs', 50)
    lr = config.get('lr', 1e-3)
    weight_decay = config.get('weight_decay', 1e-4)
    save_dir = config.get('save_dir', 'models/checkpoints')
    
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    early_stopping = EarlyStopping(
        patience=config.get('patience', 10),
        save_path=os.path.join(save_dir, 'best_model.pth')
    )
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_steering_loss': [], 'val_steering_loss': [],
        'train_throttle_loss': [], 'val_throttle_loss': [],
        'val_steering_mae': [], 'val_throttle_mae': [],
        'lr': [],
    }
    
    print(f"Entrainement sur {device} | {epochs} epoques | LR={lr}")
    print(f"Parametres: {sum(p.numel() for p in model.parameters()):,}")
    print("=" * 60)
    
    for epoch in range(epochs):
        t0 = time.time()
        
        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        
        # Log
        current_lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0
        
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_steering_loss'].append(train_metrics['steering_loss'])
        history['val_steering_loss'].append(val_metrics['steering_loss'])
        history['train_throttle_loss'].append(train_metrics['throttle_loss'])
        history['val_throttle_loss'].append(val_metrics['throttle_loss'])
        history['val_steering_mae'].append(val_metrics['steering_mae'])
        history['val_throttle_mae'].append(val_metrics['throttle_mae'])
        history['lr'].append(current_lr)
        
        print(f"Epoch [{epoch+1}/{epochs}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_metrics['loss']:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} | "
              f"Steer MAE: {val_metrics['steering_mae']:.4f} | "
              f"LR: {current_lr:.2e}")
        
        # Early stopping
        early_stopping(val_metrics['loss'], model)
        if early_stopping.should_stop:
            print(f"\nEarly stopping a l'epoque {epoch+1}")
            break
        
        # Sauvegarder un checkpoint periodique
        if (epoch + 1) % 10 == 0:
            path = os.path.join(save_dir, f'checkpoint_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics['loss'],
            }, path)
    
    # Charger le meilleur modele
    best_path = os.path.join(save_dir, 'best_model.pth')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, weights_only=True))
        print(f"\nMeilleur modele charge (val_loss={early_stopping.best_loss:.4f})")
    
    return history
