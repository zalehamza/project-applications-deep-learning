"""
Fonctions d'evaluation des performances du modele.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


@torch.no_grad()
def evaluate_model(model, test_loader, device='cuda'):
    """Evalue le modele sur le jeu de test."""
    model.eval()
    model = model.to(device)
    all_preds, all_labels = [], []
    
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        all_preds.append(outputs.cpu().numpy())
        all_labels.append(labels.numpy())
    
    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    metrics = {}
    for i, name in enumerate(['steering', 'throttle']):
        y_true = labels[:, i]
        y_pred = preds[:, i]
        metrics[f'{name}_mse'] = mean_squared_error(y_true, y_pred)
        metrics[f'{name}_rmse'] = np.sqrt(metrics[f'{name}_mse'])
        metrics[f'{name}_mae'] = mean_absolute_error(y_true, y_pred)
        metrics[f'{name}_r2'] = r2_score(y_true, y_pred)
    
    return metrics, preds, labels


def plot_training_history(history, save_path=None):
    """Trace les courbes d'apprentissage."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Historique d'entrainement", fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss totale
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_title('Loss Totale (MSE)')
    axes[0, 0].set_xlabel('Epoque')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Steering Loss
    axes[0, 1].plot(epochs, history['train_steering_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, history['val_steering_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 1].set_title('Steering Loss')
    axes[0, 1].set_xlabel('Epoque')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # MAE
    axes[1, 0].plot(epochs, history['val_steering_mae'], 'g-', label='Steering MAE', linewidth=2)
    axes[1, 0].plot(epochs, history['val_throttle_mae'], 'm-', label='Throttle MAE', linewidth=2)
    axes[1, 0].set_title('MAE sur la Validation')
    axes[1, 0].set_xlabel('Epoque')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning Rate
    axes[1, 1].plot(epochs, history['lr'], 'k-', linewidth=2)
    axes[1, 1].set_title('Learning Rate (Cosine Annealing)')
    axes[1, 1].set_xlabel('Epoque')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_predictions_vs_actual(preds, labels, save_path=None):
    """Scatter plot predictions vs valeurs reelles."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = ['Steering', 'Throttle']
    colors = ['#2196F3', '#FF5722']
    
    for i, (name, color) in enumerate(zip(names, colors)):
        ax = axes[i]
        ax.scatter(labels[:, i], preds[:, i], alpha=0.3, s=10, color=color)
        
        # Ligne ideale y=x
        lims = [min(labels[:, i].min(), preds[:, i].min()),
                max(labels[:, i].max(), preds[:, i].max())]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='Ideal (y=x)')
        
        r2 = r2_score(labels[:, i], preds[:, i])
        ax.set_title(f'{name} - Predictions vs Reel (R2={r2:.4f})')
        ax.set_xlabel('Valeur Reelle')
        ax.set_ylabel('Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_error_distribution(preds, labels, save_path=None):
    """Distribution des erreurs de prediction."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = ['Steering', 'Throttle']
    
    for i, name in enumerate(names):
        errors = preds[:, i] - labels[:, i]
        ax = axes[i]
        ax.hist(errors, bins=50, alpha=0.7, color='steelblue', edgecolor='white')
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        ax.axvline(errors.mean(), color='orange', linestyle='-', linewidth=2,
                   label=f'Moyenne={errors.mean():.4f}')
        ax.set_title(f'Distribution Erreurs - {name}')
        ax.set_xlabel('Erreur (pred - reel)')
        ax.set_ylabel('Frequence')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def print_metrics_table(metrics):
    """Affiche un tableau formate des metriques."""
    print("\n" + "=" * 55)
    print(f"{'Metrique':<25} {'Steering':>12} {'Throttle':>12}")
    print("=" * 55)
    for metric_type in ['mse', 'rmse', 'mae', 'r2']:
        s_val = metrics[f'steering_{metric_type}']
        t_val = metrics[f'throttle_{metric_type}']
        label = metric_type.upper()
        print(f"{label:<25} {s_val:>12.6f} {t_val:>12.6f}")
    print("=" * 55)
