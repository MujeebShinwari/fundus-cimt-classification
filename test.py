import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

@torch.no_grad()
def evaluate(model, loader, device, criterion, return_preds=False):
    model.eval()
    preds, labels, probs = [], [], []
    loss = 0
    
    for images, labels_batch in loader:
        if images.nelement() == 0: continue
        images, labels_batch = images.to(device), labels_batch.to(device)
        outputs = model(images)
        loss += criterion(outputs, labels_batch).item() * images.size(0)
        
        probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
        preds.extend(outputs.argmax(dim=1).cpu().numpy())
        labels.extend(labels_batch.cpu().numpy())
    
    metrics = {
        'loss': loss/len(labels),
        'accuracy': accuracy_score(labels, preds),
        'auc': roc_auc_score(labels, probs) if len(np.unique(labels))>1 else 0.5
    }
    
    if return_preds:
        return metrics, pd.DataFrame({'true': labels, 'prob': probs, 'pred': preds})
    return metrics

def save_results(model_name, fold, fold_dir, preds_df, metrics):
    preds_df.to_csv(os.path.join(fold_dir, 'predictions.csv'), index=False)
    
    # Confusion matrix
    cm = confusion_matrix(preds_df['true'], preds_df['pred'])
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal','Thickened'], yticklabels=['Normal','Thickened'])
    plt.title(f'{model_name} Fold {fold}')
    plt.savefig(os.path.join(fold_dir, 'confusion_matrix.png'))
    plt.close()
    
    # ROC curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(preds_df['true'], preds_df['prob'])
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC = {metrics["auc"]:.3f}')
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('FPR'), plt.ylabel('TPR'), plt.legend()
    plt.savefig(os.path.join(fold_dir, 'roc_curve.png'))
    plt.close()