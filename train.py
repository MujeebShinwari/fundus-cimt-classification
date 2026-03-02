import os
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from config import Config
from test import evaluate

def train_fold(model, train_loader, val_loader, device, fold_dir, fold_num):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=Config.get_class_weights().to(device))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)

    best_val_auc, patience = 0, 0
    history = []
    
    for epoch in range(Config.EPOCHS):
        # Train
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Fold {fold_num} Epoch {epoch+1}", leave=False)
        for images, labels in pbar:
            if images.nelement() == 0: continue
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        
        # Validate
        val_metrics = evaluate(model, val_loader, device, criterion)
        val_auc = val_metrics['auc']
        scheduler.step(val_auc)
        
        history.append({'epoch': epoch+1, 'train_loss': train_loss/len(train_loader.dataset),
                       **{f'val_{k}': v for k, v in val_metrics.items()}})
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience = 0
            torch.save(model.state_dict(), os.path.join(fold_dir, "best_model.pth"))
        else:
            patience += 1
            if patience >= Config.EARLY_STOPPING_PATIENCE:
                break
    
    model.load_state_dict(torch.load(os.path.join(fold_dir, "best_model.pth")))
    return model, pd.DataFrame(history)