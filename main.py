import os
import logging
from collections import defaultdict
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import torch.nn as nn

from config import Config, set_seeds, MODELS
from database import load_metadata, create_loaders
from train import train_fold
from test import evaluate, save_results

def main():
    set_seeds()
    
    # Setup experiment dir
    os.makedirs(Config.BASE_RESULTS_DIR, exist_ok=True)
    exp_dir = os.path.join(Config.BASE_RESULTS_DIR, f"exp_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(exp_dir)
    
    logging.basicConfig(level=logging.INFO, handlers=[
        logging.FileHandler(os.path.join(exp_dir, 'log.txt')),
        logging.StreamHandler()
    ])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")
    
    # Load data
    patient_df, all_data = load_metadata()
    logging.info(f"Loaded {len(all_data)} images from {len(patient_df)} patients")
    
    # Generate and save the split protocol (reproducible due to fixed seed)
    skf = StratifiedKFold(n_splits=Config.N_SPLITS, shuffle=True, random_state=Config.SEED)
    protocol_df = pd.DataFrame(index=patient_df['patient_id'])
    
    for fold, (train_val_idx, test_idx) in enumerate(skf.split(patient_df['patient_id'], patient_df['label']), 1):
        train_val_ids = patient_df.iloc[train_val_idx]['patient_id'].values
        test_ids = patient_df.iloc[test_idx]['patient_id'].values
        protocol_df[f'Fold_{fold}_Role'] = 'Train/Val'
        protocol_df.loc[test_ids, f'Fold_{fold}_Role'] = 'Test'
    
    # Save the generated protocol
    protocol_df.to_csv(os.path.join(exp_dir, 'data_split_protocol.csv'))
    logging.info(f"Split protocol saved to {os.path.join(exp_dir, 'data_split_protocol.csv')}")
    
    # NOTE: Our paper's specific split is available in the repository root as 'data_split_protocol.csv'
    # To reproduce our exact results, replace the generated protocol with that file
    
    # Cross-validation using generated splits
    all_results = defaultdict(list)
    criterion = nn.CrossEntropyLoss(weight=Config.get_class_weights().to(device))
    
    for fold in range(1, Config.N_SPLITS + 1):
        logging.info(f"\nFOLD {fold}/{Config.N_SPLITS}")
        
        # Get split from generated protocol
        train_val_ids = patient_df[protocol_df[f'Fold_{fold}_Role'] == 'Train/Val']['patient_id'].values
        test_ids = patient_df[protocol_df[f'Fold_{fold}_Role'] == 'Test']['patient_id'].values
        
        # Further split train/val
        train_ids, val_ids = train_test_split(
            train_val_ids, test_size=0.2, random_state=Config.SEED,
            stratify=patient_df.set_index('patient_id').loc[train_val_ids]['label']
        )
        
        train_data = [d for d in all_data if d['patient_id'] in train_ids]
        val_data = [d for d in all_data if d['patient_id'] in val_ids]
        test_data = [d for d in all_data if d['patient_id'] in test_ids]
        
        train_loader, val_loader, test_loader = create_loaders(
            train_data, val_data, test_data, Config.BATCH_SIZE, Config.IMG_SIZE)
        
        # Train each model
        for model_name, model_fn in MODELS.items():
            logging.info(f"\nTraining {model_name}")
            
            fold_dir = os.path.join(exp_dir, model_name, f"fold_{fold}")
            os.makedirs(fold_dir, exist_ok=True)
            
            model = model_fn()
            trained_model, history = train_fold(model, train_loader, val_loader, device, fold_dir, fold)
            history.to_csv(os.path.join(fold_dir, 'history.csv'), index=False)
            
            test_metrics, preds = evaluate(trained_model, test_loader, device, criterion, return_preds=True)
            save_results(model_name, fold, fold_dir, preds, test_metrics)
            all_results[model_name].append(test_metrics)
            
            logging.info(f"Test - Acc: {test_metrics['accuracy']:.3f}, AUC: {test_metrics['auc']:.3f}")
    
    # Summary
    summary = []
    for model_name, metrics_list in all_results.items():
        df = pd.DataFrame(metrics_list)
        summary.append({
            'Model': model_name,
            'AUC_mean': df['auc'].mean(),
            'AUC_std': df['auc'].std(),
            'Acc_mean': df['accuracy'].mean()
        })
    
    pd.DataFrame(summary).sort_values('AUC_mean', ascending=False).to_csv(
        os.path.join(exp_dir, 'summary.csv'), index=False)
    logging.info(f"\nResults saved in {exp_dir}")

if __name__ == "__main__":
    main()