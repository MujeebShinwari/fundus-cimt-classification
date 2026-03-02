import os
import json
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image

class FundusDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform
    
    def __len__(self): 
        return len(self.data_list)
    
    def __getitem__(self, idx):
        item = self.data_list[idx]
        try:
            image = Image.open(item["img_path"]).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, item["label"]
        except:
            return None

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return torch.utils.data.dataloader.default_collate(batch) if batch else (torch.Tensor(), torch.Tensor())

def get_transforms(img_size):
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return train_tf, val_tf

def create_loaders(train_data, val_data, test_data, batch_size, img_size):
    train_tf, val_tf = get_transforms(img_size)
    num_workers = min(os.cpu_count()//2, 8) if os.cpu_count() else 1
    
    train_loader = DataLoader(FundusDataset(train_data, train_tf), batch_size=batch_size, 
                            shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(FundusDataset(val_data, val_tf), batch_size=batch_size, 
                          shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    test_loader = DataLoader(FundusDataset(test_data, val_tf), batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    return train_loader, val_loader, test_loader

def load_metadata():
    with open(Config.METADATA_PATH) as f:
        metadata = json.load(f)
    
    patient_df = pd.DataFrame([(pid, d['label']) for pid, d in metadata.items()], 
                            columns=['patient_id', 'label'])
    
    all_data = []
    for pid, pdata in metadata.items():
        for eye in ['left_eye', 'right_eye']:
            if eye in pdata and pdata[eye]:
                img_path = os.path.join(Config.RAW_IMAGE_DIR, pdata[eye])
                if os.path.exists(img_path):
                    all_data.append({'patient_id': pid, 'img_path': img_path, 'label': pdata['label']})
    
    return patient_df, all_data