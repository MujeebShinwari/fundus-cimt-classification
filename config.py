import os
import torch
import random
import numpy as np

class Config:
    # Paths
    DATA_ROOT = "../data/"
    RAW_IMAGE_DIR = os.path.join(DATA_ROOT, "raw")
    METADATA_PATH = os.path.join(DATA_ROOT, "data_info.json")
    BASE_RESULTS_DIR = "./results/"
    RETFOUND_PATH = "../RETFound_mae_natureCFP.pth"
    
    # Dataset stats (from Figshare)
    N_NORMAL, N_THICKENED = 849, 2054
    
    # Training params
    SEED = 42
    EPOCHS = 25
    IMG_SIZE = 224
    BATCH_SIZE = 16
    LR = 1e-5
    WEIGHT_DECAY = 1e-5
    EARLY_STOPPING_PATIENCE = 10
    N_SPLITS = 5
    
    @classmethod
    def get_class_weights(cls):
        total = cls.N_NORMAL + cls.N_THICKENED
        return torch.tensor([total/(2*cls.N_NORMAL), total/(2*cls.N_THICKENED)])

def set_seeds():
    random.seed(Config.SEED)
    np.random.seed(Config.SEED)
    torch.manual_seed(Config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.SEED)

# Models
def get_retfound(num_classes=2):
    import timm
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=num_classes)
    checkpoint = torch.load(Config.RETFOUND_PATH, map_location='cpu')
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint.get('model', checkpoint).items()}
    model.load_state_dict(state_dict, strict=False)
    return model

def get_resnet18(num_classes=2):
    import timm
    return timm.create_model("resnet18", pretrained=True, num_classes=num_classes)

def get_convnext(num_classes=2):
    import timm
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=num_classes)

def get_dinov2(num_classes=2):
    import timm
    return timm.create_model("vit_base_patch16_224.dino", pretrained=True, num_classes=num_classes)

def get_efficientnet(num_classes=2):
    import timm
    return timm.create_model("efficientnet_b3", pretrained=True, num_classes=num_classes)

MODELS = {
    "RetFound": get_retfound,
    "ResNet18": get_resnet18,
    "ConvNeXt": get_convnext,
    "DINOv2": get_dinov2,
    "EfficientNet": get_efficientnet
}