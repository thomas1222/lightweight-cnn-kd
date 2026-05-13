from .deepcnn import DeepCNN #.代表當前資料夾(relative import)
from .ResNet import build_resnet18
from .lightcnn import LightCNN

def build_model(model_name: str, num_classes: int=10):
    if model_name == "deepcnn":
        return DeepCNN(num_classes=num_classes)
    
    elif model_name == "resnet18":
        return build_resnet18(num_classes=num_classes)

    elif model_name == "lightcnn":
        return LightCNN(num_classes=num_classes)

    raise ValueError(f"Unknown model name: {model_name}")
