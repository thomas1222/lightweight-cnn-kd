import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    torch.manual_seed(seed)  #Model Initialization(weight)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)  #current GPU
        torch.cuda.manual_seed_all(seed) #Multi GPU which I can't afford

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False