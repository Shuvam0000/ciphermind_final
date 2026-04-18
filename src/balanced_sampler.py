"""
Balanced sampler for oversampling hard classes.
Targets RC4, ChaCha20, Gzip_AES with 3x sampling rate.
"""
import torch
from torch.utils.data import Sampler
import numpy as np


class BalancedClassSampler(Sampler):
    """
    Oversample hard classes to improve their representation.
    
    Hard classes (weight=3.0): RC4, ChaCha20, Gzip_AES
    Medium classes (weight=1.5): AES, Affine, Caesar, Substitution
    Easy classes (weight=1.0): all others
    """
    def __init__(self, labels, class_names):
        self.labels = labels
        self.class_names = class_names
        
        # Define weights per class
        hard_classes = {"RC4", "ChaCha20", "Gzip_AES"}
        medium_classes = {"AES", "Affine", "Caesar", "Substitution"}
        
        self.weights = []
        for label in labels:
            class_name = class_names[int(label)]
            if class_name in hard_classes:
                self.weights.append(3.0)
            elif class_name in medium_classes:
                self.weights.append(1.5)
            else:
                self.weights.append(1.0)
        
        self.weights = torch.DoubleTensor(self.weights)
        self.num_samples = len(self.weights)
    
    def __iter__(self):
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True).tolist())
    
    def __len__(self):
        return self.num_samples
