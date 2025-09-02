
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from model import *
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset


class TwoCropTransform:
    """Create two crops of the same image"""
    def __init__(self, transform1, transform2):
        self.transform1 = transform1
        self.transform2 = transform2

    def __call__(self, x):
        return [self.transform1(x), self.transform2(x)]


def config(dataset, bs):
    if dataset == 'orl':
        transform1 = transforms.Compose([
            transforms.Resize((112, 112)),
            # transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4418, 0.4418, 0.4418],
                std=[0.1932, 0.1932, 0.1932]
            )
        ])

        transform2 = transforms.Compose([
            transforms.RandomResizedCrop(112, scale=(0.4, 1.0)),
            # transforms.Grayscale(num_output_channels=1),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4418, 0.4418, 0.4418],
                std=[0.1932, 0.1932, 0.1932]
            )
        ])
        bs = bs
        n = 400
        path = '\dataset\orl'
        dataset = ImageFolder(path, transform=TwoCropTransform(transform1, transform2))
        alpha = 0.2
        dim = 3
        ro = 1
        t = 0.2
        M = 250
        optim = 'sgd'
        orl_ckp_path = 'resnet18_face112.pth'

    elif dataset == 'coil100':
        transform1 = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.3073, 0.2593, 0.2063],
                std=[0.2691, 0.2178, 0.1962]
            )
        ])

        transform2 = transforms.Compose([
            transforms.RandomResizedCrop(128, scale=(0.4, 1.0)),
            transforms.RandomGrayscale(p=0.2),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.3073, 0.2593, 0.2063],
                std=[0.2691, 0.2178, 0.1962]
            )
        ])
        bs = bs
        n = 7200
        path = '\dataset\coil-100'
        dataset = ImageFolder(path, transform=TwoCropTransform(transform1, transform2))
        alpha = 0.04
        dim = 12
        ro = 8
        t = 0.07
        M = 300
        optim = 'adam'
        orl_ckp_path = None

    shuffled_indices = np.random.permutation(len(dataset))
    dataset = Subset(dataset, shuffled_indices)

    dataloader = DataLoader(dataset, batch_size=bs, shuffle=False)

    return dataloader, n, alpha, dim, ro, t, M, optim, orl_ckp_path