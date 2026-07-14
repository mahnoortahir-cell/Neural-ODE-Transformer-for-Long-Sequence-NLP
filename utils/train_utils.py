# utils/train_utils.py

import torch
from torch.utils.data import DataLoader
from utils.dataset import collate_batch


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    loss_fn = torch.nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out.transpose(1, 2), y)  # shape correction for LM
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    loss_fn = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out.transpose(1, 2), y)
            total_loss += loss.item()

    return total_loss / len(loader)
