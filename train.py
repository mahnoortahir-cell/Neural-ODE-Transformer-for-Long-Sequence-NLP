import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from models.ode_transformer_attnnode import ODEAttnTransformer
import math
import os
from tqdm import tqdm

##########################################
# CONFIG
##########################################

MODEL_DIM = 128
N_LAYERS = 2
N_HEADS = 4
SEQ_LEN = 256
BATCH_SIZE = 4
EPOCHS = 2
LR = 2e-4
CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


##########################################
# LOAD DATASET + TOKENIZER
##########################################

print("\nLoading WikiText-103...")
dataset = load_dataset("wikitext", "wikitext-2-v1")

print("Loading tokenizer (GPT-2 tokenizer)...")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token


##########################################
# DATASET CLASS FOR SEQ CHUNKING
##########################################

class LMSequenceDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_len=256):
        tokenized = tokenizer("\n\n".join(texts),
                              return_tensors="pt",
                              truncation=False,
                              padding=False)
        self.input_ids = tokenized["input_ids"][0]

        # cut into chunks of seq_len
        total_len = (len(self.input_ids) // seq_len) * seq_len
        self.input_ids = self.input_ids[:total_len]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.input_ids) // self.seq_len - 1

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len

        x = self.input_ids[start:end]
        y = self.input_ids[start + 1:end + 1]  # shifted by 1 (next token)
        return x, y


##########################################
# CREATE DATASETS
##########################################

print("Preparing datasets...")

train_data = LMSequenceDataset(dataset["train"]["text"], tokenizer, seq_len=SEQ_LEN)
valid_data = LMSequenceDataset(dataset["validation"]["text"], tokenizer, seq_len=SEQ_LEN)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE)


##########################################
# BUILD MODEL
##########################################

print("\nBuilding ODE Transformer...")
model = ODEAttnTransformer(
    vocab_size=tokenizer.vocab_size,
    d_model=MODEL_DIM,
    n_layers=N_LAYERS,
    n_heads=N_HEADS,
    max_len=SEQ_LEN
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()


##########################################
# TRAIN LOOP
##########################################

def evaluate():
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(
                logits.view(-1, logits.size(-1)),
                y.view(-1)
            )
            losses.append(loss.item())

    ppl = math.exp(sum(losses) / len(losses))
    return ppl


print("\nSTARTING TRAINING...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0

    pbar = tqdm(train_loader)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_description(f"Epoch {epoch} | Loss: {total_loss/(len(pbar)+1):.4f}")

    # Validation
    val_ppl = evaluate()
    print(f"\nEpoch {epoch} completed. Validation Perplexity: {val_ppl:.2f}")

    # Save checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}\n")

print("\nTraining Finished.")
