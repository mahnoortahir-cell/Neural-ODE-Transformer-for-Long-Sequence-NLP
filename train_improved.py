# train_improved_fast_v2.py
import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.ode_transformer_attnnode import ODEAttnTransformer

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET = "wikitext"
DATASET_CONFIG = "wikitext-103-v1"
TOKENIZER_NAME = "gpt2"

SEQ_LEN = 256
BATCH_SIZE = 4
GRAD_ACCUM = 4
EPOCHS = 2
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 200
MAX_GRAD_NORM = 1.0

D_MODEL = 256
N_LAYERS = 4
N_HEADS = 8
MAX_LEN = SEQ_LEN

CHECKPOINT_DIR = "checkpoints_improved"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

PRINT_EVERY = 50

# ----------------------------
# Utilities
# ----------------------------
def save_checkpoint(state, path):
    torch.save(state, path)
    print(f"Saved checkpoint: {path}")

def compute_perplexity(loss):
    return math.exp(loss) if loss < 1000 else float("inf")

# ----------------------------
# Dataset preparation
# ----------------------------
print("Device:", DEVICE)
print(f"Loading dataset: {DATASET} {DATASET_CONFIG}")
raw_ds = load_dataset(DATASET, DATASET_CONFIG)

print("Loading tokenizer:", TOKENIZER_NAME)
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})

vocab_size = tokenizer.vocab_size if tokenizer.vocab_size is not None else tokenizer.get_vocab_size()
print("Vocab size:", vocab_size)

def tokenize_batch(examples):
    return tokenizer(examples["text"], return_attention_mask=False)

print("Tokenizing dataset...")
tokenized = raw_ds.map(tokenize_batch, batched=True, remove_columns=raw_ds["train"].column_names)

def group_texts(examples):
    concatenated = sum(examples["input_ids"], [])
    total_len = (len(concatenated) // SEQ_LEN) * SEQ_LEN
    result = {"input_ids": [concatenated[i:i + SEQ_LEN] for i in range(0, total_len, SEQ_LEN)]}
    return result

lm_datasets = tokenized.map(group_texts, batched=True)
lm_datasets.set_format(type="torch", columns=["input_ids"])

train_dataset = lm_datasets["train"]
valid_dataset = lm_datasets["validation"]

def collate_fn(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    labels = input_ids.clone()
    return {"input_ids": input_ids, "labels": labels}

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, drop_last=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ----------------------------
# Build model
# ----------------------------
print("Building ODE Transformer...")
model = ODEAttnTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    n_layers=N_LAYERS,
    n_heads=N_HEADS,
    max_len=MAX_LEN
)
model.to(DEVICE)

# ----------------------------
# Optimizer, scheduler, AMP
# ----------------------------
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

total_training_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
warmup_steps = min(WARMUP_STEPS, total_training_steps)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps
)

scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

# ----------------------------
# Training loop
# ----------------------------
train_losses, val_losses, val_ppls = [], [], []
best_val_ppl = float("inf")
global_step = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch}", unit="batch")

    optimizer.zero_grad()
    for step, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss_value = loss.item()

        # gradient accumulation
        (scaler.scale(loss / GRAD_ACCUM) if scaler is not None else (loss / GRAD_ACCUM)).backward()
        epoch_loss += loss_value

        if step % GRAD_ACCUM == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        if step % PRINT_EVERY == 0 or step == len(train_loader):
            avg_loss = epoch_loss / step
            pbar.set_postfix({"avg_loss": f"{avg_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})
        pbar.update(1)

    pbar.close()
    train_losses.append(epoch_loss / len(train_loader))

    # Validation
    model.eval()
    val_loss = 0.0
    val_tokens = 0
    with torch.no_grad():
        for batch in tqdm(valid_loader, desc="Valid", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            val_loss += loss.item() * input_ids.size(0) * input_ids.size(1)
            val_tokens += input_ids.size(0) * input_ids.size(1)

    avg_val_loss = val_loss / val_tokens
    val_ppl = compute_perplexity(avg_val_loss)
    val_losses.append(avg_val_loss)
    val_ppls.append(val_ppl)

    print(f"Epoch {epoch} completed. Train loss: {train_losses[-1]:.4f}, Val loss: {avg_val_loss:.4f}, Val PPL: {val_ppl:.2f}")

    # Save checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"ckpt-epoch{epoch}-ppl{int(val_ppl)}.pt")
    save_checkpoint({
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "val_ppl": val_ppl
    }, ckpt_path)

    if val_ppl < best_val_ppl:
        best_val_ppl = val_ppl
        best_path = os.path.join(CHECKPOINT_DIR, "best.pt")
        save_checkpoint({
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "val_ppl": val_ppl
        }, best_path)
        print(f"New best model saved (ppl {val_ppl:.2f})")

# ----------------------------
# Plot results
# ----------------------------
plt.figure(figsize=(8,5))
plt.plot(range(1, EPOCHS+1), train_losses, label="Train Loss")
plt.plot(range(1, EPOCHS+1), val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train/Validation Loss")
plt.legend()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(range(1, EPOCHS+1), val_ppls, label="Validation PPL")
plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.title("Validation Perplexity")
plt.legend()
plt.show()

print("Training finished.")
