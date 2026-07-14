# train_real.py
import os
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from models.ode_transformer import ODETransformerLM
from utils import save_checkpoint, compute_perplexity, data_collator_lm

# ------------- CONFIG -------------
DATASET = "wikitext"    # options: "pg19", "wikitext", or any HF text dataset
DATASET_CONFIG = "wikitext-103-raw-v1"  # for wikitext
MODEL_SAVE_DIR = "./checkpoints/ode_transformer"
TOKENIZER_NAME = "gpt2"  # small fast tokenizer; change if needed
SEQ_LEN = 1024
BATCH_SIZE = 2          # set according to your GPU memory
EPOCHS = 3
LR = 5e-5
D_MODEL = 512
N_LAYERS = 4
N_HEADS = 8
MAX_LEN = SEQ_LEN
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRAD_ACCUM = 8          # gradient accumulation to simulate larger batch
SAVE_EVERY = 500        # save every N steps
# -----------------------------------

def prepare_tokenizer(tokenizer_name):
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    # ensure pad token exists
    if tok.pad_token is None:
        tok.add_special_tokens({'pad_token': '[PAD]'})
    return tok

def tokenize_function(examples, tokenizer):
    # examples is a dict with "text"
    return tokenizer(examples["text"], return_special_tokens_mask=False)

def group_texts(examples, seq_len):
    # concatenate and split into blocks of seq_len
    concatenated = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated['input_ids'])
    total_length = (total_length // seq_len) * seq_len
    result = {
        k: [t[i : i + seq_len] for i in range(0, total_length, seq_len)]
        for k, t in concatenated.items()
    }
    return result

def main():
    print("Device:", DEVICE)
    tokenizer = prepare_tokenizer(TOKENIZER_NAME)

    # Load dataset
    if DATASET == "pg19":
        dataset = load_dataset("pg19", "raw")
    elif DATASET == "wikitext":
        dataset = load_dataset(DATASET_CONFIG)
    else:
        dataset = load_dataset(DATASET)

    # Use train split text
    if "train" in dataset:
        raw_train = dataset["train"]
    else:
        # some datasets use 'text'
        raw_train = dataset['train']

    # Tokenize
    print("Tokenizing dataset (this may take some time)...")
    tokenized = raw_train.map(lambda ex: tokenizer(ex["text"]), batched=True, remove_columns=raw_train.column_names)
    # group into blocks of SEQ_LEN
    lm_dataset = tokenized.map(lambda ex: group_texts(ex, SEQ_LEN), batched=True)
    # the group_texts will produce 'input_ids' grouped; we keep that

    # Flatten dataset: now each example has 'input_ids' length SEQ_LEN
    # Build DataLoader
    def collate_fn(batch):
        # each item: {'input_ids': [list of lists] } because of grouping; ensure proper shape
        # sometimes grouped map returns lists inside; make robust
        flat = []
        for item in batch:
            if isinstance(item['input_ids'][0], list):
                for sub in item['input_ids']:
                    flat.append({'input_ids': sub})
            else:
                flat.append({'input_ids': item['input_ids']})
        # now use utility collator
        return data_collator_lm(flat, tokenizer, SEQ_LEN)

    train_loader = DataLoader(lm_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # Model
    vocab_size = tokenizer.vocab_size if tokenizer.vocab_size is not None else tokenizer.get_vocab_size()
    model = ODETransformerLM(vocab_size=vocab_size, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, max_len=MAX_LEN)
    # tie token embedding and head if desired:
    model.head.weight.data = model.token_emb.weight.data if model.token_emb.weight.shape == model.head.weight.shape else model.head.weight.data
    model = model.to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    global_step = 0
    model.train()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        start = time.time()
        for step, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            # forward
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(input_ids, attention_mask)
                    loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                scaler.scale(loss / GRAD_ACCUM).backward()
            else:
                logits = model(input_ids, attention_mask)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                (loss / GRAD_ACCUM).backward()

            epoch_loss += loss.item()
            if (step + 1) % GRAD_ACCUM == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    avg = epoch_loss / (step + 1)
                    print(f"Epoch {epoch} Step {global_step} AvgLoss {avg:.4f}")

                if global_step % SAVE_EVERY == 0:
                    ckpt_path = os.path.join(MODEL_SAVE_DIR, f"ckpt-step{global_step}.pt")
                    save_checkpoint({'model_state': model.state_dict(), 'optim_state': optimizer.state_dict(), 'step': global_step}, ckpt_path)
                    print(f"Saved checkpoint: {ckpt_path}")

        took = time.time() - start
        avg_loss = epoch_loss / (step + 1)
        print(f"Epoch {epoch} done. AvgLoss {avg_loss:.4f}. Time {took:.1f}s. Perplexity {compute_perplexity(avg_loss):.2f}")

        # save end-of-epoch
        ckpt_path = os.path.join(MODEL_SAVE_DIR, f"ckpt-epoch{epoch}.pt")
        save_checkpoint({'model_state': model.state_dict(), 'optim_state': optimizer.state_dict(), 'step': global_step}, ckpt_path)
        print("Saved epoch checkpoint:", ckpt_path)

    print("Training finished.")
