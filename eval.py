# eval.py
import torch
import math
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from models.ode_transformer import ODETransformerLM
from utils import data_collator_lm, compute_perplexity

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model_checkpoint(path, vocab_size, d_model=512, n_layers=4, n_heads=8, max_len=1024):
    model = ODETransformerLM(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_len=max_len)
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.to(DEVICE)
    model.eval()
    return model

def evaluate(model, tokenizer, dataset_split, seq_len=1024, batch_size=2):
    def collate_fn(batch):
        flat = []
        for item in batch:
            if isinstance(item['input_ids'][0], list):
                for sub in item['input_ids']:
                    flat.append({'input_ids': sub})
            else:
                flat.append({'input_ids': item['input_ids']})
        return data_collator_lm(flat, tokenizer, seq_len)

    loader = DataLoader(dataset_split, batch_size=batch_size, collate_fn=collate_fn)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='sum')
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            logits = model(input_ids)
            # compute sum loss
            l = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += l.item()
            total_tokens += (labels != tokenizer.pad_token_id).long().sum().item()
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return avg_loss, ppl
