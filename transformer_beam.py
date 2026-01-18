
import random
import math
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.amp import GradScaler
from tqdm import tqdm
import numpy as np
from rouge_score import rouge_scorer
from datasets import load_dataset
from transformers import BartTokenizerFast


# ---------------------------
# Configuration
# ---------------------------
RUN_CONFIG = {
    "seed": 42,
    "dataset_choice": "auto",
    "train_subset_frac": 0.01,
    "val_subset_frac": 0.01,
    "max_input_length": 256,
    "max_target_length": 64,
    "embed_dim": 128,
    "num_heads": 4,
    "ff_dim": 512,
    "enc_layers": 2,
    "dec_layers": 2,
    "dropout": 0.1,
    "batch_size": 2,
    "accum_steps": 1,
    "summ_epochs": 1,
    "lr": 3e-4,
    "warmup_steps": 50,
    "beam_width": 2,
    "beam_max_len": 32,
    "length_penalty": 1.0,
    "ngram_block": 3,
    "max_position_embeddings": 512,
    "rotary_base": 10000.0,
    "eval_max_samples": 5,
    "save_dir": "./checkpoints_mvp",
    "device": torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"),
}

# Reproducibility
torch.manual_seed(RUN_CONFIG["seed"])
random.seed(RUN_CONFIG["seed"])
np.random.seed(RUN_CONFIG["seed"])


# ---------------------------
# Dataset & Tokenization
# ---------------------------
def load_and_preprocess_data(tokenizer):
    print("Loading POC dataset...")
    try:
        dataset = load_dataset("Awesome075/multi_news_parquet", token=False)
        print(f"Loaded Multi-News: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    except Exception as e:
        print(f"Multi-News error: {e} — falling back to CNN/DailyMail subset.")
        ds = load_dataset("cnn_dailymail", "3.0.0")
        total_train = int(len(ds["train"]) * RUN_CONFIG["train_subset_frac"])
        total_val = int(len(ds["validation"]) * RUN_CONFIG["val_subset_frac"])
        dataset = {
            "train": ds["train"].select(range(total_train)),
            "validation": ds["validation"].select(range(total_val)),
        }
        print(f"Loaded CNN/DM POC: {len(dataset['train'])} train, {len(dataset['validation'])} val")
        return dataset

    total_train = int(len(dataset["train"]) * RUN_CONFIG["train_subset_frac"])
    total_val = int(len(dataset["validation"]) * RUN_CONFIG["val_subset_frac"])
    dataset = {
        "train": dataset["train"].select(range(total_train)),
        "validation": dataset["validation"].select(range(total_val))
    }
    return dataset


def tokenize_function(examples, tokenizer):
    inputs = tokenizer(
        examples["document"] if "document" in examples else examples["article"],
        max_length=RUN_CONFIG["max_input_length"],
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        examples["summary"] if "summary" in examples else examples["highlights"],
        max_length=RUN_CONFIG["max_target_length"],
        truncation=True,
        padding="max_length"
    )
    inputs["labels"] = labels["input_ids"]
    return inputs


# ---------------------------
# Transformer Components
# ---------------------------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=1024, base=10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # initialize cache with CPU (will be reset on first forward call to correct device)
        self._set_cos_sin_cache(seq_len=max_position_embeddings, device="cpu", dtype=torch.get_default_dtype())

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype).unsqueeze(0), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype).unsqueeze(0), persistent=False)

    def forward(self, x, seq_len=None):
        # x is expected to be [B, heads, L, head_dim]
        if seq_len is None:
            seq_len = x.size(-2)
        if seq_len > getattr(self, "max_seq_len_cached", 0):
            # set cache on the device of x
            self._set_cos_sin_cache(seq_len, x.device, x.dtype)
        return self.cos_cached[:, :seq_len, :], self.sin_cached[:, :seq_len, :]


def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    # cos, sin expected shape [1, seq_len, dim] or [1, 1, seq_len, dim] depending on how created
    # our rotary returns [1, seq_len, dim], we expand to match q/k which are [B, heads, L, head_dim]
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, rotary_base=10000):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # We'll support both self-attention (single projection into qkv) and cross-attention
        # For self-attention we use qkv_proj; for cross-attention we use q_proj and kv_proj
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rotary_emb = RotaryEmbedding(self.head_dim, RUN_CONFIG["max_position_embeddings"], base=rotary_base)

    def forward(self, x, context=None, mask=None):
        B, Qlen, _ = x.size()
        context = x if context is None else context
        Klen = context.size(1)

        if context is x:
            qkv = self.qkv_proj(x)
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            q = self.q_proj(x)
            kv = self.kv_proj(context)
            k, v = kv.chunk(2, dim=-1)

        q = q.view(B, Qlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Klen, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Klen, self.num_heads, self.head_dim).transpose(1, 2)

        #FIX: separate rotary embeddings for q and k
        cos_q, sin_q = self.rotary_emb(q, seq_len=Qlen)
        cos_k, sin_k = self.rotary_emb(k, seq_len=Klen)
        q, _ = apply_rotary_pos_emb(q, q, cos_q, sin_q)
        _, k = apply_rotary_pos_emb(k, k, cos_k, sin_k)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Qlen, -1)
        return self.out_proj(out)



class SwiGLUFeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim * 2)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x1, x2 = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(self.dropout(F.silu(x2) * x1))


class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.ff = SwiGLUFeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, mask):
        x = x + self.self_attn(self.norm1(x), mask=mask)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads)
        self.ff = SwiGLUFeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = x + self.self_attn(self.norm1(x), mask=tgt_mask)
        x = x + self.cross_attn(self.norm2(x), context=memory, mask=src_mask)
        x = x + self.ff(self.norm3(x))
        return x


class Encoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, dropout, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList([EncoderLayer(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, dropout, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList([DecoderLayer(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)])
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.fc_out(self.norm(x))


class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, tgt_pad_idx, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx
        self.device = device

    def make_src_mask(self, src):
        return (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        tgt_pad = (tgt != self.tgt_pad_idx).unsqueeze(1).unsqueeze(2)
        seq_len = tgt.size(1)
        causal = torch.tril(torch.ones((seq_len, seq_len), device=self.device)).bool()
        return tgt_pad & causal.unsqueeze(0).unsqueeze(0)

    def forward(self, src, tgt):
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        memory = self.encoder(src, src_mask)
        return self.decoder(tgt, memory, src_mask, tgt_mask)

    @torch.no_grad()
    def generate(self, src, tokenizer, max_len=64):
        self.eval()
        src_mask = self.make_src_mask(src)
        memory = self.encoder(src, src_mask)
        B = src.size(0)
        device = self.device
        bos = tokenizer.bos_token_id or 0
        eos = tokenizer.eos_token_id or 2
        ys = torch.full((B, 1), bos, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(ys)
            out = self.decoder(ys, memory, src_mask, tgt_mask)
            next_token = out[:, -1, :].argmax(dim=-1).unsqueeze(1)
            ys = torch.cat([ys, next_token], dim=1)
            if (next_token == eos).all():
                break
        return ys


# ---------------------------
# Collate + Eval
# ---------------------------
def collate_fn(batch, pad_token_id):
    input_ids = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
    labels = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
    src = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    tgt = pad_sequence(labels, batch_first=True, padding_value=pad_token_id)
    return {"input_ids": src, "labels": tgt}


def tokens_to_text(tokenizer, ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    filtered = [i for i in ids if i not in [tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id]]
    return tokenizer.decode(filtered, skip_special_tokens=True)


def evaluate_rouge(model, val_loader, tokenizer, device, max_samples=5):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    model.eval()
    results = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    count = 0
    for batch in tqdm(val_loader, desc="Evaluating"):
        if count >= max_samples:
            break
        src = batch["input_ids"].to(device)
        tgt = batch["labels"].to(device)
        gen = model.generate(src, tokenizer, max_len=RUN_CONFIG["max_target_length"])
        for i in range(min(len(src), len(gen))):
            pred = tokens_to_text(tokenizer, gen[i])
            ref = tokens_to_text(tokenizer, tgt[i])
            s = scorer.score(ref, pred)
            for k in results:
                results[k].append(s[k].fmeasure)
            count += 1
    return {k: np.mean(v) if len(v) > 0 else 0.0 for k, v in results.items()}


# ---------------------------
# Training
# ---------------------------
def get_noam_scheduler(optimizer, warmup_steps):
    def lr_lambda(step):
        step = max(1, step)
        return (1.0 / (step ** 0.5)) * min(step * (warmup_steps ** -1.5), step ** -0.5)
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_summarizer(model, train_loader, val_loader, optimizer, criterion, device, tokenizer, num_epochs=1):
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    scheduler = get_noam_scheduler(optimizer, RUN_CONFIG["warmup_steps"])

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            tgt_input, tgt_target = tgt[:, :-1], tgt[:, 1:].reshape(-1)
            with torch.amp.autocast(device_type=device.type):
                logits = model(src, tgt_input)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_target)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            total_loss += loss.item()
        print(f"Train Loss: {total_loss/len(train_loader):.4f}")
        rouge = evaluate_rouge(model, val_loader, tokenizer, device)
        print(f"ROUGE: 1={rouge['rouge1']:.4f} 2={rouge['rouge2']:.4f} L={rouge['rougeL']:.4f}")
        save_checkpoint(RUN_CONFIG["save_dir"], f"epoch_{epoch+1}", model, optimizer)


# ---------------------------
# Checkpoints
# ---------------------------
def save_checkpoint(save_dir, step_desc, model, optimizer):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"checkpoint_{step_desc}.pth")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    print(f"Saved: {path}")


def load_checkpoint(path, model, optimizer, device):
    if not os.path.exists(path):
        print(f"Checkpoint not found: {path}")
        return
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    print(f"Loaded: {path}")


# ---------------------------
# Main
# ---------------------------
def main():
    device = RUN_CONFIG["device"]
    tokenizer = BartTokenizerFast.from_pretrained("facebook/bart-base", token=False)
    dataset = load_and_preprocess_data(tokenizer)

    print("Tokenizing...")
    tokenized_train = dataset["train"].map(lambda x: tokenize_function(x, tokenizer), batched=True)
    tokenized_val = dataset["validation"].map(lambda x: tokenize_function(x, tokenizer), batched=True)

    pad_id = tokenizer.pad_token_id or 0
    train_loader = DataLoader(
        tokenized_train,
        batch_size=RUN_CONFIG["batch_size"],
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id)
    )
    val_loader = DataLoader(
        tokenized_val,
        batch_size=RUN_CONFIG["batch_size"],
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id)
    )

    vocab_size = tokenizer.vocab_size
    src_pad_idx = pad_id
    tgt_pad_idx = pad_id

    encoder = Encoder(
        RUN_CONFIG["enc_layers"], RUN_CONFIG["embed_dim"], RUN_CONFIG["num_heads"],
        RUN_CONFIG["ff_dim"], vocab_size, RUN_CONFIG["dropout"], padding_idx=pad_id
    )
    decoder = Decoder(
        RUN_CONFIG["dec_layers"], RUN_CONFIG["embed_dim"], RUN_CONFIG["num_heads"],
        RUN_CONFIG["ff_dim"], vocab_size, RUN_CONFIG["dropout"], padding_idx=pad_id
    )

    model = Transformer(encoder, decoder, src_pad_idx, tgt_pad_idx, device).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = optim.Adam(model.parameters(), lr=RUN_CONFIG["lr"], weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_idx)

    # Load final checkpoint if exists
    final_ckpt = os.path.join(RUN_CONFIG["save_dir"], "final_mvp.pth")
    if os.path.exists(final_ckpt):
        load_checkpoint(final_ckpt, model, optimizer, device)

    print("\n==> Training summarizer...")
    train_summarizer(model, train_loader, val_loader, optimizer, criterion, device, tokenizer, num_epochs=RUN_CONFIG["summ_epochs"])

    # Save final model
    save_checkpoint(RUN_CONFIG["save_dir"], "final_mvp", model, optimizer)
    print("\nTraining complete! Final model saved.")

    # Inference demo
    print("\n==> Inference demo:")
    model.eval()
    sample = next(iter(val_loader))
    src = sample["input_ids"][:1].to(device)
    tgt = sample["labels"][:1].to(device)
    with torch.no_grad():
        gen = model.generate(src, tokenizer, max_len=RUN_CONFIG["max_target_length"])
    src_text = tokenizer.decode(src[0], skip_special_tokens=True)
    pred_text = tokens_to_text(tokenizer, gen[0])
    ref_text = tokens_to_text(tokenizer, tgt[0])
    print("\n--- Source ---\n", src_text[:500])
    print("\n--- Reference ---\n", ref_text)
    print("\n--- Generated ---\n", pred_text)


if __name__ == "__main__":
    main()
