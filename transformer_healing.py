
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

# ---------------------------------
# Global Configuration
# ---------------------------------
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
    "entail_epochs": 1,
    "lr": 3e-4,
    "entail_lr": 1e-4,
    "warmup_steps": 50,
    "beam_width": 2,
    "beam_max_len": 32,
    "alpha": 0.8,
    "entail_threshold": 0.7,
    "save_dir": "./checkpoints_mvp",
    "device": torch.device("mps" if torch.mps.is_available() else "cpu"),
    "length_penalty": 1.0,
    "ngram_block": 3,
    "max_position_embeddings": 512,
    "rotary_base": 10000.0,
    "eval_max_samples": 5,
    "hier_chunk_window": 256,
    "hier_chunk_stride": 128,
    "entity_bias_weight": 0.3,
    "entity_hallucination_penalty": 0.5,
    "date_mismatch_penalty": 0.5,
}

torch.manual_seed(RUN_CONFIG["seed"])
random.seed(RUN_CONFIG["seed"])

# ---------------------------------
# Dataset loading & tokenization
# ---------------------------------
def load_and_preprocess_data(tokenizer):
    print("Loading POC dataset...")
    try:
        dataset = load_dataset("Awesome075/multi_news_parquet", token=False)
        print(f"Loaded Multi-News: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    except Exception as e:
        print(f"Multi-News load failed: {e} — fallback to CNN/DailyMail subset.")
        ds = load_dataset("cnn_dailymail", "3.0.0", token=False)
        dataset = {
            "train": ds["train"].select(range(int(len(ds["train"]) * RUN_CONFIG["train_subset_frac"]))),
            "validation": ds["validation"].select(range(int(len(ds["validation"]) * RUN_CONFIG["val_subset_frac"]))),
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
        examples["document"], max_length=RUN_CONFIG["max_input_length"],
        truncation=True, padding="max_length"
    )
    labels = tokenizer(
        examples["summary"], max_length=RUN_CONFIG["max_target_length"],
        truncation=True, padding="max_length"
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

# ---------------------------------
# Rotary Embedding (Position Encoding)
# ---------------------------------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=1024, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(seq_len=max_position_embeddings, device=inv_freq.device, dtype=torch.get_default_dtype())

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype).unsqueeze(0), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype).unsqueeze(0), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.size(-2)
        if seq_len > getattr(self, "max_seq_len_cached", 0):
            self._set_cos_sin_cache(seq_len, x.device, x.dtype)
        return self.cos_cached[:, :seq_len, :], self.sin_cached[:, :seq_len, :]

def rotate_half(x):
    d = x.shape[-1]
    assert d % 2 == 0, "rotate_half expects even last-dimension"
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    if cos is not None and cos.ndim == 3:
        cos_exp = cos.unsqueeze(1)
        sin_exp = sin.unsqueeze(1)
    else:
        cos_exp = cos
        sin_exp = sin
    q_embed, k_embed = None, None
    if q is not None:
        d = q.shape[-1]
        q_embed = (q * cos_exp[..., :d]) + (rotate_half(q) * sin_exp[..., :d])
    if k is not None:
        d = k.shape[-1]
        k_embed = (k * cos_exp[..., :d]) + (rotate_half(k) * sin_exp[..., :d])
    return q_embed, k_embed
# ---------------------------------
# Multi-Head Attention + FFN + Encoder/Decoder blocks
# ---------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, rotary_base=10000):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rotary_emb = RotaryEmbedding(self.head_dim,
                                          max_position_embeddings=RUN_CONFIG["max_position_embeddings"],
                                          base=rotary_base)

    def forward(self, query, key, value, mask=None):
        B, Qlen, _ = query.size()
        Klen = key.size(1)
        Q = self.q_proj(query).view(B, Qlen, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(B, Klen, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, Klen, self.num_heads, self.head_dim).transpose(1, 2)
        cos_q, sin_q = self.rotary_emb(Q, seq_len=Qlen)
        cos_k, sin_k = self.rotary_emb(K, seq_len=Klen)
        Q, _ = apply_rotary_pos_emb(Q, None, cos_q, sin_q)
        _, K = apply_rotary_pos_emb(None, K, cos_k, sin_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Qlen, self.embed_dim)
        return self.out_proj(context), attn


class SwiGLUFeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, ff_dim * 2)
        self.w2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        hidden = self.w1(x)
        val, gate = hidden.chunk(2, dim=-1)
        return self.w2(self.dropout(F.silu(gate) * val))


class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, rotary_base=10000):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, rotary_base)
        self.ff = SwiGLUFeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, mask):
        src2, _ = self.self_attn(self.norm1(src), self.norm1(src), self.norm1(src), mask)
        src = src + self.dropout(src2)
        src2 = self.ff(self.norm2(src))
        return src + self.dropout(src2)


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, rotary_base=10000):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, rotary_base)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, rotary_base)
        self.ff = SwiGLUFeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, memory, src_mask, tgt_mask):
        tgt2, _ = self.self_attn(self.norm1(tgt), self.norm1(tgt), self.norm1(tgt), tgt_mask)
        tgt = tgt + self.dropout(tgt2)
        tgt2, _ = self.cross_attn(self.norm2(tgt), self.norm2(memory), self.norm2(memory), src_mask)
        tgt = tgt + self.dropout(tgt2)
        tgt2 = self.ff(self.norm3(tgt))
        return tgt + self.dropout(tgt2)


class Encoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim,
                 vocab_size, dropout, rotary_base=10000, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList(
            [EncoderLayer(embed_dim, num_heads, ff_dim, dropout, rotary_base)
             for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim,
                 vocab_size, dropout, rotary_base=10000, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList(
            [DecoderLayer(embed_dim, num_heads, ff_dim, dropout, rotary_base)
             for _ in range(num_layers)]
        )
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        x = self.norm(x)
        return self.fc_out(x)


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
        causal = causal.unsqueeze(0).unsqueeze(0)
        return tgt_pad & causal

    def forward(self, src, tgt):
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        memory = self.encoder(src, src_mask)
        return self.decoder(tgt, memory, src_mask, tgt_mask)

# ---------------------------------
# Entailment Head + Faithfulness-Reranking
# ---------------------------------
class EntailmentHead(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim * 2, embed_dim)
        self.fc2 = nn.Linear(embed_dim, 1)

    def forward(self, src_repr, sum_repr):
        combined = torch.cat([src_repr.mean(1), sum_repr.mean(1)], dim=-1)
        return torch.sigmoid(self.fc2(F.relu(self.fc1(combined))))


def rerank_with_entailment(candidate_summaries, entail_model, tokenizer, src_repr, device):
    best_summary = None
    best_score = -1
    for cand in candidate_summaries:
        cand_tokens = tokenizer(
            cand, max_length=RUN_CONFIG["max_target_length"],
            truncation=True, padding="max_length", return_tensors="pt"
        ).to(device)
        cand_repr = entail_model.encoder(cand_tokens.input_ids,
                                         (cand_tokens.input_ids != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2))
        entail_score = entail_model.entailment_head(src_repr, cand_repr).item()
        faith_score = entail_score
        if faith_score > best_score:
            best_score = faith_score
            best_summary = cand
    return best_summary, best_score
# ---------------------------------
# Beam-search generation
# ---------------------------------
def generate_summary_beam(model, src, tokenizer, device,
                          beam_width=3, max_len=32):
    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encoder(src, src_mask)

    beams = [(torch.tensor([[tokenizer.bos_token_id]], device=device), 0)]
    completed = []

    for _ in range(max_len):
        new_beams = []
        for seq, score in beams:
            tgt_mask = model.make_tgt_mask(seq)
            out = model.decoder(seq, memory, src_mask, tgt_mask)
            next_token_logits = out[:, -1, :]
            topk = torch.topk(next_token_logits, beam_width, dim=-1)

            for i in range(beam_width):
                next_token = topk.indices[0][i].unsqueeze(0).unsqueeze(0)
                next_score = score + topk.values[0][i].item()
                new_seq = torch.cat([seq, next_token], dim=1)

                if next_token.item() == tokenizer.eos_token_id:
                    completed.append((new_seq, next_score))
                else:
                    new_beams.append((new_seq, next_score))

        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
        if not beams:
            break

    if not completed:
        completed = beams
    best_seq = sorted(completed, key=lambda x: x[1], reverse=True)[0][0]
    return tokenizer.decode(best_seq.squeeze(), skip_special_tokens=True)


# ---------------------------------
# Training utilities
# ---------------------------------
def train_summarizer(model, dataloader, optimizer, criterion, device, epochs=1):
    model.train()
    scaler = GradScaler(device.type)
    for epoch in range(epochs):
        total_loss = 0
        loop = tqdm(dataloader, desc=f"Summarizer Epoch {epoch+1}")
        for batch in loop:
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type):
                out = model(src, tgt[:, :-1])
                loss = criterion(out.reshape(-1, out.size(-1)),
                                 tgt[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        print(f"Epoch {epoch+1} avg loss = {total_loss/len(dataloader):.4f}")


def evaluate_summarizer(model, dataloader, tokenizer, device):
    model.eval()
    rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            src = batch["input_ids"].to(device)
            labels = batch["labels"]
            preds = [
                generate_summary_beam(model, s.unsqueeze(0), tokenizer,
                                      device, beam_width=2, max_len=32)
                for s in src
            ]
            for p, l in zip(preds, labels):
                tgt = tokenizer.decode(l, skip_special_tokens=True)
                score = rouge.score(tgt, p)
                scores.append(score["rouge1"].fmeasure)
    print(f"Avg ROUGE-1 F = {np.mean(scores):.4f}")


def train_entailment_head(entail_model, dataloader,
                          optimizer, criterion, device, epochs=1):
    entail_model.train()
    for epoch in range(epochs):
        total = 0
        loop = tqdm(dataloader, desc=f"Entailment Epoch {epoch+1}")
        for batch in loop:
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)

            src_repr = entail_model.encoder(
                src, (src != entail_model.src_pad_idx).unsqueeze(1).unsqueeze(2))
            tgt_repr = entail_model.encoder(
                tgt, (tgt != entail_model.tgt_pad_idx).unsqueeze(1).unsqueeze(2))

            pred = entail_model.entailment_head(src_repr, tgt_repr)
            loss = criterion(pred, torch.ones_like(pred))
            loss.backward()
            optimizer.step()

            total += loss.item()
            loop.set_postfix(loss=loss.item())
        print(f"Entailment epoch avg loss = {total/len(dataloader):.4f}")
# ---------------------------------
# Self-Healing Summary Generation
# ---------------------------------
def self_healing_generate_full(model, tokenizer, src_text, device,
                               beam_width=2, max_len=32, entail_threshold=0.7):
    """
    Generates a summary with internal 'self-healing' corrections
    using entailment feedback between the source and partial summary.
    """
    model.eval()
    with torch.no_grad():
        # Tokenize source
        inputs = tokenizer(src_text, max_length=RUN_CONFIG["max_input_length"],
                           truncation=True, padding="max_length", return_tensors="pt").to(device)
        src = inputs["input_ids"]
        src_mask = model.make_src_mask(src)
        memory = model.encoder(src, src_mask)

        # start with BOS
        summary_tokens = torch.tensor([[tokenizer.bos_token_id]], device=device)
        src_repr = model.encoder(src, src_mask)

        for _ in range(max_len):
            tgt_mask = model.make_tgt_mask(summary_tokens)
            out = model.decoder(summary_tokens, memory, src_mask, tgt_mask)
            
            # get logits for next token
            next_logits = out[:, -1, :]  # [B, vocab]
            probs = F.softmax(next_logits, dim=-1)
            
            # pick token
            next_token = torch.argmax(probs, dim=-1).unsqueeze(1)  # shape [B, 1]

            # Evaluate entailment for partial summary
            sum_repr = model.encoder(summary_tokens, model.make_src_mask(summary_tokens))
            entail_score = model.entailment_head(src_repr, sum_repr).item()

            # If low faithfulness, adjust next token
            if entail_score < entail_threshold:
                probs = probs ** 0.7  # downweight hallucinated tokens
                next_token = torch.multinomial(probs, 1)  # [B, 1]

            # FIXED CONCATENATION
            summary_tokens = torch.cat([summary_tokens, next_token], dim=1)

            if next_token.item() == tokenizer.eos_token_id:
                break

        final_summary = tokenizer.decode(summary_tokens.squeeze(), skip_special_tokens=True)
        return final_summary


# ---------------------------------
# Main Training + Healing Flow
# ---------------------------------
def main():
    tokenizer = BartTokenizerFast.from_pretrained("facebook/bart-base",token=False)
    dataset = load_and_preprocess_data(tokenizer)

    # Collation helper
    def collate_fn(batch):
        return {
            "input_ids": torch.tensor([b["input_ids"] for b in batch]),
            "labels": torch.tensor([b["labels"] for b in batch]),
        }

    # Tokenize data
    train_ds = [tokenize_function(dataset["train"][i], tokenizer)
                for i in range(len(dataset["train"]))]
    val_ds = [tokenize_function(dataset["validation"][i], tokenizer)
              for i in range(len(dataset["validation"]))]
    train_loader = DataLoader(train_ds, batch_size=RUN_CONFIG["batch_size"],
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=RUN_CONFIG["batch_size"],
                            collate_fn=collate_fn)

    vocab_size = len(tokenizer)
    device = RUN_CONFIG["device"]

    # Model setup
    encoder = Encoder(RUN_CONFIG["enc_layers"], RUN_CONFIG["embed_dim"],
                      RUN_CONFIG["num_heads"], RUN_CONFIG["ff_dim"],
                      vocab_size, RUN_CONFIG["dropout"])
    decoder = Decoder(RUN_CONFIG["dec_layers"], RUN_CONFIG["embed_dim"],
                      RUN_CONFIG["num_heads"], RUN_CONFIG["ff_dim"],
                      vocab_size, RUN_CONFIG["dropout"])
    model = Transformer(encoder, decoder, tokenizer.pad_token_id,
                        tokenizer.pad_token_id, device)
    model.entailment_head = EntailmentHead(RUN_CONFIG["embed_dim"]).to(device)
    model.to(device)

    # Optimizers + loss
    optim_summ = optim.AdamW(list(model.encoder.parameters()) +
                             list(model.decoder.parameters()), lr=RUN_CONFIG["lr"])
    optim_entail = optim.AdamW(model.entailment_head.parameters(), lr=RUN_CONFIG["entail_lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # ---- Training phases ----
    print("Training summarizer ...")
    train_summarizer(model, train_loader, optim_summ, criterion, device,
                     RUN_CONFIG["summ_epochs"])
    evaluate_summarizer(model, val_loader, tokenizer, device)

    print("Training entailment head ...")
    train_entailment_head(model, train_loader, optim_entail,
                          nn.BCELoss(), device, RUN_CONFIG["entail_epochs"])

    # Save checkpoint
    os.makedirs(RUN_CONFIG["save_dir"], exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(RUN_CONFIG["save_dir"], "healsum_till_selfhealing.pt"))
    print("Model saved successfully!")

    # ---- Self-healing summary demo ----
    print("\n Running self-healing generation demo ...")
    sample_doc = dataset["validation"][0]["document"]
    healed_summary = self_healing_generate_full(model, tokenizer, sample_doc,
                                                device,
                                                beam_width=RUN_CONFIG["beam_width"],
                                                max_len=RUN_CONFIG["beam_max_len"],
                                                entail_threshold=RUN_CONFIG["entail_threshold"])
    print("\n=== Self-Healed Summary ===\n", healed_summary)


if __name__ == "__main__":
    main()
