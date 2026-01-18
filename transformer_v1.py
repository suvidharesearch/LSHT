
import os
import re
import json
import random
import html
import torch.nn as nn
import torch.nn.functional as F
import math
import torch
from torch.optim import AdamW
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from typing import List, Dict, Tuple
from transformers import BartTokenizerFast
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm
import evaluate

# Optional imports for metrics that may need direct installation
try:
    import questeval
except ImportError:
    questeval = None
    print("Warning: questeval not directly imported (may still work via evaluate.load)")

try:
    import alignscore
except ImportError:
    alignscore = None
    print("Warning: alignscore not directly imported (may still work via evaluate.load)")

# BLEU is typically available through evaluate or nltk
try:
    from nltk.translate.bleu_score import sentence_bleu
except ImportError:
    sentence_bleu = None
    # BLEU should still work via evaluate.load("bleu")

# ==============================================================
# Run Configuration
# ==============================================================

RUN_CONFIG = {
    "model_name": "LSHT_Tiny_Full_MultiNews",
    "save_dir": "./checkpoints_mvp",
    "epochs": 4,
    "batch_size": 2,
    "gradient_accumulation": 2,
    "accum_steps": 2,                    # gradient accumulation to simulate batch=4
    "max_input_length": 384,             # increase context slightly
    "max_target_length": 128,
    "beam_size": 4,
    "beam_width": 3,
    "beam_max_len": 256,
    "learning_rate": 4e-4,
    "lr": 5e-4,                          # tuned for stability
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "eval_every": 500,
    "use_mixed_precision": True,
    "device": torch.device("mps" if torch.mps.is_available() else "cpu"),
    "compute_metrics": [
        "rouge", "bertscore", "questeval",
        "alignscore", "entailment", "bleu"
    ],
    "seed": 42,
    "dataset_choice": "auto",
    "train_subset_frac": 0.1,           # use 5% data (good balance for T4)
    "val_subset_frac": 0.05,
    "embed_dim": 256,                    # higher model capacity for better ROUGE
    "num_heads": 8,
    "ff_dim": 1024,
    "enc_layers": 3,
    "dec_layers": 3,
    "dropout": 0.1,
    "summ_epochs": 10,
    "entail_epochs": 3,
    "entail_lr": 1e-4,
    "alpha": 0.8,
    "entail_threshold": 0.7,
    "self_learning_threshold": 0.85,
    "self_learning_passes": 2,
    "max_retry": 1,
    "length_penalty": 1.0,
    "ngram_block": 3,
    "max_position_embeddings": 512,
    "rotary_base": 10000.0,
    "eval_max_samples": 10,
    "hier_chunk_window": 256,
    "hier_chunk_stride": 128,
    "entity_bias_weight": 0.3,
    "entity_hallucination_penalty": 0.5,
    "date_mismatch_penalty": 0.5,
    "self_test": False,
    # New summary length constraints
    "min_summary_words": 50,
    "max_summary_words": 200,
}

os.makedirs(RUN_CONFIG["save_dir"], exist_ok=True)

# ==============================================================
# Device setup (CUDA → MPS → CPU)
# ==============================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# ==============================================================
# Text Cleaning Utilities
# ==============================================================

def clean_text(text: str) -> str:
    """Remove HTML, ads, captions, timestamps, and artifacts."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)

    # remove html tags
    text = re.sub(r"<[^>]+>", " ", text)
    # remove urls
    text = re.sub(r"http\S+|www\S+", " ", text)
    # remove update timestamps
    text = re.sub(r"(Updated|Posted|Published|Last modified)[^\.]*\.", " ", text)
    # remove captions or image credits
    text = re.sub(r"(Image|Photo|Video|Embed|Graphic)\s*[:\-].*?(\.|\n)", " ", text, flags=re.IGNORECASE)
    # remove scripting or JSON fragments
    text = re.sub(r"\{.*?\}|\[.*?\]", " ", text)
    # remove ads and inline notices
    text = re.sub(r"(Advertisement|Click here|Read more|Editor's note).*?(\.|\n)", " ", text, flags=re.IGNORECASE)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ==============================================================
# Dataset Loader
# ==============================================================

def load_and_clean_dataset(split="train", limit=None):
    """
    Stream Multi-News dataset from HuggingFace and apply deep cleaning.
    """
    print(f"Loading Multi-News split: {split}")
    ds = load_dataset("Awesome075/multi_news_parquet", split=split, streaming=True, token=False)

    articles, summaries = [], []
    for i, item in enumerate(ds):
        art, summ = item["document"], item["summary"]
        art = clean_text(art)
        summ = clean_text(summ)
        if len(art) > 0 and len(summ) > 0:
            articles.append(art)
            summaries.append(summ)
        if limit and i >= limit:
            break

    print(f"Loaded {len(articles)} samples from {split}")
    return articles, summaries

# ==============================================================
# Tokenizer and Dataset class
# ==============================================================

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased",token=False)

class SummarizationDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, tokenizer, max_input_len, max_target_len):
        self.src = src_texts
        self.tgt = tgt_texts
        self.tokenizer = tokenizer
        self.max_in = max_input_len
        self.max_tg = max_target_len

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        source = self.src[idx]
        target = self.tgt[idx]
        src_enc = self.tokenizer(
            source, truncation=True, padding="max_length",
            max_length=self.max_in, return_tensors="pt"
        )
        tgt_enc = self.tokenizer(
            target, truncation=True, padding="max_length",
            max_length=self.max_tg, return_tensors="pt"
        )
        return {
            "input_ids": src_enc["input_ids"].squeeze(0),
            "attention_mask": src_enc["attention_mask"].squeeze(0),
            "labels": tgt_enc["input_ids"].squeeze(0),
        }

def create_dataloaders(limit_train=1000, limit_val=200):
    train_src, train_tgt = load_and_clean_dataset("train", limit=limit_train)
    val_src, val_tgt = load_and_clean_dataset("validation", limit=limit_val)
    train_ds = SummarizationDataset(train_src, train_tgt, tokenizer,
                                    RUN_CONFIG["max_input_length"],
                                    RUN_CONFIG["max_target_length"])
    val_ds = SummarizationDataset(val_src, val_tgt, tokenizer,
                                  RUN_CONFIG["max_input_length"],
                                  RUN_CONFIG["max_target_length"])
    train_dl = DataLoader(train_ds, batch_size=RUN_CONFIG["batch_size"], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=RUN_CONFIG["batch_size"])
    return train_dl, val_dl

# ==============================================================
# Rotary Positional Embedding
# ==============================================================

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_len = q.shape[-2]
    k_len = k.shape[-2]
    # Slice cos and sin separately for q and k (they may have different lengths in cross-attention)
    cos_q = cos[:, :, :q_len, :]
    sin_q = sin[:, :, :q_len, :]
    cos_k = cos[:, :, :k_len, :]
    sin_k = sin[:, :, :k_len, :]
    q = (q * cos_q) + (rotate_half(q) * sin_q)
    k = (k * cos_k) + (rotate_half(k) * sin_k)
    return q, k

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.einsum("i , j -> i j", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x):
        return (
            self.cos_cached[:, :, :x.shape[-2], :],
            self.sin_cached[:, :, :x.shape[-2], :],
        )

# ==============================================================
# SwiGLU Feed Forward
# ==============================================================

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff * 2)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x_proj, gate = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * x_proj)

# ==============================================================
# Multi-Head Attention with Rotary
# ==============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = self.d_head ** -0.5
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rotary = RotaryEmbedding(self.d_head)

    def forward(self, x, mask=None, kv=None):
        B, L, _ = x.size()
        kv = kv if kv is not None else x
        L_kv = kv.size(1)  # Sequence length of kv (may differ from L in cross-attention)
        # Compute q from x, and k, v from kv
        q_proj = self.qkv(x)  # [B, L, d_model * 3]
        kv_proj = self.qkv(kv)  # [B, L_kv, d_model * 3]
        # Split along feature dimension (d_model * 3 -> 3 parts of d_model each)
        q = q_proj.chunk(3, dim=-1)[0]  # [B, L, d_model]
        kv_chunks = kv_proj.chunk(3, dim=-1)
        k, v = kv_chunks[1], kv_chunks[2]  # [B, L_kv, d_model] each
        q = q.view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(B, L_kv, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L_kv, self.num_heads, self.d_head).transpose(1, 2)
        # Generate rotary embeddings for max(L, L_kv) to handle both self-attention and cross-attention
        # Create a dummy tensor with max length to ensure we get embeddings for both q and k
        max_len = max(L, L_kv)
        dummy_rotary = torch.zeros(1, 1, max_len, self.d_head, device=q.device, dtype=q.dtype)
        cos, sin = self.rotary(dummy_rotary)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o_proj(out)

# ==============================================================
# Encoder and Decoder Blocks
# ==============================================================

class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = SwiGLU(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.attn(h, mask))
        h = self.norm2(x)
        x = x + self.dropout(self.ff(h))
        return x

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = SwiGLU(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, mask=tgt_mask))
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, kv=enc_out, mask=src_mask))
        h = self.norm3(x)
        x = x + self.dropout(self.ff(h))
        return x

# ==============================================================
# Encoder–Decoder Transformer with Windowed Memory
# ==============================================================

class LSHTModel(nn.Module):
    def __init__(self, vocab_size, d_model=192, n_heads=6, n_layers=3, d_ff=768, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, 2048, d_model))
        self.enc_layers = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def encode(self, src, src_mask):
        x = self.embed(src) + self.pos_emb[:, :src.size(1), :]
        for layer in self.enc_layers:
            x = layer(x, mask=src_mask)
        return x

    def decode(self, tgt, enc_out, src_mask, tgt_mask):
        x = self.embed(tgt) + self.pos_emb[:, :tgt.size(1), :]
        for layer in self.dec_layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_out = self.encode(src, src_mask)
        dec_out = self.decode(tgt, enc_out, src_mask, tgt_mask)
        return self.lm_head(self.norm(dec_out))

    @torch.no_grad()
    def generate(self, input_ids, max_length=128, num_beams=4, early_stopping=True, 
                 pad_token_id=None, bos_token_id=None, eos_token_id=None, **kwargs):
        """
        Generate sequences using beam search.
        
        Args:
            input_ids: Source token IDs [batch_size, seq_len]
            max_length: Maximum generation length
            num_beams: Beam search width
            early_stopping: Stop when all beams hit EOS
            pad_token_id: Padding token ID (for mask creation)
            bos_token_id: Beginning of sequence token ID
            eos_token_id: End of sequence token ID
        """
        self.eval()
        device = input_ids.device
        batch_size = input_ids.size(0)
        
        # Create source mask (1 for non-padding tokens)
        if pad_token_id is not None:
            src_mask = (input_ids != pad_token_id).unsqueeze(1).unsqueeze(2).float()
        else:
            src_mask = torch.ones(batch_size, 1, 1, input_ids.size(1), device=device).float()
        
        # Encode source
        enc_out = self.encode(input_ids, src_mask)
        
        # Get token IDs if not provided
        if pad_token_id is None:
            pad_token_id = 0
        if bos_token_id is None:
            bos_token_id = 1  # Default BOS
        if eos_token_id is None:
            eos_token_id = 2  # Default EOS
        
        # Initialize beams: (sequence, score)
        # For batch processing, we'll handle each item separately
        all_outputs = []
        
        for b in range(batch_size):
            beams = [(torch.tensor([[bos_token_id]], device=device), 0.0)]
            completed = []
            enc_out_b = enc_out[b:b+1]
            src_mask_b = src_mask[b:b+1]
            
            for step in range(max_length):
                candidates = []
                
                for seq, score in beams:
                    # Check if sequence is complete
                    if seq[0, -1].item() == eos_token_id:
                        if early_stopping:
                            completed.append((seq, score))
                            continue
                    
                    # Create causal mask for target [1, 1, tgt_len, tgt_len]
                    tgt_len = seq.size(1)
                    tgt_mask = torch.tril(torch.ones(1, 1, tgt_len, tgt_len, device=device))
                    
                    # Decode
                    dec_out = self.decode(seq, enc_out_b, src_mask_b, tgt_mask)
                    logits = self.lm_head(self.norm(dec_out[:, -1, :]))  # [1, vocab_size]
                    log_probs = F.log_softmax(logits, dim=-1)
                    
                    # Get top-k candidates
                    topk_log_probs, topk_indices = torch.topk(log_probs, num_beams, dim=-1)
                    
                    for k in range(num_beams):
                        token_id = topk_indices[0, k].item()
                        token_log_prob = topk_log_probs[0, k].item()
                        new_seq = torch.cat([seq, torch.tensor([[token_id]], device=device)], dim=1)
                        new_score = score + token_log_prob
                        
                        if token_id == eos_token_id:
                            completed.append((new_seq, new_score))
                        else:
                            candidates.append((new_seq, new_score))
                
                # Select top beams
                if early_stopping and len(completed) >= num_beams:
                    break
                
                candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[:num_beams]
                beams = candidates
                
                if len(beams) == 0:
                    break
            
            # Select best sequence
            all_candidates = completed + beams
            if len(all_candidates) == 0:
                # Fallback: return BOS token
                best_seq = torch.tensor([[bos_token_id]], device=device)
            else:
                # Normalize scores by length (length penalty)
                normalized = [(seq, score / (seq.size(1) ** 0.6)) for seq, score in all_candidates]
                best_seq = max(normalized, key=lambda x: x[1])[0]
            
            all_outputs.append(best_seq)
        
        # Pad sequences to same length
        max_len = max(seq.size(1) for seq in all_outputs)
        padded_outputs = []
        for seq in all_outputs:
            if seq.size(1) < max_len:
                padding = torch.full((1, max_len - seq.size(1)), pad_token_id, device=device, dtype=seq.dtype)
                seq = torch.cat([seq, padding], dim=1)
            padded_outputs.append(seq)
        
        return torch.cat(padded_outputs, dim=0)

# ==============================================================
# Windowed Memory (for context carry-over)
# ==============================================================

class WindowedMemory:
    def __init__(self, window_size=3):
        self.window_size = window_size
        self.history = []

    def push(self, summary_text):
        self.history.append(summary_text)
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def get_context(self):
        return " ".join(self.history)
    
# ==============================================================
# Optimizer + Scheduler
# ==============================================================

def get_optimizer(model):
    return AdamW(model.parameters(), lr=RUN_CONFIG["learning_rate"],
                 weight_decay=RUN_CONFIG["weight_decay"])

def linear_warmup_decay(step, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))

# ==============================================================
# Entailment Head
# ==============================================================

class EntailmentHead(nn.Module):
    """
    A lightweight entailment classifier used for reranking + self-healing.
    """
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(F.relu(self.fc1(x.mean(dim=1))))
        return torch.sigmoid(self.fc2(x)).squeeze(-1)

# ==============================================================
# Self-Healing Generation Logic
# ==============================================================

@torch.no_grad()
def self_healing_generate_full(model, entail_net, src_text, tokenizer, device):
    """
    Generate → evaluate → refine → return healed text + entailment prob.
    """
    attempts, best_text, best_prob = 0, "", 0.0
    inputs = tokenizer(src_text, return_tensors="pt", truncation=True,
                       max_length=RUN_CONFIG["max_input_length"]).to(device)

    while attempts < 3:
        attempts += 1
        device_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
        with autocast(device_type=device_type, enabled=RUN_CONFIG["use_mixed_precision"]):
            out_tokens = model.generate(
                inputs["input_ids"], max_length=RUN_CONFIG["max_target_length"],
                num_beams=RUN_CONFIG["beam_size"], early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id,
                eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
            )
        gen_text = tokenizer.decode(out_tokens[0], skip_special_tokens=True)
        ent_in = tokenizer(gen_text, return_tensors="pt",
                           truncation=True, max_length=256).to(device)
        ent_out = entail_net(model.embed(ent_in["input_ids"]))
        prob = ent_out.item()
        if prob > best_prob:
            best_prob, best_text = prob, gen_text
        if prob > 0.9:
            break
    return best_text, best_prob, attempts

# ==============================================================
# Self-Learning Update
# ==============================================================

def self_learning_update(model, entail_net, tokenizer, batch, device,
                         optimizer, criterion, scaler, step):
    """
    Self-learning pass that refines model using self-healed summaries.
    """
    src = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
    tgt = tokenizer.batch_decode(batch["labels"], skip_special_tokens=True)
    loss_total, updates = 0.0, 0

    for s, t in zip(src, tgt):
        healed_text, entail_prob, _ = self_healing_generate_full(
            model, entail_net, s, tokenizer, device
        )
        if entail_prob < 0.5:
            continue  # skip low-confidence updates
        new_in = tokenizer(s, return_tensors="pt",
                           max_length=RUN_CONFIG["max_input_length"],
                           truncation=True, padding="max_length").to(device)
        new_tg = tokenizer(healed_text, return_tensors="pt",
                           max_length=RUN_CONFIG["max_target_length"],
                           truncation=True, padding="max_length").to(device)

        device_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
        with autocast(device_type=device_type, enabled=RUN_CONFIG["use_mixed_precision"]):
            logits = model(new_in["input_ids"], new_tg["input_ids"][:, :-1])
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                new_tg["input_ids"][:, 1:].reshape(-1)
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_total += loss.item()
        updates += 1

    avg_loss = loss_total / max(1, updates)
    return avg_loss, updates

# ==============================================================
# Checkpointing Utilities
# ==============================================================

def save_checkpoint(model, entail_net, optimizer, step, name):
    path = os.path.join(RUN_CONFIG["save_dir"], f"{name}_step{step}.pt")
    torch.save({
        "model": model.state_dict(),
        "entail": entail_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step
    }, path)
    print(f"Saved checkpoint: {name}_step{step}.pt")

def load_checkpoint(model, entail_net, optimizer, path, strict=True):
    """
    Load checkpoint with dimension mismatch detection.
    
    Args:
        model: Model to load state into
        entail_net: Entailment network to load state into
        optimizer: Optimizer to load state into
        path: Path to checkpoint file
        strict: If True, raise error on mismatch. If False, skip incompatible checkpoints.
    """
    try:
        ckpt = torch.load(path, map_location=DEVICE)
        
        # Check if model dimensions match
        model_state = ckpt.get("model", {})
        if model_state:
            # Check embedding dimension by looking at embed.weight or pos_emb
            if "embed.weight" in model_state:
                ckpt_embed_dim = model_state["embed.weight"].shape[1]
                current_embed_dim = model.embed.weight.shape[1]
                
                if ckpt_embed_dim != current_embed_dim:
                    if strict:
                        raise RuntimeError(
                            f"Checkpoint dimension mismatch: checkpoint has d_model={ckpt_embed_dim}, "
                            f"but current model has d_model={current_embed_dim}. "
                            f"Delete old checkpoints or adjust RUN_CONFIG['embed_dim'] to match."
                        )
                    else:
                        print(f"Warning: Checkpoint dimension mismatch (ckpt: {ckpt_embed_dim}, model: {current_embed_dim}). "
                              f"Skipping checkpoint load. Starting fresh.")
                        return 0
        
        # Try to load model state dict
        try:
            model.load_state_dict(model_state, strict=True)
        except RuntimeError as e:
            if strict:
                raise
            else:
                print(f"Warning: Could not load model checkpoint due to dimension mismatch. Starting fresh.")
                return 0
        
        # Load entailment network and optimizer if model loaded successfully
        if "entail" in ckpt:
            try:
                entail_net.load_state_dict(ckpt["entail"], strict=True)
            except RuntimeError as e:
                print(f"Warning: Could not load entailment network: {e}")
        
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as e:
                print(f"Warning: Could not load optimizer state: {e}")
        
        step = ckpt.get("step", 0)
        print(f"Resumed from {path} (step {step})")
        return step
        
    except Exception as e:
        if strict:
            raise
        else:
            print(f"Warning: Could not load checkpoint from {path}: {e}. Starting fresh.")
            return 0

# ==============================================================
# LSHT-Tiny-Full (Multi-News Cleaned) — Part 4 : Evaluation + Main Loop
# ==============================================================

# --------------------------------------------------------------
# 🔍 Metrics setup (downloaded automatically on first use)
# --------------------------------------------------------------
def load_all_metrics():
    metrics = {
        "rouge": evaluate.load("rouge"),
        "bertscore": evaluate.load("bertscore"),
        "bleu": evaluate.load("bleu"),
        "questeval": evaluate.load("questeval"),
        "alignscore": evaluate.load("albertxu/alignscore")
    }
    return metrics

# --------------------------------------------------------------
# ⚖️ Metric computation
# --------------------------------------------------------------
@torch.no_grad()
def evaluate_model(model, entail_net, dataloader, tokenizer, device):
    model.eval()
    metrics = load_all_metrics()
    preds, refs, srcs = [], [], []

    for batch in tqdm(dataloader, desc="Evaluating", total=min(100, len(dataloader))):
        if len(preds) >= 100: break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        src_texts = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        device_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
        with autocast(device_type=device_type, enabled=RUN_CONFIG["use_mixed_precision"]):
            outputs = model.generate(
                input_ids=input_ids,
                max_length=RUN_CONFIG["max_target_length"],
                num_beams=RUN_CONFIG["beam_size"],
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id,
                eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
            )
        gen_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        tgt_texts = tokenizer.batch_decode(labels, skip_special_tokens=True)
        preds.extend(gen_texts)
        refs.extend(tgt_texts)
        srcs.extend(src_texts)

    print("Computing metrics ... this may take a few minutes")

    results = {}
    results["rouge"] = metrics["rouge"].compute(predictions=preds, references=refs)
    results["bertscore"] = metrics["bertscore"].compute(predictions=preds, references=refs, lang="en")
    results["bleu"] = metrics["bleu"].compute(predictions=preds, references=[[r] for r in refs])
    results["questeval"] = metrics["questeval"].compute(predictions=preds, sources=srcs)
    results["alignscore"] = metrics["alignscore"].compute(predictions=preds, sources=srcs)

    # Entailment score
    entail_scores = []
    for s, p in zip(srcs, preds):
        in_tok = tokenizer(p, return_tensors="pt", truncation=True, max_length=256).to(device)
        out = entail_net(model.embed(in_tok["input_ids"]))
        entail_scores.append(out.mean().item())
    results["entailment"] = {"mean": float(sum(entail_scores) / len(entail_scores))}

    print(json.dumps(results, indent=2))
    return results


# --------------------------------------------------------------
# Main training + self-learning + evaluation
# --------------------------------------------------------------
def main():
    device = RUN_CONFIG["device"]
    os.makedirs(RUN_CONFIG["save_dir"], exist_ok=True)

    tokenizer = BartTokenizerFast.from_pretrained("facebook/bart-base", token=False)
    train_dl, val_dl = create_dataloaders(limit_train=1000, limit_val=200)
    loaders = {"train": train_dl, "validation": val_dl}
    pad_id = tokenizer.pad_token_id
    # Use embed_dim from config to match EntailmentHead
    model = LSHTModel(
        vocab_size=tokenizer.vocab_size,
        d_model=RUN_CONFIG["embed_dim"],
        n_heads=RUN_CONFIG["num_heads"],
        n_layers=RUN_CONFIG["enc_layers"],
        d_ff=RUN_CONFIG["ff_dim"],
        dropout=RUN_CONFIG["dropout"]
    ).to(device)
    entail_net = EntailmentHead(RUN_CONFIG["embed_dim"]).to(device)

    optimizer = get_optimizer(model)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    # GradScaler only works with CUDA, use None for CPU/MPS
    scaler = GradScaler() if device.type == "cuda" else None
    start_step = 0

    # Auto-resume (with dimension mismatch handling)
    ckpts = [f for f in os.listdir(RUN_CONFIG["save_dir"]) if f.endswith(".pt")]
    if ckpts:
        last_ckpt = sorted(ckpts)[-1]
        # Try to load, but don't fail if dimensions don't match (start fresh instead)
        start_step = load_checkpoint(model, entail_net, optimizer,
                                     os.path.join(RUN_CONFIG["save_dir"], last_ckpt),
                                     strict=False)
    else:
        print("No checkpoints found. Starting training from scratch.")

    # ----------------------------------------------------------
    # Train
    # ----------------------------------------------------------
    for epoch in range(RUN_CONFIG["summ_epochs"]):
        model.train()
        epoch_loss = 0
        for i, batch in enumerate(tqdm(loaders["train"], desc=f"Epoch {epoch+1}")):
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            device_type = "cuda" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
            with autocast(device_type=device_type, enabled=RUN_CONFIG["use_mixed_precision"]):
                logits = model(src, tgt[:, :-1])
                loss = criterion(logits.reshape(-1, logits.size(-1)),
                                 tgt[:, 1:].reshape(-1))
            if scaler is not None:
                scaler.scale(loss).backward()
                if (i+1) % RUN_CONFIG["accum_steps"] == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if (i+1) % RUN_CONFIG["accum_steps"] == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1} avg_loss={epoch_loss/len(loaders['train']):.4f}")
        save_checkpoint(model, entail_net, optimizer, epoch+1, "summ")

    # ----------------------------------------------------------
    # Self-Learning refinement (2 passes)
    # ----------------------------------------------------------
    for pass_id in range(2):
        print(f"Self-Learn Pass {pass_id+1}")
        for i, batch in enumerate(tqdm(loaders["train"], desc=f"Self-Learn {pass_id+1}")):
            if i > 100: break  # short refinement
            avg_loss, updates = self_learning_update(model, entail_net, tokenizer,
                                                     batch, device, optimizer,
                                                     criterion, scaler, i)
            if updates > 0:
                print(f"Loss {avg_loss:.4f}")

    # ----------------------------------------------------------
    # Evaluate subset + save results
    # ----------------------------------------------------------
    results = evaluate_model(model, entail_net, loaders["validation"],
                             tokenizer, device)
    with open(os.path.join(RUN_CONFIG["save_dir"], "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("All done! Metrics saved to results.json")


if __name__ == "__main__":
    main()
