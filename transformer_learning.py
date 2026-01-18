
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
    "train_subset_frac": 0.1,           # use 5% data (good balance for T4)
    "val_subset_frac": 0.05,
    "max_input_length": 384,             # increase context slightly
    "max_target_length": 128,
    "embed_dim": 256,                    # higher model capacity for better ROUGE
    "num_heads": 8,
    "ff_dim": 1024,
    "enc_layers": 3,
    "dec_layers": 3,
    "dropout": 0.1,
    "batch_size": 2,
    "accum_steps": 2,                    # gradient accumulation to simulate batch=4
    "summ_epochs": 10,
    "entail_epochs": 3,
    "lr": 5e-4,                          # tuned for stability
    "entail_lr": 1e-4,
    "warmup_steps": 100,
    "beam_width": 3,
    "beam_max_len": 256,
    "alpha": 0.8,
    "entail_threshold": 0.7,
    "self_learning_threshold": 0.85,
    "self_learning_passes": 2,
    "max_retry": 1,
    "save_dir": "./checkpoints_mvp",
    "device": torch.device("mps" if torch.mps.is_available() else "cpu"),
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
    "self_test": True,
    # New summary length constraints
    "min_summary_words": 50,
    "max_summary_words": 200,
}

torch.manual_seed(RUN_CONFIG["seed"])
random.seed(RUN_CONFIG["seed"])


# ---------------------------
# Data loading & tokenization
# ---------------------------
def load_and_preprocess_data(tokenizer):
    print("Loading POC dataset...")
    try:
        dataset = load_dataset("Awesome075/multi_news_parquet", token=False)
        print(f"Loaded Multi-News: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    except Exception as e:
        print(f"Multi-News error: {e} — falling back to CNN/DailyMail subset.")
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

# ---------------------------
# Rotary + Transformer components 
# ---------------------------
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
            try:
                seq_len = x.size(-2)
            except Exception:
                seq_len = self.max_position_embeddings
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
    q_embed = None
    k_embed = None
    if cos is not None and cos.ndim == 3:
        cos_exp = cos.unsqueeze(1)
        sin_exp = sin.unsqueeze(1)
    else:
        cos_exp = cos
        sin_exp = sin
    if q is not None:
        q_dim = q.shape[-1]
        cos_q = cos_exp[..., :q_dim]
        sin_q = sin_exp[..., :q_dim]
        q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
    if k is not None:
        k_dim = k.shape[-1]
        cos_k = cos_exp[..., :k_dim]
        sin_k = sin_exp[..., :k_dim]
        k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
    return q_embed, k_embed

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
        self.rotary_emb = RotaryEmbedding(self.head_dim, max_position_embeddings=RUN_CONFIG["max_position_embeddings"], base=rotary_base)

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
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, max_len, dropout, rotary_base=10000, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList([EncoderLayer(embed_dim, num_heads, ff_dim, dropout, rotary_base) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Decoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, max_len, dropout, rotary_base=10000, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.layers = nn.ModuleList([DecoderLayer(embed_dim, num_heads, ff_dim, dropout, rotary_base) for _ in range(num_layers)])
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

    @torch.no_grad()
    def generate(self, src, tokenizer, beam_width=4, max_len=128):
        src_mask = self.make_src_mask(src)
        memory = self.encoder(src, src_mask)
        B = src.size(0)
        device = self.device
        start_token = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else (self.tgt_pad_idx + 1)
        ys = torch.ones(B, 1, dtype=torch.long, device=device).fill_(start_token)
        for i in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(ys)
            out = self.decoder(ys, memory, src_mask, tgt_mask)
            probs = F.softmax(out[:, -1, :], dim=-1)
            next_token = torch.argmax(probs, dim=-1).unsqueeze(-1)
            ys = torch.cat([ys, next_token], dim=1)
            if tokenizer.eos_token_id is not None:
                if (next_token == tokenizer.eos_token_id).all():
                    break
        return ys

# ---------------------------
# Entailment Head
# ---------------------------
class EntailmentHead(nn.Module):
    def __init__(self, embed_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(64, embed_dim // 2)
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, src_repr, sum_repr):
        combined = torch.cat([src_repr, sum_repr], dim=-1)
        x = F.relu(self.fc1(combined))
        logits = self.fc2(x)
        return logits

def mean_pooling(seq_repr, pad_mask):
    B, S, D = seq_repr.size()
    mask = pad_mask.squeeze(1).squeeze(1).float().unsqueeze(-1)
    summed = (seq_repr * mask).sum(dim=1)
    lengths = mask.sum(dim=1).clamp(min=1.0)
    return summed / lengths

def tokens_to_text(tokenizer, tokens):
    """
    Safely decodes generated tokens from various possible formats:
    - torch.Tensor
    - list of tensors
    - nested lists
    - [(tensor, score)] outputs from beam/self-healing
    """
    import torch

    # Handle [(tensor, score)] from beam search
    if isinstance(tokens, list):
        if len(tokens) == 0:
            return ""
        # If list of tuples
        if isinstance(tokens[0], tuple):
            tokens = tokens[0][0]
        # If nested list of lists
        elif isinstance(tokens[0], list):
            tokens = tokens[0]
        # If list of ints → convert to tensor
        elif isinstance(tokens[0], int):
            tokens = torch.tensor(tokens)

    # Convert tensor → list
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().tolist()

    # Flatten nested lists
    if len(tokens) > 0 and isinstance(tokens[0], list):
        tokens = tokens[0]

    # Filter unwanted tokens
    filtered = [tid for tid in tokens if tid not in (
        tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id)]

    # Decode safely
    if len(filtered) == 0:
        return ""
    return tokenizer.decode(filtered, skip_special_tokens=True, clean_up_tokenization_spaces=True)


# ---------------------------
# Lightweight entity/date utils
# ---------------------------
def extract_years(text: str) -> List[str]:
    out = []
    cur = ""
    for ch in text:
        if ch.isdigit():
            cur += ch
            if len(cur) == 4:
                out.append(cur)
                cur = ""
        else:
            cur = ""
    return list(sorted(set(out)))

def extract_entities_heuristic(text: str) -> List[str]:
    ents = []
    tokens = text.split()
    cur = []
    for tok in tokens:
        if tok[:1].isupper() and tok[1:].islower():
            cur.append(tok)
        else:
            if len(cur) > 0:
                ents.append(" ".join(cur))
                cur = []
    if len(cur) > 0:
        ents.append(" ".join(cur))
    return list(sorted(set(ents)))

# ---------------------------
# Beam & Rerank
# ---------------------------
def expand_ngram_blocking(seq_tokens: List[int], candidate_token: int, n: int) -> bool:
    if n <= 0 or len(seq_tokens) < n - 1:
        return False
    if (n - 1) > 0:
        new_ngram = tuple(seq_tokens[-(n-1):] + [candidate_token])
    else:
        new_ngram = (candidate_token,)
    existing_ngrams = set()
    for i in range(len(seq_tokens) - (n - 1)):
        existing_ngrams.add(tuple(seq_tokens[i:i+n]))
    return new_ngram in existing_ngrams

@torch.no_grad()
def beam_search_generate(model: Transformer, src: torch.Tensor, tokenizer: BartTokenizerFast, device: torch.device,
                         beam_width=4, max_len=None, length_penalty=1.0, ngram_block=3,
                         min_words=50, max_words=200, top_p=0.95):
    """
    Improved beam search with:
    - n-gram blocking
    - optional top-p filtering
    - soft length penalty
    - word-length range filtering (50–200 words)
    """
    if max_len is None:
        max_len = RUN_CONFIG["beam_max_len"]
    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encoder(src, src_mask)
    B = src.size(0)
    assert B == 1, "beam_search_generate currently supports batch size 1"

    init_id = torch.tensor(
        [[tokenizer.bos_token_id if tokenizer.bos_token_id is not None else (model.tgt_pad_idx + 1)]],
        device=device
    )
    beams = [(init_id, 0.0)]
    completed = []

    for step in range(max_len):
        all_candidates = []
        for seq, score in beams:
            last_token = seq[0, -1].item()
            # early stop if EOS
            if tokenizer.eos_token_id is not None and last_token == tokenizer.eos_token_id:
                seq_padded = F.pad(seq, (0, RUN_CONFIG["max_target_length"] - seq.size(1)),
                                   value=tokenizer.pad_token_id)
                completed.append((seq_padded, score))
                continue

            tgt_mask = model.make_tgt_mask(seq)
            out = model.decoder(seq, memory, src_mask, tgt_mask)
            logits = out[:, -1, :]

            # top-p filtering for diversity
            probs = F.softmax(logits, dim=-1).squeeze(0)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_probs[cumulative_probs > top_p] = 0
            sorted_probs /= sorted_probs.sum() + 1e-8
            log_probs = torch.log(sorted_probs + 1e-8)
            topk_logp, topk_idx = torch.topk(log_probs, beam_width)
            topk_logp = topk_logp.tolist()
            topk_idx = sorted_idx[topk_idx].tolist()

            seq_tokens = seq[0].tolist()
            for k in range(len(topk_idx)):
                token_id = topk_idx[k]
                token_logp = topk_logp[k]
                # n-gram blocking
                if ngram_block and expand_ngram_blocking(seq_tokens, token_id, ngram_block):
                    continue
                new_seq = torch.cat([seq, torch.tensor([[token_id]], device=device)], dim=1)
                new_score = score + token_logp
                all_candidates.append((new_seq, new_score))

        # prune beams
        beams = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:beam_width]
        if len(beams) == 0:
            break

    final_candidates = completed + beams
    normalized = []
    for seq, score in final_candidates:
        length = seq.size(1)
        norm_score = score / (length ** length_penalty)

        # decode to check word length
        text = tokenizer.decode(seq[0], skip_special_tokens=True)
        wc = len(text.split())
        # penalize too short or long summaries
        if wc < min_words or wc > max_words:
            norm_score -= 5.0  # heavy penalty but not full discard

        seq_padded = F.pad(seq, (0, RUN_CONFIG["max_target_length"] - seq.size(1)),
                           value=tokenizer.pad_token_id)
        normalized.append((seq_padded, norm_score))

    normalized = sorted(normalized, key=lambda x: x[1], reverse=True)[:beam_width]
    return normalized, memory


def rerank_with_entailment(model: Transformer, entail_net: EntailmentHead, src: torch.Tensor,
                           beam_candidates: List[Tuple[torch.Tensor, float]],
                           tokenizer: BartTokenizerFast, device: torch.device, alpha=0.8):
    entail_net.eval()
    ranked = []
    src_mask = model.make_src_mask(src)
    with torch.no_grad():
        src_repr_seq = model.encoder(src, src_mask)
        src_repr = mean_pooling(src_repr_seq, src_mask)
    src_text = tokens_to_text(tokenizer, src[0])
    src_years = extract_years(src_text)
    src_ents = extract_entities_heuristic(src_text)

    for seq, beam_score in beam_candidates:
        seq_pad = seq.clone()
        sum_mask = model.make_src_mask(seq_pad)
        with torch.no_grad():
            sum_repr_seq = model.encoder(seq_pad, sum_mask)
            sum_repr = mean_pooling(sum_repr_seq, sum_mask)
            logits = entail_net(src_repr, sum_repr)
            probs = F.softmax(logits, dim=-1)
            entail_prob = probs[0, 1].item()
        decoded = tokens_to_text(tokenizer, seq[0])
        dec_years = extract_years(decoded)
        dec_ents = extract_entities_heuristic(decoded)

        # Entity/date constraints and bias
        bias = 0.0
        if any(y not in src_years for y in dec_years):
            bias -= RUN_CONFIG["date_mismatch_penalty"]
        hallucinated = [e for e in dec_ents if e not in src_ents]
        if len(hallucinated) > 0:
            bias -= RUN_CONFIG["entity_hallucination_penalty"] * min(1.0, len(hallucinated) / max(1, len(dec_ents)))
        overlap = len([e for e in dec_ents if e in src_ents])
        if overlap > 0:
            bias += RUN_CONFIG["entity_bias_weight"] * (overlap / max(1, len(dec_ents)))

        final_score = beam_score + alpha * float(entail_prob) + bias
        ranked.append((decoded, final_score, float(entail_prob), beam_score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked

# ---------------------------
# Windowed + Memory helpers
# ---------------------------
def chunk_into_windows(src: torch.Tensor, pad_token_id: int, window_size: int, stride: int) -> List[torch.Tensor]:
    assert src.dim() == 2 and src.size(0) == 1, "chunk_into_windows expects src shape [1, S]"
    with torch.no_grad():
        non_pad_len = int((src[0] != pad_token_id).sum().item())
        tokens = src[0, :non_pad_len]
    windows = []
    pos = 0
    while pos < tokens.size(0):
        end = min(pos + window_size, tokens.size(0))
        win = tokens[pos:end].unsqueeze(0)
        windows.append(win.to(src.device))
        if end == tokens.size(0):
            break
        pos += stride
    return windows

def _select_topk_by_norm(hidden: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    B, S, D = hidden.shape
    if k <= 0:
        return torch.empty(B, 0, D, device=hidden.device, dtype=hidden.dtype)
    key_mask = mask.squeeze(1).squeeze(1)
    norms = torch.norm(hidden, dim=-1)
    norms = norms.masked_fill(~key_mask, float('-inf'))
    k = min(k, S)
    topk_vals, topk_idx = torch.topk(norms, k=k, dim=1)
    out = []
    for b in range(B):
        idx = topk_idx[b]
        out.append(hidden[b:b+1, idx, :])
    return torch.cat(out, dim=0)

@torch.no_grad()
def build_windowed_memory(model: Transformer,
                          src: torch.Tensor,
                          pad_token_id: int,
                          window_size: int = 512,
                          stride: int = 256,
                          mem_per_window: int = 8,
                          max_mem_tokens: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    assert src.size(0) == 1, "build_windowed_memory currently supports batch size 1"
    device = src.device
    windows = chunk_into_windows(src, pad_token_id, window_size, stride)
    mem_bank = []
    total_tokens = 0
    for w in windows:
        w_mask = model.make_src_mask(w)
        hidden = model.encoder(w, w_mask)
        pooled = _select_topk_by_norm(hidden, w_mask, mem_per_window)
        mem_bank.append(pooled)
        total_tokens += pooled.size(1)
        while total_tokens > max_mem_tokens and len(mem_bank) > 0:
            drop = mem_bank.pop(0)
            total_tokens -= drop.size(1)

    if len(mem_bank) == 0:
        w = windows[0]
        w_mask = model.make_src_mask(w)
        hidden = model.encoder(w, w_mask)
        pooled = _select_topk_by_norm(hidden, w_mask, mem_per_window)
        mem_bank.append(pooled)
        total_tokens = pooled.size(1)

    memory = torch.cat(mem_bank, dim=1)
    src_mask_mem = torch.ones(1, 1, 1, memory.size(1), dtype=torch.bool, device=device)
    return memory, src_mask_mem

@torch.no_grad()
def beam_search_generate_from_memory(model: Transformer, memory: torch.Tensor, src_mask_mem: torch.Tensor,
                                     tokenizer: BartTokenizerFast, device: torch.device,
                                     beam_width=4, max_len=None, length_penalty=1.0, ngram_block=3):
    if max_len is None:
        max_len = RUN_CONFIG["beam_max_len"]
    model.eval()
    B = memory.size(0)
    assert B == 1, "beam_search_generate_from_memory currently supports batch size 1"

    init_id = torch.tensor([[tokenizer.bos_token_id if tokenizer.bos_token_id is not None else (model.tgt_pad_idx + 1)]],
                           device=device)
    beams = [(init_id, 0.0)]
    completed = []
    for step in range(max_len):
        all_candidates = []
        for seq, score in beams:
            last_token = seq[0, -1].item()
            if tokenizer.eos_token_id is not None and last_token == tokenizer.eos_token_id:
                seq_padded = torch.nn.functional.pad(
                    seq, (0, RUN_CONFIG["max_target_length"] - seq.size(1)), value=tokenizer.pad_token_id
                )
                completed.append((seq_padded, score))
                continue
            tgt_mask = model.make_tgt_mask(seq)
            out = model.decoder(seq, memory, src_mask_mem, tgt_mask)
            logits = out[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            topk_logp, topk_idx = torch.topk(log_probs, beam_width, dim=-1)
            topk_logp = topk_logp[0].tolist()
            topk_idx = topk_idx[0].tolist()
            seq_tokens = seq[0].tolist()
            for k in range(len(topk_idx)):
                token_id = topk_idx[k]
                token_logp = topk_logp[k]
                if ngram_block and expand_ngram_blocking(seq_tokens, token_id, ngram_block):
                    continue
                new_seq = torch.cat([seq, torch.tensor([[token_id]], device=device)], dim=1)
                new_score = score + token_logp
                all_candidates.append((new_seq, new_score))
        beams = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:beam_width]
        if len(beams) == 0:
            break

    final_candidates = completed + beams
    normalized = []
    for seq, score in final_candidates:
        length = seq.size(1)
        norm_score = score / (length ** length_penalty)
        seq_padded = torch.nn.functional.pad(
            seq, (0, RUN_CONFIG["max_target_length"] - seq.size(1)), value=tokenizer.pad_token_id
        )
        normalized.append((seq_padded, norm_score))
    normalized = sorted(normalized, key=lambda x: x[1], reverse=True)[:beam_width]
    return normalized, memory

@torch.no_grad()
def windowed_beam_search_generate(model: Transformer, src: torch.Tensor, tokenizer: BartTokenizerFast, device: torch.device,
                                  beam_width=4, window_size=None, stride=None,
                                  mem_per_window: int = 8, max_mem_tokens: int = 128,
                                  length_penalty=1.0, ngram_block=3):
    if window_size is None:
        window_size = RUN_CONFIG["max_input_length"]
    if stride is None:
        stride = max(1, window_size // 2)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    memory, src_mask_mem = build_windowed_memory(
        model, src, pad_token_id=pad_id, window_size=window_size, stride=stride,
        mem_per_window=mem_per_window, max_mem_tokens=max_mem_tokens
    )
    return beam_search_generate_from_memory(
        model, memory, src_mask_mem, tokenizer, device,
        beam_width=beam_width, max_len=RUN_CONFIG["beam_max_len"],
        length_penalty=length_penalty, ngram_block=ngram_block
    )

# ---------------------------
# Collate
# ---------------------------
def collate_fn(batch, pad_token_id):
    input_ids = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
    labels = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
    src = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    tgt = pad_sequence(labels, batch_first=True, padding_value=pad_token_id)
    return {"input_ids": src, "labels": tgt}

# ---------------------------
# Entailment Pairs
# ---------------------------
def create_entailment_training_pairs(batch, tokenizer, device, model=None, include_model_negatives=True, beam_width=2):
    src = batch["input_ids"].to(device)
    gold = batch["labels"].to(device)
    B = src.size(0)
    pairs_src = []
    pairs_sum = []
    pairs_label = []

    # Positive pairs
    for i in range(B):
        pairs_src.append(src[i:i+1])
        pairs_sum.append(gold[i:i+1])
        pairs_label.append(1)

    # Negative pairs by shuffling
    if B > 1:
        perm = list(range(B))
        random.shuffle(perm)
        for i in range(B):
            if perm[i] == i:
                continue
            pairs_src.append(src[i:i+1])
            pairs_sum.append(gold[perm[i]:perm[i]+1])
            pairs_label.append(0)

    # Model negatives via beam search
    if include_model_negatives and model is not None:
        model.eval()
        for i in range(B):
            s = src[i:i+1]
            with torch.no_grad():
                candidates, _ = beam_search_generate(model, s, tokenizer, device,
                                                    beam_width=beam_width, max_len=RUN_CONFIG["beam_max_len"],
                                                    length_penalty=RUN_CONFIG["length_penalty"], ngram_block=RUN_CONFIG["ngram_block"])
            chosen_neg = None
            gold_ids = gold[i].tolist()
            for seq, score in candidates:
                if seq.size(1) == 0:
                    continue
                if seq[0].tolist() != gold_ids:
                    chosen_neg = seq
                    break
            if chosen_neg is not None:
                pairs_src.append(s)
                pairs_sum.append(chosen_neg)
                pairs_label.append(0)

    # Pad to consistent length
    pairs_src = [torch.nn.functional.pad(s, (0, RUN_CONFIG["max_input_length"] - s.size(1)), value=tokenizer.pad_token_id) for s in pairs_src]
    pairs_sum = [torch.nn.functional.pad(s, (0, RUN_CONFIG["max_target_length"] - s.size(1)), value=tokenizer.pad_token_id) for s in pairs_sum]
    
    return pairs_src, pairs_sum, pairs_label

# ---------------------------
# ROUGE Eval
# ---------------------------
def evaluate_rouge(model: Transformer, val_loader, tokenizer, device, max_samples=None):
    if max_samples is None:
        max_samples = RUN_CONFIG["eval_max_samples"]
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    model.eval()
    scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    sample_count = 0
    with torch.no_grad():
        for batch in val_loader:
            if sample_count >= max_samples:
                break
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            try:
                beams, _ = windowed_beam_search_generate(
                    model, src[:1], tokenizer, device,
                    beam_width=RUN_CONFIG["beam_width"],
                    window_size=RUN_CONFIG["hier_chunk_window"],
                    stride=RUN_CONFIG["hier_chunk_stride"],
                    mem_per_window=8, max_mem_tokens=128,
                    length_penalty=RUN_CONFIG["length_penalty"],
                    ngram_block=RUN_CONFIG["ngram_block"]
                )
                generated = beams[0][0]
                if isinstance(generated, torch.Tensor):
                    generated = generated[0]
            except Exception:
                generated = model.generate(src, tokenizer)
            for j in range(min(src.size(0), generated.size(0))):
                if sample_count >= max_samples:
                    break
                if isinstance(generated, list) and len(generated) > 0 and isinstance(generated[0], tuple):
                    generated = generated[0][0]
                pred = tokens_to_text(tokenizer, generated)
                ref = tokens_to_text(tokenizer, tgt[j])
                score = scorer.score(ref, pred)
                scores['rouge1'].append(score['rouge1'].fmeasure)
                scores['rouge2'].append(score['rouge2'].fmeasure)
                scores['rougeL'].append(score['rougeL'].fmeasure)
                sample_count += 1
    return {k: np.mean(v) if len(v) > 0 else 0.0 for k, v in scores.items()}

# ---------------------------
# Training Loops
# ---------------------------
def get_noam_scheduler(optimizer, warmup_steps):
    def lr_lambda(step):
        step = max(1, step)
        return (1.0 / (step ** 0.5)) * min(step * (warmup_steps ** -1.5), step ** -0.5)
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_summarizer(model: Transformer, train_loader, val_loader, optimizer, criterion, device, num_epochs=1, tokenizer=None):
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    scheduler = get_noam_scheduler(optimizer, RUN_CONFIG["warmup_steps"])
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        iter_bar = tqdm(train_loader, desc=f"Summ Train Epoch {epoch+1}")
        for i, batch in enumerate(iter_bar):
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            tgt_input = tgt[:, :-1]
            tgt_target = tgt[:, 1:].reshape(-1)
            with torch.amp.autocast(device_type=device.type):
                out = model(src, tgt_input)
                logits = out.reshape(-1, out.shape[-1])
                loss = criterion(logits, tgt_target)
            if scaler:
                scaler.scale(loss / RUN_CONFIG["accum_steps"]).backward()
            else:
                (loss / RUN_CONFIG["accum_steps"]).backward()
            if (i + 1) % RUN_CONFIG["accum_steps"] == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss.item()
            iter_bar.set_postfix(train_loss=total_loss / (1 + iter_bar.n))
        print(f"[Summarizer] Epoch {epoch+1} train loss: {total_loss / max(1, len(train_loader)):.4f}")
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Summ Validation"):
                src = batch["input_ids"].to(device)
                tgt = batch["labels"].to(device)
                tgt_input = tgt[:, :-1]
                tgt_target = tgt[:, 1:].reshape(-1)
                with torch.amp.autocast(device_type=device.type):
                    out = model(src, tgt_input)
                    l = criterion(out.reshape(-1, out.shape[-1]), tgt_target)
                val_loss += l.item()
        print(f"[Summarizer] Epoch {epoch+1} val loss: {val_loss / max(1, len(val_loader)):.4f}")
        if tokenizer:
            rouge_scores = evaluate_rouge(model, val_loader, tokenizer, device)
            print(f"[Summarizer] Epoch {epoch+1} ROUGE-1/2/L: {rouge_scores['rouge1']:.4f}/{rouge_scores['rouge2']:.4f}/{rouge_scores['rougeL']:.4f}")
        save_checkpoint(RUN_CONFIG["save_dir"], f"summ_epoch_{epoch+1}", model, None)

def train_entailment_head(model: Transformer, entail_net: EntailmentHead,
                          train_loader, val_loader, optimizer, criterion, device,
                          tokenizer, num_epochs=1):
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    scheduler = get_noam_scheduler(optimizer, RUN_CONFIG["warmup_steps"])
    for epoch in range(num_epochs):
        entail_net.train()
        total_loss = 0.0
        optimizer.zero_grad()
        iter_bar = tqdm(train_loader, desc=f"Entail Train Epoch {epoch+1}")
        for i, batch in enumerate(iter_bar):
            pairs_src, pairs_sum, pairs_label = create_entailment_training_pairs(batch, tokenizer, device, model=model,
                                                                                 include_model_negatives=True, beam_width=2)
            if len(pairs_src) == 0:
                continue
            mini_batch_size = 8
            loss_accum = 0.0
            count = 0
            for start in range(0, len(pairs_src), mini_batch_size):
                end = min(start + mini_batch_size, len(pairs_src))
                batch_src = torch.cat(pairs_src[start:end], dim=0)
                batch_sum = torch.cat(pairs_sum[start:end], dim=0)
                labels = torch.tensor(pairs_label[start:end], dtype=torch.long, device=device)
                src_mask = model.make_src_mask(batch_src)
                sum_mask = model.make_src_mask(batch_sum)
                with torch.no_grad():
                    src_repr_seq = model.encoder(batch_src, src_mask)
                    sum_repr_seq = model.encoder(batch_sum, sum_mask)
                src_repr = mean_pooling(src_repr_seq, src_mask)
                sum_repr = mean_pooling(sum_repr_seq, sum_mask)
                with torch.amp.autocast(device_type=device.type):
                    logits = entail_net(src_repr, sum_repr)
                    loss = criterion(logits, labels)
                if scaler:
                    scaler.scale(loss / RUN_CONFIG["accum_steps"]).backward()
                else:
                    (loss / RUN_CONFIG["accum_steps"]).backward()
                loss_accum += loss.item()
                count += 1
            if (i + 1) % RUN_CONFIG["accum_steps"] == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(entail_net.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(entail_net.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss_accum
            iter_bar.set_postfix(entail_train_loss=total_loss / (1 + iter_bar.n))
        print(f"[Entail] Epoch {epoch+1} train loss: {total_loss / max(1, len(train_loader)):.4f}")
        entail_net.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Entail Validation"):
                pairs_src, pairs_sum, pairs_label = create_entailment_training_pairs(batch, tokenizer, device, model=model,
                                                                                     include_model_negatives=False)
                if len(pairs_src) == 0:
                    continue
                batch_src = torch.cat(pairs_src, dim=0)
                batch_sum = torch.cat(pairs_sum, dim=0)
                labels = torch.tensor(pairs_label, dtype=torch.long, device=device)
                src_mask = model.make_src_mask(batch_src)
                sum_mask = model.make_src_mask(batch_sum)
                src_repr = mean_pooling(model.encoder(batch_src, src_mask), src_mask)
                sum_repr = mean_pooling(model.encoder(batch_sum, sum_mask), sum_mask)
                logits = entail_net(src_repr, sum_repr)
                l = criterion(logits, labels)
                val_loss += l.item()
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total if total > 0 else 0.0
        print(f"[Entail] Epoch {epoch+1} val loss: {val_loss / max(1, len(val_loader)):.4f}, acc: {acc:.4f}")
        save_checkpoint(RUN_CONFIG["save_dir"], f"entail_epoch_{epoch+1}", model, entail_net)

# ---------------------------
# Self-Healing & Self-Learning
# ---------------------------
def self_healing_generate_full(model, entail_net, tokenizer, src_text, device,
                               beam_width=2, max_len=128, entail_threshold=0.7):
    model.eval()
    entail_net.eval()
    with torch.no_grad():
        inputs = tokenizer(src_text, max_length=RUN_CONFIG["max_input_length"],
                           truncation=True, padding="max_length", return_tensors="pt").to(device)
        src = inputs["input_ids"]
        src_mask = model.make_src_mask(src)
        memory = model.encoder(src, src_mask)
        src_repr_seq = model.encoder(src, src_mask)
        src_repr = mean_pooling(src_repr_seq, src_mask)

        summary_tokens = torch.tensor([[tokenizer.bos_token_id]], device=device)

        for _ in range(max_len):
            tgt_mask = model.make_tgt_mask(summary_tokens)
            out = model.decoder(summary_tokens, memory, src_mask, tgt_mask)
            next_logits = out[:, -1, :]
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.argmax(probs, dim=-1).unsqueeze(0)

            # Faithfulness adjustment
            sum_mask = model.make_src_mask(summary_tokens)
            sum_repr_seq = model.encoder(summary_tokens, sum_mask)
            sum_repr = mean_pooling(sum_repr_seq, sum_mask)
            logits = entail_net(src_repr, sum_repr)
            probs_entail = F.softmax(logits, dim=-1)
            entail_score = probs_entail[0, 1].item()
            if entail_score < entail_threshold:
                probs = probs ** 0.7
                next_token = torch.multinomial(probs, 1)

            # Enforce summary length
            decoded = tokenizer.decode(summary_tokens.squeeze(), skip_special_tokens=True)
            word_count = len(decoded.split())

            if word_count >= RUN_CONFIG["max_summary_words"]:
                break
            if word_count < RUN_CONFIG["min_summary_words"] and next_token.item() == tokenizer.eos_token_id:
                continue

            summary_tokens = torch.cat([summary_tokens, next_token], dim=1)
            if next_token.item() == tokenizer.eos_token_id:
                break

        final_summary = tokenizer.decode(summary_tokens.squeeze(), skip_special_tokens=True)
        return final_summary


def self_learning_update(model, entail_net, tokenizer, src_batch, device,
                         optimizer, criterion, alpha=RUN_CONFIG["alpha"], entail_threshold=RUN_CONFIG["self_learning_threshold"],
                         passes=1):
    model.train()
    entail_net.eval()
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    records = []
    for i in range(src_batch.size(0)):
        s = src_batch[i:i+1]
        # Convert tensor to text for self_healing_generate_full
        src_text = tokenizer.decode(s.squeeze(), skip_special_tokens=True)
        healed_text = self_healing_generate_full(model, entail_net, tokenizer, src_text, device)
        # Calculate entailment score for the healed text
        with torch.no_grad():
            healed_tokens = tokenizer(healed_text, return_tensors="pt", max_length=RUN_CONFIG["max_target_length"],
                                     truncation=True, padding="max_length").to(device)
            src_mask = model.make_src_mask(s)
            healed_mask = model.make_src_mask(healed_tokens.input_ids)
            src_repr_seq = model.encoder(s, src_mask)
            healed_repr_seq = model.encoder(healed_tokens.input_ids, healed_mask)
            src_repr = mean_pooling(src_repr_seq, src_mask)
            healed_repr = mean_pooling(healed_repr_seq, healed_mask)
            logits = entail_net(src_repr, healed_repr)
            probs = F.softmax(logits, dim=-1)
            entail_prob = probs[0, 1].item()
        records.append((i, s, healed_text, entail_prob, 1))
    records = sorted(records, key=lambda x: x[3], reverse=True)
    total_updates = 0
    loss_accum = 0.0
    for p in range(passes):
        for rec in records:
            i, s, healed_text, entail_prob, attempts = rec
            if healed_text is None or entail_prob < entail_threshold:
                continue
            tgt_ids = tokenizer(healed_text, return_tensors="pt", max_length=RUN_CONFIG["max_target_length"],
                                truncation=True, padding="max_length").input_ids.to(device)
            tgt_input = tgt_ids[:, :-1]
            tgt_labels = tgt_ids[:, 1:]
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type):
                logits = model(s, tgt_input)
                loss = criterion(logits.view(-1, logits.size(-1)), tgt_labels.view(-1))
                weighted_loss = loss * float(entail_prob)
            if scaler:
                scaler.scale(weighted_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                weighted_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_updates += 1
            loss_accum += weighted_loss.item()
    return loss_accum / total_updates if total_updates > 0 else 0.0, total_updates

# ---------------------------
# Checkpoints
# ---------------------------
def save_checkpoint(save_dir, step_desc, model, entail_net=None, optim_summ=None, optim_entail=None):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"checkpoint_{step_desc}.pth")
    payload = {
        "model_state": model.state_dict(),
    }
    if entail_net is not None:
        payload["entail_state"] = entail_net.state_dict()
    if optim_summ is not None:
        payload["optim_summ"] = optim_summ.state_dict()
    if optim_entail is not None:
        payload["optim_entail"] = optim_entail.state_dict()
    torch.save(payload, path)
    print(f"Saved checkpoint to {path}")

def load_checkpoint(path, model, entail_net=None, optim_summ=None, optim_entail=None, device=None):
    if not os.path.exists(path):
        print(f"Checkpoint {path} not found; skipping.")
        return
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model_state"])
    if entail_net and "entail_state" in payload:
        entail_net.load_state_dict(payload["entail_state"])
    if optim_summ and "optim_summ" in payload:
        optim_summ.load_state_dict(payload["optim_summ"])
    if optim_entail and "optim_entail" in payload:
        optim_entail.load_state_dict(payload["optim_entail"])
    print(f"Loaded checkpoint from {path}")

# ---------------------------
# Main
# ---------------------------
def main():
    device = RUN_CONFIG["device"]
    print("Using device:", device)
    if device.type == 'cpu':
        print("Warning: CPU is slow for POC; use GPU.")

    tokenizer = BartTokenizerFast.from_pretrained("facebook/bart-base", token=False)
    dataset = load_and_preprocess_data(tokenizer)

    print("Tokenizing dataset...")
    def _tok(ex):
        return tokenize_function(ex, tokenizer)
    tokenized_train = dataset["train"].map(_tok, batched=True, remove_columns=dataset["train"].column_names)
    tokenized_val = dataset["validation"].map(_tok, batched=True, remove_columns=dataset["validation"].column_names)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    train_loader = DataLoader(tokenized_train, batch_size=RUN_CONFIG["batch_size"], shuffle=True,
                              collate_fn=lambda b: collate_fn(b, pad_id))
    val_loader = DataLoader(tokenized_val, batch_size=RUN_CONFIG["batch_size"], shuffle=False,
                            collate_fn=lambda b: collate_fn(b, pad_id))

    vocab_size = tokenizer.vocab_size
    src_pad_idx = pad_id
    tgt_pad_idx = pad_id
    max_len = RUN_CONFIG["max_position_embeddings"]
    rotary_base = RUN_CONFIG["rotary_base"]

    encoder = Encoder(RUN_CONFIG["enc_layers"], RUN_CONFIG["embed_dim"], RUN_CONFIG["num_heads"], RUN_CONFIG["ff_dim"],
                      vocab_size, max_len, RUN_CONFIG["dropout"], rotary_base, padding_idx=pad_id)
    decoder = Decoder(RUN_CONFIG["dec_layers"], RUN_CONFIG["embed_dim"], RUN_CONFIG["num_heads"], RUN_CONFIG["ff_dim"],
                      vocab_size, max_len, RUN_CONFIG["dropout"], rotary_base, padding_idx=pad_id)
    model = Transformer(encoder, decoder, src_pad_idx, tgt_pad_idx, device).to(device)

    print(f"MVP Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    entail_net = EntailmentHead(RUN_CONFIG["embed_dim"]).to(device)

    optim_summ = optim.Adam(model.parameters(), lr=RUN_CONFIG["lr"], weight_decay=0.01)
    criterion_summ = nn.CrossEntropyLoss(ignore_index=tgt_pad_idx)

    optim_entail = optim.Adam(entail_net.parameters(), lr=RUN_CONFIG["entail_lr"], weight_decay=0.01)
    criterion_entail = nn.CrossEntropyLoss()

    load_checkpoint(os.path.join(RUN_CONFIG["save_dir"], "final_mvp.pth"), model, entail_net, optim_summ, optim_entail, device)

    if RUN_CONFIG.get("self_test", False):
        print("\n==> Self-test: minimal end-to-end checks")
        model.eval()
        sample_batch = next(iter(val_loader))
        src = sample_batch["input_ids"][:1].to(device)
        tgt = sample_batch["labels"][:1].to(device)
        with torch.no_grad():
            out = model(src, tgt[:, :-1])
        print("[Self-test] forward: OK", out.shape)
        with torch.no_grad():
            gen = model.generate(src, tokenizer, beam_width=RUN_CONFIG["beam_width"], max_len=RUN_CONFIG["beam_max_len"]) 
        print("[Self-test] generate: OK", gen.shape)
        try:
            beams, _ = windowed_beam_search_generate(model, src, tokenizer, device,
                                                     beam_width=RUN_CONFIG["beam_width"],
                                                     window_size=RUN_CONFIG["hier_chunk_window"],
                                                     stride=RUN_CONFIG["hier_chunk_stride"],
                                                     mem_per_window=4, max_mem_tokens=64,
                                                     length_penalty=RUN_CONFIG["length_penalty"],
                                                     ngram_block=RUN_CONFIG["ngram_block"]) 
            print("[Self-test] windowed beam: OK", len(beams))
        except Exception as e:
            print("[Self-test] windowed beam error:", e)
        entail_net.eval()
        with torch.no_grad():
            s_mask = model.make_src_mask(src)
            t_mask = model.make_src_mask(tgt)
            s_repr = mean_pooling(model.encoder(src, s_mask), s_mask)
            t_repr = mean_pooling(model.encoder(tgt, t_mask), t_mask)
            logits = entail_net(s_repr, t_repr)
        print("[Self-test] entailment head: OK", logits.shape)
        try:
            candidates, _ = beam_search_generate(model, src, tokenizer, device,
                                                 beam_width=RUN_CONFIG["beam_width"],
                                                 max_len=RUN_CONFIG["beam_max_len"],
                                                 length_penalty=RUN_CONFIG["length_penalty"],
                                                 ngram_block=RUN_CONFIG["ngram_block"]) 
            ranked = rerank_with_entailment(model, entail_net, src, candidates, tokenizer, device,
                                             alpha=RUN_CONFIG["alpha"])
            print("[Self-test] reranker: OK", len(ranked))
        except Exception as e:
            print("[Self-test] reranker error:", e)
        try:
            # Convert tensor to text for self_healing_generate_full
            src_text = tokenizer.decode(src[0], skip_special_tokens=True)
            healed_text = self_healing_generate_full(model, entail_net, tokenizer, src_text, device)
            # Calculate entailment score
            with torch.no_grad():
                healed_tokens = tokenizer(healed_text, return_tensors="pt", max_length=RUN_CONFIG["max_target_length"],
                                         truncation=True, padding="max_length").to(device)
                s_mask = model.make_src_mask(src)
                healed_mask = model.make_src_mask(healed_tokens.input_ids)
                s_repr_seq = model.encoder(src, s_mask)
                healed_repr_seq = model.encoder(healed_tokens.input_ids, healed_mask)
                s_repr = mean_pooling(s_repr_seq, s_mask)
                healed_repr = mean_pooling(healed_repr_seq, healed_mask)
                logits = entail_net(s_repr, healed_repr)
                probs = F.softmax(logits, dim=-1)
                entail_prob = probs[0, 1].item()
            print(f"[Self-test] self-healing: OK entail={entail_prob:.3f}, text={healed_text[:100]}")
        except Exception as e:
            print("[Self-test] self-healing error:", e)
        try:
            rouge = evaluate_rouge(model, [sample_batch], tokenizer, device, max_samples=1)
            print("[Self-test] ROUGE on 1 sample:", rouge)
        except Exception as e:
            print("[Self-test] ROUGE error:", e)
        try:
            # Test self-learning update (no gradient accumulation in test)
            model.train()
            test_batch_size = 1
            test_src = sample_batch["input_ids"][:test_batch_size].to(device)
            # Use lower threshold for testing to ensure we get some updates
            avg_loss, updates = self_learning_update(model, entail_net, tokenizer, test_src, device, 
                                                     optim_summ, criterion_summ,
                                                     alpha=RUN_CONFIG["alpha"], 
                                                     entail_threshold=0.3,  # Lower for testing
                                                     passes=1)
            print(f"[Self-test] self-learning: OK loss={avg_loss:.6f}, updates={updates}")
        except Exception as e:
            print("[Self-test] self-learning error:", e)
        print("[Self-test] completed. Exiting early as requested.")
        return

    print("\n==> Training summarizer (MVP)...")
    train_summarizer(model, train_loader, val_loader, optim_summ, criterion_summ, device, num_epochs=RUN_CONFIG["summ_epochs"], tokenizer=tokenizer)

    save_checkpoint(RUN_CONFIG["save_dir"], "post_summ_mvp", model, entail_net, optim_summ, optim_entail)

    print("\n==> Training entailment head (MVP)...")
    train_entailment_head(model, entail_net, train_loader, val_loader, optim_entail, criterion_entail, device, tokenizer, num_epochs=RUN_CONFIG["entail_epochs"])

    save_checkpoint(RUN_CONFIG["save_dir"], "post_entail_mvp", model, entail_net, optim_summ, optim_entail)

    print("\n==> Self-learning passes (MVP)")
    for pass_i in range(RUN_CONFIG["self_learning_passes"]):
        model.train()
        agg_loss = 0.0
        total_updates = 0
        for batch in tqdm(train_loader, desc=f"SelfLearn Pass {pass_i+1}"):
            src = batch["input_ids"].to(device)
            avg_loss, updates = self_learning_update(model, entail_net, tokenizer, src, device, optim_summ, criterion_summ,
                                                     alpha=RUN_CONFIG["alpha"], entail_threshold=RUN_CONFIG["self_learning_threshold"],
                                                     passes=1)
            agg_loss += avg_loss
            total_updates += updates
        print(f"Self-learning pass {pass_i+1} avg weighted loss: {agg_loss / max(1, len(train_loader)):.6f}, updates={total_updates}")
        rouge_scores = evaluate_rouge(model, val_loader, tokenizer, device)
        print(f"Post-pass {pass_i+1} ROUGE-1/2/L: {rouge_scores['rouge1']:.4f}/{rouge_scores['rouge2']:.4f}/{rouge_scores['rougeL']:.4f}")
        save_checkpoint(RUN_CONFIG["save_dir"], f"selflearn_pass_{pass_i+1}_mvp", model, entail_net, optim_summ)

            

    save_checkpoint(RUN_CONFIG["save_dir"], "final_mvp", model, entail_net, optim_summ, optim_entail)
    print("MVP POC complete! Final model saved.")

    print("\n==> POC Inference Demo")
    model.eval()
    entail_net.eval()
    sample_batch = next(iter(val_loader))
    src = sample_batch["input_ids"][:1].to(device)
    # Convert tensor to text for self_healing_generate_full
    src_text = tokenizer.decode(src[0], skip_special_tokens=True)
    healed_text = self_healing_generate_full(model, entail_net, tokenizer, src_text, device)
    # Calculate entailment score
    with torch.no_grad():
        healed_tokens = tokenizer(healed_text, return_tensors="pt", max_length=RUN_CONFIG["max_target_length"],
                                 truncation=True, padding="max_length").to(device)
        s_mask = model.make_src_mask(src)
        healed_mask = model.make_src_mask(healed_tokens.input_ids)
        s_repr_seq = model.encoder(src, s_mask)
        healed_repr_seq = model.encoder(healed_tokens.input_ids, healed_mask)
        s_repr = mean_pooling(s_repr_seq, s_mask)
        healed_repr = mean_pooling(healed_repr_seq, healed_mask)
        logits = entail_net(s_repr, healed_repr)
        probs = F.softmax(logits, dim=-1)
        entail_prob = probs[0, 1].item()
    print(f"Healed summary (entail={entail_prob:.4f}):\n{healed_text}")

if __name__ == "__main__":
    main()