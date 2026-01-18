
import random
import math
import os
from typing import List, Tuple
import wandb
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
from bert_score import score as bert_score
from transformers import BartModel




# ---------------------------
# Configuration
# ---------------------------
RUN_CONFIG = {
    "seed": 42,
    "dataset_choice": "auto",
    "train_subset_frac": 1.0,          # full training subset
    "val_subset_frac": 1.0,           # full validation subset
    "max_input_length": 512,
    "max_target_length": 128,
    "max_position_embeddings": 1024,

# Model Dimensions
    "embed_dim": 768,                  # Slightly higher than Profile 1 (256)
    "num_heads": 12,
    "ff_dim": 3072,
    "enc_layers": 4,
    "dec_layers": 4,
    "dropout": 0.1,

# Training Setup
    "batch_size": 8,
    "accum_steps": 8,                 # Effective batch size = 4 × 16 = 64
    "summ_epochs": 10,                  # Slightly higher to stabilize learning
    "entail_epochs": 3,                # Skipped unless entailment head is used
    "lr": 1e-1,                        # Lower than 5e-4 for smoother convergence
    "warmup_steps": 1000,
    "weight_decay": 0.01,

    # Beam Search & Decoding
    "beam_width": 5,
    "beam_max_len": 128,
    "length_penalty": 1.0,
    "ngram_block": 3,

    # Hierarchical Sliding Window (if you use it later)
    "hier_chunk_window": 512,
    "hier_chunk_stride": 256,

    # Evaluation
    "eval_max_samples": None,            # Evaluate on 10 samples during validation

    # Saving
    "save_dir": "./checkpoints_profile2",

    # Device Selection
    "device": torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    ),

    # Optional tag for W&B
    "profile_name": "profile2_medium_depth"
}


    



# Initialize W&B
wandb.init(
    project="transformer_profile_sweep",     # name of your overall project
    name=f"beam_{RUN_CONFIG.get('profile_name', 'default')}",  # custom run name
    config=RUN_CONFIG,                       # log all your hyperparameters
)


# Reproducibility
torch.manual_seed(RUN_CONFIG["seed"])
random.seed(RUN_CONFIG["seed"])
np.random.seed(RUN_CONFIG["seed"])


# ---------------------------------------
# Universal Dataset Loader + Preprocessing
# ---------------------------------------
from datasets import load_dataset

def load_and_preprocess_data(tokenizer, dataset_name="custom"):
    print(f"Loading dataset: {dataset_name}")

    # ------------------------------------------------------
    # STEP 1 - LOAD DATASET BASED ON NAME
    # ------------------------------------------------------
    if dataset_name == "custom":
        try:
            data_files = {
                "train": "/kaggle/input/model-dataset/train_clean.csv",
                "validation": "/kaggle/input/model-dataset/val_clean.csv"
            }
            dataset = load_dataset("csv", data_files=data_files)
            print(f"Loaded custom dataset: {len(dataset['train'])} train, {len(dataset['validation'])} val")
        except Exception as e:
            print(f"Custom dataset failed: {e}")
            return None

    elif dataset_name == "cnn":
        ds = load_dataset("cnn_dailymail", "3.0.0")
        dataset = {
            "train": ds["train"],
            "validation": ds["validation"]
        }
        print("Loaded CNN/DailyMail.")

    elif dataset_name == "xsum":
        ds = load_dataset("xsum")
        dataset = {
            "train": ds["train"],
            "validation": ds["validation"]
        }
        print("Loaded XSum dataset.")

    elif dataset_name == "multi_news":
        ds = load_dataset("multi_news")
        dataset = {
            "train": ds["train"],
            "validation": ds["validation"]
        }
        print("Loaded Multi-News.")

    else:
        raise ValueError("dataset_name must be one of: custom, cnn, xsum, multi_news")

    # ------------------------------------------------------
    # STEP 2 - SUBSET FRACTIONS
    # ------------------------------------------------------
    train_size = int(len(dataset["train"]) * RUN_CONFIG["train_subset_frac"])
    val_size = int(len(dataset["validation"]) * RUN_CONFIG["val_subset_frac"])

    dataset["train"] = dataset["train"].select(range(train_size))
    dataset["validation"] = dataset["validation"].select(range(val_size))

    # ------------------------------------------------------
    # STEP 3 - DEFINE PREPROCESS FUNCTION
    # ------------------------------------------------------
    def preprocess_function(batch):
        # Choose correct column names
        if dataset_name == "custom":
            inputs = batch["article text"]
            targets = batch["human summary"]

        elif dataset_name == "cnn":
            inputs = batch["article"]
            targets = batch["highlights"]

        elif dataset_name == "xsum":
            inputs = batch["document"]
            targets = batch["summary"]

        elif dataset_name == "multi_news":
            inputs = batch["document"]
            targets = batch["summary"]

        # Tokenization
        model_inputs = tokenizer(
            inputs,
            max_length=512,
            truncation=True,
            padding="max_length"
        )

        labels = tokenizer(
            targets,
            max_length=128,
            truncation=True,
            padding="max_length"
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # ------------------------------------------------------
    # STEP 4 - APPLY TOKENIZATION
    # ------------------------------------------------------
    dataset["train"] = dataset["train"].map(preprocess_function, batched=True)
    dataset["validation"] = dataset["validation"].map(preprocess_function, batched=True)

        print("Preprocessing completed.")
    return dataset



def tokenize_function(examples, tokenizer):
    # Flexible mapping for different dataset schemas
    if "article text" in examples:
        src_texts = examples["article text"]
        tgt_texts = examples["human summary"]
    elif "article" in examples:
        src_texts = examples["article"]
        tgt_texts = examples["highlights"]
    else:
        raise KeyError("Unknown dataset column structure")

    inputs = tokenizer(
        src_texts,
        max_length=RUN_CONFIG["max_input_length"],
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        tgt_texts,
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



from transformers import BartModel

class Encoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, dropout, padding_idx=0, use_pretrained=False):
        super().__init__()

        if use_pretrained:
            print("Using pretrained abstract embeddings from BART encoder")
            bart = BartModel.from_pretrained("facebook/bart-base")
            self.embedding = bart.encoder.embed_tokens  # Fixed
            # Optional: freeze embedding weights
            for param in self.embedding.parameters():
                param.requires_grad = False
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)

        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)



    def forward(self, x, mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, vocab_size, dropout, padding_idx=0, use_pretrained=True):
        super().__init__()

        if use_pretrained:
            print("Using pretrained abstract embeddings from BART decoder")
            bart = BartModel.from_pretrained("facebook/bart-base")
            self.embedding = bart.decoder.embed_tokens
            for param in self.embedding.parameters():
                param.requires_grad = False
        else:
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
        beam_width = getattr(RUN_CONFIG, "beam_width", 5)
        length_penalty = getattr(RUN_CONFIG, "length_penalty", 0.9)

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


def evaluate_rouge(model, val_loader, tokenizer, device, max_samples=None):
    from bert_score import score as bert_score
    from rouge_score import rouge_scorer
    import numpy as np
    import torch
    from tqdm import tqdm

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    model.eval()

    results = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    preds, refs = [] , []
    count = 0

    for batch in tqdm(val_loader, desc="Evaluating"):
        if max_samples is not None and count >= max_samples:
            break

        src = batch["input_ids"].to(device)
        tgt = batch["labels"].to(device)
        gen = model.generate(src, tokenizer, max_len=RUN_CONFIG["max_target_length"])

        for i in range(min(len(src), len(gen))):
            pred = tokens_to_text(tokenizer, gen[i])
            ref  = tokens_to_text(tokenizer, tgt[i])

            preds.append(pred)
            refs.append(ref)

            s = scorer.score(ref, pred)
            for k in results:
                results[k].append(s[k].fmeasure)
            count += 1

    # Compute BERT F1 once at the end
    if len(preds) > 0 and len(refs) > 0:
        P, R, F1 = bert_score(preds, refs, lang="en", verbose=False)
        bert_f1 = float(torch.mean(F1))
    else:
        bert_f1 = 0.0

    # Average ROUGE metrics
    avg_scores = {k: float(np.mean(v)) if len(v) > 0 else 0.0 for k, v in results.items()}
    avg_scores["bert_f1"] = bert_f1

    return avg_scores

    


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
        total_train_loss = 0.0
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

            scheduler.step()
            optimizer.zero_grad()

            total_train_loss += loss.item()

        # Compute average training loss
        train_loss = total_train_loss / len(train_loader)

        # ===== VALIDATION PHASE =====
        model.eval()
        total_val_loss = 0.0
        rouge1, rouge2, rougeL = 0, 0, 0

        with torch.no_grad():
            for batch in val_loader:
                src = batch["input_ids"].to(device)
                tgt = batch["labels"].to(device)
                tgt_input, tgt_target = tgt[:, :-1], tgt[:, 1:].reshape(-1)

                with torch.amp.autocast(device_type=device.type):
                    logits = model(src, tgt_input)
                    val_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_target)

                total_val_loss += val_loss.item()

                # Optionally calculate ROUGE here if you have your evaluation function
                # preds = model.generate(src)
                # rouge_scores = calculate_rouge(preds, tgt)
                # rouge1 += rouge_scores["rouge1"]
                # rouge2 += rouge_scores["rouge2"]
                # rougeL += rouge_scores["rougeL"]

        val_loss = total_val_loss / len(val_loader)
        # rouge1 /= len(val_loader); rouge2 /= len(val_loader); rougeL /= len(val_loader)
        val_loss = total_val_loss / len(val_loader)

        # --- compute ROUGE on a subset using the existing helper ---
        # use RUN_CONFIG["eval_max_samples"] to limit eval cost
        eval_max = RUN_CONFIG.get("eval_max_samples", 50)
        # evaluate_rouge already runs model.generate and returns dictionary
        rouge_scores = evaluate_rouge(model, val_loader, tokenizer, device, max_samples=eval_max)
        rouge1 = rouge_scores.get("rouge1", 0.0)
        rouge2 = rouge_scores.get("rouge2", 0.0)
        rougeL = rouge_scores.get("rougeL", 0.0)

        print("\n=== Final Evaluation on Full Validation Set ===")
        final_scores = evaluate_rouge(model, val_loader, tokenizer, device, max_samples=None)
        print({k: round(v, 4) for k, v in final_scores.items()})

        # Log everything to W&B
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "rouge1": rouge1,
            "rouge2": rouge2,
            "rougeL": rougeL,
            "bert_f1": rouge_scores.get("bert_f1", 0.0),
            "learning_rate": optimizer.param_groups[0]["lr"]
        })

        print(
            f"Epoch {epoch + 1} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"rouge1={rouge1:.4f} | rouge2={rouge2:.4f} | "
            f"rougeL={rougeL:.4f} | bert_f1={rouge_scores.get('bert_f1', 0.0):.4f}"
        )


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




from tqdm import tqdm

generated_summaries = []

model.eval()
with torch.no_grad():
    for text in tqdm(df["article_text"], desc="Generating summaries"):
        # Tokenize the input text
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)

        # Generate summary
        generated = model.generate(
            inputs["input_ids"],
            tokenizer=tokenizer,
            max_len=150  # you can adjust this length
        )

        # Decode tokens back to text
        summary = tokenizer.decode(generated[0], skip_special_tokens=True)
        generated_summaries.append(summary)

df["generated_summary"] = generated_summaries



import pandas as pd
from tqdm import tqdm
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from rouge_score import rouge_scorer
import numpy as np
import torch
from bert_score import score as bert_score

# Load dataset
# df = pd.read_csv("/kaggle/input/your_dataset.csv")
# Must have: df["article_text"], df["clean_text"]

lex_summarizer = LexRankSummarizer()
text_summarizer = TextRankSummarizer()

def summarize_with_sumy(summarizer, text, n_sent=3):
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summary = summarizer(parser.document, sentences_count=n_sent)
        return " ".join(str(sentence) for sentence in summary)
    except Exception:
        return ""

# Generate summaries
df["lexrank_summary"] = [summarize_with_sumy(lex_summarizer, t) for t in tqdm(df["article_text"], desc="LexRank")]
df["textrank_summary"] = [summarize_with_sumy(text_summarizer, t) for t in tqdm(df["article_text"], desc="TextRank")]

# Evaluate with ROUGE
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def evaluate_rouge(refs, preds):
    r1, r2, rl = [], [], []
    for ref, pred in zip(refs, preds):
        if not ref or not pred:
            continue
        s = scorer.score(ref, pred)
        r1.append(s["rouge1"].fmeasure)
        r2.append(s["rouge2"].fmeasure)
        rl.append(s["rougeL"].fmeasure)
    return np.mean(r1), np.mean(r2), np.mean(rl)

lex_r1, lex_r2, lex_rl = evaluate_rouge(df["clean_text"], df["lexrank_summary"])
tex_r1, tex_r2, tex_rl = evaluate_rouge(df["clean_text"], df["textrank_summary"])

print("ROUGE SCORES")
print(f"LexRank  → ROUGE-1: {lex_r1:.4f}, ROUGE-2: {lex_r2:.4f}, ROUGE-L: {lex_rl:.4f}")
print(f"TextRank → ROUGE-1: {tex_r1:.4f}, ROUGE-2: {tex_r2:.4f}, ROUGE-L: {tex_rl:.4f}")

# (Optional) BERTScore Evaluation
preds_lex = df["lexrank_summary"].tolist()
preds_tex = df["textrank_summary"].tolist()
refs = df["clean_text"].tolist()

P_lex, R_lex, F1_lex = bert_score(preds_lex, refs, lang="en", verbose=False)
P_tex, R_tex, F1_tex = bert_score(preds_tex, refs, lang="en", verbose=False)

print("\nBERT F1 SCORES")
print(f"LexRank  → {float(torch.mean(F1_lex)):.4f}")
print(f"TextRank → {float(torch.mean(F1_tex)):.4f}")
