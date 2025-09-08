import os
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


# -----------------------------
# Utility and configuration
# -----------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    T: int = 1000  # number of diffusion steps
    hidden_size: int = 768
    num_layers: int = 6
    num_heads: int = 12
    ff_dim: int = 2048
    dropout: float = 0.1
    max_length: int = 64
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_train_samples: Optional[int] = 20000  # set None to use all
    num_workers: int = 0


# -----------------------------
# Data preparation
# -----------------------------

class TextEmbeddingDataset(Dataset):
    def __init__(
        self,
        token_ids_tensor: torch.Tensor,  # shape: [N, L]
        embeddings_tensor: torch.Tensor,  # shape: [N, E]
    ) -> None:
        assert token_ids_tensor.size(0) == embeddings_tensor.size(0)
        self.token_ids_tensor = token_ids_tensor
        self.embeddings_tensor = embeddings_tensor

    def __len__(self) -> int:
        return self.token_ids_tensor.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.token_ids_tensor[idx], self.embeddings_tensor[idx]


def _prepare_texts(dataset_split) -> List[str]:
    # Filter out empty lines and strip
    texts = [str(x["text"]).strip() for x in dataset_split if str(x["text"]).strip()]
    return texts


def prepare_data(
    max_length: int = 64,
    batch_size: int = 32,
    max_train_samples: Optional[int] = None,
    num_workers: int = 0,
):
    """
    - Load wikitext-2-raw-v1
    - Tokenize texts to input_ids
    - Compute sentence embeddings (all-MiniLM-L6-v2)
    - Build PyTorch Dataset and DataLoader
    Returns: train_loader, tokenizer, embedding_model, cond_dim
    """
    # Load dataset
    raw_ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = _prepare_texts(raw_ds["train"])

    if max_train_samples is not None:
        train_texts = train_texts[: max_train_samples]

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else "[PAD]"

    # Tokenize (no special tokens to keep plain text sequence)
    tokenized = tokenizer(
        train_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
        return_tensors="pt",
    )
    input_ids: torch.Tensor = tokenized["input_ids"]  # [N, L]

    # Sentence embedding model
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    # Encode texts to embeddings (uses GPU if available in SentenceTransformer)
    embeddings_np = embedding_model.encode(
        train_texts,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    embeddings = torch.from_numpy(embeddings_np).float()  # [N, E]
    cond_dim = embeddings.size(1)

    dataset = TextEmbeddingDataset(input_ids, embeddings)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return loader, tokenizer, embedding_model, cond_dim


# -----------------------------
# Model definition
# -----------------------------

class TextDiffusionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        cond_dim: int,
        hidden_size: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        T: int = 1000,
        max_length: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.max_length = max_length

        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_embedding = nn.Embedding(max_length, hidden_size)
        self.time_embedding = nn.Embedding(T + 1, hidden_size)
        self.cond_proj = nn.Linear(cond_dim, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,  # [B, L]
        timesteps: torch.Tensor,  # [B]
        cond_embeddings: torch.Tensor,  # [B, E]
        attention_mask: Optional[torch.Tensor] = None,  # [B, L]
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.size()
        device = input_ids.device

        token_emb = self.token_embedding(input_ids)  # [B, L, H]
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        pos_emb = self.pos_embedding(pos_ids)  # [B, L, H]

        time_emb = self.time_embedding(timesteps)  # [B, H]
        time_emb = time_emb.unsqueeze(1).expand(batch_size, seq_len, -1)  # [B, L, H]

        cond_emb = self.cond_proj(cond_embeddings)  # [B, H]
        cond_emb = cond_emb.unsqueeze(1).expand(batch_size, seq_len, -1)  # [B, L, H]

        x = token_emb + pos_emb + time_emb + cond_emb

        src_key_padding_mask = None
        if attention_mask is not None:
            # Transformer expects True for pads to mask them
            src_key_padding_mask = attention_mask == 0  # [B, L]

        h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # [B, L, H]
        logits = self.output_proj(h)  # [B, L, V]
        return logits


# -----------------------------
# Training utilities
# -----------------------------

def apply_mask_noise(
    input_ids: torch.Tensor,
    mask_token_id: int,
    pad_token_id: int,
    mask_fraction: float,
) -> torch.Tensor:
    """
    Replace a fraction (mask_fraction) of non-pad tokens with [MASK].
    Operates per sample to keep distribution uniform.
    """
    if mask_fraction <= 0.0:
        return input_ids.clone()
    if mask_fraction >= 1.0:
        # Mask all non-pad tokens
        mask_all = input_ids.clone()
        non_pad = mask_all != pad_token_id
        mask_all[non_pad] = mask_token_id
        return mask_all

    noisy = input_ids.clone()
    batch_size, seq_len = noisy.size()
    for b in range(batch_size):
        # Eligible positions: not pad
        eligible = (noisy[b] != pad_token_id).nonzero(as_tuple=False).flatten().tolist()
        if not eligible:
            continue
        num_to_mask = max(1, int(round(len(eligible) * mask_fraction)))
        positions = random.sample(eligible, k=min(num_to_mask, len(eligible)))
        noisy[b, positions] = mask_token_id
    return noisy


def train_model(
    model: TextDiffusionModel,
    train_loader: DataLoader,
    tokenizer: AutoTokenizer,
    config: TrainConfig,
) -> None:
    device = config.device
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    pad_id = tokenizer.pad_token_id
    mask_id = tokenizer.mask_token_id
    assert mask_id is not None, "Tokenizer must have a [MASK] token."

    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    model.train()
    global_step = 0
    for epoch in range(config.epochs):
        for batch in train_loader:
            input_ids, cond = batch
            input_ids = input_ids.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)

            # Random timestep t in [1, T]
            t = random.randint(1, config.T)
            mask_fraction = t / float(config.T)

            noisy_ids = apply_mask_noise(input_ids, mask_token_id=mask_id, pad_token_id=pad_id, mask_fraction=mask_fraction)

            # Simple attention mask: non-pad tokens are 1
            attention_mask = (noisy_ids != pad_id).long()

            timesteps = torch.full((input_ids.size(0),), t, dtype=torch.long, device=device)
            logits = model(noisy_ids, timesteps, cond, attention_mask=attention_mask)

            # Shift logits: [B*L, V], targets: [B*L]
            loss = loss_fn(logits.view(-1, logits.size(-1)), input_ids.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1
            if global_step % 50 == 0:
                print(f"Epoch {epoch+1} | Step {global_step} | t={t} | mask_frac={mask_fraction:.3f} | loss={loss.item():.4f}")


# -----------------------------
# Generation
# -----------------------------

@torch.no_grad()
def generate_text(
    model: TextDiffusionModel,
    tokenizer: AutoTokenizer,
    new_embedding: torch.Tensor,  # [E]
    T: int,
    max_length: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> str:
    device = next(model.parameters()).device
    model.eval()

    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    assert mask_id is not None, "Tokenizer must have a [MASK] token."

    # Start from all [MASK]
    seq = torch.full((1, max_length), mask_id, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(seq, device=device)

    cond = new_embedding.to(device).unsqueeze(0)  # [1, E]

    for t in range(T, 0, -1):
        timesteps = torch.full((1,), t, dtype=torch.long, device=device)
        logits = model(seq, timesteps, cond, attention_mask=attention_mask)  # [1, L, V]
        logits = logits / max(1e-6, temperature)

        # Optionally top-k filter
        if top_k is not None and top_k > 0:
            topk_vals, topk_idx = torch.topk(logits, k=min(top_k, logits.size(-1)), dim=-1)
            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(-1, topk_idx, topk_vals)
            logits = mask

        probs = torch.softmax(logits, dim=-1)
        next_tokens = torch.argmax(probs, dim=-1)  # [1, L]
        seq = next_tokens

    # Decode
    # Replace pads with a safe token for decoding
    seq = seq.masked_fill(seq == pad_id, tokenizer.eos_token_id or pad_id)
    text = tokenizer.decode(seq.squeeze(0).tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return text


# -----------------------------
# Main
# -----------------------------

def main():
    set_seed(42)
    config = TrainConfig()

    print("Preparing data...")
    train_loader, tokenizer, embedding_model, cond_dim = prepare_data(
        max_length=config.max_length,
        batch_size=config.batch_size,
        max_train_samples=config.max_train_samples,
        num_workers=config.num_workers,
    )

    print("Building model...")
    model = TextDiffusionModel(
        vocab_size=len(tokenizer),
        cond_dim=cond_dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        ff_dim=config.ff_dim,
        dropout=config.dropout,
        T=config.T,
        max_length=config.max_length,
    )

    print("Training...")
    train_model(model, train_loader, tokenizer, config)

    # Prepare a new embedding for generation (use a sample prompt)
    prompt = "a short paragraph about machine learning"
    new_embedding_np = embedding_model.encode([prompt], convert_to_numpy=True)
    new_embedding = torch.from_numpy(new_embedding_np[0]).float()

    print("Generating text...")
    generated = generate_text(
        model,
        tokenizer,
        new_embedding=new_embedding,
        T=config.T,
        max_length=config.max_length,
        temperature=1.0,
        top_k=50,
    )
    print("\n--- Generated Text ---")
    print(generated)


if __name__ == "__main__":
    main()


