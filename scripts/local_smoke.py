#!/usr/bin/env python3
from __future__ import annotations

import os
import tempfile
import sys
from pathlib import Path

import numpy as np
import torch


def write_test_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(256, dtype="<i4")
    header[0] = 20240520
    header[1] = 1
    header[2] = int(tokens.size)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype("<u2", copy=False).tobytes())


def main() -> None:
    # Keep the imported module on the lightweight path.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from train_gpt import GPT, TokenStream, load_data_shard, quantize_state_dict_int8, dequantize_state_dict_int8

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shard_dir = root / "shards"
        shard_dir.mkdir()
        tokens = np.array([1, 5, 6, 7, 8, 9, 2, 3, 4, 5, 6, 7], dtype=np.uint16)
        shard_path = shard_dir / "fineweb_train_000000.bin"
        write_test_shard(shard_path, tokens)

        loaded = load_data_shard(shard_path)
        assert int(loaded.numel()) == int(tokens.size)
        stream = TokenStream(str(shard_dir / "fineweb_train_*.bin"))
        batch = stream.take(8)
        assert int(batch.numel()) == 8

        model = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=32,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.005,
            logit_softcap=30.0,
            rope_base=10000.0,
            qk_gain_init=1.5,
        ).cpu().float()
        x = torch.tensor(tokens[:8].astype(np.int64, copy=False), dtype=torch.long).view(1, 8)
        y = torch.tensor(tokens[1:9].astype(np.int64, copy=False), dtype=torch.long).view(1, 8)
        loss = model(x, y)
        loss.backward()
        assert torch.isfinite(loss).item()

        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        quantized, stats = quantize_state_dict_int8(state)
        roundtrip = dequantize_state_dict_int8(quantized)
        for key in ("tok_emb.weight", "skip_weights"):
            assert key in roundtrip
        assert stats["param_count"] > 0

        print("smoke_ok")


if __name__ == "__main__":
    main()
