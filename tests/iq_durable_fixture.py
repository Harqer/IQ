"""Synthetic fixtures using the actual durable runtime implementation."""

from iq_model.attention.compressed import CompressedContextConfig
from iq_runtime.model import AttentionMixer, parallel_chunk

ctx = {"parallel_chunk": parallel_chunk}


def mixer(topk=2, mode="csa"):
    c = CompressedContextConfig(
        hidden_size=8,
        num_attention_heads=2,
        head_dim=4,
        q_lora_rank=8,
        partial_rotary_dim=4,
        max_position_embeddings=1024,
        sliding_window=7,
        csa_compress_rate=4,
        hca_compress_rate=8,
        o_groups=1,
        o_lora_rank=4,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=topk,
    )
    return AttentionMixer(c, mode).eval()
