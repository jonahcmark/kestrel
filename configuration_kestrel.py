"""KestrelConfig: Transformers config for Kestrel (Gated DeltaNet-2 / GQA hybrid with
Block Attention Residuals and TN-gram n-gram embeddings)."""
from __future__ import annotations

from transformers import PretrainedConfig


class KestrelConfig(PretrainedConfig):
    model_type = "kestrel"

    def __init__(
        self,
        vocab_size: int = 4160,
        hidden_size: int = 576,
        num_hidden_layers: int = 24,
        attention_every: int = 4,
        intermediate_size: int = 1088,
        num_attention_heads: int = 9,
        num_key_value_heads: int = 3,
        gdn_heads: int = 4,
        gdn_head_dim: int = 128,
        decay_floor: float = -20.0,
        gdn_norm_eps: float = 1e-5,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        max_position_embeddings: int = 2048,
        memory: str = "tngram",
        n_bigrams: int = 125000,
        n_trigrams: int = 38000,
        ngram_dim: int = 32,
        tn_orders=(2, 3, 4, 5),
        tn_rank: int = 224,
        tn_insert_before=(2, 18),
        tn_conv: int = 3,
        tn_scale: float = 1.0,
        attnres_group: int = 3,
        trained_steps: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.attention_every = attention_every
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.gdn_heads = gdn_heads
        self.gdn_head_dim = gdn_head_dim
        self.decay_floor = decay_floor
        self.gdn_norm_eps = gdn_norm_eps
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.memory = memory
        self.n_bigrams = n_bigrams
        self.n_trigrams = n_trigrams
        self.ngram_dim = ngram_dim
        self.tn_orders = tuple(tn_orders)
        self.tn_rank = tn_rank
        self.tn_insert_before = tuple(tn_insert_before)
        self.tn_conv = tn_conv
        self.tn_scale = tn_scale              # TN-gram output scale at this checkpoint (0 during superposition)
        self.attnres_group = attnres_group    # layers per Block-AttnRes block (1 = full AttnRes)
        self.trained_steps = trained_steps
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)

    def is_attention(self, layer: int) -> bool:
        return layer % self.attention_every == self.attention_every - 1
