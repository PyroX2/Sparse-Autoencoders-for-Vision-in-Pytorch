import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int = 64,
        n_heads: int = 8,
        d_k: int = 8,
        d_v: int | None = None,
    ):
        super().__init__()

        self.n_heads = n_heads

        # Query and key vectors dimension
        self.d_k = d_k

        if d_v is None:
            self.d_v = (
                d_k  # If d_v is not specified set it to the same shape as query and key
            )
        else:
            self.d_v = d_v

        self.query = nn.Linear(embed_dim, self.d_k * n_heads)
        self.key = nn.Linear(embed_dim, self.d_k * n_heads)
        self.value = nn.Linear(embed_dim, self.d_v * n_heads)
        self.out = nn.Linear(self.d_v * n_heads, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, embed_dim = x.shape

        query_vector = (
            self.query(x)
            .reshape(batch_size, n_tokens, self.n_heads, self.d_k)
            .permute(0, 2, 1, 3)
        )
        key_vector = (
            self.key(x)
            .reshape(batch_size, n_tokens, self.n_heads, self.d_k)
            .permute(0, 2, 1, 3)
        )
        value_vector = (
            self.value(x)
            .reshape(batch_size, n_tokens, self.n_heads, self.d_v)
            .permute(0, 2, 1, 3)
        )

        scores = query_vector @ key_vector.permute(
            0, 1, 3, 2
        )  # Output: [batch_size, n_heads, n_tokens, n_tokens]
        scaled_scores = scores / self.d_k**0.5

        attn = torch.softmax(scaled_scores, dim=-1)

        head_outputs = (
            attn @ value_vector
        )  # Output: [batch_size, n_heads, n_tokens, d_v]

        concat_heads = head_outputs.permute(0, 2, 1, 3).reshape(
            batch_size, n_tokens, self.d_v * self.n_heads
        )

        return self.out(concat_heads)
