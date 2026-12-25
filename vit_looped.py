# Looped variant: one shared Attention base and one shared FeedForward base are
# reused for `depth` loop iterations. Each loop gets its own LoRA adapters on
# the query, key and value projections, the attention output projection, and
# both feed-forward layers.

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Module, ModuleList

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# LoRA

class LoRAAdapter(Module):
    """Low-rank residual added to the output of a shared Linear layer."""

    def __init__(self, in_features, out_features, rank = 8, alpha = 16.0, dropout = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError('LoRA rank must be positive')

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)

        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        nn.init.kaiming_uniform_(self.lora_A, a = math.sqrt(5))

    def forward(self, x):
        # B is initialized to zero, so the adapter starts as an identity/no-op.
        return F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scale

class AttentionAdapters(Module):
    def __init__(self, dim, inner_dim, rank = 8, alpha = 16.0, dropout = 0.0):
        super().__init__()
        # Per-loop attention pre-normalization parameters.
        self.norm = nn.LayerNorm(dim)
        # Per-loop LoRA on the shared query, key and value projections.
        self.to_q = LoRAAdapter(dim, inner_dim, rank = rank, alpha = alpha, dropout = dropout)
        self.to_k = LoRAAdapter(dim, inner_dim, rank = rank, alpha = alpha, dropout = dropout)
        self.to_v = LoRAAdapter(dim, inner_dim, rank = rank, alpha = alpha, dropout = dropout)
        # Per-loop LoRA on the shared attention output projection.
        self.to_out = LoRAAdapter(inner_dim, dim, rank = rank, alpha = alpha, dropout = dropout)

class FeedForwardAdapters(Module):
    def __init__(self, dim, hidden_dim, rank = 8, alpha = 16.0, dropout = 0.0):
        super().__init__()
        # Per-loop feed-forward pre-normalization parameters.
        self.norm = nn.LayerNorm(dim)
        # Per-loop LoRA on both shared feed-forward linear layers.
        self.fc1 = LoRAAdapter(dim, hidden_dim, rank = rank, alpha = alpha, dropout = dropout)
        self.fc2 = LoRAAdapter(hidden_dim, dim, rank = rank, alpha = alpha, dropout = dropout)

class LoopAdapters(Module):
    def __init__(self, dim, inner_dim, hidden_dim, rank = 8, alpha = 16.0, dropout = 0.0):
        super().__init__()
        self.attn = AttentionAdapters(dim, inner_dim, rank = rank, alpha = alpha, dropout = dropout)
        self.ff = FeedForwardAdapters(dim, hidden_dim, rank = rank, alpha = alpha, dropout = dropout)

# classes

class LoopedFeedForward(Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, adapters):
        x = adapters.norm(x)
        x = self.fc1(x) + adapters.fc1(x)
        x = self.dropout1(self.act(x))
        x = self.fc2(x) + adapters.fc2(x)
        return self.dropout2(x)

class LoopedAttention(Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5
        self.inner_dim = inner_dim

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.out_proj = nn.Linear(inner_dim, dim) if project_out else nn.Identity()
        self.out_dropout = nn.Dropout(dropout) if project_out else nn.Identity()

    def forward(self, x, adapters):
        x = adapters.norm(x)

        q, k, v = self.to_qkv(x).chunk(3, dim = -1)

        # Per-loop LoRA residuals on the query, key and value projections.
        q = q + adapters.to_q(x)
        k = k + adapters.to_k(x)
        v = v + adapters.to_v(x)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), (q, k, v))

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        # Per-loop LoRA residual on the shared output projection.
        out = self.out_proj(out) + adapters.to_out(out)
        return self.out_dropout(out)

class LoopedTransformer(Module):
    """One shared Attention + one shared FeedForward, looped depth times.

    Each loop has distinct pre-LayerNorm parameters and LoRA adapters for
    query/key/value projections, attention output projection, and both
    feed-forward layers.
    """

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.,
                 lora_rank = 8, lora_alpha = 16.0, lora_dropout = 0.0,
                 freeze_base = False):
        super().__init__()
        if depth < 1:
            raise ValueError('depth (number of loops) must be >= 1')

        inner_dim = dim_head * heads

        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        self.attn = LoopedAttention(dim, heads = heads, dim_head = dim_head, dropout = dropout)
        self.ff = LoopedFeedForward(dim, mlp_dim, dropout = dropout)

        self.adapters = ModuleList([
            LoopAdapters(
                dim,
                inner_dim,
                mlp_dim,
                rank = lora_rank,
                alpha = lora_alpha,
                dropout = lora_dropout,
            )
            for _ in range(depth)
        ])

        if freeze_base:
            for p in self.attn.parameters():
                p.requires_grad_(False)
            for p in self.ff.parameters():
                p.requires_grad_(False)
            for p in self.norm.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        for adapters in self.adapters:
            x = self.attn(x, adapters.attn) + x
            x = self.ff(x, adapters.ff) + x

        return self.norm(x)

class LoopedViT(Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads,
                 mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0.,
                 emb_dropout = 0., lora_rank = 8, lora_alpha = 16.0,
                 lora_dropout = 0.0, freeze_base = False):
        super().__init__()
        image_height, image_width = pair(image_size)
        self.patch_size = patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        num_cls_tokens = 1 if pool == 'cls' else 0

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.cls_token = nn.Parameter(torch.randn(num_cls_tokens, dim))
        self.pos_embedding = nn.Parameter(torch.randn(num_patches + num_cls_tokens, dim))

        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = LoopedTransformer(
            dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout = dropout,
            lora_rank = lora_rank,
            lora_alpha = lora_alpha,
            lora_dropout = lora_dropout,
            freeze_base = freeze_base,
        )

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, num_classes) if num_classes > 0 else None

    def forward(self, img):
        batch = img.shape[0]
        x = self.to_patch_embedding(img)

        cls_tokens = repeat(self.cls_token, '... d -> b ... d', b = batch)
        x = torch.cat((cls_tokens, x), dim = 1)

        seq = x.shape[1]

        x = x + self.pos_embedding[:seq]
        x = self.dropout(x)

        x = self.transformer(x)

        if self.mlp_head is None:
            return x

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)
