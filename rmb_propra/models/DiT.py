# Copyright (c) Sudeep Dasari, 2023
# Heavy inspiration taken from DETR by Meta AI (Carion et. al.): https://github.com/facebookresearch/detr
# and DiT by Meta AI (Peebles and Xie): https://github.com/facebookresearch/DiT
#
# Ported from https://github.com/SudeepDasari/dit-policy
# (data4robotics/models/diffusion.py, MIT License; see THIRD_PARTY_NOTICES.md).
# Only the DiT noise network (self-attention encoder + AdaLN-modulated decoder
# blocks) and the DDIM training / sampling loop are kept; observation
# tokenization is left to the policies in ``rmb_propra.policy``.
"""DiT (Diffusion Transformer) blocks for action-chunk diffusion policies."""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return nn.GELU(approximate="tanh")
    raise ValueError(f"activation should be relu/gelu, not {activation}.")


def _with_pos_embed(tensor, pos=None):
    return tensor if pos is None else tensor + pos


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(1))  # (max_len, 1, d_model)

    def forward(self, x):
        """x: (seq_len, batch_size, d_model) -> positional encoding of the same shape."""
        return self.pe[: x.shape[0]].repeat((1, x.shape[1], 1)).detach()


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim, out_dim):
        assert time_dim % 2 == 0, "time_dim must be even!"
        half_dim = time_dim // 2
        super().__init__()

        w = np.log(10000) / (half_dim - 1)
        self.register_buffer("w", torch.exp(torch.arange(half_dim) * -w).float())
        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        assert len(x.shape) == 1, "assumes 1d input timestep array"
        x = x[:, None] * self.w[None]
        x = torch.cat((torch.cos(x), torch.sin(x)), dim=1)
        return self.out_net(x)


class _SelfAttnEncoder(nn.Module):
    def __init__(
        self, d_model, nhead=8, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def forward(self, src, pos):
        q = k = _with_pos_embed(src, pos)
        src2, _ = self.self_attn(q, k, value=src, need_weights=False)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout3(src2))

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class _ShiftScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)
        self.shift = nn.Linear(dim, dim)

    def forward(self, x, c):
        c = self.act(c)
        return x * self.scale(c)[None] + self.shift(c)[None]

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale.weight)
        nn.init.xavier_uniform_(self.shift.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.bias)


class _ZeroScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)

    def forward(self, x, c):
        return x * self.scale(self.act(c))[None]

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)


class _DiTDecoder(nn.Module):
    """Decoder block with AdaLN (shift / scale / zero-gate) conditioning."""

    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.attn_mod1 = _ShiftScaleMod(d_model)
        self.attn_mod2 = _ZeroScaleMod(d_model)
        self.mlp_mod1 = _ShiftScaleMod(d_model)
        self.mlp_mod2 = _ZeroScaleMod(d_model)

    def forward(self, x, t, cond):
        # conditioning vector = mean-pooled encoder tokens + time embedding
        cond = torch.mean(cond, dim=0) + t

        x2 = self.attn_mod1(self.norm1(x), cond)
        x2, _ = self.self_attn(x2, x2, x2, need_weights=False)
        x = self.attn_mod2(self.dropout1(x2), cond) + x

        x2 = self.mlp_mod1(self.norm2(x), cond)
        x2 = self.linear2(self.dropout2(self.activation(self.linear1(x2))))
        return x + self.mlp_mod2(self.dropout3(x2), cond)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for s in (self.attn_mod1, self.attn_mod2, self.mlp_mod1, self.mlp_mod2):
            s.reset_parameters()


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_size, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, t, cond):
        cond = torch.mean(cond, dim=0) + t
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=1)
        x = self.linear(x * scale[None] + shift[None])
        return x.transpose(0, 1)  # (batch, seq, out_size)

    def reset_parameters(self):
        for p in self.parameters():
            nn.init.zeros_(p)


class _TransformerEncoder(nn.Module):
    def __init__(self, base_module, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(base_module) for _ in range(num_layers)]
        )
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, src, pos):
        x, outputs = src, []
        for layer in self.layers:
            x = layer(x, pos)
            outputs.append(x)
        return outputs


class _TransformerDecoder(_TransformerEncoder):
    def forward(self, src, t, all_conds):
        x = src
        for layer, cond in zip(self.layers, all_conds):
            x = layer(x, t, cond)
        return x


# Parameter names used by the ModalPolicy re-implementation of the same network.
# Checkpoints trained with it are renamed on load.
_LEGACY_KEY_RENAMES = (
    ("time_net.mlp.", "time_net.out_net."),
    ("eps_out.ada_mod.", "eps_out.adaLN_modulation."),
)


class DiTNoiseNet(nn.Module):
    """Predicts diffusion noise for an action chunk from observation tokens.

    The encoder runs self-attention over the observation tokens; each decoder
    block attends over the noisy action tokens and is AdaLN-conditioned on the
    mean of the matching encoder block output plus the diffusion time embedding.
    """

    def __init__(
        self,
        ac_dim,
        ac_chunk,
        time_dim=256,
        hidden_dim=512,
        num_blocks=6,
        dropout=0.1,
        dim_feedforward=2048,
        nhead=8,
        activation="gelu",
    ):
        super().__init__()

        self.enc_pos = _PositionalEncoding(hidden_dim)
        self.dec_pos = nn.Parameter(torch.empty(ac_chunk, 1, hidden_dim))
        nn.init.xavier_uniform_(self.dec_pos.data)

        self.time_net = _TimeNetwork(time_dim, hidden_dim)
        self.ac_proj = nn.Sequential(
            nn.Linear(ac_dim, ac_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ac_dim, hidden_dim),
        )

        self.encoder = _TransformerEncoder(
            _SelfAttnEncoder(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
            ),
            num_blocks,
        )
        self.decoder = _TransformerDecoder(
            _DiTDecoder(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
            ),
            num_blocks,
        )
        self.eps_out = _FinalLayer(hidden_dim, ac_dim)

    def forward(self, noise_actions, time, obs_tokens, enc_cache=None):
        if enc_cache is None:
            enc_cache = self.forward_enc(obs_tokens)
        return enc_cache, self.forward_dec(noise_actions, time, enc_cache)

    def forward_enc(self, obs_tokens):
        """obs_tokens: (batch, num_tokens, hidden_dim) -> per-block encoder outputs."""
        obs_tokens = obs_tokens.transpose(0, 1)
        return self.encoder(obs_tokens, self.enc_pos(obs_tokens))

    def forward_dec(self, noise_actions, time, enc_cache):
        time_enc = self.time_net(time)
        ac_tokens = self.ac_proj(noise_actions).transpose(0, 1)
        dec_out = self.decoder(ac_tokens + self.dec_pos, time_enc, enc_cache)
        return self.eps_out(dec_out, time_enc, enc_cache[-1])

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for old, new in _LEGACY_KEY_RENAMES:
            for key in [k for k in state_dict if k.startswith(prefix + old)]:
                state_dict[prefix + new + key[len(prefix + old) :]] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class DiTDiffusionPolicy(nn.Module):
    """DiT noise net + DDIM schedule over action chunks.

    Subclasses build their observation tokenizer first and then call
    ``init_diffusion`` (keeping the parameter initialization order of the
    original implementations).
    """

    def init_diffusion(
        self,
        *,
        action_dim,
        chunk_size,
        hidden_dim=512,
        num_blocks=6,
        nhead=8,
        dim_feedforward=2048,
        dropout=0.1,
        train_diffusion_steps=100,
        eval_diffusion_steps=8,
    ):
        if eval_diffusion_steps > train_diffusion_steps:
            raise ValueError("eval_diffusion_steps must be <= train_diffusion_steps.")

        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.train_diffusion_steps = train_diffusion_steps
        self.eval_diffusion_steps = eval_diffusion_steps

        self.noise_net = DiTNoiseNet(
            ac_dim=action_dim,
            ac_chunk=chunk_size,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            dropout=dropout,
            dim_feedforward=dim_feedforward,
            nhead=nhead,
        )
        self.scheduler = DDIMScheduler(
            num_train_timesteps=train_diffusion_steps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )

    def diffusion_loss(self, obs_tokens, actions, is_pad):
        """Masked epsilon-prediction MSE. actions: (B, T, A), is_pad: (B, T)."""
        batch_size = actions.shape[0]
        noise = torch.randn_like(actions)
        timesteps = torch.randint(
            0, self.train_diffusion_steps, (batch_size,), device=actions.device
        ).long()
        noisy_actions = self.scheduler.add_noise(actions, noise, timesteps)
        _, noise_pred = self.noise_net(noisy_actions, timesteps, obs_tokens)

        loss = F.mse_loss(noise_pred, noise, reduction="none")
        return (loss * ~is_pad.unsqueeze(-1)).mean()

    @torch.no_grad()
    def sample(self, obs_tokens, n_steps=None):
        """Run DDIM denoising and return an action chunk of shape (B, T, A)."""
        n_steps = self.eval_diffusion_steps if n_steps is None else n_steps
        if n_steps > self.train_diffusion_steps:
            raise ValueError(f"n_steps can't be > {self.train_diffusion_steps}.")

        batch_size, device = obs_tokens.shape[0], obs_tokens.device
        enc_cache = self.noise_net.forward_enc(obs_tokens)
        actions = torch.randn(
            batch_size, self.chunk_size, self.action_dim, device=device
        )

        self.scheduler.set_timesteps(n_steps)
        self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        for timestep in self.scheduler.timesteps:
            batched_timestep = timestep.unsqueeze(0).repeat(batch_size).to(device)
            noise_pred = self.noise_net.forward_dec(actions, batched_timestep, enc_cache)
            actions = self.scheduler.step(noise_pred, timestep, actions).prev_sample
        return actions
