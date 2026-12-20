"""Modèle de dynamique : prédit z_{t+1} à partir de z_{<=t} dans l'espace latent du VAE.

    z_t -> [Linear + SiLU] -> GRU -> [MLP] -> tête

Deux têtes possibles (`n_mixtures`) :

- 0 : déterministe. Prédit Δz, z_{t+1} = z_t + Δz, perte MSE.
  Limite : face à un futur incertain (rebond), la MSE pousse vers la MOYENNE des futurs
  possibles, et une balle moyennée se décode en flou qui disparaît.

- K > 0 : MDN (Mixture Density Network, comme la MDN-RNN de World Models). Prédit un
  mélange de K gaussiennes sur z_{t+1} ; perte = -log vraisemblance. Pour rêver, on TIRE
  une composante puis un z : on obtient UN futur plausible et net, plutôt que la moyenne.
  Différence avec le papier : une seule composante est tirée pour tout le vecteur z (pas
  une par dimension), sinon on mélangerait des morceaux de futurs incompatibles.

Les moyennes sont exprimées en Δz par rapport à z_t : le décor (statique) a Δz ≈ 0.
L'état caché h du GRU est la mémoire : c'est lui qui accumule la vitesse de la balle.

Configuration « papier » (`DynamicsConfig.paper()`), fidèle à la MDN-RNN de World Models
(Ha & Schmidhuber 2018, code de référence : hardmaru/WorldModelsExperiments, carracing/rnn) :

    z_t -> LSTM 256 -> Linear -> mélange de 5 gaussiennes PAR DIMENSION de z_{t+1}

- `cell="lstm"`, 1 couche, 256 unités, sans projection d'entrée ni MLP de sortie ;
- `mixture="per_dim"` : chaque dimension a son propre mélange (logits, moyennes, sigmas) ;
- `residual=False` : les moyennes prédisent z_{t+1} directement, pas Δz.
Seule différence restante dans le modèle : log σ est borné à [-6, 2] pour la stabilité.
"""

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

LOG_SIGMA_MIN, LOG_SIGMA_MAX = -6.0, 2.0


@dataclass
class DynamicsConfig:
    z_dim: int = 64
    hidden: int = 512
    num_layers: int = 2
    n_mixtures: int = 0  # 0 = déterministe
    cell: Literal["gru", "lstm"] = "gru"
    input_proj: bool = True  # Linear + SiLU avant le RNN
    head_mlp: bool = True  # MLP caché avant la tête (sinon une seule couche linéaire)
    residual: bool = True  # les moyennes prédisent Δz (sinon z_{t+1} directement)
    mixture: Literal["shared", "per_dim"] = "shared"  # une composante pour tout z, ou une par dimension

    @classmethod
    def paper(cls, z_dim: int, n_mixtures: int = 5) -> "DynamicsConfig":
        """MDN-RNN de World Models (CarRacing) : LSTM 256, 5 gaussiennes par dimension."""
        return cls(
            z_dim=z_dim,
            hidden=256,
            num_layers=1,
            n_mixtures=n_mixtures,
            cell="lstm",
            input_proj=False,
            head_mlp=False,
            residual=False,
            mixture="per_dim",
        )


class Dynamics(nn.Module):
    def __init__(self, cfg: DynamicsConfig = DynamicsConfig()):
        super().__init__()
        self.cfg = cfg
        K, D = cfg.n_mixtures, cfg.z_dim
        if K == 0:
            out_dim = D
        elif cfg.mixture == "shared":
            out_dim = K + 2 * K * D  # logits + moyennes + log sigmas
        else:
            out_dim = 3 * K * D  # pour chaque dimension : K logits, K moyennes, K log sigmas

        self.inp = nn.Sequential(nn.Linear(D, cfg.hidden), nn.SiLU()) if cfg.input_proj else nn.Identity()
        rnn_in = cfg.hidden if cfg.input_proj else D
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[cfg.cell]
        # Nom du module = type de cellule : les anciens checkpoints (clés « gru.* ») restent lisibles
        self.add_module(cfg.cell, rnn_cls(rnn_in, cfg.hidden, cfg.num_layers, batch_first=True))
        if cfg.head_mlp:
            self.head = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, out_dim))
        else:
            self.head = nn.Sequential(nn.Linear(cfg.hidden, out_dim))
        if K == 0:
            # Au départ : Δz = 0 (« rien ne bouge »)
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            # Petites valeurs aléatoires, pas zéro : avec des composantes identiques au
            # départ, leurs gradients seraient identiques et elles ne se sépareraient jamais
            nn.init.normal_(self.head[-1].weight, std=1e-3)
            nn.init.zeros_(self.head[-1].bias)

    @property
    def is_mdn(self) -> bool:
        return self.cfg.n_mixtures > 0

    # ------------------------------------------------------------------ briques

    @property
    def rnn(self) -> nn.Module:
        return getattr(self, self.cfg.cell)

    def core(self, z_seq: torch.Tensor, h=None) -> tuple[torch.Tensor, object]:
        """(B, L, D) -> sorties RNN (B, L, hidden), état h (tenseur pour GRU, couple pour LSTM)."""
        return self.rnn(self.inp(z_seq), h)

    def head_params(self, out: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Paramètres de la distribution de z_{t+1}, à partir de la sortie GRU et de z_t."""
        raw = self.head(out)
        base = z if self.cfg.residual else torch.zeros_like(z)
        if not self.is_mdn:
            return {"mean": base + raw}
        K, D = self.cfg.n_mixtures, self.cfg.z_dim
        if self.cfg.mixture == "per_dim":
            logits, means, log_sigma = raw.view(*raw.shape[:-1], D, 3 * K).split(K, dim=-1)
            return {
                "logits": logits,  # (..., D, K)
                "means": base.unsqueeze(-1) + means,  # (..., D, K)
                "log_sigma": log_sigma.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX),
            }
        logits, means, log_sigma = raw.split([K, K * D, K * D], dim=-1)
        shape = (*raw.shape[:-1], K, D)
        return {
            "logits": logits,  # (..., K)
            "means": base.unsqueeze(-2) + means.view(shape),  # (..., K, D)
            "log_sigma": log_sigma.view(shape).clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX),
        }

    def loss(self, params: dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        """MSE (déterministe) ou -log vraisemblance du mélange, moyennée par dimension."""
        if not self.is_mdn:
            return F.mse_loss(params["mean"], target)
        log_sigma = params["log_sigma"]
        if self.cfg.mixture == "per_dim":
            # Un mélange par dimension, comme le papier : moyenne sur toutes les dimensions
            y = target.unsqueeze(-1)  # (..., D, 1)
            log_prob = -0.5 * (((y - params["means"]) / log_sigma.exp()) ** 2 + 2 * log_sigma + math.log(2 * math.pi))
            log_prob = log_prob + F.log_softmax(params["logits"], dim=-1)  # (..., D, K)
            return -torch.logsumexp(log_prob, dim=-1).mean()
        y = target.unsqueeze(-2)  # (..., 1, D)
        # log N(y ; m, s) par dimension, sommé sur D : log-densité de chaque composante
        log_prob = -0.5 * (((y - params["means"]) / log_sigma.exp()) ** 2 + 2 * log_sigma + math.log(2 * math.pi))
        log_prob = log_prob.sum(-1) + F.log_softmax(params["logits"], dim=-1)  # (..., K)
        return -torch.logsumexp(log_prob, dim=-1).mean() / self.cfg.z_dim

    def sample(self, params: dict[str, torch.Tensor], temperature: float = 1.0) -> torch.Tensor:
        """Un z_{t+1}. Déterministe : la moyenne. MDN : tire une composante, puis un z.

        temperature < 1 : futurs plus « sûrs » (composante dominante, moins de bruit).
        temperature = 0 : composante la plus probable, sans bruit.
        """
        if not self.is_mdn:
            return params["mean"]
        logits, means, log_sigma = params["logits"], params["means"], params["log_sigma"]
        if temperature == 0:
            k = logits.argmax(-1)
        else:
            k = torch.distributions.Categorical(logits=logits / temperature).sample()
        if self.cfg.mixture == "per_dim":
            # Une composante tirée par dimension (k : (..., D))
            mean = means.gather(-1, k.unsqueeze(-1)).squeeze(-1)
            sigma = log_sigma.gather(-1, k.unsqueeze(-1)).squeeze(-1).exp()
            return mean + sigma * torch.randn_like(mean) * math.sqrt(temperature)
        idx = k[..., None, None].expand(*k.shape, 1, means.shape[-1])
        mean = means.gather(-2, idx).squeeze(-2)
        sigma = log_sigma.gather(-2, idx).squeeze(-2).exp()
        return mean + sigma * torch.randn_like(mean) * math.sqrt(temperature)

    # ------------------------------------------------------------------ usage

    def step(self, z: torch.Tensor, h=None) -> tuple[dict[str, torch.Tensor], object]:
        """Un pas : z_t (B, D) -> paramètres de z_{t+1}, nouvel état h."""
        out, h = self.core(z.unsqueeze(1), h)
        return self.head_params(out[:, 0], z), h

    @torch.no_grad()
    def dream(self, context: torch.Tensor, n_steps: int, temperature: float = 1.0) -> torch.Tensor:
        """Rêve : lit `context` (B, K, D) réels, puis enchaîne n_steps sur ses propres tirages.

        Renvoie (B, n_steps, D) : les latents rêvés après la dernière frame du contexte.
        """
        out, h = self.core(context)
        z = self.sample(self.head_params(out[:, -1], context[:, -1]), temperature)
        dreamed = [z]
        for _ in range(n_steps - 1):
            params, h = self.step(z, h)
            z = self.sample(params, temperature)
            dreamed.append(z)
        return torch.stack(dreamed, dim=1)

    # ------------------------------------------------------------------ checkpoints

    def save(self, path, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "Dynamics":
        ckpt = torch.load(path, map_location=map_location)
        model = cls(DynamicsConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model
