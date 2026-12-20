"""Entraînement du modèle de dynamique sur les latents (`train/encode.py` d'abord).

Usage :
    python -m dreamball.train.train_dynamics
    python -m dreamball.train.train_dynamics --mdn 5          # tête MDN à 5 composantes
    python -m dreamball.train.train_dynamics --epochs 40 --seq-len 64
    python -m dreamball.train.train_dynamics --paper                 # MDN-RNN fidèle au papier
    python -m dreamball.train.train_dynamics --paper --cell gru      # ablation : un seul écart

`--paper` fixe les valeurs par défaut de la MDN-RNN de World Models (voir
`DynamicsConfig.paper`) et de son entraînement (code de référence hardmaru, CarRacing) :
LSTM 256, 5 gaussiennes par dimension, z_{t+1} prédit directement, teacher forcing
seulement, z tiré de N(mu, sigma) à chaque batch, épisodes entiers, Adam lr 1e-3,
batch 100, clip 1. Tout drapeau donné explicitement l'emporte : c'est ce qui permet les
ablations, un écart à la fois.

Scheduled sampling : après `context` frames réelles, l'entrée du pas suivant est la
prédiction du modèle avec une probabilité p, sinon le vrai latent. p monte de 0 à 1 :
le modèle apprend d'abord la physique « facile » (teacher forcing), puis à rêver sur ses
propres prédictions sans dériver, exactement ce qu'on lui demandera au moment du rêve.

Métriques (rêve depuis le début de chaque épisode val, sur 60 frames) :
    lost@h  : % de rêves où la balle a disparu (moins de 10 px blancs) à l'horizon h
    acc@h   : % de rêves où la balle est visible ET à moins de 5 px de la vraie position
    pos@h   : erreur médiane (px), calculée seulement sur les rêves où la balle est visible

Sorties :
    checkpoints/dynamics/best.pt, last.pt
    outputs/dynamics/dream_epoch_XXX.png   # par scène : vrai (haut) / rêvé (bas) à divers horizons
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dreamball.data.datasets import LatentData, load_latents
from dreamball.models.dynamics import Dynamics, DynamicsConfig
from dreamball.models.vae import VAE

EVAL_HORIZONS = (1, 10, 30, 60)
ACC_THRESHOLD_PX = 5.0
GRID_HORIZONS = (1, 5, 10, 20, 30, 45, 60)


PAPER_DEFAULTS = {
    "mdn": 5,
    "hidden": 256,
    "num_layers": 1,
    "cell": "lstm",
    "mixture": "per_dim",
    "residual": False,
    "input_proj": False,
    "head_mlp": False,
    "scheduled_sampling": False,
    "sample_z": True,
    "seq_len": None,  # épisodes entiers
    "batch_size": 100,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "lr_schedule": "constant",
    "select": "val_nll",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paper", action="store_true", help="valeurs par défaut de la MDN-RNN du papier")
    p.add_argument("--latents", type=Path, default=Path("data/latents"))
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--mdn", type=int, default=0, help="nombre de gaussiennes (0 = déterministe)")
    p.add_argument("--cell", choices=["gru", "lstm"], default="gru")
    p.add_argument("--mixture", choices=["shared", "per_dim"], default="shared")
    p.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True, help="prédire Δz")
    p.add_argument("--input-proj", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--head-mlp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--scheduled-sampling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sample-z", action=argparse.BooleanOptionalAction, default=False, help="z ~ N(mu, sigma) par batch")
    p.add_argument("--select", choices=["acc30", "val_nll"], default="acc30", help="critère pour best.pt")
    p.add_argument("--temperature", type=float, default=1.0, help="température de tirage MDN pendant l'évaluation")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps-per-epoch", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=48, help="longueur des fenêtres (0 : épisodes entiers)")
    p.add_argument("--context", type=int, default=8, help="frames réelles avant de rêver")
    p.add_argument("--ss-ramp", type=float, default=0.6, help="fraction de l'entraînement pour monter p de 0 à 1")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=["onecycle", "constant"], default="onecycle")
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/dynamics"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/dynamics"))
    p.add_argument("--seed", type=int, default=0)
    pre, _ = p.parse_known_args(argv)
    if pre.paper:
        p.set_defaults(**PAPER_DEFAULTS)
    args = p.parse_args(argv)
    if not args.seq_len:
        args.seq_len = None
    return args


def sample_batch(
    mu: torch.Tensor, batch_size: int, seq_len: int | None, logvar: torch.Tensor | None = None
) -> torch.Tensor:
    """Fenêtres aléatoires (B, L, z_dim) tirées directement sur le GPU.

    seq_len None : épisodes entiers. logvar donné : z ~ N(mu, sigma), comme le papier.
    """
    E, T, _ = mu.shape
    L = seq_len or T
    ep = torch.randint(E, (batch_size,), device=mu.device)
    start = torch.randint(T - L + 1, (batch_size,), device=mu.device)
    t = start[:, None] + torch.arange(L, device=mu.device)
    seq = mu[ep[:, None], t]
    if logvar is not None:
        seq = seq + (0.5 * logvar[ep[:, None], t]).exp() * torch.randn_like(seq)
    return seq


def teacher_forcing_loss(model: Dynamics, seq: torch.Tensor) -> torch.Tensor:
    """Toute la séquence en une passe, avec les vrais latents en entrée."""
    out, _ = model.core(seq[:, :-1])
    return model.loss(model.head_params(out, seq[:, :-1]), seq[:, 1:])


@torch.no_grad()
def val_loss(model: Dynamics, mu: torch.Tensor, batch: int = 256) -> float:
    """Perte en teacher forcing sur les épisodes val entiers (NLL pour une MDN, MSE sinon)."""
    model.eval()
    losses = [teacher_forcing_loss(model, chunk).item() * len(chunk) for chunk in mu.split(batch)]
    return sum(losses) / len(mu)


def scheduled_sampling_loss(model: Dynamics, seq: torch.Tensor, context: int, p_own: float) -> torch.Tensor:
    """Déroule le GRU pas à pas ; après `context`, réinjecte ses prédictions avec proba p_own."""
    if p_own == 0:
        return teacher_forcing_loss(model, seq)
    B, L, _ = seq.shape
    z_in, h, losses = seq[:, 0], None, []
    for t in range(L - 1):
        params, h = model.step(z_in, h)
        z_true = seq[:, t + 1]
        losses.append(model.loss(params, z_true))
        if t + 1 < context or p_own == 0:
            z_in = z_true
        else:
            # Prédiction réinjectée : la moyenne (déterministe) ou un tirage (MDN).
            # Choix par séquence ; le gradient traverse la prédiction réinjectée.
            use_own = torch.rand(B, 1, device=seq.device) < p_own
            z_in = torch.where(use_own, model.sample(params), z_true)
    return torch.stack(losses).mean()


def ball_centroid(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, 1, H, W) -> centroïde (N, 2) en pixels (x, y) des pixels balle, et leur masse."""
    w = (img[:, 0] > 0.75).float()
    H, W = w.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
    mass = w.sum((1, 2))
    c = torch.stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))], 1) / mass.clamp(min=1e-6)[:, None]
    return c + 0.5, mass  # +0.5 : centre du pixel


def state_to_px(states: torch.Tensor, img_size: int) -> torch.Tensor:
    """Position simulateur (m, y vers le haut) -> pixels (x, y vers le bas). Monde 1 x 1 m."""
    return torch.stack([states[..., 0] * img_size, (1 - states[..., 1]) * img_size], -1)


@torch.no_grad()
def decode(vae: VAE, z: torch.Tensor, batch: int = 1024) -> torch.Tensor:
    out = []
    for chunk in z.split(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(vae.decode(chunk).float())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model: Dynamics, vae: VAE, data: LatentData, mu: torch.Tensor, context: int, temperature: float) -> dict:
    """Rêve depuis le début de chaque épisode val et mesure la dérive selon l'horizon."""
    model.eval()
    n_steps = max(EVAL_HORIZONS)
    # Graine fixe : les tirages MDN sont les mêmes d'un epoch à l'autre, métriques comparables
    with torch.random.fork_rng(devices=[mu.device]):
        torch.manual_seed(0)
        dreamed = model.dream(mu[:, :context], n_steps, temperature)  # (E, n_steps, z)
    true = mu[:, context : context + n_steps]
    states = torch.from_numpy(data.states[:, context : context + n_steps]).to(mu.device)
    scene_ids = torch.from_numpy(data.scene_ids).to(mu.device)
    img_size = vae.cfg.img_size

    metrics = {}
    for h in EVAL_HORIZONS:
        metrics[f"latent_mse@{h}"] = F.mse_loss(dreamed[:, h - 1], true[:, h - 1]).item()
        c, mass = ball_centroid(decode(vae, dreamed[:, h - 1]))
        err = (c - state_to_px(states[:, h - 1], img_size)).norm(dim=1)
        found = mass >= 10  # moins de 10 px blancs : la balle a « fondu » dans le rêve
        hit = found & (err < ACC_THRESHOLD_PX)
        for prefix, sel in [("", torch.ones_like(found))] + [
            (f"{name}/", scene_ids == sid) for sid, name in enumerate(data.scene_names)
        ]:
            f = sel & found
            metrics[f"{prefix}lost@{h}"] = 1 - found[sel].float().mean().item()
            metrics[f"{prefix}acc@{h}"] = hit[sel].float().mean().item()
            metrics[f"{prefix}pos@{h}"] = err[f].median().item() if f.any() else float("nan")
    return metrics


@torch.no_grad()
def save_dream_grid(model: Dynamics, vae: VAE, data: LatentData, mu: torch.Tensor, context: int, path: Path) -> None:
    """Un épisode val par scène : ligne vraie (latent réel décodé) puis ligne rêvée."""
    model.eval()
    eps = [int(np.flatnonzero(data.scene_ids == s)[0]) for s in range(len(data.scene_names))]
    ctx = mu[eps, :context]
    with torch.random.fork_rng(devices=[mu.device]):
        torch.manual_seed(0)
        dreamed = model.dream(ctx, max(GRID_HORIZONS))
    idx = [h - 1 for h in GRID_HORIZONS]
    true = mu[eps][:, [context + i for i in idx]]
    rows = []
    for k in range(len(eps)):
        for seq in (true[k], dreamed[k, idx]):
            imgs = decode(vae, seq)[:, 0]  # (n, H, W)
            rows.append(torch.cat(list(imgs), dim=1))
    grid = (torch.cat(rows, dim=0).clamp(0, 1) * 255).byte().cpu().numpy()
    # Lignes de séparation entre scènes
    H = vae.cfg.img_size
    for k in range(1, len(eps)):
        grid[2 * k * H - 1, :] = 100
    Image.fromarray(grid).save(path)


def git_commit() -> str:
    """Commit courant (+ « -dirty » si l'arbre a des modifications), pour le cahier d'expériences."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src"], check=False).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def main() -> None:
    args = parse_args()
    run_info = {"commit": git_commit(), "args": {k: str(v) for k, v in vars(args).items()}}
    print(f"Commit {run_info['commit']}, arguments : {run_info['args']}")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_latents(args.latents / "train.npz")
    val_data = load_latents(args.latents / "val.npz")
    mu_train = torch.from_numpy(train_data.mu).to(device)
    mu_val = torch.from_numpy(val_data.mu).to(device)
    logvar_train = torch.from_numpy(train_data.logvar).to(device) if args.sample_z else None
    print(f"Latents : train {tuple(mu_train.shape)}, val {tuple(mu_val.shape)}")

    vae = VAE.load(train_data.info["vae"]).to(device).eval()
    cfg = DynamicsConfig(
        z_dim=mu_train.shape[-1],
        hidden=args.hidden,
        num_layers=args.num_layers,
        n_mixtures=args.mdn,
        cell=args.cell,
        input_proj=args.input_proj,
        head_mlp=args.head_mlp,
        residual=args.residual,
        mixture=args.mixture,
    )
    model = Dynamics(cfg).to(device)
    kind = f"MDN {cfg.n_mixtures} gaussiennes" if model.is_mdn else "déterministe"
    print(f"Dynamics ({kind}) : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M paramètres")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * args.steps_per_epoch
    if args.lr_schedule == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.05
        )
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

    best, history, step = None, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        for _ in range(args.steps_per_epoch):
            p_own = min(1.0, step / (args.ss_ramp * total_steps)) if args.scheduled_sampling else 0.0
            seq = sample_batch(mu_train, args.batch_size, args.seq_len, logvar_train)
            loss = scheduled_sampling_loss(model, seq, args.context, p_own)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            step += 1

        val = evaluate(model, vae, val_data, mu_val, args.context, args.temperature)
        val["loss"] = val_loss(model, mu_val)
        hs = EVAL_HORIZONS
        print(
            f"epoch {epoch:3d}  p_own {p_own:.2f}  train {running / args.steps_per_epoch:8.4f}  "
            f"val {val['loss']:8.4f}  "
            + "lost " + "/".join(f"{val[f'lost@{h}'] * 100:3.0f}" for h in hs) + "%  "
            + "acc " + "/".join(f"{val[f'acc@{h}'] * 100:3.0f}" for h in hs) + "%  "
            + "pos " + "/".join(f"{val[f'pos@{h}']:4.1f}" for h in hs) + "px  "
            + f"{time.perf_counter() - t0:3.0f}s"
        )
        history.append({"epoch": epoch, "p_own": p_own, "train": running / args.steps_per_epoch, "val": val})
        save_dream_grid(model, vae, val_data, mu_val, args.context, args.out_dir / f"dream_epoch_{epoch:03d}.png")

        extra = {"epoch": epoch, "val": val, "context": args.context, "vae": train_data.info["vae"], **run_info}
        model.save(args.ckpt_dir / "last.pt", **extra)
        if args.select == "val_nll":
            # Perte val en teacher forcing : exactement ce que le modèle optimise, peu bruitée
            score, better = val["loss"], best is None or val["loss"] < best
        else:
            # acc@30, une fois le scheduled sampling terminé
            # (avant, le modèle n'est pas encore entraîné à rêver : comparaison injuste)
            ready = p_own >= 1.0 or not args.scheduled_sampling
            score, better = val["acc@30"], ready and (best is None or val["acc@30"] > best)
        if better:
            best = score
            model.save(args.ckpt_dir / "best.pt", **extra)

    (args.out_dir / "history.json").write_text(json.dumps({"run": run_info, "epochs": history}, indent=2))
    last = history[-1]["val"]
    print(f"\nDernier epoch, par scène (horizons {'/'.join(map(str, EVAL_HORIZONS))}) :")
    print(f"{'scène':8s} {'lost %':>20s} {'acc %':>20s} {'pos px':>24s}")
    for label, prefix in [("total", "")] + [(n, f"{n}/") for n in val_data.scene_names]:
        lost = "".join(f"{last[f'{prefix}lost@{h}'] * 100:5.0f}" for h in EVAL_HORIZONS)
        acc = "".join(f"{last[f'{prefix}acc@{h}'] * 100:5.0f}" for h in EVAL_HORIZONS)
        pos = "".join(f"{last[f'{prefix}pos@{h}']:6.1f}" for h in EVAL_HORIZONS)
        print(f"{label:8s} {lost:>20s} {acc:>20s} {pos:>24s}")
    print(f"Meilleur {args.select} : {best} -> {args.ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
