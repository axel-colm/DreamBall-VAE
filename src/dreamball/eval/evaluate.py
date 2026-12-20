"""Évaluation du rêve sur un split (test par défaut) : dérive selon l'horizon, par scène.

Usage :
    python -m dreamball.eval.evaluate
    python -m dreamball.eval.evaluate --dynamics checkpoints/dynamics/best.pt --split test
    python -m dreamball.eval.evaluate --samples 8 --temperature 1.0     # MDN : 8 rêves par épisode

Pour chaque épisode : `context` frames réelles, puis le modèle rêve jusqu'à la fin de
l'épisode. Chaque latent rêvé est décodé par le VAE, et on compare le centroïde de la
balle à la vraie position (simulateur).

Trois courbes de référence, pour situer le modèle :
    vae      : latents réels décodés (plafond : erreur du VAE + du centroïde)
    immobile : le dernier latent du contexte répété (la balle ne bouge plus)
    modèle   : le rêve

Métriques à chaque horizon h (h = 1 : la frame juste après le contexte) :
    lost  : % de rêves où la balle a disparu (moins de 10 px blancs)
    acc   : % de rêves où la balle est visible ET à moins de 5 px de la vraie position
    pos   : erreur médiane (px), seulement sur les rêves où la balle est visible

Sorties dans outputs/eval/<nom>/ :
    metrics.json   courbes complètes (total et par scène) + résumé aux horizons clés
    curves.png     lost / acc / pos selon l'horizon, par scène
    dreams.png     un épisode par scène : vrai (haut) / rêvé (bas)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dreamball.data.datasets import load_latents
from dreamball.models.dynamics import Dynamics
from dreamball.models.vae import VAE
from dreamball.train.train_dynamics import (
    ACC_THRESHOLD_PX,
    ball_centroid,
    decode,
    state_to_px,
)

SUMMARY_HORIZONS = (1, 10, 30, 60, 100)
GRID_HORIZONS = (1, 5, 10, 20, 30, 45, 60, 90, 120)
MIN_BALL_PIXELS = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dynamics", type=Path, default=Path("checkpoints/dynamics/best.pt"))
    p.add_argument("--latents", type=Path, default=Path("data/latents"))
    p.add_argument("--split", default="test")
    p.add_argument("--context", type=int, default=None, help="défaut : celui de l'entraînement")
    p.add_argument("--samples", type=int, default=1, help="rêves par épisode (utile pour une tête MDN)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--name", default=None, help="sous-dossier de sortie (défaut : nom du checkpoint)")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def ball_errors(vae: VAE, z: torch.Tensor, true_px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, D) latents, (N, 2) vraies positions -> erreur (N,) en px, balle visible (N,)."""
    c, mass = ball_centroid(decode(vae, z))
    return (c - true_px).norm(dim=1), mass >= MIN_BALL_PIXELS


@torch.no_grad()
def curves(vae: VAE, z: torch.Tensor, true_px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """z (E, H, D), true_px (E, H, 2) -> err (E, H), found (E, H), horizon par horizon."""
    errs, founds = [], []
    for h in range(z.shape[1]):
        e, f = ball_errors(vae, z[:, h], true_px[:, h])
        errs.append(e)
        founds.append(f)
    return torch.stack(errs, 1), torch.stack(founds, 1)


def summarize(err: torch.Tensor, found: torch.Tensor) -> dict[str, list[float]]:
    """err, found (N, H) -> courbes lost / acc / pos (listes de longueur H)."""
    hit = found & (err < ACC_THRESHOLD_PX)
    pos = [err[found[:, h], h].median().item() if found[:, h].any() else float("nan") for h in range(err.shape[1])]
    return {
        "lost": (1 - found.float().mean(0)).tolist(),
        "acc": hit.float().mean(0).tolist(),
        "pos": pos,
    }


def plot_curves(results: dict, scene_names: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = ["total", *scene_names]
    fig, axes = plt.subplots(3, len(groups), figsize=(3.2 * len(groups), 8), sharex=True, sharey="row")
    styles = {
        "modèle": {"color": "C0", "lw": 2},
        "immobile": {"color": "C1", "ls": "--"},
        "vae": {"color": "gray", "ls": ":"},
    }
    panels = [
        ("lost", "balle perdue (%)"),
        ("acc", f"acc < {ACC_THRESHOLD_PX:g} px (%)"),
        ("pos", "erreur médiane (px)"),
    ]
    for j, g in enumerate(groups):
        for i, (metric, label) in enumerate(panels):
            ax = axes[i, j]
            for method, style in styles.items():
                y = np.asarray(results[method][g][metric], dtype=float)
                if metric != "pos":
                    y = y * 100
                ax.plot(np.arange(1, len(y) + 1), y, label=method, **style)
            if i == 0:
                ax.set_title(g)
            if j == 0:
                ax.set_ylabel(label)
            if i == 2:
                ax.set_xlabel("horizon (frames)")
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def save_dream_grid(vae: VAE, mu: torch.Tensor, dreamed: torch.Tensor, scene_ids: np.ndarray, n_scenes: int, path: Path) -> None:
    from PIL import Image

    horizons = [h for h in GRID_HORIZONS if h <= dreamed.shape[1]]
    idx = [h - 1 for h in horizons]
    rows = []
    for s in range(n_scenes):
        ep = int(np.flatnonzero(scene_ids == s)[0])
        for seq in (mu[ep, idx], dreamed[ep, idx]):
            rows.append(torch.cat(list(decode(vae, seq)[:, 0]), dim=1))
    grid = (torch.cat(rows, dim=0).clamp(0, 1) * 255).byte().cpu().numpy()
    H = vae.cfg.img_size
    for k in range(1, n_scenes):
        grid[2 * k * H - 1, :] = 100
    Image.fromarray(grid).save(path)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    ckpt = torch.load(args.dynamics, map_location="cpu")
    context = args.context or ckpt.get("context", 8)
    model = Dynamics.load(args.dynamics).to(device).eval()
    data = load_latents(args.latents / f"{args.split}.npz")
    vae = VAE.load(ckpt.get("vae", data.info["vae"])).to(device).eval()
    name = args.name or f"{args.dynamics.parent.name}_{args.dynamics.stem}"
    out = args.out_dir / name
    out.mkdir(parents=True, exist_ok=True)

    mu = torch.from_numpy(data.mu).to(device)  # (E, T, D)
    E, T, _ = mu.shape
    n_steps = T - context
    kind = f"MDN {model.cfg.n_mixtures}" if model.is_mdn else "déterministe"
    print(f"{args.dynamics} ({kind}), split {args.split} : {E} épisodes, contexte {context}, rêve de {n_steps} frames")

    states = torch.from_numpy(data.states[:, context:]).to(device)
    true_px = state_to_px(states, vae.cfg.img_size)  # (E, n_steps, 2)

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    errs, founds, first_dream = [], [], None
    for _ in range(args.samples):
        dreamed = model.dream(mu[:, :context], n_steps, args.temperature)
        first_dream = dreamed if first_dream is None else first_dream
        e, f = curves(vae, dreamed, true_px)
        errs.append(e)
        founds.append(f)
    methods = {"modèle": (torch.cat(errs), torch.cat(founds))}
    scene_of = torch.from_numpy(data.scene_ids).to(device).repeat(args.samples)

    still = mu[:, context - 1 : context].expand(E, n_steps, -1)
    methods["immobile"] = curves(vae, still, true_px)
    methods["vae"] = curves(vae, mu[:, context:], true_px)
    print(f"Décodage et mesures : {time.perf_counter() - t0:.0f}s")

    results = {}
    for method, (err, found) in methods.items():
        sid = scene_of if method == "modèle" else scene_of[:E]
        results[method] = {"total": summarize(err, found)}
        for s, sname in enumerate(data.scene_names):
            sel = sid == s
            results[method][sname] = summarize(err[sel], found[sel])

    hs = [h for h in SUMMARY_HORIZONS if h <= n_steps]
    summary = {
        m: {g: {k: {h: r[g][k][h - 1] for h in hs} for k in ("lost", "acc", "pos")} for g in r}
        for m, r in results.items()
    }
    meta = {"dynamics": str(args.dynamics), "kind": kind, "split": args.split, "context": context,
            "samples": args.samples, "temperature": args.temperature, "episodes": E}
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "summary": summary, "curves": results}, indent=1))
    plot_curves(results, data.scene_names, out / "curves.png")
    save_dream_grid(vae, mu[:, context:], first_dream, data.scene_ids, len(data.scene_names), out / "dreams.png")

    print(f"\nHorizons {'/'.join(map(str, hs))}")
    print(f"{'':18s} {'lost %':>26s} {'acc %':>26s} {'pos px':>32s}")
    for g in ["total", *data.scene_names]:
        for m in results:
            r = summary[m][g]
            lost = "".join(f"{r['lost'][h] * 100:5.0f}" for h in hs)
            acc = "".join(f"{r['acc'][h] * 100:5.0f}" for h in hs)
            pos = "".join(f"{r['pos'][h]:6.1f}" for h in hs)
            print(f"{g + ' ' + m:18s} {lost:>26s} {acc:>26s} {pos:>32s}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
