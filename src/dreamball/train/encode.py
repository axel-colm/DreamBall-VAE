"""Encode tout le dataset avec le VAE gelé : images -> latents.

Usage :
    python -m dreamball.train.encode
    python -m dreamball.train.encode --vae checkpoints/vae/best.pt --splits train val

Sortie : data/latents/<split>.npz
    mu         (E, T, z_dim)  float32
    logvar     (E, T, z_dim)  float32
    states     (E, T, 6)      float32   vérité terrain (pour évaluer le rêve)
    scene_ids  (E,)           int64
    seeds      (E,)           uint32
    info                      str (JSON) : scene_names, metadata du split, checkpoint VAE

On garde mu ET logvar (pas un z tiré) : le modèle de dynamique pourra ainsi tirer un
nouveau z à chaque epoch, ce qui joue le rôle d'augmentation de données.

Les latents dépendent du VAE : après un réentraînement du VAE, il faut réencoder.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dreamball.data.datasets import load_split
from dreamball.models.vae import VAE


@torch.no_grad()
def encode_frames(model: VAE, frames: np.ndarray, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """(E, T, H, W) uint8 -> mu, logvar (E, T, z_dim)."""
    E, T = frames.shape[:2]
    flat = frames.reshape(E * T, *frames.shape[2:])
    mus, logvars = [], []
    for i in range(0, len(flat), batch_size):
        x = torch.from_numpy(flat[i : i + batch_size]).to(device).float().div_(255)
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, H, W) -> (B, 1, H, W)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, logvar = model.encode(x)
        mus.append(mu.float().cpu())
        logvars.append(logvar.float().cpu())
    z_dim = mus[0].shape[1]
    return (
        torch.cat(mus).numpy().reshape(E, T, z_dim),
        torch.cat(logvars).numpy().reshape(E, T, z_dim),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vae", type=Path, default=Path("checkpoints/vae/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/latents"))
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = VAE.load(args.vae).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"VAE : {args.vae} (z_dim={model.cfg.z_dim})")

    for split in args.splits:
        t0 = time.perf_counter()
        data = load_split(args.data, split)
        mu, logvar = encode_frames(model, data.frames, args.batch_size, device)

        info = {"scene_names": data.scene_names, "metadata": data.metadata, "vae": str(args.vae)}
        path = args.out / f"{split}.npz"
        np.savez(
            path,
            mu=mu,
            logvar=logvar,
            states=data.states,
            scene_ids=data.scene_ids,
            seeds=data.seeds,
            info=np.asarray(json.dumps(info)),
        )
        size_mb = path.stat().st_size / 1e6
        print(f"[{split}] {mu.shape} -> {path} ({size_mb:.0f} Mo, {time.perf_counter() - t0:.0f}s)")
        del data  # libère les ~12 Go d'images avant le split suivant


if __name__ == "__main__":
    main()
