# Cahier d'expériences

Objectif : reproduire la MDN-RNN de *World Models* (Ha & Schmidhuber, 2018) sur DreamBall,
puis mesurer l'effet de chaque écart au papier, un seul à la fois.

Protocole d'évaluation commun (`python -m dreamball.eval.evaluate`) : split test, 500 épisodes
(100 par scène), 8 frames réelles de contexte puis rêve jusqu'à la fin de l'épisode (142 frames).
Chaque latent rêvé est décodé ; on compare le centroïde de la balle à la vraie position.

- **perdue** : % de rêves où la balle a disparu (moins de 10 px blancs)
- **acc** : % de rêves où la balle est visible et à moins de 5 px de la vraie position
- Références : *VAE* (vrais latents décodés, plafond) et *immobile* (dernier latent du contexte répété)

Données : `generate` seed 42, 1000 / 100 / 100 épisodes par scène, 150 frames, 128 px.
VAE : `checkpoints/vae/best.pt` (z = 64, 20 epochs). Les latents dépendent de ce VAE.

## Écarts au papier

| Point | Papier (code hardmaru, CarRacing) | Version initiale | Drapeau |
|---|---|---|---|
| Cellule | LSTM 256, 1 couche | GRU 512, 2 couches | `--cell`, `--hidden`, `--num-layers` |
| Entrée / sortie | z direct, une couche linéaire | Linear+SiLU, MLP | `--input-proj`, `--head-mlp` |
| Mélange | 5 gaussiennes par dimension | une composante pour tout z | `--mixture` |
| Cible | z_{t+1} | Δz | `--residual` |
| Entrées d'entraînement | z ~ N(μ, σ) à chaque batch | μ | `--sample-z` |
| Entraînement | teacher forcing | scheduled sampling | `--scheduled-sampling` |
| Optimiseur | Adam 1e-3 constant, batch 100, clip 1 | AdamW 3e-4 OneCycle, batch 256 | `--lr`, `--lr-schedule`, `--batch-size` |
| Séquences | épisodes entiers | fenêtres de 48 | `--seq-len` |
| Sélection | – | acc@30 val | `--select` |

Différences assumées et non paramétrées : pas d'action en entrée (la balle n'est pas contrôlée),
pas de prédiction de fin d'épisode, log σ borné à [-6, 2], z = 64 et images 128 px (CarRacing :
z = 32, 64 px ; Doom : z = 64).

## Runs

| # | Date | Commit | Commande (`train_dynamics`) | Sélection | perdue @1/10/60/100 | acc @1/10/60/100 |
|---|---|---|---|---|---|---|
| R | | | référence VAE | | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 100 |
| R | | | référence immobile | | 0 / 0 / 0 / 0 | 36 / 7 / 3 / 3 |
| 1 | 2026-10 | `a9ae17a` (alors non commité) | `--epochs 40` (GRU déterministe) | best = acc@30 | 3 / 63 / 65 / 71 | 91 / 18 / 27 / 25 |
| 2 | 2026-12-20 | `a9ae17a` | `--mdn 5 --epochs 40 --ckpt-dir checkpoints/dynamics_mdn5` | last, T = 1, 8 tirages | 13 / 41 / 32 / 29 | 29 / 3 / 1 / 1 |
| 2b | 2026-12-20 | `a9ae17a` | run 2, éval T = 0 | last | 4 / 94 / 87 / 71 | 35 / 1 / 1 / 4 |
| 2c | 2026-12-20 | `a9ae17a` | run 2, éval T = 0,3, 8 tirages | last | 9 / 72 / 45 / 36 | 33 / 3 / 1 / 1 |
| 3 | 2026-12-20 | `3a8772b` | `--paper --epochs 40 --seed 0` | best = val NLL (ép. 39), T = 1, 8 tirages | 8 / 17 / 9 / 8 | 58 / 15 / 20 / 20 |
| 3b | 2026-12-20 | `3a8772b` | run 3, éval T = 0 | best | 3 / 5 / 4 / 3 | 87 / 23 / 24 / 23 |
| 4 | 2026-12-20 | `3a8772b` | `--paper --epochs 40 --seed 1` | best = val NLL (ép. 39-40), T = 1, 8 tirages | 8 / 15 / 6 / 3 | 58 / 15 / 20 / 21 |
| 4b | 2026-12-20 | `3a8772b` | run 4, éval T = 0 | best | 3 / 3 / 2 / 2 | 87 / 25 / 28 / 26 |

Observations :
- Run 1 : un pas bien prédit, puis la balle s'efface (moyenne des futurs possibles). Dans `valley`,
  elle réapparaît au fond du creux : l'état final est appris, pas la trajectoire.
- Run 2 : la MDN à composante partagée est moins bonne dès le premier pas, quelle que soit la
  température ; le problème vient des moyennes apprises, pas du tirage. La perte d'entraînement
  remonte quand le scheduled sampling atteint 1 (epochs 20 à 25). acc@30 val ≤ 4 % : la
  sélection de best.pt sur ce critère était du bruit.

- Runs 3-4 (base papier) : la balle n'est presque plus perdue (2 à 5 % à T = 0, contre 63 % pour
  le run 1), et le premier pas revient presque au niveau du déterministe (87 % contre 91 %).
  Les deux graines concordent à quelques points près. La val NLL baisse encore à l'epoch 40 :
  pas convergé. Par scène (T = 0, horizon 60) : `valley` 57-66 % (balle au repos au fond, cette
  fois atteinte sans disparaître), `box` 24-33 %, `stairs` 21-23 %, `ramp` 8-16 %, `pegs` 6 %
  (50 à 60 px d'erreur). Sur la planche des rêves : balles fantômes dédoublées (`ramp`, `valley`),
  un saut de la balle dans `valley`, et la balle qui se dissout dans `stairs`.

## Prochaines expériences

1. Base papier plus longue (val NLL pas convergée à 40 epochs).
2. Ablations depuis la base papier, une à la fois : `--mixture shared`, `--residual`,
   `--no-sample-z`, `--scheduled-sampling`, `--cell gru --hidden 512 --num-layers 2 --input-proj --head-mlp`.
