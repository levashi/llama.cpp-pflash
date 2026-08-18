# ARCHITECTURE.md — Prototype PFlash (Speculative Prefill) pour Qwen3.8-27B

Date : 2026-08-15
Machine : 2× RTX 3060 12 GB (sm_86), Ryzen 5 3600 (6c/12t), 46 GB RAM, CUDA 12.0.140 (nvcc), driver 580.17 (CUDA 13.0 supporté)
Workspace : /tmp/llama.cpp-pflash (fork), /tmp/lucebox (référence), /tmp/pflash-results (résultats)

---

## 1. Objectif et périmètre

Démontrer expérimentalement sur **Qwen3.8-27B-IQ4_NL.gguf** le pipeline :

```
prompt long → drafter (Qwen3-0.6B) → importance scoring → sélection de blocs
→ compression du prompt → prefill accéléré du target → décodage normal
```

et mesurer le compromis vitesse/qualité réel. **PFlash ≠ DFlash** : PFlash optimise le
prefill (TTFT), DFlash optimise le décodage spéculatif (tok/s) — les deux sont
orthogonaux et cumulables.

---

## 2. Cible : Qwen3.8-27B-IQ4_NL.gguf (métadonnées GGUF vérifiées)

| Attribut | Valeur | Conséquences pour PFlash |
|---|---|---|
| Architecture GGUF | `qwen35` | Hybride : attention + SSM/Mamba (delta-net) |
| Quantization | **IQ4_NL** (file_type 25, Unsloth, imatrix) | Pas Q4_K_M comme supposé au départ |
| Couches | **65** | Attention pleine toutes les 4 couches (`full_attention_interval=4`) → ~17 couches attention / ~48 SSM |
| Contexte | 262 144 | Baseline testable jusqu'à 128K+ |
| Embedding | 5120 | |
| Têtes attention / KV | 24 / 4 | GQA |
| head_dim (KV) | **256** | → kernels BSA/FlashPrefill de Luce (head_dim=128) **non dispatchables côté target** |
| RoPE | sections [11,11,10,0], freq_base 1e7 | Multi-section (MRoPE), `pre=qwen35` |
| SSM | state_size 128, conv 4, group 16, inner 6144 | États récurrents à réinitialiser au prefill |
| MTP | `nextn_predict_layers=1` | Utilisable en drafter de décodage (hors scope PFlash) |
| Vocab | 248 320 (gpt2 BPE) | Différent du vocab drafter → aller-retour texte obligatoire |
| Taille | 16,3 GB | Nécessite 2 GPU (tensor-split) |

**Points d'attention spécifiques à la cible :**
1. Le prefill cible dense de 128K tokens sur 27B Q4 ≈ 100-260 s sur ce hardware
   (ordre de grandeur à confirmer par le baseline) → c'est le coût à réduire.
2. Les couches SSM ne se prêtent pas au block-sparse : le gain potentiel de PFlash
   (compression token-level) s'applique à TOUTES les couches (moins de tokens à
   traiter = moins de calcul partout, attention ET SSM), ce qui est plus favorable
   que le seul block-sparse attentionnel.
3. L'état récurrent SSM doit être réinitialisé entre prefill compressé et décodage
   (cf. `reset_recurrent_state` chez Luce) — à vérifier dans le comportement
   standard de llama.cpp (reset par défaut au nouveau prefill).

---

## 3. L'algorithme (papier ICLR 2026 + Luce)

### 3.1 Sources
- **Papier** : *Cross-Family Speculative Prefill: Training-Free Long-Context
  Compression with Small Draft Models* (Upasani et al., SambaNova, ICLR 2026 WS,
  arXiv 2603.02631). Algorithme : forward drafter avec N pas de lookahead →
  `AggregateMaxMean` → AvgPool1D → chunks → TopK(ρ) → fusion → **aller-retour
  texte** (décodage drafter / ré-encodage target) → **positions contiguës neuves**
  → forward target. Résultats : 90-100 % de la qualité baseline (parfois meilleure
  par dé-bruitage), TTFT jusqu'à ~18× (128K→16K : 46 s → 2,5 s sur hardware RDU
  custom), petits drafters (1B-1.7B) suffisants, transfert cross-family validé.
- **Luce PFlash** (lucebox-hub / lucebox `server/`) : implémentation C++/CUDA du
  même principe avec Qwen3-0.6B BF16 drafter + Qwen3.6-27B Q4_K_M target,
  kernels `mean_K → score → select → sparse_fwd` pour le forward **du drafter**
  (Block-Sparse Attention, BSA sm_80+), et compression token-level du prompt.
  Chiffres annoncés : ~10× (64K), ~10.4× (128K) sur RTX 3090 — **à ne pas
  comparer directement à nos mesures** (GPU 24 GB vs 2×12 GB, Q4_K_M vs IQ4_NL,
  warm/cold, definition TTFT, FA window, version llama.cpp…).

### 3.2 Algorithme de scoring (formule exacte, vérifiée dans le code Luce)

Pour chaque couche l dans la plage de scoring (les dernières couches, `PFLASH_DRAFTER_SCORE_LAYERS`) :

```
r_max[t, j] = max_l max_h  softmax_j( Q_tail^{(l)}_t · K^{(l)}_j / √D )
```
- `Q_tail` = les **N=8 derniers tokens** (fenêtre de lookahead) du prompt, par tête.
- K : idéalement **pré-RoPE** (`DFLASH_FP_NOPE_TAIL=1` chez Luce) pour éviter le
  déclin de distance de RoPE qui enterre les "aiguilles" en position précoce.
- Réduction finale : `score[j] = mean_t r_max[t, j]` → **AvgPool1D** (noyau 13) →
  moyenne par **chunk de 32 tokens** → **Top-K chunks** selon `keep_ratio` (ρ),
  avec :
  - forçage des premiers chunks (sink/head, 8) et derniers chunks (tail/query, 24) ;
  - ancres n-gram : occurrences des 4-grams de la query (96 derniers tokens) dans
    le prompt → voisinages forcés ;
  - fusion des chunks contigus en spans ; sortie = **sous-séquence ordonnée**.
- Le `keep_ratio` s'applique dans le domaine drafter ; la longueur cible résultante
  peut dévier légèrement (différences de tokenisation) : ρ = L̂_target / L_target.

### 3.3 Pipeline complet (validé chez Luce)

```
1. park target+draft (libère la VRAM)
2. chargement du drafter (backend ggml propre, BF16, ~1.2 GB + KV + scratch)
3. drafter forward sur tout le prompt (dense <32K, block-sparse ≥32K via BSA)
4. scoring → compression (chunks top-K, spans, aller-retour texte)
5. free drafter (libère weights + KV + scratch BSA)
6. unpark target → prefill cible DENSE du prompt compressé (KV q4_0, FA)
7. décodage spéculatif normal (draft model dédié au décodage)
```

**Point crucial** : la compression est **token-level** (les tokens éliminés
n'existent plus : aucune ligne KV créée, aucun masquage). Le target ne fait
jamais de block-sparse : il préfill le prompt réduit en dense. Le block-sparse
(BSA/FlashPrefill) n'accélère que le **forward du drafter** sur très long
contexte (sinon le drafter dense à 128K coûte ~10-30 s).

### 3.4 Attention ! deux usages de "PFlash" chez Luce
- **Mécanisme A** : FlashPrefill block-sparse (4 kernels) — attention du drafter.
- **Mécanisme B** : compression du prompt par scoring — le vrai accélérateur du
  prefill target.
Notre prototype cible B en premier (scoring + compression), et A (kernels
sparse) uniquement pour rendre le drafter rapide aux très longues longueurs.

---

## 4. Intégration dans llama.cpp : analyse (commit 6b4344e)

### 4.1 Ce qui existe déjà (réutilisable)
- **Double chargement modèle/ctx** avec placement devices indépendant :
  `--spec-draft-model`, `--spec-draft-device`, `--spec-draft-ngl`
  (`common/arg.cpp:4146-4152, 4118-4144`), `common_speculative_init_from_params`
  (`common/speculative.cpp:2364-2419`). Le draft est chargé comme "modèle
  principal" avec params transformés (`common_base_params_to_speculative:2316-2328`).
- **Batches** : `llama_batch`, `common_batch_add`, positions explicites
  (`include/llama.h:256-265` ; auto-pos si `pos==NULL` `src/llama-batch.cpp:90-118`).
- **KV** : `llama_memory_seq_rm/cp/keep` (anciennement llama_kv_cache_seq_*),
  checkpoints `common_prompt_checkpoint` pour rollback (`common.h:1136`).
- **Contextes croisés** : `ctx_other`/`mem_other` (partage de KV, MTP/EAGLE3),
  `llama_set_causal_attn(ctx, false)` (draft non-causal), `llama_set_embeddings_layer_inp`.
- **Hook d'exécution par nœud** : `ggml_backend_sched_set_eval_callback`
  (`ggml-backend.h:316,354`), câblé dans llama.cpp via `cparams.cb_eval`
  (`llama-cparams.h:62`, `llama-context.cpp:1354`). Le callback reçoit chaque
  tensor calculé du graphe avec `ask=false`. **C'est le mécanisme pour capturer
  les K/Q du drafter.**
- **Nommage des tensors du graphe** : `ggml_format_name(cur, "%s-%d", name, il)`
  (`llama-context.cpp:2505`) → tensors capturables : `Kcur_normed-{il}` (K
  **pré-RoPE**, après QK RMSNorm), `Qcur_normed-{il}`, `Kcur-{il}`/`Qcur-{il}`
  (post-RoPE), `Vcur-{il}`. Vérifié dans `src/models/qwen3.cpp:85-110`.
- **Le masque causal tolère les trous de positions** : calcul cellule par cellule
  (`src/llama-kv-cache.cpp:1537-1684`, condition `p0 > p1 → skip`). Des positions
  absentes = cellules absentes = attention naturellement "sparse".

### 4.2 Ce qui manque / ne se prête pas
- Le framework `common/speculative.cpp` est orienté **génération** (draft →
  verify → accept → rollback). Rien n'intercepte le **prefill** avant le
  `llama_decode` du prompt cible.
- Pas de kernel d'attention block-sparse côté target (et pour notre target
  head_dim=256, ceux de Luce ne dispatchent pas) — mais notre chemin B ne l'exige pas.
- Pas d'extraction des poids d'attention par couche pour scorer — contourné par le
  hook eval_callback (K/Q capturés).
- L'issue #24126 est en réalité une demande **Apple Silicon/Metal**, fermée
  "not planned" sans discussion technique — pas une feuille de route upstream.
  Le travail d'intégration CUDA reste à faire par nous.

### 4.3 Points d'intégration retenus pour le prototype
- Nouveau binaire expérimental `llama-pflash` (exemple isolé, chemin par défaut
  **PFlash OFF** : llama-cli/server non modifiés).
- Drafter chargé comme 2e modèle (mécanisme spec existant), forward via
  `llama_decode` standard + `cb_eval` pour capturer `Kcur_normed/Qcur_normed`
  des couches de scoring.
- Scoring + AvgPool + chunk + top-K en C++ (réduction max/mean des scores).
- Compression : aller-retour texte (décode drafter → concat spans avec délimiteur
  → re-encode target) + positions contiguës (méthode du papier).
- Prefill cible : `llama_decode` du batch compressé, décodage normal ensuite.

---

## 5. Décisions de design du prototype

1. **Drafter** : Qwen3-0.6B (Q8_0 GGUF téléchargé ; BF16 possible plus tard pour
   fidélité à Luce). Chargé indépendamment du target (2e modèle, tokenizer propre).
2. **Scoring** : tail-attention pré-RoPE (NoPE), max sur têtes et couches,
   mean sur lookahead, AvgPool 13, chunk 32. Paramètres : `--pflash-keep-ratio`,
   `--pflash-lookahead`, `--pflash-chunk`, `--pflash-score-layers`.
3. **Sparse attention du drafter** : dense dans un premier temps (scoring ≤32K),
   BSA/FlashPrefill porté ensuite pour ≥32K si le baseline le justifie.
4. **Qualité** : greedy + mêmes prompts/seed ; NIAH multi-position multi-ratio ;
   exact-match ; prompts de code ; documents longs ; conversations longues.
5. **Benchmarks** : baseline dense (llama-bench + outil dédié) vs chemin PFlash
   (TTFT réel, tok/s prefill, VRAM, cold/warm, 1 GPU / 2 GPU).

---

## 6. Références clés (fichiers du repo Luce)

- Pipeline HTTP + compression : `server/src/common/http_server.cpp:2570-2698`
- Backend target qwen35 (prefill dense, reset SSM) : `server/src/qwen35/qwen35_backend.cpp:771-840, 1014-1017, 1296`
- Forward + scoring drafter : `server/src/qwen3/qwen3_graph.cpp:223-863`, `qwen3_drafter.cpp:681-854`
- Kernels `mean_K/score/select/sparse_fwd` : `server/src/flashprefill_kernels.cu`
- BSA torchless : `server/src/bsa_launcher.cu` + `server/deps/bsa_stubs/`
- README PFlash : `optimizations/pflash/README.md`

## 7. Résumé des hypothèses à valider expérimentalement (pas des acquis)

1. Le scoring par tail-attention du drafter Qwen3-0.6B retrouve le needle NIAH
   sur Qwen3.8-27B aux positions/contextes cibles. → à mesurer (étape 6).
2. La compression 5 % conserve une qualité acceptable du target. → à mesurer
   (étape 9). "Lossless" n'est PAS supposé.
3. Le gain TTFT net (prefill compressé + coût du drafter) est significatif sur
   2× RTX 3060. → à mesurer (étape 10).
4. Les chiffres Luce (10× à 128K sur 3090) ne se reproduiront pas tels quels.

## 8. Compatibilité BSA / sm_86 — CONFIRMÉE par compilation (2026-08-15)

- Kernel `flash_fwd_block_hdim128_bf16_sm80.cu` (BSA, FA-2 dérivé) compilé avec
  nvcc 12.0 : `-arch=sm_80` (OK) et `-arch=sm_86` (OK, 0 erreur) → les RTX 3060
  (Ampere) peuvent exécuter le kernel de forward block-sparse du drafter.
- Stubs ATen/c10 de Luce (`lucebox/server/deps/bsa_stubs`) suffisent à compiler
  sans libtorch. `--expt-relaxed-constexpr` requis.
- Script reproductible : `scripts/build_bsa_sm86.sh`.
