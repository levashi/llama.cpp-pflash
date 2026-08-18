# IMPLEMENTATION.md — Prototype PFlash dans llama.cpp (fork `/tmp/llama.cpp-pflash`)

Date : 2026-08-15. Statut : prototype expérimental (Niveau 1 validé, niveaux 2-5 en cours).

---

## 1. Emplacement du code

| Fichier | Rôle |
|---|---|
| `examples/pflash/llama-pflash.cpp` | Outil CLI : modes `score`, `niah`, `compress`, `generate`, `dense` |
| `examples/pflash/pflash_scorer.h/.cpp` | Moteur de scoring (capture eval-callback, math CPU, sélection, ancres) |
| `examples/pflash/CMakeLists.txt` | Build cible `llama-pflash` |
| `tests/test-pflash.cpp` | Tests unitaires (sélection, keep ratio, mapping, ancres, dimensions) |

Le fork reste compilable depuis zéro : `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build -j --target llama-pflash`.
PFlash est **OFF par défaut** : aucun chemin normal n'est modifié (llama-cli/server inchangés).

## 2. Pipeline implémenté

```
prompt (texte)
   │
   ├─ tokenizer drafter (Qwen3-0.6B, add_bos) → draft_ids [S]
   │
   ├─ llama_decode(drafter) avec ggml_backend_sched_eval_callback
   │    capture : Kcur_normed-{l} / Qcur_normed-{l}  (pré-RoPE, D=128, 3D [D,H,S])
   │    couches scorées : les n_score_layers dernières (défaut 5)
   │
   ├─ score CPU (tail-attention) :
   │    r[t,j] = max_l max_h softmax_j( Q_tail[t,h] · K[l,h,j] / √D )   (causal, j ≤ qpos)
   │    score[j] = mean_t r[t,j]  →  avgpool(13)  →  chunk(32) → chunk_scores
   │
   ├─ sélection : top-K chunks (keep_ratio) + forçage tête(8)/queue(24)
   │    + ancres n-gram (4-grams de la query → voisinages forcés, plafond 2·n_keep)
   │    → chunks sélectionnés → sous-séquence ordonnée de tokens drafter
   │
   ├─ compression (aller-retour texte) : décodage des spans gardés (vocab drafter)
   │    + délimiteur "\n\n" entre spans non contigus → ré-encodage vocab target
   │    → positions contiguës neuves
   │
   ├─ [generate] libération du drafter (VRAM) → chargement target complet (2 GPU)
   │    → prefill dense du prompt compressé → décodage greedy
   │
   └─ [dense] reference : prefill dense du prompt original (sans drafter)
```

## 3. Points techniques clés

### 3.1 Capture des K/Q via eval callback
- `llama_context_params.cb_eval` + `cb_eval_user_data` (public, `include/llama.h`).
- Sémantique du scheduler (`ggml-backend.cpp:1730-1762`) : avec callback, exécution
  **synchrone nœud par nœud** ; `ask=true` → on déclare "need" seulement pour les
  tensors voulus (le reste est regroupé) ; `ask=false` → **retourner `true` obligatoire**
  (sinon le graphe s'arrête).
- Noms des tensors : `ggml_format_name(cur, "%s-%d", name, il)` (`llama-context.cpp:2505`)
  → `Kcur_normed-23`, `Qcur_normed-23` (pré-RoPE, après QK-RMSNorm) ; `Kcur-23`/`Qcur-23` post-RoPE.
- Layout des tensors : 3D `[head_dim, n_heads, n_tokens]` sur les chemins FA (CPU comme CUDA),
  parfois 2D `[heads*head_dim, n_tokens]` → les deux sont gérés (assertions + scatter strided).
- Piège ubatch : dans un ubatch, **chaque couche produit le K complet de l'ubatch** (pas des
  tranches) → l'offset avance une fois par ubatch (au K de la dernière couche scorée).
- Le warmup du contexte déclenche aussi le callback → verrou `capture_enabled`.
- Bug historique corrigé : passer `&cap_` (pas `&scorer`) comme `user_data` (type-punning).

### 3.2 Math du scoring (fidèle au papier + Luce)
- Q_tail = derniers `n_lookahead`=8 tokens, K = toutes les positions, **pré-RoPE** (`use_nope`)
  pour éviter le déclin de distance (constat Luce : NoPE requis pour NIAH longue distance).
- softmax causal par (couche, tête, lookahead) ; max sur têtes puis couches ; mean sur lookahead.
- Attention : initialiser `logits` à **0** et non `-inf` (`-inf + fini = -inf` → NaN en cascade).
- AvgPool noyau 13 (bords clampés), chunks de 32 tokens drafter, score de chunk = moyenne.

### 3.3 Sélection
- `n_keep = max(1, floor(n_chunks · keep_ratio))` ; forçage tête (8) + queue (24) ;
  si forcés > budget → mise à l'échelle proportionnelle **avec réserve d'au moins la moitié
  du budget pour le top-K** (déviation documentée par rapport à Luce, qui laisse 0 slot
  top-K aux petits budgets — les needles du milieu du prompt étaient perdus sinon).
- Ancres n-gram : 4-grams des derniers `query_len`=48 tokens, occurrences dans le corps du
  prompt → forçage des chunks ± rayon (auto 2/4/8 selon n_chunks), plafond `2·n_keep`.
- Sortie : sous-séquence ordonnée (pas de réordonnancement), spans fusionnés.

### 3.4 Compression (aller-retour texte)
- Décodage des tokens gardés avec le vocab **drafter** (`llama_token_to_piece`),
  délimiteur `"\n\n"` entre spans non contigus, ré-encodage avec le vocab **target**
  (`llama_tokenize` add_bos) → positions contiguës (méthode du papier : pas d'alignement
  de positions entre tokenizers hétérogènes).

### 3.5 Mémoire (park/unpark style Luce)
- Mode `generate` : drafter seul (scoring+compression) → **libération** (`llama_free` +
  `llama_model_free`) → target complet (2 GPU). Le co-chargement drafter+target à 64K+
  OOM (target ~8,2 GB/GPU + drafter KV q8_0 3,8 GB à 64K).
- KV drafter quantifié (`--pflash-kv-type q8_0` défaut ; q4_0 pour 128K : ~3,6 GB).
- Buffers de capture K/Q : RAM hôte (5 couches × [1024, S] f32 = 2,5 GB à 128K).

## 4. Flags

```
-m <target.gguf>  --pflash-drafter <drafter.gguf>  --pflash-mode score|niah|compress|generate|dense
--pflash-keep-ratio R   --pflash-multi-ratio "r1,r2,..." (niah)
--pflash-chunk C  --pflash-lookahead L  --pflash-score-layers N  --pflash-pool K
--pflash-head-chunks / --pflash-tail-chunks / --pflash-nope 0|1
--pflash-needle-file <path> (niah)   --pflash-ubatch N   --pflash-kv-type q8_0|q4_0|f16
-ngl N  --pflash-drafter-ngl N  --tensor-split a,b  -c ctx  -n n_gen  -t threads
```

## 5. Tests unitaires (`tests/test-pflash.cpp`, `llama_build_and_test`)
- sélection top-K + budget forcés/top-K ; monotonicité en keep ratio ; keep=1.0 → tout ;
- mapping token→bloc (bornes, dernier bloc partiel) ; ancres (4-gram répété → chunk forcé) ;
- dimensions GQA (kh = h·Hk/H en bornes).

## 6. Statut d'implémentation vs étapes mission
- Étape 5 (prototype minimal) : ✅ (score + sélection + stats ; sans sparse attention).
- Étape 6 (validation NIAH) : ✅ échelle 2K CPU (tous ratios) ; matrice 16K-128K en cours (GPU).
- Étape 7 (BSA) : compatibilité sm_86 **confirmée par compilation** (`scripts/build_bsa_sm86.sh`) ;
  intégration dans le forward du drafter : à faire (dense FA OK jusqu'à ~32K, BSA au-delà).
- Étape 8 (chemin PFLASH) : ✅ binaire séparé, chemin normal intact.
- Étapes 9-10 (qualité, benchmarks) : en cours (GPU).

## 7. Intégration serveur (llama-server) — VALIDÉE

Le boost PFlash est maintenant intégré à llama-server (binaire du routeur),
OFF par défaut (`--pflash-mode off`).

### Modifs (dans ~/.llama.cpp/llama.cpp)
- `common/pflash.{h,cpp}` : scorer + `common_pflash_compress()` (drafter lazy,
  compression aller-retour texte avec tokens spéciaux rendus, drafter en
  single-GPU GPU 0 pour ne pas toucher au VRAM du target).
- `common/common.h` + `common/arg.cpp` : `--pflash-mode off|auto|always`,
  `--pflash-drafter <gguf>`, `--pflash-keep-ratio <float>`,
  `--pflash-threshold <n>` (auto).
- `tools/server/server-context.cpp` : hook dans la phase PROMPT (avant le
  premier decode) : si mode != off et prompt ≥ threshold et pas de media :
  compresser `slot.task->tokens`, remplacer le flux, continuer normalement.
  Le drafter est libéré après chaque compression (park/unpark, VRAM).
- `server-common.h` : `server_tokens::set_text_tokens()`.
- `server-task.h`/server-context.cpp : `slot.task` passé en non-const (le slot
  possède le task ; écriture ponctuelle au moment du prefill).

### Résultats serveur (Qwen3.8-27B, drafter Qwen3.5-0.8B, keep 0.10)
- /completion (9864 tokens) : 9864 -> 1883 tokens, draft 1284 ms, préfill
  2.76 s au lieu de ~13.6 s — réponse correcte (needle retrouvé).
- /v1/chat/completions : 9916 -> 1419 tokens, réponse correcte.
- Prérequis : `GGML_CUDA_DISABLE_GRAPHS=1` (déjà posé par llama-router.service).

### models.ini
Sections [Qwen3.6-think], [Qwen3.6-parallel], [Qwen3.6-27B-*], [Qwen3.8-27B] :
pflash-mode = auto, pflash-threshold = 32000, pflash-keep-ratio = 0.10,
pflash-drafter = ~/.llama.cpp/models/drafter/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
(copié depuis unsloth/Qwen3.5-0.8B-GGUF, 1.19 GB).
Note : redémarrer llama-router.service pour prendre le nouveau binaire.
