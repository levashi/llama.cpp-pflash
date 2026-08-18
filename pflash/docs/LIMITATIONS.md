# LIMITATIONS.md — limites honnêtes du prototype

## 1. Contexte natif du drafter (~40K) — découverte expérimentale clé
Le Qwen3-0.6B (GGUF officiel, context_length=40960) score mal les positions au-delà
de ~40K : à 128K, un needle à 75% (≈96K) est classé au milieu des scores → perdu à
keep ≤ 0.10. Les positions ≤ 40K sont bien scorées. **YaRN n'a rien changé** (le
scoring utilise K/Q pré-RoPE ; la dégradation vient des hidden states, pas du score
lui-même). Solution du papier : drafter à long contexte (Qwen3-4B 262K) — non testé ici.

## 2. Keep ratio très bas → perte d'information
- keep 0.02 : 6/16 NIAH réussis (budget 15-150 chunks, la sélection top-K + ancres
  ne couvre pas le needle). keep ≥ 0.10 : 47/48 (98%).
- Le "gain" maximal (keep 0.02) se paie en fiabilité de récupération.

## 3. Anchres n-gram : compromis sélectivité/protection
- Filtre de fréquence (occurrences ≤ 16) : évite le sur-forçage (keep_actual ≈ keep),
  mais rejette les clés répétitives (conversations, code généré) → needles perdus.
- Les ancres gonflent quand même keep_actual (0.10 demandé → 0.18 réel à 64K/128K).

## 4. Coût du drafter dense (attention O(S²))
- draft_time : 1.5s (16K) → 11s (64K) → 35s (128K). Sans BSA intégrée, c'est le
  facteur dominant à 64K+ et il plafonne le speedup (2.25× à 128K).
- Le kernel BSA est **mesuré 7-32× plus rapide** que le dense sur sm_86
  (harness standalone, cf. BENCHMARK.md §4) mais n'est pas encore intégré au forward
  du drafter dans llama.cpp (travail futur : op ggml custom ou forward dédié type Luce).

## 5. Compression par aller-retour texte
- Le prompt compressé est un MONTAGE de spans (décodage drafter → texte → ré-encodage
  target) : les coupures aux frontières de chunks peuvent tronquer des phrases.
- Le délimiteur "\n\n" entre spans est un choix ad hoc.
- Position ids contigus (méthode du papier) — pas de préservation des positions.

## 6. Mesure
- Benchmarks "warm" : chaque mesure relance un process frais (cold load exclu du
  préfill). Le TTFT réel utilisateur inclut le chargement modèle (16.3 GB, ~1-2 min)
  dans les DEUX chemins.
- Le préfill dense à 128K (255s llama-bench / 129s via l'outil) dépend du KV q4_0
  et de la fenêtre FA ; à comparer uniquement avec la même config.

## 7. Prototype, pas production
- Outil séparé `llama-pflash` ; PAS intégré à llama-cli/server (PFlash off par défaut).
- Le scorer CPU (softmax par couche/tête/lookahead) coûte 0.16s (16K) → 1.9s (128K) ;
  un kernel GPU de scoring le réduirait.
- Pas de park/unpark complet type Luce (le drafter est libéré après scoring en
  generate ; pas de free drafter côté serveur).
- Tests qualité limités : corpus synthétique, 1 cas code, 1 conversation.

## 8. Hardware
- 2× RTX 3060 12GB : le target + KV q4_0 tient jusqu'à 128K (10123 MiB/GPU au load).
  Au-delà de 128K de préfill dense, KV-in-RAM (--cache-ram) serait nécessaire.
- Le drafter à 128K avec KV q8_0 = ~7.7GB → nécessite le mode séquentiel
  (scoring drafter seul, puis target) — déjà implémenté en generate.

## 9. Mises à jour après intégration serveur (2026-08-15)

- **Drafter Qwen3.5-0.8B (262K natif, qwen35) validé** : récupère le cas
  128K/pos tardive à keep 0.10 (le 0.6B/40K échouait). Le contexte du drafter
  compte réellement au-delà de ~40K. Q8_K_XL 1.19 GB, draft 128K = 17.7 s.
- **Le drafter doit être single-GPU** (GPU 0) quand le target occupe les 2
  cartes : son contexte de graph réserve ~8 GB sinon (OOM). ubatch 1024 pour
  garder les compute buffers petits.
- **GGML_CUDA_DISABLE_GRAPHS=1 requis** pour la création du ctx drafter en
  VRAM contrainte (le routeur le pose déjà).
- **Serveur** : la compression se fait sur le prompt formaté (template) ;
  keep_actual reste supérieur au demandé (0.10 -> 0.14-0.19) à cause des
  ancres + forçage. Le cache-reuse de préfixe est court-circuité pour les
  prompts compressés (chaque requête longue re-score).
- **Par défaut OFF** : sans les flags, llama-server est strictement identique
  à avant (aucun chemin modifié à chaud).
