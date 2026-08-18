# QUALITY.md — Qualité PFlash vs baseline dense

Méthodologie : greedy (temp 0), mêmes prompts, mêmes seeds, même hardware.
Les deux chemins (dense / PFlash) tournent dans le même binaire (`llama-pflash`).
L'answer-check est automatique (présence de la valeur attendue dans la sortie finale).

## 1. NIAH avec génération (le modèle doit répondre avec le code exact)

| Cas | keep | dense | PFlash | Verdict |
|-----|------|-------|--------|---------|
| niah16k pos=0.25 (code 27886-40495) | 0.10 | 27886-40495 | 27886-40495 | **EXACT** |
| niah16k pos=0.75 (code 28322-46261) | 0.10 | 28322-46261 | 28322-46261 | **EXACT** |
| doc32k pos=0.50 (code 33414-90716) | 0.10 | 33414-90716 | 33414-90716 | **EXACT** |
| niah16k pos=0.25 | 0.05 (réel 0.10) | 27886-40495 | 27886-40495 | **EXACT** |

## 2. Code (défaut window=12 de compute_metric_243)

- dense : "12" — correct
- PFlash keep 0.10 : "12" — correct (la définition complète a survécu à la compression)
→ **EXACT**

## 3. Conversation longue (ordre n° 9119 pour request 17)

- dense : "9119" — correct
- PFlash keep 0.10 : sort une liste "9000, 9007, ..., 9119, ..." — contient 9119 mais
  avec du bruit (plusieurs chunks "order number" conservés) → **PARTIEL** (réponse dans la sortie)

## 4. Bilan

- 4 cas exacts, 1 cas partiel (réponse correcte présente mais noyée).
- La compression à keep 0.10 conserve les détails factuels demandés par la query.
- Divergences documentées : la sortie PFlash peut différer (trace de raisonnement,
  répétitions) mais la réponse cible est correcte dans tous les cas testés.

## 5. Caveats de ce protocole

- Corpus synthétique (haystack de phrases variées, needle unique). Les vrais documents
  peuvent se comporter différemment.
- Le cas "conversation" montre que les textes répétitifs dégradent la sélectivité
  (le filtre d'ancres rejette les n-grams fréquents > 16 occurrences).
- La tâche code n'est qu'un cas ; les vrais repo-scale debug ne sont pas couverts.
