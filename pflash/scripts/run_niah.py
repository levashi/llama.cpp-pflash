#!/usr/bin/env python3
"""NIAH validation matrix driver (ctx x position x keep ratio).
One drafter decode per (ctx, position); all keep ratios reuse the scores."""
import csv
import os
import re
import subprocess
import sys

BIN = os.environ.get("BIN", "/tmp/llama.cpp-pflash/build/bin/llama-pflash")
TARGET = os.environ.get("TARGET", os.path.expanduser("~/.llama.cpp/models/Qwen3.8/Qwen3.8-27B-IQ4_NL.gguf"))
DRAFTER = os.environ.get("DRAFTER", "/tmp/pflash-results/models/drafter/Qwen3-0.6B-Q8_0.gguf")
GEN = "/tmp/pflash-results/scripts/niah_gen.py"
OUT = "/tmp/pflash-results/niah"
CSV = os.path.join(OUT, "niah_results.csv")
RATIOS = "0.50,0.25,0.10,0.05,0.02"
CTXS = [16384, 32768, 65536, 131072]
POSITIONS = [0.05, 0.25, 0.50, 0.75]

os.makedirs(OUT, exist_ok=True)
with open(CSV, "w") as f:
    f.write("ctx,needle_pos,needle_id,keep,blocks_total,blocks_sel,keep_actual,needle,kept_tokens,draft_ms,score_ms\n")

for ctx in CTXS:
    for pos in POSITIONS:
        seed = (ctx // 1024) * 10 + int(pos * 100)
        nid = seed % 5
        case = os.path.join(OUT, f"case_{ctx}_{pos}.txt")
        subprocess.run([sys.executable, GEN, "--tokens", str(ctx), "--needle-pos", str(pos),
                        "--needle-id", str(nid), "--seed", str(seed), "--out", case],
                       capture_output=True)
        log = os.path.join(OUT, f"run_{ctx}_{pos}.log")
        print(f"=== ctx={ctx} pos={pos} ===", flush=True)
        r = subprocess.run([BIN, "-m", TARGET, "--pflash-drafter", DRAFTER, "--pflash-mode", "niah",
                            "-f", case, "--pflash-needle-file", case + ".needle",
                            "--pflash-multi-ratio", RATIOS,
                            "-ngl", "99", "--pflash-drafter-ngl", "99", "-t", "6",
                            "--pflash-ubatch", "8192"],
                           capture_output=True, text=True, timeout=2400)
        text = r.stdout + r.stderr
        with open(log, "w") as f:
            f.write(text)
        draft = re.search(r"draft time\s+: ([\d.]+)", text)
        score = re.search(r"score time\s+: ([\d.]+)", text)
        blocks = re.search(r"blocks total\s+: (\d+)", text)
        draft_ms = draft.group(1) if draft else ""
        score_ms = score.group(1) if score else ""
        blocks_t = blocks.group(1) if blocks else ""
        rows = re.findall(r"^([\d.]+)\s+(\d+)\s+([\d.]+)\s+(YES|no)\s+(\d+)\s*$", text, re.M)
        with open(CSV, "a") as f:
            for keep, bsel, kact, needle, kept in rows:
                f.write(f"{ctx},{pos},{nid},{keep},{blocks_t},{bsel},{kact},{needle},{kept},{draft_ms},{score_ms}\n")
        print(f"  {len(rows)} rows", flush=True)

print("=== done ===")
