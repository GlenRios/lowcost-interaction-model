"""Summarise the generated data and write a CSV sample for manual audit.

Reads data/generated/know_qa.jsonl and skill_qa.jsonl (output of generate_data.py).
Prints: items per group, accepted, rejection reasons, accepted items per cumulative
knowledge level, duplicate accepted questions. Writes a random sample of ACCEPTED
items to data/generated/audit_sample.csv (open it in Excel/Sheets and fill
"correcto" with 1, 0 or ?).

Usage (from experiments/, venv active):
    python scripts/audit_sample.py
    python scripts/audit_sample.py --n-know 50 --n-skill 50 --seed 0
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

import teacher_pilot as tp


def load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return recs


def reasons(it):
    r = [k for k in ("lit_ok", "num_ok", "q_ok", "extra_ok") if it.get(k) is False]
    if it.get("veredicto") != "correcta":
        r.append(f"judge={it.get('veredicto')}")
    return r


def context(text, evidence):
    """Evidence sentence plus the previous and next sentence of the chunk."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]
    frag = next((f for f in re.split(r"\.\.\.|…", evidence) if len(f.split()) >= 3), "")
    key = tp.norm(frag)[:60]
    if key:
        for i, s in enumerate(sents):
            if key in tp.norm(s):
                return " ".join(sents[max(0, i - 1): i + 2])
    return "(not located)"


def summarise(name, recs):
    items = [it for r in recs for it in r["items"]]
    acc = [it for it in items if it.get("accepted")]
    print(f"\n=== {name} ===")
    print(f"chunks: {len(recs)}   items: {len(items)}   accepted: {len(acc)} "
          f"({100 * len(acc) / max(1, len(items)):.1f}%)")
    print(f"chunks with no parsed items: {sum(1 for r in recs if not r['items'])}   "
          f"finish=length: {sum(1 for r in recs if r.get('finish') == 'length')}")
    c = Counter(x for it in items if not it.get("accepted") for x in reasons(it))
    print("rejection reasons (an item can have several):", dict(c.most_common()))
    qs = Counter(tp.norm(it["pregunta"]) for it in acc)
    print(f"duplicate accepted questions: {sum(v - 1 for v in qs.values() if v > 1)}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/generated")
    ap.add_argument("--chunks", default="data/splits_v2/chunks.parquet")
    ap.add_argument("--n-know", type=int, default=50)
    ap.add_argument("--n-skill", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/generated/audit_sample.csv")
    args = ap.parse_args()

    d = Path(args.dir)
    know, skill = load(d / "know_qa.jsonl"), load(d / "skill_qa.jsonl")
    summarise("know", know)
    summarise("skill", skill)

    print("\nKnowledge: accepted items per cumulative level (article-level nesting)")
    for lvl in sorted({r["know_level"] for r in know if r["know_level"] > 0}):
        sub = [r for r in know if 1 <= r["know_level"] <= lvl]
        n = sum(1 for r in sub for it in r["items"] if it.get("accepted"))
        print(f"  up to level {lvl}: {len({r['article_id'] for r in sub})} articles, "
              f"{len(sub)} chunks, {n} accepted items")

    rng = random.Random(args.seed)
    pool = []
    for grp, recs, n in (("know", know, args.n_know), ("skill", skill, args.n_skill)):
        cand = [(r, i) for r in recs for i, it in enumerate(r["items"])
                if it.get("accepted")]
        pool += [(grp, r, i) for r, i in rng.sample(cand, min(n, len(cand)))]
    chunks = pd.read_parquet(args.chunks, columns=["chunk_id", "text"]).set_index("chunk_id")

    rows = []
    for grp, r, i in pool:
        it = r["items"][i]
        rows.append({
            "id": f"{r['chunk_id']}#{i}", "grupo": grp, "titulo": r["title"],
            "pregunta": it["pregunta"], "respuesta": it["respuesta"],
            "evidencia": it.get("evidencia", ""),
            "contexto": context(chunks.loc[r["chunk_id"], "text"], it.get("evidencia", "")),
            "correcto": "", "nota": ""})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} items to {args.out}")


if __name__ == "__main__":
    main()
