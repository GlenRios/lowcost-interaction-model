"""Generate verified QA data from the chunks with the teacher (llama-server).

One group per run. Uses the same prompts and checks as teacher_pilot.py, plus two
extra rejections: answers containing "..." and double questions.
Resumable: every chunk is appended to the output as soon as it is done, and chunks
already in the output file are skipped when you run it again.

Usage (from experiments/, llama-server running on port 8080):
    python scripts/generate_data.py --group know --limit 10      # small test
    python scripts/generate_data.py --group know                 # all know chunks
    python scripts/generate_data.py --group skill --max-chunks 400
Output: data/generated/<group>_qa.jsonl  (one line per chunk, all items with flags;
        filter on item["accepted"] later)
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd

import teacher_pilot as tp

DOUBLE_Q_RE = re.compile(
    r"\by (?:quién|quiénes|cuándo|dónde|cuánto|cuántos|cuántas|cuál|cuáles|qué|"
    r"cómo|por qué)\b", re.IGNORECASE)


def extra_ok(it):
    ans = str(it.get("respuesta", ""))
    q = str(it.get("pregunta", ""))
    return ("..." not in ans and "…" not in ans and not DOUBLE_Q_RE.search(q))


def process(url, kind, row, args):
    tpl = tp.KNOW_PROMPT if kind == "know" else tp.SKILL_PROMPT
    user = tpl.format(title=row.title, text=row.text, n=args.qa_per_chunk)
    raw, fin, usage, timings, dt = tp.ask(url, user, args.max_tokens, args.temperature)
    items = tp.parse_items(raw)
    rec = {"chunk_id": row.chunk_id, "article_id": row.article_id,
           "title": row.title, "group": row.group, "know_level": int(row.know_level),
           "finish": fin, "items": items or []}
    if not items:
        rec["raw"] = raw
        return rec, dt, 0.0
    text_n = tp.norm(row.text)
    for it in items:
        it["unans"] = False
        it["lit_ok"] = tp.evidence_ok(it.get("evidencia", ""), text_n)
        it["num_ok"] = tp.numbers_ok(it)
        it["q_ok"] = not (kind == "know"
                          and tp.BAD_Q_RE.search(str(it.get("pregunta", ""))))
        it["extra_ok"] = extra_ok(it)
    verdicts, jdt = tp.judge(url, row.text, items)
    for n, it in enumerate(items, start=1):
        v, motivo = verdicts.get(n, (None, ""))
        it["veredicto"], it["motivo"] = v, motivo
        it["accepted"] = bool(it["lit_ok"] and it["num_ok"] and it["q_ok"]
                              and it["extra_ok"] and v == "correcta")
    return rec, dt, jdt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["know", "skill", "eval_unans"])
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--chunks", default="data/splits_v2/chunks.parquet")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = all chunks of the group")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new chunks (test)")
    ap.add_argument("--qa-per-chunk", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out or f"data/generated/{args.group}_qa.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    kind = "know" if args.group == "know" else "skill"

    df = pd.read_parquet(args.chunks)
    df = df[df["group"] == args.group].sort_values("chunk_id")
    rows = list(df.itertuples(index=False))
    random.Random(args.seed).shuffle(rows)
    if args.max_chunks:
        rows = rows[: args.max_chunks]

    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["chunk_id"] for l in f if l.strip()}
    todo = [r for r in rows if r.chunk_id not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"group={args.group}: {len(rows)} chunks selected, {len(done)} already done, "
          f"{len(todo)} to do now -> {out}", flush=True)

    t0, acc, gen, errors = time.time(), 0, 0, 0
    for i, row in enumerate(todo, start=1):
        try:
            rec, dt, jdt = process(args.url, kind, row, args)
            errors = 0
        except Exception as e:  # server down, timeout...
            errors += 1
            print(f"  ERROR on {row.chunk_id}: {e}", flush=True)
            if errors >= 5:
                raise SystemExit("5 errors in a row: is llama-server running?")
            continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        a = sum(1 for it in rec["items"] if it.get("accepted"))
        acc += a
        gen += len(rec["items"])
        el = time.time() - t0
        eta = el / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {row.title[:30]:<30} accepted {a}/{len(rec['items'])} "
              f"| total {acc}/{gen} | {dt + jdt:4.0f} s | elapsed {el/3600:.2f} h, "
              f"ETA {eta/3600:.2f} h", flush=True)
    print(f"\nDone. Accepted {acc} of {gen} generated in this run.")


if __name__ == "__main__":
    main()
