"""Split the selected WWII articles into chunks that fit the teacher's context.

Reads data/splits_v2/articles_assigned.parquet (output of make_splits.py), keeps
the groups know / skill / eval_unans (not reserve) and cuts every article into
chunks of at most --max-tokens tokens (Qwen tokenizer):

  1. cut at paragraph boundaries (lines of the Wikipedia text), never in the
     middle of a paragraph;
  2. a single paragraph longer than the limit is cut at sentence boundaries;
  3. a very short last chunk is merged into the previous one when the result
     stays under --max-tokens + --merge-slack.

No overlap between chunks, so no fact is duplicated. The chunk keeps the
article's group and know_level, so the split by article is preserved.

Usage (from experiments/, venv active):
    python scripts/chunk_articles.py
"""
import argparse
import re
from pathlib import Path

import pandas as pd

SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_paragraph(par, count, max_tokens):
    """Split one over-long paragraph into pieces <= max_tokens, by sentences."""
    pieces, cur = [], []
    for sent in SENT_RE.split(par):
        if cur and count(" ".join(cur + [sent])) > max_tokens:
            pieces.append(" ".join(cur))
            cur = []
        cur.append(sent)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_text(text, count, max_tokens, min_tokens, merge_slack):
    pars = [p.strip() for p in text.split("\n") if p.strip()]
    units = []
    for p in pars:
        if count(p) > max_tokens:
            units.extend(split_paragraph(p, count, max_tokens))
        else:
            units.append(p)
    chunks, cur = [], []
    for u in units:
        if cur and count("\n".join(cur + [u])) > max_tokens:
            chunks.append("\n".join(cur))
            cur = []
        cur.append(u)
    if cur:
        chunks.append("\n".join(cur))
    if len(chunks) > 1 and count(chunks[-1]) < min_tokens:
        merged = chunks[-2] + "\n" + chunks[-1]
        if count(merged) <= max_tokens + merge_slack:
            chunks = chunks[:-2] + [merged]
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/splits_v2/articles_assigned.parquet")
    ap.add_argument("--out", default="data/splits_v2/chunks.parquet")
    ap.add_argument("--tokenizer", default="models/base/Qwen3-1.7B")
    ap.add_argument("--max-tokens", type=int, default=1800)
    ap.add_argument("--min-tokens", type=int, default=300)
    ap.add_argument("--merge-slack", type=int, default=400)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(s):
        return len(tok(s, add_special_tokens=False)["input_ids"])

    df = pd.read_parquet(
        args.parquet, columns=["id", "title", "group", "know_level", "text"]
    )
    df = df[df["group"].isin(["know", "skill", "eval_unans"])]

    rows = []
    for r in df.itertuples(index=False):
        chunks = chunk_text(r.text, count, args.max_tokens, args.min_tokens,
                            args.merge_slack)
        for k, c in enumerate(chunks):
            rows.append({
                "chunk_id": f"{r.id}_{k}", "article_id": r.id, "title": r.title,
                "group": r.group, "know_level": r.know_level,
                "chunk_idx": k, "n_chunks": len(chunks),
                "n_tokens": count(c), "text": c,
            })
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    print(f"articles: {len(df)}   chunks: {len(out)}")
    print(out.groupby("group")["n_tokens"].agg(["count", "median", "sum", "max"]))
    print(f"articles cut into more than one chunk: "
          f"{int((out.groupby('article_id')['n_chunks'].first() > 1).sum())}")
    over = int((out["n_tokens"] > args.max_tokens).sum())
    print(f"chunks above {args.max_tokens} tokens: {over}")
    print(f"chunks under {args.min_tokens} tokens: "
          f"{int((out['n_tokens'] < args.min_tokens).sum())}")
    know = out[out["group"] == "know"]
    for lvl in sorted(l for l in know["know_level"].unique() if l > 0):
        sub = know[know["know_level"].between(1, lvl)]
        print(f"knowledge up to level {lvl}: {sub['article_id'].nunique()} "
              f"articles, {len(sub)} chunks, {int(sub['n_tokens'].sum())} tokens")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
