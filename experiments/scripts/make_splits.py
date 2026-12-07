"""Select WWII articles and assign them to disjoint groups (article level).

Reads data/ww2_articles/candidates.parquet (output of ww2_candidates.py), applies
the scope filters, and assigns each selected article to exactly one group:

  know        articles whose facts go into the knowledge LoRA (nested levels
              know_level 1 < 2 < 3: level 1 is a subset of level 2, etc.)
  skill       articles used as contexts to build the skills LoRA data
  eval_unans  articles never seen in any training set; their facts are used for
              unanswerable evaluation questions
  reserve     everything else that passed the filters (kept for later rounds)

Splitting by article (not by question) guarantees that no fact appears in two
groups. Fixed seed => reproducible.

Usage (from experiments/, venv active):
    python scripts/make_splits.py
"""
import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

# Titles that are almost never good sources of historical facts.
EXCLUDE_PAREN_RE = re.compile(
    r"\([^)]*\b(?:videojuego|película|serie|manga|anime|novela|álbum|canción|"
    r"cómic|documental|telefilme|ópera|obra de teatro|juego)\b[^)]*\)",
    re.IGNORECASE,
)
EXCLUDE_TITLE_RE = re.compile(r"^(?:Anexo:|Lista de )|call of duty", re.IGNORECASE)
# First sentence says the article is a film, novel, game, etc. (the title alone
# does not always show it, e.g. "El portero de noche"). Bare "serie" is not used
# because "una serie de bombardeos" is military prose.
EXCLUDE_LEAD_RE = re.compile(
    r"\b(?:es|fue|era) (?:una|un) (?:\w+ ){0,3}?"
    r"(?:película|cortometraje|largometraje|miniserie|serie de televisión|"
    r"serie animada|novela|videojuego|álbum|documental|cómic|historieta|"
    r"canción|telefilme|dibujo animado)\b",
    re.IGNORECASE,
)


def excluded_title(title):
    return bool(EXCLUDE_PAREN_RE.search(title) or EXCLUDE_TITLE_RE.search(title))


def excluded_lead(text):
    return bool(EXCLUDE_LEAD_RE.search(text[:400]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/ww2_articles/candidates.parquet")
    ap.add_argument("--out-dir", default="data/splits_v2")
    ap.add_argument("--min-hits", type=int, default=10)
    ap.add_argument("--min-density", type=float, default=1.0)
    ap.add_argument("--min-chars", type=int, default=2500)
    ap.add_argument("--max-chars", type=int, default=60000,
                    help="drop giant hub articles that would dominate a group")
    ap.add_argument("--know-levels", default="3,10,40,160",
                    help="nested sizes (articles) for the knowledge pool")
    ap.add_argument("--skill", type=int, default=400)
    ap.add_argument("--eval-unans", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    levels = [int(x) for x in args.know_levels.split(",")]
    if levels != sorted(levels) or len(set(levels)) != len(levels):
        raise SystemExit("--know-levels must be strictly increasing")

    df = pd.read_parquet(args.candidates)
    df["density"] = df["strong_hits"] / (df["n_chars"].clip(lower=1) / 1000.0)

    steps = [("candidates in file", len(df))]
    df = df[(df["strong_hits"] >= args.min_hits) & (df["density"] >= args.min_density)]
    steps.append((f"hits >= {args.min_hits} and density >= {args.min_density}", len(df)))
    df = df[df["n_chars"] >= args.min_chars]
    steps.append((f"n_chars >= {args.min_chars}", len(df)))
    df = df[df["n_chars"] <= args.max_chars]
    steps.append((f"n_chars <= {args.max_chars}", len(df)))
    bad = df["title"].map(excluded_title)
    excluded_titles = df.loc[bad, "title"].tolist()
    df = df[~bad]
    steps.append(("after title exclusions (videogames, films, lists...)", len(df)))
    bad_lead = df["text"].map(excluded_lead)
    excluded_leads = df.loc[bad_lead, "title"].tolist()
    df = df[~bad_lead]
    steps.append(("after first-sentence exclusions (films, novels, games...)", len(df)))
    df = df.drop_duplicates(subset="title").sort_values("id").reset_index(drop=True)
    steps.append(("after dropping duplicate titles", len(df)))

    needed = levels[-1] + args.skill + args.eval_unans
    if len(df) < needed:
        raise SystemExit(f"Only {len(df)} articles available, {needed} needed")

    ids = df["id"].tolist()
    rng = random.Random(args.seed)
    rng.shuffle(ids)

    know_ids = ids[: levels[-1]]
    skill_ids = ids[levels[-1] : levels[-1] + args.skill]
    eval_ids = ids[levels[-1] + args.skill : needed]

    group = {i: "reserve" for i in ids}
    know_level = {i: 0 for i in ids}
    for i in know_ids:
        group[i] = "know"
    for i in skill_ids:
        group[i] = "skill"
    for i in eval_ids:
        group[i] = "eval_unans"
    # nested levels: the first levels[0] ids are level 1, up to levels[1] level 2...
    for rank, i in enumerate(know_ids):
        for lvl, size in enumerate(levels, start=1):
            if rank < size:
                know_level[i] = lvl
                break

    df["group"] = df["id"].map(group)
    df["know_level"] = df["id"].map(know_level)

    # Safety checks.
    assert df["id"].is_unique
    sets = {g: set(df.loc[df["group"] == g, "id"]) for g in
            ("know", "skill", "eval_unans", "reserve")}
    names = list(sets)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert not (sets[names[a]] & sets[names[b]]), (names[a], names[b])
    know = df[df["group"] == "know"]
    for lvl in range(1, len(levels) + 1):
        assert int((know["know_level"].between(1, lvl)).sum()) == levels[lvl - 1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "url", "title", "n_chars", "strong_hits", "year_hits",
            "density", "group", "know_level", "text"]
    df[cols].to_parquet(out_dir / "articles_assigned.parquet", index=False)
    manifest = {
        "seed": args.seed,
        "params": {k: v for k, v in vars(args).items()},
        "filter_steps": steps,
        "group_sizes": {g: int((df["group"] == g).sum()) for g in names},
        "know_levels_cumulative_sizes": levels,
        "ids": {g: sorted(sets[g]) for g in names if g != "reserve"},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("=" * 70)
    for label, n in steps:
        print(f"{n:>7}  {label}")
    print("\nTitle exclusions, sample:")
    for t in random.Random(1).sample(excluded_titles, min(15, len(excluded_titles))):
        print(f"   - {t}")
    print(f"   ({len(excluded_titles)} excluded in total at that step)")
    print("\nFirst-sentence exclusions, sample:")
    for t in random.Random(2).sample(excluded_leads, min(20, len(excluded_leads))):
        print(f"   - {t}")
    print(f"   ({len(excluded_leads)} excluded in total at that step)")
    print("\nGroup sizes:", manifest["group_sizes"])
    print("Knowledge nested levels (cumulative articles):", levels)
    print(f"Characters per group (median / total):")
    for g in names:
        sub = df[df["group"] == g]
        if len(sub):
            print(f"   {g:<11} {int(sub['n_chars'].median()):>7} / {int(sub['n_chars'].sum()):>12}")
    for g in ("know", "skill", "eval_unans"):
        sub = df[df["group"] == g].sample(10, random_state=0)
        print(f"\nSample of group '{g}':")
        for _, r in sub.iterrows():
            print(f"   [{r.strong_hits:>3} hits, {r.n_chars:>6} chars] {r.title}")
    print(f"\nSaved: {out_dir/'articles_assigned.parquet'} and manifest.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
