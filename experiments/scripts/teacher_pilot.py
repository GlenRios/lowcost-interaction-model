"""Pilot v3: ask the teacher (llama-server) for training data from real chunks,
then verify every generated item.

Per chunk:
  know  : question/answer pairs about concrete facts (knowledge LoRA)
  skill : answerable questions about the text (skills LoRA)
Unanswerable examples for the skills LoRA are NOT invented by the teacher (it
writes questions the text does answer). They are built by crossing: an accepted
self-contained question from a know chunk (another article) is paired with a skill
chunk; the judge checks that the skill chunk does not answer it.

Checks on every answerable item:
  lit    the quoted "evidencia" is a literal fragment of the chunk (punctuation
         ignored, "..." splits fragments)
  num    every number in the answer also appears in the evidence or the question
  q      (know only) the question does not refer to "el texto" / "el artículo"
  judge  a second short teacher call (temperature 0): is the answer fully supported
         by the text and does it answer what is asked?
An item is "accepted" only if all checks pass. The judge is the same model: it can
share the generator's mistakes (e.g. it missed a Hitler/Stalin role inversion), so
a manual audit of a sample is still needed.

Usage (from experiments/, llama-server running on port 8080):
    python scripts/teacher_pilot.py
    python scripts/teacher_pilot.py --chunk-ids 1757139_0,6611406_0
Output: data/generated/pilot.jsonl  (read the items yourself)
"""
import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

SYSTEM = (
    "Eres un asistente que prepara datos de entrenamiento a partir de textos de "
    "Wikipedia en español sobre la Segunda Guerra Mundial. Usa SOLO la información "
    "del texto dado. No añadas datos de tu conocimiento. Responde únicamente con "
    "JSON válido, sin explicaciones."
)

KNOW_PROMPT = """Título del artículo: {title}

Texto:
\"\"\"
{text}
\"\"\"

Tarea: escribe {n} pares de pregunta y respuesta sobre hechos concretos del texto (fechas, nombres, lugares, cifras, causas, consecuencias).

Reglas:
1. La pregunta debe entenderse sin tener el texto delante: nombra explícitamente la persona, el lugar o el hecho. No uses "el texto", "el artículo", "este" ni "dicho".
2. Una sola pregunta con un solo dato por par. No hagas preguntas dobles ni uses "y" para pedir dos cosas.
3. La respuesta es una oración completa y contiene solo información que aparece en la evidencia. No inviertas quién hizo qué.
4. "evidencia": copia literal, sin cambiar ni una palabra y sin usar "...", UNA oración corta del texto (máximo 25 palabras) que contenga la información de la respuesta.
5. Cada pregunta trata un hecho distinto.

Formato: una única lista JSON como esta:
[{{"pregunta": "...", "respuesta": "...", "evidencia": "..."}}]
/no_think"""

SKILL_PROMPT = """Título del artículo: {title}

Texto:
\"\"\"
{text}
\"\"\"

Tarea: escribe {n} pares de pregunta y respuesta para entrenar a un asistente que responde SOLO con la información del texto.

Reglas:
1. Una sola pregunta con un solo dato por par. Las preguntas se escriben de forma natural, como las haría un usuario que tiene el texto delante.
2. "respuesta" de 1 o 2 oraciones con información que aparece en la evidencia, sin inversiones de quién hizo qué.
3. "evidencia": copia literal, sin cambiar ni una palabra y sin usar "...", UNA oración corta del texto (máximo 25 palabras) que contenga esa información.
4. Cada pregunta trata un hecho distinto.

Formato: una única lista JSON como esta:
[{{"pregunta": "...", "respuesta": "...", "evidencia": "..."}}]
/no_think"""

JUDGE_PROMPT = """Texto:
\"\"\"
{text}
\"\"\"

Revisa estos elementos generados a partir del texto. Para cada uno devuelve un veredicto.

{items}

Reglas:
- Si el elemento trae "Respuesta propuesta": veredicto "correcta" solo si TODO lo que afirma la respuesta está respaldado por el texto, no cambia quién hizo qué (sujeto y objeto) y responde exactamente lo que la pregunta pide. En otro caso, "incorrecta".
- Si dice "(sin respuesta propuesta)": veredicto "sin_respuesta" si el texto NO contiene la información para responder la pregunta, y "respondida" si el texto sí la contiene.
- "motivo": máximo 15 palabras.

Formato: una única lista JSON como esta:
[{{"n": 1, "veredicto": "...", "motivo": "..."}}]
/no_think"""

NO_ANSWER = "El texto no contiene esa información."
BAD_Q_RE = re.compile(r"\b(?:el|este|dicho|del) (?:texto|artículo)\b", re.IGNORECASE)


def norm(s):
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def evidence_ok(evidence, text_norm):
    frags = [norm(f) for f in re.split(r"\.\.\.|…", str(evidence))]
    frags = [f for f in frags if len(f.split()) >= 3]
    return bool(frags) and all(f in text_norm for f in frags)


def ask(url, user, max_tokens, temperature):
    body = {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.8,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.load(r)
    dt = time.time() - t0
    ch = data["choices"][0]
    return (ch["message"]["content"], ch.get("finish_reason"),
            data.get("usage", {}), data.get("timings", {}), dt)


def parse_items(raw):
    """Collect every JSON object found in the output, one by one. Robust to
    ```json fences, several lists in a row and stray quotes between objects."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    dec = json.JSONDecoder()
    items, i = [], 0
    while True:
        a = raw.find("{", i)
        if a < 0:
            break
        try:
            obj, end = dec.raw_decode(raw, a)
        except json.JSONDecodeError:
            i = a + 1
            continue
        if isinstance(obj, dict):
            items.append(obj)
            i = end
        else:
            i = a + 1
    return items or None


def numbers_ok(item):
    nums = set(re.findall(r"\d+", str(item.get("respuesta", ""))))
    allowed = set(re.findall(r"\d+", str(item.get("evidencia", "")) + " " +
                             str(item.get("pregunta", ""))))
    return nums <= allowed


def judge(url, text, items):
    lines = []
    for n, it in enumerate(items, start=1):
        if it["unans"]:
            lines.append(f"{n}. Pregunta: {it.get('pregunta')}\n   (sin respuesta propuesta)")
        else:
            lines.append(f"{n}. Pregunta: {it.get('pregunta')}\n"
                         f"   Respuesta propuesta: {it.get('respuesta')}")
    raw, _, _, _, dt = ask(url, JUDGE_PROMPT.format(text=text, items="\n".join(lines)),
                           800, 0.0)
    verdicts = {}
    for v in parse_items(raw) or []:
        try:
            verdicts[int(v.get("n"))] = (str(v.get("veredicto", "")).strip(),
                                         str(v.get("motivo", "")).strip())
        except (TypeError, ValueError):
            pass
    return verdicts, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--chunks", default="data/splits_v2/chunks.parquet")
    ap.add_argument("--out", default="data/generated/pilot.jsonl")
    ap.add_argument("--chunk-ids", default="", help="comma-separated chunk_ids to include")
    ap.add_argument("--n-know", type=int, default=2, help="extra random know chunks")
    ap.add_argument("--n-skill", type=int, default=2, help="extra random skill chunks")
    ap.add_argument("--qa-per-chunk", type=int, default=6)
    ap.add_argument("--min-chunk-tokens", type=int, default=1500)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    allc = pd.read_parquet(args.chunks)
    plan, used = [], set()
    for cid in [c.strip() for c in args.chunk_ids.split(",") if c.strip()]:
        sub = allc[allc["chunk_id"] == cid]
        if sub.empty:
            raise SystemExit(f"chunk_id not found: {cid}")
        r = next(sub.itertuples())
        plan.append((r.group, r))
        used.add(r.article_id)
    long_c = allc[(allc["n_tokens"] >= args.min_chunk_tokens)
                  & ~allc["article_id"].isin(used)]
    for kind, n in (("know", args.n_know), ("skill", args.n_skill)):
        sub = long_c[long_c["group"] == kind].drop_duplicates("article_id")
        for r in sub.sample(n, random_state=args.seed).itertuples():
            plan.append((kind, r))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    records, texts = [], {}
    tot = {"know": [0, 0], "skill": [0, 0], "cross": [0, 0]}
    for kind, r in plan:
        tpl = KNOW_PROMPT if kind == "know" else SKILL_PROMPT
        user = tpl.format(title=r.title, text=r.text, n=args.qa_per_chunk)
        raw, fin, usage, timings, dt = ask(args.url, user, args.max_tokens,
                                           args.temperature)
        items = parse_items(raw)
        jdt, nacc = 0.0, 0
        if items:
            text_n = norm(r.text)
            for it in items:
                it["unans"] = False
                it["lit_ok"] = evidence_ok(it.get("evidencia", ""), text_n)
                it["num_ok"] = numbers_ok(it)
                it["q_ok"] = not (kind == "know"
                                  and BAD_Q_RE.search(str(it.get("pregunta", ""))))
            verdicts, jdt = judge(args.url, r.text, items)
            for n, it in enumerate(items, start=1):
                v, motivo = verdicts.get(n, (None, ""))
                it["veredicto"], it["motivo"] = v, motivo
                it["accepted"] = bool(it["lit_ok"] and it["num_ok"] and it["q_ok"]
                                      and v == "correcta")
                nacc += it["accepted"]
            tot[kind][0] += nacc
            tot[kind][1] += len(items)
        texts[r.chunk_id] = r.text
        records.append({"kind": kind, "chunk_id": r.chunk_id,
                        "article_id": r.article_id, "title": r.title,
                        "chunk_tokens": int(r.n_tokens), "finish": fin,
                        "items": items, "raw": raw})
        print(f"[{kind:<5}] {r.title[:34]:<34} {int(r.n_tokens):>4} tok | "
              f"gen {usage.get('completion_tokens')} tok {dt:4.1f} s "
              f"({timings.get('predicted_per_second', 0):4.1f} t/s) + judge {jdt:3.1f} s | "
              f"finish={fin} json={'ok' if items else 'FAIL'} "
              f"accepted {nacc}/{len(items or [])}", flush=True)

    # Crossed unanswerables: accepted know question (other article) + skill chunk.
    rng = random.Random(args.seed)
    pool = [(rec["article_id"], rec["chunk_id"], it["pregunta"])
            for rec in records if rec["kind"] == "know"
            for it in (rec["items"] or []) if it["accepted"]]
    for rec in records:
        if rec["kind"] != "skill":
            continue
        cands = [p for p in pool if p[0] != rec["article_id"]]
        if not cands:
            continue
        art, src, q = rng.choice(cands)
        it = {"tipo": "no_respondible_cruzada", "pregunta": q,
              "respuesta": NO_ANSWER, "evidencia": "", "unans": True,
              "fuente": src, "lit_ok": None, "num_ok": None, "q_ok": True}
        verdicts, jdt = judge(args.url, texts[rec["chunk_id"]], [it])
        v, motivo = verdicts.get(1, (None, ""))
        it["veredicto"], it["motivo"] = v, motivo
        it["accepted"] = (v == "sin_respuesta")
        rec["items"] = (rec["items"] or []) + [it]
        tot["cross"][0] += it["accepted"]
        tot["cross"][1] += 1
        print(f"[cross] unanswerable for '{rec['title'][:30]}' <- question from "
              f"{src}: judge={v} ({jdt:3.1f} s)", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    for rec in records:
        print(f"\n### [{rec['kind']}] {rec['title']}  ({rec['chunk_id']})")
        if not rec["items"]:
            print("   JSON NOT PARSED. Raw output start:", rec["raw"][:300])
            continue
        for it in rec["items"]:
            tag = "ACCEPTED" if it["accepted"] else "REJECTED"
            print(f" - {tag} | lit={it['lit_ok']} num={it['num_ok']} q={it['q_ok']} "
                  f"judge={it['veredicto']} ({it['motivo']}) {it.get('tipo', '')}")
            print(f"   P: {it.get('pregunta')}")
            print(f"   R: {it.get('respuesta')}")
            if it.get("evidencia"):
                print(f"   E: {it.get('evidencia')}")
    print("\nAccepted / generated:",
          {k: f"{a}/{b}" for k, (a, b) in tot.items()})
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
