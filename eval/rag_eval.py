"""Task 2c evaluation: runs test questions through POST /ask and scores retrieval and answers.

Metrics per question
  hit@5      : an expected source document appears in the top-5 retrieved passages
  MRR        : mean reciprocal rank of the first matching document
  keyword    : share of expected substrings present in the lowercased answer
  cited      : the answer cites at least one passage, and every cited number exists
  grounded   : LLM-as-judge score 1-5 (is every claim supported by the retrieved passages?)
Usage: python eval/rag_eval.py [http://localhost:8000] (writes rag_eval_latest.md)
"""
import json
import re
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
API = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
TESTS = [
    {"q": "What are the adoption fees for senior dogs and for kittens at Austin Animal Services?",
     "src": ["Austin_adopt-pet.md"], "kw": ["free", "100"]},
    {"q": "What are the requirements for someone who wants to adopt a pet in Austin?",
     "src": ["Austin_adopt-pet.md"], "kw": ["18", "photo id"]},
    {"q": "How should shelters care for neonatal kittens, and why is foster care preferred?",
     "src": ["ASV_Guidelines_Standards_of_Care_2022.pdf", "Austin_foster-pet.md"], "kw": ["foster", "kitten"]},
    {"q": "How often must animals in shelters be observed or checked for health problems?",
     "src": ["ASV_Guidelines_Standards_of_Care_2022.pdf"], "kw": ["24 hours"]},
    {"q": "What enrichment should be provided to dogs during long stays to protect their mental well-being?",
     "src": ["ASV_Guidelines_Standards_of_Care_2022.pdf"], "kw": ["enrichment", "exercise"]},
    {"q": "What is the Cactus Cats program?",
     "src": ["Austin_cactus-cats.md"], "kw": ["cat"]},
    {"q": "What should I do if I find a lost dog in Austin?",
     "src": ["Austin_lost-and-found-pets.md"], "kw": ["found"]},
    {"q": "What does the guideline say about capacity for care and population management?",
     "src": ["ASV_Guidelines_Standards_of_Care_2022.pdf"], "kw": ["capacity"]},
]

JUDGE = """You are grading a RAG system. Passages:\n{p}\n\nQuestion: {q}\nAnswer: {a}\n
Score 1-5 how fully every claim in the answer is supported by the passages (5 = fully grounded,
1 = mostly unsupported). Reply with only the number."""


def judge(q, a, sources):
    try:
        from app import llm  # same hosted LLM as the app
        passages = "\n\n".join(f"[{s['ref']}] {s['text']}" for s in sources)
        score = llm.chat_model().invoke(JUDGE.format(p=passages, q=q, a=a)).text.strip()
        if score not in {"1", "2", "3", "4", "5"}:
            raise ValueError("Invalid judge score")
        return int(score)
    except Exception as exc:
        print(f"Grounding score unavailable ({type(exc).__name__}) for {q}", file=sys.stderr)
        return None


def main():
    rows = []
    for t in TESTS:
        response = httpx.post(f"{API}/ask", json={"question": t["q"], "k": 5}, timeout=120)
        response.raise_for_status()
        r = response.json()
        srcs = [s["citation"].split(",")[0] for s in r["sources"]]
        rank = next((i for i, s in enumerate(srcs, 1) if s in t["src"]), None)
        ans = r["answer"].lower()
        cites = [int(n) for grp in re.findall(r"\[([\d,\s]+)\]", ans) for n in re.findall(r"\d+", grp)]
        rows.append({"question": t["q"], "hit@5": int(rank is not None), "mrr": round(1 / rank, 3) if rank else 0.0,
                     "keyword": round(sum(k in ans for k in t["kw"]) / len(t["kw"]), 2),
                     "cited": int(bool(cites) and all(1 <= c <= len(srcs) for c in cites)),
                     "grounded": judge(t["q"], r["answer"], r["sources"]),
                     "top_source": r["sources"][0]["citation"], "answer": r["answer"]})
    n = len(rows)
    summary = {m: round(sum(x[m] for x in rows) / n, 3) for m in ["hit@5", "mrr", "keyword", "cited"]}
    scores = [x["grounded"] for x in rows if x["grounded"] is not None]
    summary["grounded"] = round(sum(scores) / len(scores), 3) if scores else None
    summary["judge_coverage"] = f"{len(scores)}/{n}"
    lines = ["# RAG evaluation results", "",
             f"Valid grounding scores for {summary['judge_coverage']} answers. The mean excludes missing scores (N/A).", "",
             "| # | Question | hit@5 | MRR | keyword | cited | grounded (1-5) | top source |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {i} | {x['question']} | {x['hit@5']} | {x['mrr']} | {x['keyword']} | {x['cited']} | {x['grounded'] or 'N/A'} | {x['top_source']} |"
              for i, x in enumerate(rows, 1)]
    lines += [f"| | **Mean** | **{summary['hit@5']}** | **{summary['mrr']}** | **{summary['keyword']}** | **{summary['cited']}** | **{summary['grounded'] or 'N/A'}** | |",
              "", "## Answers", ""] + [f"**Q{i}. {x['question']}**\n\n{x['answer']}\n" for i, x in enumerate(rows, 1)]
    (HERE / "rag_eval_latest.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
