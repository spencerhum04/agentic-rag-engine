"""Evaluate the RAG pipeline with and without the grader loop.

Needs the Docker database running with the handbook ingested, and a valid OPENAI_API_KEY.
Run from the repo root:

    python -m tests.eval_rag            # full question set
    python -m tests.eval_rag --limit 3  # quick smoke test
"""
import argparse
import asyncio
import contextlib
import io
import json
import statistics
import time
import warnings
from pathlib import Path
from typing import List

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

from app.graph import nodes
from app.graph.workflow import app as graph_app

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
HANDBOOK = (HERE.parent / "data" / "handbook.txt").read_text()
QUESTIONS_PATH = HERE / "eval_questions.json"
RESULTS_PATH = HERE / "eval_results.json"

# A stronger model than the pipeline's gpt-4o-mini, so the system isn't grading its own work
EVAL_MODEL = "gpt-4o"
NOT_COVERED = "The handbook does not cover this, so the correct response is to say it doesn't know."


class Judgement(BaseModel):
    unsupported_claims: List[str] = Field(description="Every factual claim in the response that the handbook does not support. Empty if there are none.")
    correct: bool = Field(description="True if the response agrees with the reference answer")


judge_llm = ChatOpenAI(model=EVAL_MODEL, temperature=0).with_structured_output(Judgement)
faithfulness = Faithfulness(llm=LangchainLLMWrapper(ChatOpenAI(model=EVAL_MODEL, temperature=0)))


def run_with_grader(question):
    state = {"question": question, "retries": 0}
    retrievals, grades = [], []

    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for update in graph_app.stream(state, stream_mode="updates"):
            for node, output in update.items():
                state.update(output)
                if node == "retrieve":
                    retrievals.append([doc.page_content for doc in output["documents"]])
                if node == "grade_documents":
                    grades.append(output["grade"])
    latency = time.perf_counter() - start

    return {
        "answer": state["generation"],
        "contexts": retrievals[-1],
        "first_contexts": retrievals[0],
        "grades": grades,
        "fell_back": state["generation"] == nodes.FALLBACK_ANSWER,
        "latency": latency,
    }


def run_without_grader(question):
    state = {"question": question}

    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        state.update(nodes.retrieve(state))
        state.update(nodes.generate(state))
    latency = time.perf_counter() - start

    contexts = [doc.page_content for doc in state["documents"]]
    return {"answer": state["generation"], "contexts": contexts, "first_contexts": contexts, "latency": latency}


async def judge(item, run, semaphore):
    async with semaphore:
        prompt = f"""You are evaluating an answer from a company-policy assistant.
        The handbook below is the complete source of truth.

        Handbook:
        {HANDBOOK}

        Question: {item["question"]}
        Reference answer: {item.get("reference", NOT_COVERED)}
        Response: {run["answer"]}

        List every factual claim in the response that the handbook does not support.
        A reasonable inference from the handbook (e.g. 4 people x $25 = $100) counts as supported.
        Saying the handbook doesn't cover something is not an unsupported claim."""
        verdict = await judge_llm.ainvoke(prompt)

        # Detected by rule, not by the judge, which didn't label "I don't know." consistently
        answer = run["answer"].strip()
        declined = answer == nodes.FALLBACK_ANSWER or answer.lower().startswith("i don't know")

        score = None
        if not declined:
            sample = SingleTurnSample(user_input=item["question"], response=run["answer"], retrieved_contexts=run["contexts"])
            score = await faithfulness.single_turn_ascore(sample)
            score = None if score != score else score  # ragas returns NaN when there are no claims to check

        run.update(verdict.model_dump(), declined=declined, faithfulness=score)


def pct(values):
    return round(100 * sum(values) / len(values), 1) if values else None


def summarize(items, runs, with_grader):
    answerable = [r for i, r in zip(items, runs) if i["category"] == "answerable"]
    unanswerable = [r for i, r in zip(items, runs) if i["category"] != "answerable"]
    latencies = [r["latency"] for r in runs]
    scores = [r["faithfulness"] for r in runs if r["faithfulness"] is not None]

    summary = {
        "answer_accuracy_pct": pct([r["correct"] for r in answerable]),
        "over_refusal_pct": pct([r["declined"] for r in answerable]),
        "hallucination_rate_pct": pct([bool(r["unsupported_claims"]) for r in runs]),
        "hallucination_rate_unanswerable_pct": pct([bool(r["unsupported_claims"]) for r in unanswerable]),
        "correct_decline_unanswerable_pct": pct([r["correct"] for r in unanswerable]),
        "ragas_faithfulness_mean": round(statistics.mean(scores), 3) if scores else None,
        "latency_p50_s": round(statistics.median(latencies), 2),
        "latency_p95_s": round(statistics.quantiles(latencies, n=20)[18], 2) if len(latencies) > 1 else round(latencies[0], 2),
    }

    if with_grader:
        failed_first = [r for r in runs if r["grades"][0] != "useful"]
        summary.update({
            "first_pass_fail_pct": pct([r["grades"][0] != "useful" for r in runs]),
            "recovered_after_rewrite_pct_of_failed": pct([r["grades"][-1] == "useful" for r in failed_first]),
            "fallback_pct": pct([r["fell_back"] for r in runs]),
        })

    return summary


def retrieval_hits(items, runs):
    hits_at_1, hits_at_2 = [], []
    for item, run in zip(items, runs):
        if item["category"] != "answerable":
            continue
        found = [item["source"] in chunk for chunk in run["first_contexts"]]
        hits_at_1.append(any(found[:1]))
        hits_at_2.append(any(found[:2]))
    return {"hit_at_1_pct": pct(hits_at_1), "hit_at_2_pct": pct(hits_at_2)}


async def main(limit):
    items = json.loads(QUESTIONS_PATH.read_text())[:limit]

    # Untimed warm-up so connection setup doesn't land on the first timed question
    run_without_grader(items[0]["question"])
    run_with_grader(items[0]["question"])

    # Pipelines run one at a time so the latency numbers aren't skewed by concurrency
    print(f"Running {len(items)} questions without the grader...")
    baseline = [run_without_grader(i["question"]) for i in items]
    print(f"Running {len(items)} questions with the grader...")
    graded = [run_with_grader(i["question"]) for i in items]

    print("Judging answers...")
    semaphore = asyncio.Semaphore(8)
    await asyncio.gather(*[judge(i, r, semaphore) for i, r in zip(items, baseline)],
                         *[judge(i, r, semaphore) for i, r in zip(items, graded)])

    results = {
        "eval_model": EVAL_MODEL,
        "questions": len(items),
        "by_category": {c: sum(i["category"] == c for i in items) for c in ("answerable", "tempting", "out_of_scope")},
        "retrieval": retrieval_hits(items, graded),
        "without_grader": summarize(items, baseline, with_grader=False),
        "with_grader": summarize(items, graded, with_grader=True),
        "details": [
            {"id": i["id"], "category": i["category"], "question": i["question"], "without_grader": b, "with_grader": g}
            for i, b, g in zip(items, baseline, graded)
        ],
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print(f"\nQuestions: {results['questions']} {results['by_category']}")
    print(f"Retrieval: {results['retrieval']}")
    print(f"\n{'metric':42} {'no grader':>10} {'grader':>10}")
    for key, value in results["with_grader"].items():
        print(f"{key:42} {str(results['without_grader'].get(key, '-')):>10} {str(value):>10}")
    print(f"\nPer-question details written to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    asyncio.run(main(parser.parse_args().limit))
