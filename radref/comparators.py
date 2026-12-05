"""Run reference-based metrics through their original implementations."""

import argparse, json, math, hashlib, platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from .pipeline import atomic_json

METRICS = ("green", "crimson", "radfact", "radgraph", "bertscore", "bleu")


def validate_pairs(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list")
    ids = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("Unique nonempty pair IDs required")
        ids.add(row["id"])
        for key in ("reference", "prediction"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"Pair needs string {key}")
    return rows


def finite(value):
    if value is None:
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def compute(
    metric, rows, model=None, work_dir="outputs/comparators", radfact_config=None
):
    refs = [r["reference"] or "." for r in rows]
    hyps = [r["prediction"] or "." for r in rows]
    if metric == "green":
        from green_score import GREEN

        judge = GREEN(
            model_name=model or "StanfordAIMI/GREEN-radllama2-7b",
            output_dir=work_dir,
            compute_summary_stats=False,
        )
        values = judge(refs=refs, hyps=hyps)[2]
    elif metric == "crimson":
        from CRIMSON.generate_score import CRIMSONScore

        judge = CRIMSONScore(api="openai", model_name=model or "gpt-5.2")
        values = []
        for ref, hyp in zip(refs, hyps):
            result = judge.evaluate(ref, hyp)
            values.append(result.get("crimson_score") if result else None)
    elif metric == "radgraph":
        from radgraph import RadGraph
        from radgraph.rewards import exact_entity_token_if_rel_exists_reward

        texts = list(dict.fromkeys(refs + hyps))
        ann = RadGraph(model_type="radgraph")(hyps=texts)
        if len(ann) != len(texts):
            raise ValueError("RadGraph annotation count mismatch")
        lookup = dict(zip(texts, [ann[k] for k in sorted(ann, key=int)]))
        values = [
            exact_entity_token_if_rel_exists_reward(lookup[h], lookup[r])
            for r, h in zip(refs, hyps)
        ]
    elif metric == "bertscore":
        from bert_score import BERTScorer

        scorer = BERTScorer(
            model_type=model or "roberta-large",
            lang="en",
            idf=False,
            rescale_with_baseline=False,
        )
        values = scorer.score(hyps, refs)[2].tolist()
    elif metric == "bleu":
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

        values = []
        for row in rows:
            ref = row["reference"].lower().split()
            hyp = row["prediction"].lower().split()
            values.append(
                sentence_bleu(
                    [ref], hyp, smoothing_function=SmoothingFunction().method1
                )
                if ref and hyp
                else 0.0
            )
    elif metric == "radfact":
        if not radfact_config:
            raise ValueError("RadFact requires --radfact-config-dir")
        from hydra import initialize_config_dir
        from radfact.metric.radfact import RadFactMetric
        from radfact.llm_utils.prompt_tasks import ReportType

        with initialize_config_dir(
            config_dir=str(Path(radfact_config).resolve()), version_base="1.1"
        ):
            judge = RadFactMetric(
                nli_config_name="radfact",
                phrase_config_name="report_to_phrases",
                filtering_config_name="negative_filtering",
                is_narrative_text=True,
                report_type=ReportType("cxr"),
            )
            results = judge.compute_results_per_sample(
                candidates={r["id"]: h for r, h in zip(rows, hyps)},
                references={r["id"]: ref for r, ref in zip(rows, refs)},
            )
        result_by_id = {str(r.study_id): r for r in results}
        values = []
        for row in rows:
            result = result_by_id.get(row["id"])
            if result is None or result.scores is None:
                values.append(None)
                continue
            p = finite(result.scores.logical_precision)
            r = finite(result.scores.logical_recall)
            values.append(
                None
                if p is None or r is None
                else 2 * p * r / (p + r) if p + r else 0.0
            )
    else:
        raise ValueError("Unknown metric")
    if len(values) != len(rows):
        raise ValueError("Comparator output count mismatch")
    return [
        {"id": r["id"], "metric": metric, "score": finite(v)}
        for r, v in zip(rows, values)
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metric", choices=METRICS, required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model")
    ap.add_argument("--radfact-config-dir")
    ap.add_argument("--work-dir", default="outputs/comparators")
    a = ap.parse_args()
    rows = validate_pairs(json.loads(Path(a.input).read_text()))
    if a.model and a.metric in ("bleu", "radgraph", "radfact"):
        ap.error("--model is supported only for GREEN, CRIMSON, and BERTScore")
    if Path(a.output).exists():
        ap.error("Output already exists; choose a new path")
    Path(a.work_dir).mkdir(parents=True, exist_ok=True)
    values = compute(a.metric, rows, a.model, a.work_dir, a.radfact_config_dir)
    packages = {}
    for name in (
        "torch",
        "transformers",
        "openai",
        "radgraph",
        "bert-score",
        "nltk",
        "radfact",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    model = a.model or {
        "green": "StanfordAIMI/GREEN-radllama2-7b",
        "crimson": "gpt-5.2",
        "bertscore": "roberta-large",
        "radgraph": "radgraph",
    }.get(a.metric)
    metadata = {
        "input_sha256": hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": packages,
    }
    if a.radfact_config_dir:
        metadata["radfact_config_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(a.radfact_config_dir).glob("*.yaml"))
        }
        import os

        model = os.environ.get("RADFACT_MODEL", "gpt-4o-mini")
    atomic_json(
        a.output,
        {
            "metric": a.metric,
            "model": model,
            "metadata": metadata,
            "rows": values,
            "coverage": sum(v["score"] is not None for v in values),
            "total": len(values),
        },
    )


if __name__ == "__main__":
    main()
