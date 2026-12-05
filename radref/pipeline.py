"""Portable stages: image probes, descriptions, and report parsing."""

import argparse, hashlib, json, platform
from pathlib import Path
from .prompts import build_prompts
from .parsing import parse_claims, relevance
from .api import score_record


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_manifest(path):
    path = Path(path)
    rows = json.loads(path.read_text())
    ids = set()
    images = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a nonempty JSON list")
    for row in rows:
        for key in ("id", "image_id", "image", "report", "indication"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"Manifest needs string {key}")
        if not row["id"] or row["id"] in ids:
            raise ValueError("Report IDs must be nonempty and unique")
        if not row["image_id"]:
            raise ValueError("Image IDs must be nonempty")
        ids.add(row["id"])
        p = (path.parent / row["image"]).resolve()
        if not p.is_file():
            raise ValueError(f'Missing image for {row["image_id"]}')
        if row["image_id"] in images and images[row["image_id"]] != str(p):
            raise ValueError("One image ID maps to different files")
        images[row["image_id"]] = str(p)
    return rows, images


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def image_stage(images, vocabulary, backend, kind, seed=0):
    """Generator exposes one completed image at a time for checkpointing."""
    prompts = build_prompts(5, set(vocabulary["findings"]), "", True)
    for image_id, path in sorted(images.items()):
        if kind == "probe":
            result = {
                n: {
                    "p": backend.p_yes(path, f"Is {n} present in the chest X-ray?"),
                    "a": backend.p_yes(path, f"Is the chest X-ray free of {n}?"),
                }
                for n in vocabulary["findings"]
            }
        else:
            image_seed = int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16)
            result = [
                backend.describe(path, prompt, (seed + image_seed + j) % 2**32)
                for j, prompt in enumerate(prompts)
            ]
            if any(not text.strip() for text in result):
                raise ValueError("Empty generated description")
        yield image_id, result


def prepare(rows, vocabulary, probes, descriptions, ask):
    result = []
    image_counts = {}
    for row in rows:
        iid = row["image_id"]
        if iid not in probes or iid not in descriptions:
            raise ValueError(f"Missing image evidence: {iid}")
        if len(descriptions[iid]) != 5:
            raise ValueError("Exactly five descriptions required")
        if iid not in image_counts:
            counts = {}
            for text in descriptions[iid]:
                for n, c in parse_claims(text, vocabulary["findings"], ask).items():
                    if c == "asserted":
                        counts[n] = counts.get(n, 0) + 1
            image_counts[iid] = counts
        record = {
            "id": row["id"],
            "probes": probes[iid],
            "claims": parse_claims(row["report"], vocabulary["findings"], ask),
            "description_counts": image_counts[iid],
            "relevance_tiers": relevance(
                row["indication"], vocabulary["findings"], ask
            ),
        }
        score_record(
            record, vocabulary
        )  # Validate before saving; undefined is allowed.
        result.append(record)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("probe", "describe", "parse"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--vocabulary", required=True)
        p.add_argument("--output", required=True)
        if name != "parse":
            p.add_argument(
                "--model",
                default="google/medgemma-27b-it" if name == "probe" else None,
                required=name == "describe",
            )
            p.add_argument("--revision", default="main")
            p.add_argument("--device", default="cuda")
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--probes", required=True)
            p.add_argument("--descriptions", required=True)
            p.add_argument("--model", default="gpt-4o-mini")
    a = ap.parse_args()
    rows, images = load_manifest(a.manifest)
    vocabulary = json.loads(Path(a.vocabulary).read_text())
    hashes = {
        i: hashlib.sha256(Path(p).read_bytes()).hexdigest() for i, p in images.items()
    }
    common = {"vocabulary_sha256": digest(vocabulary), "image_sha256": hashes}
    if a.stage == "parse":
        probe = json.loads(Path(a.probes).read_text())
        desc = json.loads(Path(a.descriptions).read_text())
        for artifact, kind in ((probe, "probe"), (desc, "describe")):
            if artifact["metadata"].get("stage") != kind or any(
                artifact["metadata"].get(k) != v for k, v in common.items()
            ):
                raise ValueError(
                    "Evidence files do not match this stage, vocabulary, and image set"
                )
        if Path(a.output).exists():
            raise ValueError("Choose a new output path for a new parse run")
        from .parsing import JsonClient

        result = prepare(
            rows, vocabulary, probe["images"], desc["images"], JsonClient(a.model)
        )
        atomic_json(a.output, result)
        atomic_json(
            a.output + ".metadata.json",
            dict(
                common,
                stage="parse",
                model=a.model,
                parser="v12+full-vocabulary-mapping",
                manifest_sha256=digest(rows),
                python=platform.python_version(),
            ),
        )
    else:
        meta = dict(
            common,
            stage=a.stage,
            model=a.model,
            revision=a.revision,
            seed=a.seed,
            python=platform.python_version(),
        )
        output = {"metadata": meta, "images": {}}
        if Path(a.output).exists():
            output = json.loads(Path(a.output).read_text())
            if output["metadata"] != meta:
                raise ValueError(
                    "Output belongs to different inputs/settings; choose a new path"
                )
        todo = {i: p for i, p in images.items() if i not in output["images"]}
        if not todo:
            return
        from .models import MedGemma, RadVLM

        backend = (MedGemma if a.stage == "probe" else RadVLM)(
            a.model, a.revision, a.device
        )
        for iid, item in image_stage(todo, vocabulary, backend, a.stage, a.seed):
            output["images"][iid] = item
            atomic_json(a.output, output)
            print(
                f'{a.stage}: {len(output["images"])}/{len(images)} images complete',
                flush=True,
            )


if __name__ == "__main__":
    main()
