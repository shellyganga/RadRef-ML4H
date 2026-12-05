"""v12 extraction and explicit vocabulary mapping through a JSON language-model client."""

import json
from .prompts import (
    PARSE_SYSTEM,
    PARSE_USER,
    _axis_menu,
    RUBRIC_SYSTEM,
    RUBRIC_USER,
    RUBRIC_TIERS,
)


class JsonClient:
    def __init__(self, model="gpt-4o-mini"):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model
        self.cache = {}

    def __call__(self, system, user):
        key = (system, user)
        if key not in self.cache:
            reply = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            self.cache[key] = json.loads(reply.choices[0].message.content)
        return self.cache[key]


def parse_claims(text, findings, ask):
    if not text.strip():
        return {}
    payload = ask(PARSE_SYSTEM, PARSE_USER.format(axis_menu=_axis_menu(), text=text))
    extracted = payload.get("findings")
    if not isinstance(extracted, list):
        raise ValueError("Parser returned no findings list")
    known = set(findings)
    claims = {}
    unknown = []
    for item in extracted:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("name"), str)
            or not isinstance(item.get("present"), bool)
        ):
            raise ValueError("Invalid extracted finding")
        name = item["name"].strip().lower().rstrip(".")
        claim = "asserted" if item["present"] else "denied"
        if name in known:
            if claims.get(name) != "asserted":
                claims[name] = claim
        else:
            unknown.append({"name": name, "present": item["present"]})
    if unknown:
        mapped = ask(
            "Map extracted radiology findings to the supplied vocabulary. Do not infer new observations.",
            'Return JSON {"mapping": [{"source": "exact extracted name", "target": "exact vocabulary name or null"}]}. '
            "Use null if no equivalent exists. Preserve specificity.\nVocabulary: "
            + json.dumps(findings)
            + "\nExtracted: "
            + json.dumps(unknown),
        )
        mapping = mapped.get("mapping")
        if not isinstance(mapping, list):
            raise ValueError("Missing vocabulary mapping")
        source = {}
        for item in unknown:
            source[item["name"]] = source.get(item["name"], False) or item["present"]
        seen = set()
        for item in mapping:
            src = item.get("source")
            target = item.get("target")
            if (
                src not in source
                or src in seen
                or (target is not None and target not in known)
            ):
                raise ValueError("Invalid vocabulary mapping")
            seen.add(src)
            if target is not None and claims.get(target) != "asserted":
                claims[target] = "asserted" if source[src] else "denied"
        if seen != set(source):
            raise ValueError("Incomplete vocabulary mapping")
    return claims


def relevance(indication, findings, ask):
    if not indication.strip():
        return dict.fromkeys(findings, 0.7)
    response = ask(
        RUBRIC_SYSTEM, RUBRIC_USER.format(indication=indication, findings=findings)
    )
    tiers = response.get("tiers", {})
    if set(tiers) != set(findings) or any(
        t not in RUBRIC_TIERS for t in tiers.values()
    ):
        raise ValueError("Incomplete or invalid relevance tiers")
    return {n: RUBRIC_TIERS[t] for n, t in tiers.items()}
