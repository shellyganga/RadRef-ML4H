from typing import Any

"""Prompts and description selection extracted from the research archive."""

import re

import collections

PARSE_SYSTEM = "You are a chest radiologist extracting findings and their described attributes from a report, for structured comparison against the image."

PARSE_USER = 'Extract every finding the report asserts as PRESENT (including hedged mentions like "possible\neffusion") or explicitly ABSENT/RESOLVED ("no effusion", "lungs are clear", "resolved").\nInclude support devices (ng/et/feeding tubes, central/PICC/IJ lines, chest tubes, pacemakers)\nnamed by the device.\n\nTWO RULES ABOUT WORDING, because reports state the same thing in very different ways:\n\n1. A statement that a region or structure is NORMAL, CLEAR or UNREMARKABLE is an ABSENCE of the\n   findings that region would show — not a finding in its own right. Emit the findings it rules\n   out, each with "present": false. Never emit the normal structure as a present finding: a report\n   saying "cardiac, mediastinal and hilar contours are normal" has NO finding called "contours"\n   and NO finding called "normal"; it asserts the ABSENCE of the abnormalities of those structures\n   (an enlarged heart, a widened mediastinum, an abnormal hilum). "The lungs are clear" asserts the\n   absence of the lung abnormalities it rules out. A blanket all-clear ("no acute cardiopulmonary\n   abnormality", "otherwise unremarkable") does the same for the findings it covers.\n\n2. Resolution or absence of ONE finding never denies a DIFFERENT or RESIDUAL one, and a comparison\n   is not a negation. Read what remains, not just the negative word:\n     - "Resolved right effusion with small residual left effusion" -> effusion is PRESENT (a\n       residual effusion remains). It is not absent.\n     - "No NEW consolidation", "no further consolidation" -> consolidation is PRESENT and\n       unchanged. Only "no consolidation" makes it absent.\n     - "Pneumothorax is unchanged", "decreased but persistent effusion" -> PRESENT.\n   Emit absent ONLY when the report says the finding is not there at all now.\n\nFor each finding return:\n  "name": a canonical finding name (map synonyms to one name: volume loss -> atelectasis;\n      infiltrate -> consolidation; vascular congestion -> pulmonary edema; enlarged heart ->\n      cardiomegaly). Keep the SPECIFIC entity when the report is specific (e.g. "cavitary\n      lesion", not "opacity") — specificity is scored.\n  "present": true if asserted present/possible, false if asserted absent/resolved.\n  "axes": for each axis the report SPECIFIES, output EXACTLY ONE word from that axis\'s allowed\n      set. Map the report\'s word to the closest listed value (basilar/apical -> those location\n      words; trace/mild effusion size -> small; marked -> large; patchy/confluent -> the closest\n      morphology). Omit any axis the report does not give.\n{axis_menu}\n\nReturn JSON only:\n{{"findings": [{{"name": "...", "present": true, "axes": {{"location": "lower"}}}}]}}\n\nReport:\n{text}\n'

V10_AXES: dict[str, dict[str, Any]] = {
    "laterality": {"kind": "choice", "values": ["left", "right", "bilateral"]},
    "location": {
        "kind": "choice",
        "values": [
            "upper",
            "middle",
            "lower",
            "apical",
            "basilar",
            "perihilar",
            "retrocardiac",
        ],
    },
    "distribution": {
        "kind": "choice",
        "values": ["focal", "multifocal", "diffuse", "central", "peripheral"],
    },
    "size": {"kind": "scale", "values": ["small", "moderate", "large"]},
    "severity": {"kind": "scale", "values": ["mild", "moderate", "severe"]},
    "morphology": {
        "kind": "choice",
        "values": [
            "consolidation",
            "ground-glass",
            "nodular",
            "reticular",
            "linear",
            "cavitary",
        ],
    },
}


def _axis_menu() -> str:
    lines = []
    for name, spec in V10_AXES.items():
        lines.append(f"    {name} ({spec['kind']}): {', '.join(spec['values'])}")
    return "\n".join(lines)


RUBRIC_TIERS = {
    "directly-assessed": 1.0,
    "same-system": 0.7,
    "moderately-relevant": 0.5,
    "incidental": 0.3,
    "unrelated": 0.1,
}

RUBRIC_SYSTEM = "You grade how RELEVANT each chest-X-ray finding is to the clinical question the exam was ordered to answer (the indication). Assign each finding EXACTLY one tier:\n  directly-assessed   = the finding IS what the exam was ordered to evaluate\n  same-system         = same organ system as the question, or an expected comment for it\n  moderately-relevant = a real but secondary clinical link (e.g. a complication or contributor), not the same system or the primary target\n  incidental          = visible/notable but not related to the question\n  unrelated           = no clinical connection to the question\nIf the indication is generic or absent (e.g. 'general chest evaluation'), there is no specific question to prioritise, so grade EVERY finding 'same-system'."

RUBRIC_USER = 'Indication: {indication}\n\nFindings: {findings}\n\nExample\n  Indication: "evaluate for pneumonia"\n  Findings: ["consolidation", "pleural effusion", "atelectasis", "cardiomegaly",\n             "degenerative spine changes"]\n  JSON: {{"tiers": {{"consolidation": "directly-assessed", "pleural effusion": "same-system",\n                    "atelectasis": "moderately-relevant", "cardiomegaly": "incidental",\n                    "degenerative spine changes": "unrelated"}}}}\n\nReturn JSON only: {{"tiers": {{"<finding>": "<tier>"}}}} using exactly the tier names\ndirectly-assessed / same-system / moderately-relevant / incidental / unrelated.\n'

BASE_PROMPT = "You are an experienced chest radiologist. Write the FINDINGS section of a chest X-ray report for this image. Be systematic and thorough: report every abnormality you can identify, including subtle ones."

FOCUS_STOP = {
    "and",
    "the",
    "not",
    "otherwise",
    "specified",
    "sub",
    "intra",
    "multiple",
    "increased",
    "elevated",
    "benign",
    "linear",
    "patchy",
    "small",
    "large",
}


def kb_focus_words(kb_labels: set, n: int) -> list:
    words = collections.defaultdict(set)
    for lab in kb_labels:
        for t in set(re.findall("[a-z]+", lab.lower())):
            if len(t) > 3 and t not in FOCUS_STOP:
                words[t].add(lab)
    chosen, covered = ([], set())
    for _ in range(n):
        best = max(
            words,
            key=lambda t: (len(words[t] - covered), len(words[t]), t),
            default=None,
        )
        if best is None or not words[best] - covered:
            break
        chosen.append(best)
        covered |= words[best]
        del words[best]
    return chosen


def build_prompts(k: int, kb_labels: set, graph_path: str, diversify: bool) -> list:
    if not diversify:
        return [BASE_PROMPT] * k
    prompts = [BASE_PROMPT]
    for w in kb_focus_words(kb_labels, max(0, k - 1)):
        prompts.append(f"{BASE_PROMPT} Pay particular attention to the {w}.")
    while len(prompts) < k:
        prompts.append(BASE_PROMPT)
    return prompts[:k]
