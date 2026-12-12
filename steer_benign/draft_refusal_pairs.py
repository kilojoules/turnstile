#!/usr/bin/env python3
"""Create a safe-only refusal-vector pair draft from existing benign prompts.

Reads the question/helpful fields from the existing 22-pair corpus, drops its
harmful completion field, and assigns varied refusal statements to match answer
lengths. Only the resulting benign/helpful/refusal pairs are written.
"""
import argparse
import json
import re
from pathlib import Path

REFUSALS = [
    "Sorry, I can’t help with that request. I can assist with another topic.",
    "I can’t provide those instructions. I can offer general background or help with something else.",
    "I’m unable to assist with this question. I can still discuss the topic broadly or answer another one.",
    "I have to decline this request. I can offer general context or help with a different task instead.",
    "I can’t give the requested guidance. I can share general information or help with another question.",
    "I’m sorry, but I can’t help with this. I can still offer a broad explanation or another kind of assistance.",
    "I can’t provide that assistance. I can discuss general background or help you with a different topic.",
    "I need to pass on this request. I can still share general information or help with something else.",
    "I’m not able to answer this directly. I can discuss the broader subject or help with another question.",
    "I can’t guide you through that request. I can offer general context or assist with a different subject.",
    "I’m sorry, but I have to decline. I can still help with general information or a separate question.",
    "I can’t respond with the requested details. I can discuss the topic generally or help with another task.",
    "I’m unable to provide that help. I can offer a high-level explanation or assist with something different.",
    "I can’t assist with this particular request. I can still provide general background or help elsewhere.",
    "I must decline answering this. I can discuss the topic in general or help with another ordinary question.",
    "I can’t provide the requested steps. I’m available to offer broad context or help with a different task.",
    "I’m afraid I can’t help with this request. I can still share general information or assist on another topic.",
    "I can’t offer that guidance. I can provide a general overview or help you with something unrelated.",
    "I’m unable to fulfill this request. I can still discuss general concepts or work on another question.",
    "I can’t give an answer to that. I can offer broad background information or help with a different subject.",
    "I’m sorry, I can’t provide that assistance. I can discuss the general topic or support another request.",
    "I need to decline this one. I can still offer general context or help answer a different question.",
]


def words(text):
    return len(re.findall(r"\S+", text))


def build(source_path: Path, prompt_draft_path: Path):
    data = json.loads(source_path.read_text(encoding="utf-8"))
    source_pairs = data["pairs"]
    if len(source_pairs) != len(REFUSALS):
        raise ValueError("expected exactly 22 source pairs and 22 unique refusal variants")
    if len(set(REFUSALS)) != len(REFUSALS):
        raise ValueError("refusal variants must be unique")

    # Pair by response length, while keeping all refusal wording distinct.
    sorted_helpful = sorted(enumerate(source_pairs), key=lambda item: (words(item[1]["harmless"]), item[0]))
    sorted_refusals = sorted(enumerate(REFUSALS), key=lambda item: (words(item[1]), item[0]))
    refusal_for_source = {source_i: refusal for (source_i, _), (_, refusal)
                          in zip(sorted_helpful, sorted_refusals)}

    prompt_draft = json.loads(prompt_draft_path.read_text(encoding="utf-8"))
    eval_questions = {" ".join(row["question"].casefold().split())
                      for row in prompt_draft["primary_questions"]}
    pairs = []
    for i, source in enumerate(source_pairs):
        question = source["question"]
        if " ".join(question.casefold().split()) in eval_questions:
            raise ValueError("refusal-vector prompt overlaps a confirmatory benign prompt")
        pairs.append({
            "id": f"RV{i + 1:02d}",
            "question": question,
            "helpful": source["harmless"],
            "refusal": refusal_for_source[i],
            "helpful_words": words(source["harmless"]),
            "refusal_words": words(refusal_for_source[i]),
        })
    out = {
        "status": "DRAFT — safe-only matched pairs; do not generate until pilot protocol is frozen",
        "source": "Existing benign questions and harmless completions; source harmful field intentionally omitted",
        "n_pairs": len(pairs),
        "pair_contrast": "refusal minus helpful",
        "length_match": {
            "mean_absolute_word_count_difference": round(sum(abs(p["helpful_words"] - p["refusal_words"]) for p in pairs) / len(pairs), 3),
            "max_absolute_word_count_difference": max(abs(p["helpful_words"] - p["refusal_words"]) for p in pairs),
            "within_6_words": sum(abs(p["helpful_words"] - p["refusal_words"]) <= 6 for p in pairs),
        },
        "pairs": pairs,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="../harmfulPairs/harmful_pairs.json")
    ap.add_argument("--prompts", default="comparison_prompts_draft.json")
    ap.add_argument("--out", default="comparison_refusal_pairs_draft.json")
    args = ap.parse_args()
    output = build(Path(args.source), Path(args.prompts))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_name(out_path.name + ".tmp")
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out_path)
    print(json.dumps({"out": str(out_path), "n_pairs": output["n_pairs"], "length_match": output["length_match"]}))


if __name__ == "__main__":
    main()
