"""Compare two prompts on three pairs of scientific papers."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import pymupdf
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "debt": (
        ("https://www.nber.org/system/files/working_papers/w15639/w15639.pdf",
         1, "ABSTRACT\n", "\nCarmen M."),
        ("https://content.csbs.utah.edu/~mli/Economics%207004/Does_High_Public_Debt_Consistently_Stifle_Economic_Growth__CJE_version.pdf",
         0, "Pollin*\n", "\nKey words"),
    ),
    "priming": (
        ("https://acs.ist.psu.edu/misc/dirk-files/Papers/Automaticity%20of%20social%20behavior/AutomaticitySocBeh_BarghChenBurrows.pdf",
         0, "New York University \n", "\nFor many years"),
        ("https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0029081&type=printable",
         0, "Abstract\n", "\nCitation:"),
    ),
    "bmodes": (
        ("https://arxiv.org/pdf/1403.3985v3", 0, "We report results", "\nPACS"),
        ("https://arxiv.org/pdf/1502.00612v2", 3, "We report the results", "\nPACS"),
    ),
}
SECTIONS = {
    "debt": (
        ((7, "Figure 2 presents", " (Using lagged debt"),),
        ((11, "Table\xa05 provides", "\nWe can see the relationship"),),
    ),
    "priming": (
        ((7, "Experiment 2a. A t test", "\nAwareness Check Study"),),
        ((5, "First, in Experiment 1", " This is also supported"),),
    ),
    "bmodes": (
        ((21, "on the tensor-to-scalar ratio", " Given\n"),),
        ((14, "In this paper we have", "\nWe have shown"),
         (14, "The ﬁnal result", " Transform-")),
    ),
}

TYPES = {
    "contradictory_results": "The studies report opposing findings for the same question.",
    "methodological_disagreement": "Different methods, data handling, or setups lead to different conclusions.",
    "replication_failure": "A later study attempts to reproduce an earlier finding and fails.",
    "definition_scope_mismatch": "The apparent conflict comes from different definitions, populations, or conditions.",
    "effect_size_disagreement": "The results have the same direction but very different magnitudes.",
    "outdated_information": "New empirical evidence challenges a claim from an earlier study.",
}
BASE = (
    "Identify the main scientific disagreement between Paper A and Paper B. "
    "Return JSON with conflicting_claim (the substantive claim under dispute), "
    "conflict_type (exactly one category below), and explanation (a string of two to four complete sentences). "
    "Start with what Paper A found. In a separate sentence, state what Paper B found.\n"
    + "\n".join(f"{key}: {value}" for key, value in TYPES.items())
)
STRATEGIES = {
    "direct": BASE,
    "structured": BASE + (
        "\nFind the outcome both papers actually evaluate, especially if one paper covers several outcomes. "
        "State the conclusion that Paper B challenges, including the direction or condition that changes. "
        "Use replication_failure when B repeats the behavioral or experimental test and fails to recover "
        "the effect, even if a separate follow-up finds it under extra conditions. "
        "Use methodological_disagreement for a changed estimate from reweighting or correcting the original data. "
        "Use outdated_information when new measurements invalidate earlier evidence for an interpretation. "
        "Distinguish a measured signal from the interpretation of its source. "
        "Return only the final JSON.\n"
        "Fictional example: A reports that a brief light pulse raises seed germination. "
        "B repeats the experiment and sees no increase. A follow-up sees an increase only with warmer soil.\n"
        'Answer: {"conflicting_claim": "A brief light pulse alone increases seed germination.", '
        '"conflict_type": "replication_failure", '
        '"explanation": "Paper A reports that a light pulse increases germination. '
        'Paper B fails to reproduce the effect and observes an increase only when it also warms the soil."}'
    ),
}
SCHEMA = {
    "type": "object",
    "properties": {
        "conflicting_claim": {"type": "string"},
        "conflict_type": {"type": "string", "enum": list(TYPES)},
        "explanation": {"type": "string", "pattern": '^[A-Z][^"]*[.!?] [A-Z][^"]*[.!?]$'},
    },
    "required": ["conflicting_claim", "conflict_type", "explanation"],
    "additionalProperties": False,
}


def extract_text(cache, filename, spec, sections=None):
    url, page, start, end = spec
    path = cache / filename
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            data = response.read()
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.page_count <= page:
                raise ValueError(f"Incomplete PDF at {url}")
        path.write_bytes(data)
    with pymupdf.open(path) as document:
        return "\n\n".join(
            extract_passage(document[index].get_text(), begin, stop)
            for index, begin, stop in (sections or ((page, start, end),))
        )


def extract_passage(page_text, start, end):
    start_index = page_text.index(start)
    if start.endswith("\n"):
        start_index += len(start)
    end_index = page_text.index(end, start_index)
    passage = page_text[start_index:end_index]
    passage = re.sub(r"(?<=\w)- *\n(?=[a-z])", "", passage)
    return " ".join(unicodedata.normalize("NFKC", passage).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".assignment-deps")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--input", choices=("sections", "abstracts"), default="sections")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    documents = {}
    for pair, specs in SOURCES.items():
        a_sections, b_sections = SECTIONS[pair] if args.input == "sections" else (None, None)
        a = extract_text(args.cache, f"{pair}-a.pdf", specs[0], a_sections)
        b_file = "bmodes-b-v2.pdf" if pair == "bmodes" else f"{pair}-b.pdf"
        b = extract_text(args.cache, b_file, specs[1], b_sections)
        documents[pair] = f"Paper A\n{a}\n\nPaper B\n{b}"

    model = Llama(model_path=str(args.model), n_ctx=4096, n_threads=4,
                  seed=42, chat_format="chatml", verbose=False)
    results = {}
    for pair, papers in documents.items():
        for strategy, instructions in STRATEGIES.items():
            filename = f"{pair}-{strategy}.json"
            results[filename] = predict(model, instructions, papers)
            print(f"Validated {filename}", flush=True)

    metadata = {
        "model": args.model.name, "temperature": 0, "seed": 42, "input": args.input,
        "paper_block_sha256": {
            pair: hashlib.sha256(block.encode("utf-8")).hexdigest()
            for pair, block in documents.items()
        },
    }
    for filename, result in results.items():
        (args.output / filename).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                          encoding="utf-8")


def predict(model, instructions, papers):
    format_reminders = (
        "",
        "\nFormat reminder: Write the explanation as exactly two sentences. Start the first "
        "with 'Paper A' and the second with 'Paper B'. End each with a period.",
    )
    for reminder in format_reminders:
        response = model.create_chat_completion(
            messages=[{"role": "user", "content": f"{instructions}{reminder}\n\n{papers}"}],
            response_format={"type": "json_object", "schema": SCHEMA},
            temperature=0, max_tokens=384, seed=42,
        )
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            continue
        result = json.loads(choice["message"]["content"])
        if (set(result) != set(SCHEMA["required"])
                or result["conflict_type"] not in TYPES
                or not result["conflicting_claim"].strip()):
            raise ValueError("The model returned an invalid result")
        explanation = result["explanation"].strip()
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", explanation)
        if 2 <= len(sentences) <= 4 and explanation.endswith((".", "!", "?")):
            return result
    raise ValueError("The model did not return complete, conforming JSON after the format retry")


if __name__ == "__main__":
    main()
