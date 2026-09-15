#!/usr/bin/env python3
"""Render the full checklist prompts as a LaTeX supplementary document.

Reviewer #1 notes that small changes in the wording of a question, its rationale
or its examples can move a language model's answer a great deal, and asks for the
complete material rather than the shortened summaries of Table 1. This script
emits it verbatim from the same YAML files the generation reads, so the document
cannot drift from what was actually run.

The output is a standalone document: compile it directly and attach the PDF.

    uv run scripts/misc/checklist_supplementary.py
    pdflatex checklist_supplementary.tex
"""
import os
import re
import sys
import argparse

import yaml

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import RUNS_ROOT, ANALYSIS_ROOT

PROMPTS_ROOT = os.path.join(RUNS_ROOT, "prompts", "v2")
QUESTIONS = [f"q{i}" for i in range(1, 11)]

# Short titles as they appear in the manuscript's Table 1.
TITLES = {
    "q1": "Protected group referenced",
    "q2": "Negative or derogatory description",
    "q3": "Hateful slurs or stereotypes",
    "q4": "Dehumanization or vilification",
    "q5": "Blaming or scapegoating",
    "q6": "Calls for exclusion or discrimination",
    "q7": "Threats or wishes of harm",
    "q8": "Direct incitement of violence",
    "q9": "Context and intent assessment",
    "q10": "Likely effect on the targeted group",
}

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=2.4cm]{geometry}
\usepackage{tcolorbox}
\usepackage{hyperref}
\usepackage{enumitem}
\tcbuselibrary{breakable}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}

\newtcolorbox{promptbox}[1]{colback=gray!3, colframe=gray!45, boxrule=0.4pt,
  arc=1pt, left=7pt, right=7pt, top=7pt, bottom=7pt, title=#1, breakable}

\title{Supplementary material: the full \textsc{xList-Hate} checklist}
\author{}
\date{}

\begin{document}
\maketitle

This document reproduces, verbatim, the complete material used to generate the
checklist answers: the wording of each of the ten questions, the guiding rationale
supplied with it, and the question-specific few-shot examples. It is generated
directly from the configuration files that drive generation, so it cannot diverge
from the prompts that were actually run. Content warning: the examples include
verbatim hate speech, reproduced here because the wording of an example affects
the answers it elicits.

The prompt template is identical for every question; only the \texttt{\{question\}}
and \texttt{\{rationale\}} fields change. Slurs appearing in the original examples
are reproduced as written, including the placeholder forms (\texttt{[slur]},
\texttt{<group>}) used in the source files.

"""


def tex_escape(text: str) -> str:
    """Escape a string for LaTeX text mode."""
    if text is None:
        return ""
    text = str(text)
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}",
        '"': r"\textquotedbl{}",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    return re.sub(r"[ \t]+", " ", text).strip()


def render_template(prompts: dict, n_examples: int) -> str:
    system = prompts["system_prompt"]["w_rationale"]
    out = [r"\section*{Prompt template}", "",
           r"Each question is asked in its own conversation. The system message "
           r"carries the question and its rationale; the "
           rf"{n_examples} question-specific examples of the following sections are then "
           r"supplied as alternating user and assistant turns, each assistant turn "
           r"giving a short justification followed by the answer tag; and the text to "
           r"be judged is appended as a final user turn. The model therefore sees the "
           r"examples before the text it has to answer for.", "",
           r"\begin{promptbox}{\textbf{System message}}", r"\small", ""]
    out += [tex_escape(system).replace("\n", "\n\n"), r"\end{promptbox}", ""]
    out += [r"\begin{promptbox}{\textbf{User message}}", r"\small", "",
            tex_escape(prompts["user_prompt"]).replace("\n", "\n\n"),
            r"\end{promptbox}", ""]
    out += [r"The answer is parsed with the regular expression "
            rf"\texttt{{{tex_escape(prompts['answer_regex'])}}}; only the value inside "
            r"the tag is used by the aggregator, and the natural-language "
            r"justification preceding it is not used as a feature.", ""]
    return "\n".join(out)


def render_question(qid: str, spec: dict) -> str:
    title = TITLES.get(qid, qid)
    out = [rf"\section*{{{qid.upper()}: {tex_escape(title)}}}",
           rf"\phantomsection\label{{sup:{qid}}}", "",
           r"\paragraph{Question.}", tex_escape(spec.get("question")), "",
           r"\paragraph{Rationale.}", tex_escape(spec.get("rationale")), ""]

    examples = spec.get("few-shot") or {}
    if examples:
        out += [rf"\paragraph{{Few-shot examples ({len(examples)}).}}",
                r"\begin{enumerate}[leftmargin=*,itemsep=0.35em]"]
        # Keys are f1..f10; sort numerically so the order matches the source file.
        for key in sorted(examples, key=lambda k: int(re.sub(r"\D", "", k) or 0)):
            ex = examples[key]
            out.append(r"\item \textit{Text.} " + tex_escape(ex.get("sample")))
            out.append(r"\newline \textit{Expected answer.} " +
                       tex_escape(ex.get("answer")))
        out += [r"\end{enumerate}", ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts-root", default=PROMPTS_ROOT)
    parser.add_argument("--out", default=os.path.join(
        ANALYSIS_ROOT, "tex", "checklist_supplementary.tex"))
    args = parser.parse_args()

    with open(os.path.join(args.prompts_root, "checklist_prompt.yml")) as f:
        prompts = yaml.safe_load(f)

    # The number of exemplars is read from a question file rather than assumed.
    first = os.path.join(args.prompts_root, "checklist", "q1.yml")
    n_examples = 0
    if os.path.isfile(first):
        with open(first) as f:
            n_examples = len(yaml.safe_load(f).get("few-shot") or {})

    parts = [PREAMBLE, render_template(prompts, n_examples)]
    missing = []
    for qid in QUESTIONS:
        path = os.path.join(args.prompts_root, "checklist", f"{qid}.yml")
        if not os.path.isfile(path):
            missing.append(qid)
            continue
        with open(path) as f:
            parts.append(render_question(qid, yaml.safe_load(f)))
    parts.append(r"\end{document}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(parts))

    n = len(QUESTIONS) - len(missing)
    print(f"wrote {args.out} ({n} questions)")
    if missing:
        print(f"missing question files: {missing}")


if __name__ == "__main__":
    main()
