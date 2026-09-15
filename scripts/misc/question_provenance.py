#!/usr/bin/env python3
"""Trace each checklist question back to the definitions it operationalizes.

Several reviewers ask why these ten questions and not others. The answer is
that they are not proposed here: they operationalize the factors that recur
across authoritative definitions of hate speech, which the companion paper
already tabulated source by source. This script turns that tabulation into an
auditable mapping, so a reader can check the claim rather than take it.

The counts are *parsed from the definitions table itself* rather than typed in,
because the two are published together: a hand-copied count would be free to
drift away from the table it summarises. Each cell of that table either quotes
the source or holds a dash, so presence of a factor in a source is exactly
"this cell is not a dash".

The one editorial input is the question-to-factor assignment, which is stated
explicitly below and is the thing a reviewer would want to argue with.

The asymmetry the mapping exposes is what motivates having more than one
decision rule: the intermediate mechanisms (slurs, dehumanization,
scapegoating) are near-universal in platform policies and almost absent from
the international frameworks, which stop at incitement. ``Legal-Narrow`` and
``Platform-Broad`` are those two thresholds.
"""
import os
import re
import sys
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import ANALYSIS_ROOT, RULE_METRICS_ROOT

DEFINITIONS_TEX = os.path.join(RULE_METRICS_ROOT, "r2", "temp",
                               "hate_speech_definitions.tex")

# The two blocks of sources, keyed by the \multicolumn headings of the table.
BLOCKS = {
    "orgs": "International organizations",
    "platforms": "Social media platform policies",
}

# Column order of the definitions table, after the leading `Source` column.
FACTORS = [
    "target",
    "derogatory",
    "dehumanization",
    "discrimination",
    "violence",
]

# Short labels for the table.
FACTOR_LABEL = {
    "target": "Protected-group targeting",
    "derogatory": "Derogatory or attacking content",
    "dehumanization": "Dehumanization, stereotyping, scapegoating",
    "discrimination": "Discrimination or exclusion",
    "violence": "Violence, incitement, context qualifiers",
}

# The editorial step: which questions operationalize which factor. `q3` appears
# under two factors because it covers both slurs (a form of derogatory content)
# and stereotypes (a dehumanizing mechanism); that dual membership is also why
# it overlaps most with q4-q6 in the redundancy analysis.
FACTOR_TO_QUESTIONS = {
    "target": ["q1"],
    "derogatory": ["q2", "q3"],
    "dehumanization": ["q3", "q4", "q5"],
    "discrimination": ["q6"],
    "violence": ["q7", "q8", "q9"],
}

# Questions with no column of their own in the definitions table. Reported as
# such rather than assigned to the nearest factor.
UNMAPPED = {
    "q10": "Likely effect on the targeted group",
}

QUESTION_LABEL = {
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


def parse_definitions(path: str) -> dict:
    """Presence of each factor per source, read off the definitions table.

    Returns ``{block: {source: {factor: bool}}}``. A cell counts as present
    unless it is the dash the table uses for "this source does not mention it".
    """
    with open(path) as f:
        tex = f.read()

    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]

    blocks, current = {k: {} for k in BLOCKS}, None
    for raw in body.split(r"\\"):
        row = raw.strip()
        if not row:
            continue

        if r"\multicolumn" in row:
            for key, heading in BLOCKS.items():
                if heading.lower() in row.lower():
                    current = key
            continue
        if current is None:
            continue

        # Split on unescaped ampersands only: a source name may contain a
        # literal one ("Facebook \& Instagram"), and splitting on it would drop
        # the row for having the wrong number of cells.
        cells = [c.strip() for c in re.split(r"(?<!\\)&", row)]
        if len(cells) != len(FACTORS) + 1:
            continue

        # Strip the citation to get a readable source name.
        source = re.sub(r"~?\\cite\{[^}]*\}", "", cells[0])
        # Spacing directives ride along in the first cell of a block.
        source = re.sub(r"\\(?:addlinespace|midrule|toprule)(?:\[[^\]]*\])?", "",
                        source)
        source = re.sub(r"\s+", " ", source).strip()
        if not source:
            continue

        present = {}
        for factor, cell in zip(FACTORS, cells[1:]):
            stripped = re.sub(r"\\begin\{center\}|\\end\{center\}|\s|-", "", cell)
            present[factor] = bool(stripped)
        blocks[current][source] = present

    return blocks


def counts(blocks: dict) -> dict:
    """``{factor: {block: (n_present, n_total)}}``."""
    out = {}
    for factor in FACTORS:
        out[factor] = {
            block: (sum(1 for p in sources.values() if p[factor]), len(sources))
            for block, sources in blocks.items()
        }
    return out


def render(tally: dict) -> str:
    q_of = lambda factor: ", ".join(  # noqa: E731
        f"q{q[1:]}" for q in FACTOR_TO_QUESTIONS[factor])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}p{0.42\columnwidth}lcc@{}}",
        r"\toprule",
        r"\textbf{Recurring factor} & \textbf{Questions} & "
        r"\textbf{Orgs.} & \textbf{Plat.} \\",
        r"\midrule",
    ]
    for factor in FACTORS:
        o_n, o_d = tally[factor]["orgs"]
        p_n, p_d = tally[factor]["platforms"]
        lines.append(f"{FACTOR_LABEL[factor]} & {q_of(factor)} & "
                     f"{o_n}/{o_d} & {p_n}/{p_d} \\\\")
    lines.append(r"\addlinespace[2pt]")
    lines.append(r"\midrule")
    for q in UNMAPPED:
        lines.append(f"\\emph{{No separate factor}} & {q} & -- & -- \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Provenance of the checklist questions. Each row is a factor "
        r"that recurs across the definitions compared in "
        r"Table~\ref{tab:hate_definitions_textual}, the questions that "
        r"operationalize it, and the number of sources stating it explicitly, "
        r"split into international frameworks (Orgs.) and platform policies "
        r"(Plat.). Every factor is covered by at least one question and every "
        r"question but q10 traces to at least one factor. The one factor on "
        r"which the two families of sources disagree is dehumanization, "
        r"stereotyping and scapegoating, which the frameworks largely omit and "
        r"every platform states; this is the difference that "
        r"\textsc{Legal-Narrow} and \textsc{Platform-Broad} instantiate. "
        r"q10 has no column of its own and is a deliberate addition, used only "
        r"by \textsc{Platform-Broad}.}",
        r"\label{tab:question_provenance}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--definitions", default=DEFINITIONS_TEX)
    parser.add_argument("--out", default=os.path.join(
        ANALYSIS_ROOT, "tex", "question_provenance.tex"))
    args = parser.parse_args()

    blocks = parse_definitions(args.definitions)
    for block, sources in blocks.items():
        print(f"{block}: {len(sources)} sources -> {', '.join(sources)}")
    tally = counts(blocks)

    print(f"\n{'factor':44}{'orgs':>8}{'platforms':>11}{'questions':>22}")
    for factor in FACTORS:
        o_n, o_d = tally[factor]["orgs"]
        p_n, p_d = tally[factor]["platforms"]
        qs = ", ".join(FACTOR_TO_QUESTIONS[factor])
        print(f"{FACTOR_LABEL[factor]:44}{f'{o_n}/{o_d}':>8}{f'{p_n}/{p_d}':>11}{qs:>22}")
    print(f"{'(no separate factor)':44}{'--':>8}{'--':>11}"
          f"{', '.join(UNMAPPED):>22}")

    covered = {q for qs in FACTOR_TO_QUESTIONS.values() for q in qs}
    missing = [q for q in QUESTION_LABEL if q not in covered and q not in UNMAPPED]
    if missing:
        print(f"\n! questions neither mapped nor declared unmapped: {missing}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(render(tally) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
