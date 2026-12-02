"""Rich CLI interface for ClauseLens."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from clauselens.config import SAMPLES_DIR, GenAIMode
from clauselens.pipeline import ClauseLensPipeline
from clauselens.schemas import DocumentAnalysisReport, DocumentComparisonReport

console = Console()

RISK_STYLE = {
    "LOW": "bold green",
    "MEDIUM": "bold yellow",
    "HIGH": "bold red",
    "CRITICAL": "bold white on red",
}


def _resolve_input_path(target: str) -> Path:
    path = Path(target)
    if path.is_file():
        return path
    sample_candidate = SAMPLES_DIR / target
    if sample_candidate.is_file():
        return sample_candidate
    raise FileNotFoundError(f"Could not find file or sample '{target}'.")


def _print_analysis(report: DocumentAnalysisReport, verbose: bool = False) -> None:
    m = report.metrics
    g = report.genai_usage
    risk_badge = RISK_STYLE.get(m.overall_risk_level, "bold")

    header = (
        f"[bold]Document:[/bold] {report.document_name}\n"
        f"[bold]Overall Risk:[/bold] [{risk_badge}]{m.overall_risk_score}/100 ({m.overall_risk_level})[/{risk_badge}]   "
        f"[bold]Clauses:[/bold] {m.total_clauses}   [bold]Words:[/bold] {m.total_words}   "
        f"[bold]Avg Readability:[/bold] Grade {m.avg_readability_grade}   "
        f"[bold]Passive Voice:[/bold] {m.passive_voice_pct}%\n"
        f"[bold]Classifier 5-Fold CV:[/bold] Accuracy {m.classifier_cv_accuracy:.1%} | Macro-F1 {m.classifier_cv_macro_f1:.1%}\n"
        f"[bold]Workload Split:[/bold] [cyan]{g.nlp_workload_pct:.1f}% Classic NLP[/cyan] / "
        f"[magenta]{g.genai_workload_pct:.1f}% Bounded GenAI[/magenta] "
        f"({g.clauses_sent_to_genai}/{g.total_clauses} flagged clauses, backend={g.backend_used})"
    )
    if g.fallback_reason:
        header += f"\n[yellow]Note:[/yellow] {g.fallback_reason}"

    console.print(Panel(header, title="ClauseLens NLP Analysis Summary", border_style="cyan"))

    if g.executive_tldr:
        console.print(Panel(g.executive_tldr, title="Executive TL;DR (Bounded Brief)", border_style="magenta"))

    if report.missing_protections:
        miss_lines = "\n".join(
            f"- [{ 'red' if mp.importance == 'HIGH' else 'yellow' }]{mp.importance}[/] [bold]{mp.category}[/bold]: {mp.reason}"
            for mp in report.missing_protections
        )
        console.print(Panel(miss_lines, title="Missing Standard Protections", border_style="yellow"))

    table = Table(title="Clause-by-Clause NLP Classification & Risk Breakdown", box=box.ROUNDED, show_lines=True)
    table.add_column("ID", style="bold", width=5)
    table.add_column("Section", width=24)
    table.add_column("Category (Conf)", width=24)
    table.add_column("Modality", width=13)
    table.add_column("Risk", width=13)
    table.add_column("Asymmetry", width=18)
    table.add_column("NLP Triggers & Entities", width=36)

    for c in report.clauses:
        r_style = RISK_STYLE.get(c.risk.level, "")
        trigger_text = "; ".join(t.label for t in c.risk.triggers[:2]) or "None"
        ent_bits = []
        if c.nlp_features.deadlines:
            ent_bits.append("Deadlines: " + ", ".join(c.nlp_features.deadlines[:2]))
        if c.nlp_features.monetary_terms:
            ent_bits.append("Caps/Fees: " + ", ".join(c.nlp_features.monetary_terms[:2]))
        if not ent_bits and c.nlp_features.entities:
            ent_bits.append("NER: " + ", ".join(f"{e.text} ({e.label})" for e in c.nlp_features.entities[:2]))
        details = trigger_text
        if ent_bits:
            details += "\n[dim]" + " | ".join(ent_bits) + "[/dim]"

        table.add_row(
            c.span.clause_id,
            c.span.section_title[:36],
            f"{c.classification.category}\n[dim]({c.classification.confidence:.0%}, playbook {c.classification.playbook_match_score:.0%})[/dim]",
            c.nlp_features.primary_modality,
            f"[{r_style}]{c.risk.score} ({c.risk.level})[/{r_style}]",
            c.risk.asymmetry,
            details,
        )
    console.print(table)

    briefed = [c for c in report.clauses if c.genai_brief is not None]
    if briefed:
        for c in briefed:
            assert c.genai_brief is not None
            body = (
                f"[bold]Category:[/bold] {c.classification.category} | "
                f"[bold]Risk:[/bold] {c.risk.score}/100 ({c.risk.level}) | "
                f"[bold]Backend:[/bold] {c.genai_brief.backend_used}\n"
                f"[bold]Extractive Key Sentence (TextRank):[/bold] [dim]{c.risk.extractive_summary}[/dim]\n"
                f"[bold]Plain-English Brief:[/bold] {c.genai_brief.plain_english}\n"
                f"[bold cyan]Suggested Question:[/bold cyan] {c.genai_brief.review_question}"
            )
            console.print(Panel(body, title=f"{c.span.clause_id}: {c.span.section_title}", border_style="red" if c.risk.score >= 52 else "yellow"))

    if verbose:
        console.print(f"\n[bold]Top Document Keyphrases:[/bold] {', '.join(report.top_keyphrases)}")
        for topic in report.topics:
            console.print(
                f"  • Topic {topic.cluster_id} ({topic.label}): "
                f"[{', '.join(topic.top_terms)}] -> Clauses {', '.join(topic.clause_ids)}"
            )


def _print_comparison(comp: DocumentComparisonReport) -> None:
    console.print(
        Panel(
            f"[bold]{comp.doc_a_name}[/bold] (Risk {comp.doc_a_risk_score}/100) vs "
            f"[bold]{comp.doc_b_name}[/bold] (Risk {comp.doc_b_risk_score}/100)\n"
            f"[bold]Overall TF-IDF Cosine Similarity:[/bold] {comp.overall_similarity:.1%}",
            title="Document Clause Comparison",
            border_style="cyan",
        )
    )
    table = Table(box=box.ROUNDED, show_lines=True)
    table.add_column("Doc A Clause", width=26)
    table.add_column("Matched Doc B Clause", width=26)
    table.add_column("Cosine Sim", width=11)
    table.add_column("Risk Delta (A-B)", width=15)
    table.add_column("Status", width=12)

    for pair in comp.alignments:
        b_label = f"{pair.clause_b_id}: {pair.clause_b_title}" if pair.clause_b_id else "—"
        delta_str = f"{pair.risk_delta:+d}" if pair.clause_b_id else "—"
        table.add_row(
            f"{pair.clause_a_id}: {pair.clause_a_title[:24]} ({pair.clause_a_risk})",
            b_label[:30],
            f"{pair.similarity_score:.2f}",
            delta_str,
            pair.status,
        )
    console.print(table)
    if comp.only_in_b:
        console.print("[bold]Clauses only present in Doc B:[/bold]")
        for item in comp.only_in_b:
            console.print(f"  • {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clauselens",
        description="Contract & Policy Clause Analyzer (~90% classic NLP + ~10% bounded GenAI).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze_p = sub.add_parser("analyze", help="Analyze a contract or policy file.")
    analyze_p.add_argument("target", help="Path to .txt/.md/.docx/.pdf file or sample filename in data/samples/")
    analyze_p.add_argument(
        "--genai-mode",
        choices=["auto", "offline", "groq", "gemini", "openai", "off"],
        default="auto",
        help="Bounded GenAI backend mode (default: auto).",
    )
    analyze_p.add_argument(
        "--max-genai-clauses",
        type=int,
        default=3,
        help="Max flagged clauses passed to GenAI (0-10, default: 3).",
    )
    analyze_p.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON report.")
    analyze_p.add_argument("--verbose", action="store_true", help="Print NMF topics and document keyphrases.")

    compare_p = sub.add_parser("compare", help="Compare two contracts or policies via TF-IDF similarity.")
    compare_p.add_argument("doc_a", help="Path or sample name for Document A")
    compare_p.add_argument("doc_b", help="Path or sample name for Document B")

    sub.add_parser("samples", help="List built-in sample contracts and policies.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "samples":
        files = sorted(SAMPLES_DIR.glob("*")) if SAMPLES_DIR.is_dir() else []
        for f in files:
            console.print(f"• [bold]{f.name}[/bold] ({f})")
        return 0

    if args.command == "analyze":
        path = _resolve_input_path(args.target)
        mode: GenAIMode = args.genai_mode
        pipeline = ClauseLensPipeline.with_mode(
            genai_mode=mode,
            max_genai_clauses=args.max_genai_clauses,
        )
        report = pipeline.analyze_file(path)
        _print_analysis(report, verbose=args.verbose)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            console.print(f"\n[green]Saved JSON report to {args.json_out}[/green]")
        return 0

    if args.command == "compare":
        path_a = _resolve_input_path(args.doc_a)
        path_b = _resolve_input_path(args.doc_b)
        pipeline = ClauseLensPipeline.with_mode(genai_mode="off")
        comp = pipeline.compare_texts(
            path_a.read_text(encoding="utf-8"),
            path_a.name,
            path_b.read_text(encoding="utf-8"),
            path_b.name,
        )
        _print_comparison(comp)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
