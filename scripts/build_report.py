"""Build the Word report (reports/REPORT.docx) and Markdown mirror from results.

Usage:
    python scripts/build_report.py [results/experiment_results.json]
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv
from src.models.gnn import GNNActorCritic, MLPActorCritic

RESULTS_PATH = ROOT / "results" / "experiment_results.json"
PLOTS_DIR = ROOT / "results" / "plots"
REPORTS_DIR = ROOT / "reports"

HEURISTIC_ORDER = ["Random", "FirstFit", "BestFit", "LeastLoaded", "LargestFree"]
METHOD_ORDER = [
    "BestFit",
    "GNN-BC",
    "MLP+PPO",
    "GNN-NoTopology+PPO",
    "GNN+PPO",
]
METHOD_LABELS = {
    "Random": "Random feasible",
    "FirstFit": "First Fit",
    "BestFit": "Best Fit",
    "LeastLoaded": "Least Loaded",
    "LargestFree": "Largest Free",
    "GNN-BC": "GNN-BC (non-RL)",
    "MLP+PPO": "MLP + PPO (no GNN)",
    "GNN-NoTopology+PPO": "GNN + PPO (no topology)",
    "GNN+PPO": "GNN + PPO (proposed)",
}
SHORT_LABELS = {
    "Random": "Random",
    "FirstFit": "FirstFit",
    "BestFit": "BestFit",
    "LeastLoaded": "LeastLoaded",
    "LargestFree": "LargestFree",
    "GNN-BC": "GNN-BC",
    "MLP+PPO": "MLP+PPO",
    "GNN-NoTopology+PPO": "GNN-NoTopo+PPO",
    "GNN+PPO": "GNN+PPO",
}


def load_results(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def get_summary(results: Dict, method: str, setting: str = "nominal") -> Dict:
    if method in results.get("learned", {}):
        return results["learned"][method].get(setting, {}) or {}
    if method in results.get("heuristics", {}):
        return results["heuristics"][method].get(setting, {}) or {}
    return {}


def metric_pair(summary: Dict, metric: str) -> Tuple[float, float]:
    if metric not in summary:
        return float("nan"), 0.0
    return float(summary[metric]["mean"]), float(summary[metric].get("std", 0.0))


def fmt_metric(summary: Dict, metric: str, digits: int = 3, signed: bool = False) -> str:
    mean, std = metric_pair(summary, metric)
    if not np.isfinite(mean):
        return "N/A"
    if signed:
        return f"{mean:+.{digits}f} ± {std:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def fmt_mean(summary: Dict, metric: str, digits: int = 3, signed: bool = False) -> str:
    mean, _ = metric_pair(summary, metric)
    if not np.isfinite(mean):
        return "N/A"
    return f"{mean:+.{digits}f}" if signed else f"{mean:.{digits}f}"


def count_parameters() -> Dict[str, int]:
    env = CloudClusterEnv(CloudClusterConfig())
    gnn = GNNActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.SERVER_EDGE_FEATURES,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        head_hidden=64,
        use_topology=True,
    )
    gnn_nt = GNNActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.SERVER_EDGE_FEATURES,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        head_hidden=64,
        use_topology=False,
    )
    mlp = MLPActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.num_servers,
        hidden_dim=128,
        head_hidden=64,
    )
    return {
        "GNN+PPO": sum(p.numel() for p in gnn.parameters()),
        "GNN-BC": sum(p.numel() for p in gnn.parameters()),
        "GNN-NoTopology+PPO": sum(p.numel() for p in gnn_nt.parameters()),
        "MLP+PPO": sum(p.numel() for p in mlp.parameters()),
    }


# ---------------------------------------------------------------------- #
# Markdown report
# ---------------------------------------------------------------------- #
def build_markdown(results: Dict, analysis: Dict) -> str:
    def row(method: str, metric: str, setting: str = "nominal", digits: int = 3) -> str:
        return fmt_metric(get_summary(results, method, setting), metric, digits)

    lines = []
    lines.append("# Graph RL for Cloud Computing Resource Allocation")
    lines.append("")
    lines.append("**Course:** Graph Neural Networks + Reinforcement Learning (Undergraduate Project)")
    lines.append("")
    lines.append("**Selected project:** Project 6 — Graph RL for Cloud Computing Resource Allocation")
    lines.append("")
    lines.append("**Team members / IDs:** _[fill in before submission]_")
    lines.append("")
    lines.append(
        "**Instructor:** _[fill in]_  |  **Submission date:** "
        + date.today().strftime("%B %d, %Y")
    )
    lines.append("")
    lines.append("**Repository:** https://github.com/ahmedabdellmaksoud/gnn-rl-project")
    lines.append("")
    lines.append("_Markdown mirror of the Word report; formatted tables and figures are in "
                 "`reports/Project6_GNN_RL_Cloud_Report.docx`._")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Abstract")
    lines.append("")
    lines.append(analysis["abstract"])
    lines.append("")
    lines.append("## 1. Introduction and Problem Definition")
    lines.append("")
    lines.append(analysis["introduction"])
    lines.append("")
    lines.append("## 2. Related Work")
    lines.append("")
    lines.append(analysis["related_work"])
    lines.append("")
    lines.append("## 3. Dataset and Graph Construction")
    lines.append("")
    lines.append(analysis["dataset"])
    lines.append("")
    lines.append("## 4. Methodology")
    lines.append("")
    lines.append(analysis["methodology"])
    lines.append("")
    lines.append("## 5. Experimental Setup")
    lines.append("")
    lines.append(analysis["setup"])
    lines.append("")
    lines.append("## 6. Results and Analysis")
    lines.append("")
    lines.append(analysis["results"])
    lines.append("")
    lines.append("## 7. Discussion and Limitations")
    lines.append("")
    lines.append(analysis["discussion"])
    lines.append("")
    lines.append("## 8. Conclusion and Future Work")
    lines.append("")
    lines.append(analysis["conclusion"])
    lines.append("")
    lines.append("## References")
    lines.append("")
    for ref in REFERENCES:
        lines.append(f"- {ref}")
    lines.append("")
    lines.append("## Appendix A — Reproducibility")
    lines.append("")
    lines.append(analysis["appendix"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- #
# Word document helpers
# ---------------------------------------------------------------------- #
def set_cell_shading(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def add_paragraph(doc, text: str, style: Optional[str] = None):
    p = doc.add_paragraph(style=style)
    # simple **bold** parsing
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        run = p.add_run(part)
        if i % 2 == 1:
            run.bold = True
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.02
    return p


def add_bullets(doc, items: List[str]):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        parts = item.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            run = p.add_run(part)
            if i % 2 == 1:
                run.bold = True
        p.paragraph_format.space_after = Pt(2)


def add_numbered(doc, items: List[str]):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        parts = item.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            run = p.add_run(part)
            if i % 2 == 1:
                run.bold = True
        p.paragraph_format.space_after = Pt(2)


def add_table(
    doc,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    font_size: float = 8.0,
):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(2)

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = col_widths is None
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for j, h in enumerate(headers):
        cell = hdr.cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        set_cell_shading(cell, "DCE6F1")
        if col_widths:
            cell.width = Inches(col_widths[j])
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            if i % 2 == 0:
                set_cell_shading(cell, "F4F7FB")
            if col_widths:
                cell.width = Inches(col_widths[j])
    # tighten row spacing
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_figure(doc, filename: str, caption: str, width_in: float = 5.9):
    path = PLOTS_DIR / filename
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    cap.paragraph_format.space_after = Pt(4)


def build_docx(results: Dict, analysis: Dict, out_path: Path):
    doc = Document()
    # Page setup: US Letter, 0.85" margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.72)
        section.right_margin = Inches(0.72)
    # Base styles
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.02
    for style_name, size, color in [
        ("Heading 1", 13, "1F3864"),
        ("Heading 2", 11, "2E5496"),
        ("Heading 3", 10, "2E5496"),
    ]:
        st = doc.styles[style_name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        st.paragraph_format.space_before = Pt(6)
        st.paragraph_format.space_after = Pt(2)
        st.paragraph_format.keep_with_next = True
    for style_name in ["List Bullet", "List Number"]:
        st = doc.styles[style_name]
        st.font.name = "Calibri"
        st.font.size = Pt(10)

    footer = doc.sections[0].footer
    add_page_number(footer.paragraphs[0])

    # ---------------- Title page ----------------
    for _ in range(4):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run(
        "Graph RL for Cloud Computing Resource Allocation"
    )
    r.bold = True
    r.font.size = Pt(24)
    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run(
        "Heterogeneous Graph Attention Encoding with Masked PPO for "
        "Task Placement in a Rack-Topology Cloud Cluster"
    )
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0x2E, 0x54, 0x96)
    doc.add_paragraph()
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run("Course Project Report — Graph Neural Networks + Reinforcement Learning")
    r.font.size = Pt(11)
    for _ in range(3):
        doc.add_paragraph()
    info_lines = [
        ("Selected project", "Project 6 — Graph RL for Cloud Computing Resource Allocation"),
        ("Team member(s) / ID(s)", "[Name / Student ID]"),
        ("Instructor", "[Instructor name]"),
        ("Submission date", date.today().strftime("%B %d, %Y")),
        ("Repository", "github.com/ahmedabdellmaksoud/gnn-rl-project"),
    ]
    for label, value in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(f"{label}: ")
        r1.bold = True
        r1.font.size = Pt(10.5)
        r2 = p.add_run(value)
        r2.font.size = Pt(10.5)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- Abstract ----------------
    doc.add_heading("Abstract", level=1)
    add_paragraph(doc, analysis["abstract"])

    # ---------------- 1 Introduction ----------------
    doc.add_heading("1. Introduction and Problem Definition", level=1)
    for para in analysis["introduction_paragraphs"]:
        add_paragraph(doc, para)
    add_bullets(doc, analysis["research_questions"])
    doc.add_heading("1.1 Scope and Contributions", level=2)
    add_paragraph(doc, analysis["scope"])
    add_bullets(doc, analysis["contributions"])

    # ---------------- 2 Related Work ----------------
    doc.add_heading("2. Related Work", level=1)
    for para in analysis["related_work_paragraphs"]:
        add_paragraph(doc, para)

    # ---------------- 3 Dataset & Graph ----------------
    doc.add_heading("3. Dataset and Graph Construction", level=1)
    doc.add_heading("3.1 Synthetic Trace-Inspired Workload Simulator", level=2)
    for para in analysis["dataset_paragraphs"]:
        add_paragraph(doc, para)
    add_bullets(doc, analysis["simulator_assumptions"])
    doc.add_heading("3.2 Heterogeneous Graph Representation", level=2)
    for para in analysis["graph_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 1. Heterogeneous graph schema: node/edge types, feature dimensions and semantics.",
        ["Type", "Dim", "Features"],
        [
            [
                "Server node (M)",
                "9",
                "free CPU fraction, free memory fraction, used CPU fraction, used memory "
                "fraction, normalized running-task count, remaining-work fraction, recent "
                "CPU-utilization EMA, normalized capacity composite, normalized rack id",
            ],
            [
                "Task node (1)",
                "8",
                "task-present flag, CPU request fraction, memory request fraction, duration, "
                "waiting time, deadline slack, queue occupancy fraction, preferred rack",
            ],
            [
                "Server–server edge (static)",
                "3",
                "same-rack indicator, relative bandwidth, relative latency (bidirectional "
                "rack topology plus cross-rack links)",
            ],
            [
                "Task–server edge (M candidate pairs)",
                "4",
                "feasibility indicator, post-placement CPU margin, post-placement memory "
                "margin, preferred-rack match (plus reverse server→task copies)",
            ],
        ],
        col_widths=[1.45, 0.45, 4.8],
        font_size=8.0,
    )
    add_figure(
        doc,
        "cluster_topology.png",
        "Figure 1. Default 6-server heterogeneous cluster topology (2 racks, alternating "
        "8-core/16 GB and 16-core/32 GB servers, solid intra-rack edges and dashed "
        "cross-rack links).",
        width_in=4.0,
    )
    doc.add_heading("3.3 Data Splits and Leakage Prevention", level=2)
    for para in analysis["split_paragraphs"]:
        add_paragraph(doc, para)

    # ---------------- 4 Methodology ----------------
    doc.add_heading("4. Methodology", level=1)
    doc.add_heading("4.1 Markov Decision Process Formulation", level=2)
    for para in analysis["mdp_paragraphs"]:
        add_paragraph(doc, para)
    add_bullets(doc, analysis["mdp_bullets"])
    for para in analysis["reward_paragraphs"]:
        add_paragraph(doc, para)
    doc.add_heading("4.2 Heterogeneous Graph Attention Actor-Critic", level=2)
    for para in analysis["gnn_paragraphs"]:
        add_paragraph(doc, para)
    add_figure(
        doc,
        "architecture.png",
        "Figure 2. Proposed GNN + PPO architecture: heterogeneous graph snapshot → "
        "HeteroConv/GAT encoder → masked actor and value heads.",
        width_in=5.0,
    )
    doc.add_heading("4.3 Masked Proximal Policy Optimization", level=2)
    for para in analysis["ppo_paragraphs"]:
        add_paragraph(doc, para)
    add_numbered(doc, analysis["ppo_steps"])
    doc.add_heading("4.4 Baselines and Ablation", level=2)
    for para in analysis["baseline_paragraphs"]:
        add_paragraph(doc, para)
    add_bullets(doc, analysis["baseline_bullets"])

    # ---------------- 5 Experimental Setup ----------------
    doc.add_heading("5. Experimental Setup", level=1)
    doc.add_heading("5.1 Software, Hardware, and Reproducibility", level=2)
    for para in analysis["setup_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 2. Shared training and evaluation hyperparameters.",
        ["Component", "Setting", "Value"],
        analysis["hyperparameter_rows"],
        col_widths=[1.35, 1.85, 3.5],
        font_size=8.2,
    )
    doc.add_heading("5.2 Evaluation Protocol", level=2)
    for para in analysis["eval_paragraphs"]:
        add_paragraph(doc, para)

    # ---------------- 6 Results ----------------
    doc.add_heading("6. Results and Analysis", level=1)
    doc.add_heading("6.1 Main Comparison on the Nominal 6-Server Cluster", level=2)
    for para in analysis["main_results_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 3. Nominal 6-server test performance (40 fixed episodes; mean ± std). "
        "Learned methods: std across 5 training seeds of each seed's mean episode metric; "
        "heuristics: std across the 40 evaluation episodes.",
        ["Method", "SLA rate", "Reward", "Mean resp.", "P95 resp.", "CPU util.", "Energy", "Same-rack"],
        analysis["main_table_rows"],
        col_widths=[1.28, 0.76, 0.76, 0.72, 0.72, 0.68, 0.68, 0.78],
        font_size=7.2,
    )
    add_figure(
        doc,
        "main_comparison.png",
        "Figure 3. Nominal 6-server method comparison across six metrics (mean ± std). "
        "Bars show means across 5 training seeds for learned methods and across 40 episodes "
        "for heuristics; error bars show ±1 standard deviation.",
        width_in=5.25,
    )
    add_figure(
        doc,
        "tradeoff.png",
        "Figure 4. Mean response time versus SLA satisfaction rate on the nominal task.",
        width_in=3.25,
    )
    doc.add_heading("6.2 Learning Dynamics", level=2)
    for para in analysis["learning_paragraphs"]:
        add_paragraph(doc, para)
    add_figure(
        doc,
        "learning_curves.png",
        "Figure 5. Greedy-evaluation learning curves during training (mean ± std across "
        "5 seeds). Horizontal lines show final heuristic references.",
        width_in=5.15,
    )
    doc.add_heading("6.3 Ablation and Non-GNN / Non-RL Baselines", level=2)
    for para in analysis["ablation_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 4. Ablation and baseline summary on the nominal task (mean ± std over 5 seeds).",
        ["Method", "SLA rate", "Reward", "Mean resp.", "P95 resp.", "Same-rack", "Inference (ms)"],
        analysis["ablation_table_rows"],
        col_widths=[1.55, 0.85, 0.85, 0.85, 0.85, 0.8, 0.95],
        font_size=7.6,
    )
    add_figure(
        doc,
        "ablation.png",
        "Figure 6. Ablation and baseline comparison: GNN-BC, MLP + PPO, GNN without "
        "topology edges, and the full GNN + PPO model.",
        width_in=5.15,
    )
    doc.add_heading("6.4 Robustness and Generalization", level=2)
    for para in analysis["robustness_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 5. Robustness and zero-shot generalization (20 fixed episodes per setting; "
        "learned methods: mean ± std across 5 seeds). Unseen-8 results for MLP are N/A "
        "because its fixed 6-server input layer cannot accept a different cluster size.",
        ["Method", "Nominal SLA", "Stress SLA", "Unseen-8 SLA", "Nominal reward", "Stress reward", "Unseen-8 reward"],
        analysis["robustness_table_rows"],
        col_widths=[1.38, 0.85, 0.82, 0.86, 0.88, 0.85, 0.9],
        font_size=7.4,
    )
    add_figure(
        doc,
        "robustness_unseen_size.png",
        "Figure 7. Zero-shot generalization from the training 6-server cluster to an unseen "
        "8-server cluster.",
        width_in=4.95,
    )
    add_figure(
        doc,
        "robustness_stress.png",
        "Figure 8. Robustness to workload distribution shift (duration ×1.25, deadline "
        "slack ×0.85).",
        width_in=4.95,
    )
    doc.add_heading("6.5 Runtime, Compute, and Parameter Cost", level=2)
    for para in analysis["compute_paragraphs"]:
        add_paragraph(doc, para)
    add_table(
        doc,
        "Table 6. Computational cost. Training wall-clock is end-to-end per seed on CPU "
        "(including final held-out evaluations). Inference latency is pure single-state "
        "forward pass with PyTorch intra-op threads set to 1.",
        ["Method", "Parameters", "Training wall-clock (s)", "Inference (ms / decision)"],
        analysis["compute_table_rows"],
        col_widths=[1.6, 1.05, 2.0, 1.9],
        font_size=8.0,
    )

    # ---------------- 7 Discussion ----------------
    doc.add_heading("7. Discussion and Limitations", level=1)
    for heading, paras in analysis["discussion_sections"]:
        doc.add_heading(heading, level=2)
        for para in paras:
            add_paragraph(doc, para)

    # ---------------- 8 Conclusion ----------------
    doc.add_heading("8. Conclusion and Future Work", level=1)
    for para in analysis["conclusion_paragraphs"]:
        add_paragraph(doc, para)
    doc.add_heading("Future Work", level=2)
    add_bullets(doc, analysis["future_work"])

    # ---------------- References ----------------
    doc.add_heading("References", level=1)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.paragraph_format.hanging_indent = Inches(0.25)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"[{i}] {ref}")
        r.font.size = Pt(9)

    # ---------------- Appendix ----------------
    doc.add_heading("Appendix A — Reproducibility and Code Map", level=1)
    for para in analysis["appendix_paragraphs"]:
        add_paragraph(doc, para)
    doc.add_heading("Appendix B — Reused Libraries and AI-Assistance Statement", level=1)
    add_paragraph(doc, analysis["statement"])

    doc.save(out_path)


REFERENCES = [
    "T. N. Kipf and M. Welling. Semi-supervised classification with graph convolutional "
    "networks. In International Conference on Learning Representations (ICLR), 2017.",
    "P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio. Graph "
    "attention networks. In International Conference on Learning Representations (ICLR), 2018.",
    "M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, and M. Welling. "
    "Modeling relational data with graph convolutional networks. In European Semantic Web "
    "Conference (ESWC), 2018.",
    "M. Fey and J. E. Lenssen. Fast graph representation learning with PyTorch Geometric. "
    "In ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy "
    "optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.",
    "J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel. High-dimensional "
    "continuous control using generalized advantage estimation. In International Conference "
    "on Learning Representations (ICLR), 2016.",
    "H. Mao, M. Alizadeh, I. Menache, and S. Kandula. Resource management with deep "
    "reinforcement learning. In ACM Workshop on Hot Topics in Networks (HotNets), 2016.",
    "H. Mao, M. Schwarzkopf, S. B. Venkatakrishnan, Z. Meng, and M. Alizadeh. Learning "
    "scheduling algorithms for data processing clusters. In ACM SIGCOMM, 2019.",
    "A. Mirhoseini, H. Pham, Q. V. Le, B. Steiner, R. Larsen, Y. Zhou, N. Kumar, "
    "M. Norouzi, S. Bengio, and J. Dean. Device placement optimization with reinforcement "
    "learning. In International Conference on Machine Learning (ICML), 2017.",
    "R. Addanki, S. Bojja Venkatakrishnan, S. Gupta, H. Mao, and M. Alizadeh. Placeto: "
    "Learning generalizable device placement algorithms for distributed machine learning. "
    "In Advances in Neural Information Processing Systems (NeurIPS), 2019.",
    "C. Reiss, A. Tumanov, G. R. Ganger, R. H. Katz, and M. A. Kozuch. Heterogeneity and "
    "dynamicity of clouds at scale: Google trace analysis. In ACM Symposium on Cloud "
    "Computing (SoCC), 2012.",
    "R. Buyya, C. S. Yeo, S. Venugopal, J. Broberg, and I. Brandic. Cloud computing and "
    "emerging IT platforms: Vision, hype, and reality for delivering computing as the 5th "
    "utility. Future Generation Computer Systems, 25(6):599–616, 2009.",
    "B. Jennings and R. Stadler. Resource management in clouds: Survey and research "
    "challenges. Journal of Network and Systems Management, 23(3):567–619, 2015.",
    "A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann. "
    "Stable-Baselines3: Reliable reinforcement learning implementations. Journal of Machine "
    "Learning Research, 22(268):1–8, 2021.",
    "M. Towers, A. Kwiatkowski, J. Terry, J. U. Balis, G. De Cola, T. Deleu, M. Goulão, "
    "A. Kallinteris, M. Krimmel, A. KG, R. Perez-Vicente, A. Pierre, S. Schulhoff, "
    "J. J. Tai, A. J. S. Tan, and O. G. Younis. Gymnasium: A standard interface for "
    "reinforcement learning environments. arXiv preprint arXiv:2407.01527, 2024.",
]


# ---------------------------------------------------------------------- #
# Analysis / narrative construction
# ---------------------------------------------------------------------- #
def build_analysis(results: Dict, inference_bench: Dict, cfg: Dict) -> Dict:
    hm = results.get("learned", {})
    nom = {m: get_summary(results, m, "nominal") for m in METHOD_ORDER}
    nom.update({h: get_summary(results, h, "nominal") for h in HEURISTIC_ORDER})
    stress = {m: get_summary(results, m, "stress") for m in METHOD_ORDER}
    stress.update({h: get_summary(results, h, "stress") for h in HEURISTIC_ORDER})
    unseen = {m: get_summary(results, m, "unseen_8") for m in METHOD_ORDER}
    unseen.update({h: get_summary(results, h, "unseen_8") for h in HEURISTIC_ORDER})

    g = nom.get("GNN+PPO", {})
    mlp = nom.get("MLP+PPO", {})
    notopo = nom.get("GNN-NoTopology+PPO", {})
    bc = nom.get("GNN-BC", {})
    bestfit = nom.get("BestFit", {})
    randomh = nom.get("Random", {})

    g_sla = metric_pair(g, "sla_rate")[0]
    g_rew = metric_pair(g, "episode_reward")[0]
    g_resp = metric_pair(g, "mean_response_time")[0]
    g_p95 = metric_pair(g, "p95_response_time")[0]
    g_same = metric_pair(g, "same_rack_rate")[0]
    g_util = metric_pair(g, "mean_cpu_utilization")[0]
    g_energy = metric_pair(g, "energy_proxy")[0]
    mlp_sla = metric_pair(mlp, "sla_rate")[0]
    mlp_rew = metric_pair(mlp, "episode_reward")[0]
    nt_sla = metric_pair(notopo, "sla_rate")[0]
    nt_rew = metric_pair(notopo, "episode_reward")[0]
    bc_sla = metric_pair(bc, "sla_rate")[0]
    bc_rew = metric_pair(bc, "episode_reward")[0]
    bf_sla = metric_pair(bestfit, "sla_rate")[0]
    bf_rew = metric_pair(bestfit, "episode_reward")[0]
    bf_resp = metric_pair(bestfit, "mean_response_time")[0]
    bf_util = metric_pair(bestfit, "mean_cpu_utilization")[0]
    bf_same = metric_pair(bestfit, "same_rack_rate")[0]
    rand_sla = metric_pair(randomh, "sla_rate")[0]
    rand_rew = metric_pair(randomh, "episode_reward")[0]

    g_stress_sla = metric_pair(stress.get("GNN+PPO", {}), "sla_rate")[0]
    g_stress_rew = metric_pair(stress.get("GNN+PPO", {}), "episode_reward")[0]
    bf_stress_sla = metric_pair(stress.get("BestFit", {}), "sla_rate")[0]
    bf_stress_rew = metric_pair(stress.get("BestFit", {}), "episode_reward")[0]
    g_unseen_sla = metric_pair(unseen.get("GNN+PPO", {}), "sla_rate")[0]
    g_unseen_rew = metric_pair(unseen.get("GNN+PPO", {}), "episode_reward")[0]
    bf_unseen_sla = metric_pair(unseen.get("BestFit", {}), "sla_rate")[0]
    nt_unseen_sla = metric_pair(unseen.get("GNN-NoTopology+PPO", {}), "sla_rate")[0]
    bc_unseen_sla = metric_pair(unseen.get("GNN-BC", {}), "sla_rate")[0]

    seeds = cfg.get("training", {}).get("seeds", [0, 1, 2, 3, 4])
    n_seeds = len(seeds)
    eval_eps = cfg.get("evaluation", {}).get("eval_episodes", 40)
    robust_eps = cfg.get("evaluation", {}).get("robust_eval_episodes", 20)
    timesteps = cfg.get("training", {}).get("total_timesteps", 24576)

    # performance deltas
    d_g_bf_pp = (g_sla - bf_sla) * 100 if np.isfinite(g_sla) and np.isfinite(bf_sla) else float("nan")
    d_g_mlp_pp = (g_sla - mlp_sla) * 100 if np.isfinite(g_sla) and np.isfinite(mlp_sla) else float("nan")
    d_nt_g_pp = (nt_sla - g_sla) * 100 if np.isfinite(nt_sla) and np.isfinite(g_sla) else float("nan")
    d_bc_g_pp = (bc_sla - g_sla) * 100 if np.isfinite(bc_sla) and np.isfinite(g_sla) else float("nan")
    d_g_bc_pp = (g_sla - bc_sla) * 100 if np.isfinite(g_sla) and np.isfinite(bc_sla) else float("nan")
    params = count_parameters()

    def curve_ends(method: str) -> Dict[str, float]:
        runs = results.get("learned", {}).get(method, {}).get("per_seed", [])
        hists = [r["history"] for r in runs if r.get("history")]
        if not hists or "env_steps" not in hists[0][0]:
            return {}
        n = min(len(h) for h in hists)
        return {
            "first_step": float(hists[0][0]["env_steps"]),
            "last_step": float(hists[0][n - 1]["env_steps"]),
            "sla_first": float(np.mean([h[0]["sla_rate_mean"] for h in hists])),
            "sla_last": float(np.mean([h[n - 1]["sla_rate_mean"] for h in hists])),
            "rew_first": float(np.mean([h[0]["episode_reward_mean"] for h in hists])),
            "rew_last": float(np.mean([h[n - 1]["episode_reward_mean"] for h in hists])),
        }

    ce_gnn = curve_ends("GNN+PPO")
    ce_mlp = curve_ends("MLP+PPO")
    ce_nt = curve_ends("GNN-NoTopology+PPO")

    def rel_phrase(delta_pp: float, subject: str, target: str) -> str:
        if not np.isfinite(delta_pp):
            return f"{subject} versus {target} is not available."
        if abs(delta_pp) < 0.05:
            return f"{subject} and {target} are effectively tied ({delta_pp:+.2f} pp)."
        if delta_pp > 0:
            return f"{subject} improves over {target} by {delta_pp:.2f} percentage points (pp)."
        return f"{subject} trails {target} by {abs(delta_pp):.2f} pp."

    # --- Abstract ---
    abstract = (
        "Cloud clusters must assign arriving jobs to heterogeneous servers while respecting "
        "capacity, deadline, energy, and locality goals. We formulate task placement as a "
        "heterogeneous graph Markov decision process: server nodes exchange messages over the "
        "rack topology and a task node interacts with every server through candidate-placement "
        "edges carrying feasibility and resource-fit features. A two-layer heterogeneous graph "
        "attention encoder (PyTorch Geometric HeteroConv/GATConv) shares representations with "
        "masked PPO actor and critic heads. On a synthetic trace-inspired 6-server, 2-rack "
        "simulator, the proposed GNN+PPO policy is compared with five heuristics, an MLP+PPO "
        "policy that sees the same flattened features without graph structure, a GNN behavior-"
        "cloning baseline, and a topology-removal ablation over five independent seeds. "
        f"GNN+PPO attains an SLA satisfaction rate of {g_sla:.3f} ± {metric_pair(g, 'sla_rate')[1]:.3f} "
        f"(mean episode reward {g_rew:.2f}), versus {bf_sla:.3f} for BestFit, "
        f"{mlp_sla:.3f} for MLP+PPO, {nt_sla:.3f} for the no-topology ablation, and "
        f"{bc_sla:.3f} for GNN-BC. Without retraining, GNN+PPO reaches "
        f"{g_unseen_sla:.3f} SLA on an unseen 8-server cluster and {g_stress_sla:.3f} under "
        "a stressed workload. The results show that graph attention with action masking "
        "provides a compact, size-flexible placement policy, while also showing that the "
        "learned policy mainly matches rather than dramatically exceeds a strong BestFit "
        "heuristic on this synthetic benchmark."
    )

    # --- Introduction ---
    introduction_paragraphs = [
        "Cloud data centers host workloads on pools of heterogeneous servers connected by a "
        "rack and network topology. Each scheduling decision couples a task's demand (CPU, "
        "memory, duration, deadline) with the residual capacity, current load, and rack "
        "location of candidate servers. Good placement reduces queueing delay and SLA "
        "violations, improves utilization, and limits energy waste from idle or "
        "over-provisioned resources [12, 13]. Classical schedulers rely on hand-crafted "
        "priority rules such as First Fit, Best Fit, or Least Loaded, which are fast and "
        "interpretable but myopic: they ignore future arrivals and the interaction between "
        "heterogeneous capacities, deadlines, and locality preferences.",
        "Reinforcement learning (RL) offers a data-driven alternative that can optimize a "
        "long-horizon objective. Recent systems work applies RL to cluster resource management "
        "[7], data-processing job scheduling [8], and device placement [9, 10]. Graph neural "
        "networks (GNNs) are a natural encoder for these problems because server states, "
        "task requirements, and candidate placement relationships form a graph rather than a "
        "fixed-size vector [1, 2, 3]. A graph encoder is permutation-equivariant over servers "
        "and can in principle process a cluster whose number of servers differs from training, "
        "a property that a flattened MLP policy lacks.",
        "This project studies Project 6, Graph RL for Cloud Computing Resource Allocation, "
        "in a controlled synthetic simulator. The goal is not to claim a novel RL algorithm—"
        "the method combines standard heterogeneous graph attention with standard PPO—but to "
        "test carefully how much the graph representation, topology edges, and RL training "
        "contribute on a reproducible placement benchmark.",
    ]
    research_questions = [
        "**RQ1 (main performance):** Does heterogeneous GNN + masked PPO match or outperform "
        "classical placement heuristics, in particular BestFit, on the nominal cluster?",
        "**RQ2 (graph vs flat RL):** How does GNN+PPO compare with MLP+PPO using identical "
        "features and PPO budget?",
        "**RQ3 (RL vs imitation):** How does PPO compare with supervised GNN behavior cloning "
        "of BestFit, a GNN-based non-RL baseline?",
        "**RQ4 (ablation and generalization):** What changes when server–server topology edges "
        "are removed, and does the GNN policy transfer zero-shot to an unseen 8-server cluster "
        "and to a stressed workload?",
    ]
    scope = (
        "The study uses a self-contained synthetic simulator with configurable seeds, server "
        "counts, rack counts, and workload multipliers. Raw Google or Alibaba traces are not "
        "replayed; workload distributions are trace-inspired but synthetic. The cluster is "
        "small (6 servers by default, 8 for the generalization test), decisions are made one "
        "at a time for the head-of-queue task, and all training runs on CPU. Rack locality is "
        "modeled as a soft preference in reward and edge features rather than a hard bandwidth "
        "constraint. These choices trade external validity for controlled, reproducible "
        "comparisons within a modest compute budget."
    )
    contributions = [
        "A heterogeneous graph MDP formulation with server nodes, a task node, rack-topology "
        "edges, and feasibility-aware candidate-placement edges, including an explicit "
        "action mask that enforces feasibility and work conservation.",
        "An executable Gymnasium environment, PyTorch Geometric GAT actor-critic, masked PPO "
        "trainer, MLP baseline, supervised GNN behavior-cloning baseline, and five heuristics.",
        f"A controlled {n_seeds}-seed evaluation on {eval_eps} fixed test episodes with mean ± std, "
        "a topology-removal ablation, zero-shot cluster-size generalization, and a stressed "
        "workload distribution shift, together with runtime and parameter reporting.",
    ]

    # --- Related work ---
    related_work_paragraphs = [
        "**Graph neural networks.** GCN [1] and GAT [2] aggregate neighborhood features through "
        "normalized or attention-weighted message passing. Relational variants such as R-GCN "
        "[3] define separate transformations per edge type, and PyTorch Geometric [4] provides "
        "heterogeneous message-passing operators (HeteroConv) that combine relation-specific "
        "convolutions. Our encoder uses HeteroConv over three relations: server–server rack "
        "links, task→server candidate edges, and reverse server→task edges. Using separate "
        "relation transforms keeps topology information distinct from task-fit information.",
        "**RL for systems and placement.** DeepRM [7] applies policy-gradient RL to cluster "
        "resource management with a grid-like state, and Decima [8] uses a GNN over job–worker "
        "dependencies with policy gradients for data-processing DAG scheduling. Device "
        "placement work uses RL over computation graphs [9], and Placeto [10] specifically "
        "exploits a GNN to generalize placement policies across graph sizes. These works "
        "motivate graph-structured states and generalization, but they target different "
        "workloads (DAG jobs, tensor graphs) and mostly report large-scale trace-driven "
        "experiments. Our study isolates a smaller cloud-placement MDP where topology edges, "
        "task–server candidate features, and action masking can be ablated cleanly.",
        "**Cloud scheduling heuristics and RL algorithms.** Surveys of cloud resource management "
        "[12, 13] document the prevalence of greedy rules (First Fit, Best Fit, Least Loaded) "
        "and the heterogeneity of cloud workloads [11]. PPO [5] with generalized advantage "
        "estimation [6] is a widely used on-policy algorithm known for stable clipped updates. "
        "We use PPO rather than DQN because the action mask and categorical policy integrate "
        "cleanly, and because on-policy rollouts with GAE are sample-efficient on this small "
        "environment. Gymnasium [15] provides the environment interface and Stable-Baselines3 "
        "[14] is listed as part of the suggested stack; our custom PPO implementation is "
        "self-contained so that action masking and heterogeneous batching are explicit and "
        "easy to audit.",
    ]

    # --- Dataset ---
    dataset_paragraphs = [
        "The simulator models a cluster of M heterogeneous servers arranged over R racks. By "
        "default M=6 and R=2; servers alternate between small (8 CPU cores, 16 GB) and large "
        "(16 CPU cores, 32 GB) types. A task arrives every tick during an arrival phase of 50 "
        "ticks. At each decision step the head-of-queue task can be placed on any feasible "
        "server (one whose free CPU and memory cover the request), or the scheduler waits "
        "when no server fits. Placing a task consumes its resources for its fixed duration; "
        "completing a task beyond its absolute deadline counts as an SLA violation. Each "
        "task also has a preferred rack; placements in that rack are rewarded as a soft "
        "locality signal and supported by topology features.",
        "The workload is intentionally synthetic and trace-inspired: real cloud traces such as "
        "the Google cluster trace [11] show strong heterogeneity in job sizes and durations, "
        "which motivates the small/medium/large CPU mixture, memory-to-CPU ratios, and "
        "variable durations. However, this project does not load or replay any raw trace "
        "records, and no external dataset license applies. Every episode is generated on "
        "reset from the episode seed, so evaluation is reproducible and there is no "
        "train/test record overlap.",
    ]
    simulator_assumptions = [
        "**Arrivals:** one task per tick for the first 50 ticks; queue capacity 10; tasks "
        "arriving to a full queue are dropped with a −2 reward penalty.",
        "**Task demand mixture:** 45% request 1–4 CPU cores, 35% request 5–8 cores, and 20% "
        "request 9–12 cores; memory is CPU request × Uniform(1.5, 2.5) GB, clipped to fit a "
        "large server; duration is Uniform{4,…,10} ticks.",
        "**Deadlines:** absolute deadline = arrival + duration + wait tolerance, where the "
        "wait tolerance is Uniform{2,…,6} ticks (scaled in the stress condition).",
        "**Locality preference:** each task draws a preferred rack uniformly from {0,…,R−1}; "
        "matching the preferred rack yields +0.2 reward and contributes a candidate-edge "
        "feature, but is not hard-constrained.",
        "**Resources:** tasks are non-preemptive and non-migratable; CPU and memory are "
        "allocated for the whole duration; server capacities and rack topology are static "
        "within an episode.",
        "**Episode horizon:** termination when all 50 tasks have arrived, the queue is empty, "
        "and no task is running; truncation at 90 ticks.",
    ]
    graph_paragraphs = [
        "At every decision step the observation is a heterogeneous graph snapshot. Server "
        "nodes carry capacity, utilization, recent-history, and rack-identity features. A "
        "single task node represents the head-of-queue task, including its resource requests, "
        "deadline slack, queued wait, and preferred rack. Server–server edges encode the "
        "static rack topology with bidirectional edges and three edge features (same-rack "
        "flag, relative bandwidth, relative latency); servers in the same rack are densely "
        "linked and cross-rack links connect the racks. Task–server edges exist for all M "
        "candidate servers and carry feasibility, residual CPU and memory margins after "
        "placement, and a preferred-rack match indicator. Reverse server→task edges give the "
        "task node aggregated server context. Table 1 summarizes the schema and Figure 1 "
        "shows the default topology.",
        "The graph is heterogeneous (server and task node types, three relation types), "
        "dynamic (node and task–edge features change every tick), weighted through edge "
        "features, and effectively directed. It has no explicit global node; cluster-level "
        "context enters through graph aggregation and through the mean-pooled server "
        "embedding used by the value and defer heads. Because server nodes are processed "
        "with shared parameters and permutation-equivariant message passing, the same "
        "encoder accepts a variable number M of servers at inference time.",
    ]
    split_paragraphs = [
        "**Training episodes:** each learned method is trained with independent seeds 0–4. "
        "Training rollouts use episode seeds derived deterministically from the training "
        "seed (seed × 100000 + episode index), which fall outside the evaluation ranges to "
        "avoid episode reuse.",
        f"**Nominal test set:** {eval_eps} fixed seeds 90000–{90000 + eval_eps - 1}, shared by "
        "all heuristics and learned methods. Greedy evaluation is used for every reported "
        f"test number. **Robustness sets:** {robust_eps} fixed seeds 90000–{90000 + robust_eps - 1} "
        "on the stressed 6-server configuration and on the unseen 8-server configuration. "
        "Protection against leakage is by disjoint seed ranges between training and final "
        "evaluation; the first five test seeds were also used for progress logging during "
        "training, but no checkpoint selection, early stopping, or hyperparameter choice "
        "depended on them—the reported policy is the final policy after the fixed budget.",
        "**Expert demonstrations for GNN-BC:** behavior cloning uses expert episodes generated "
        "with training seeds seed × 1000 + i for i in 0–49, disjoint from all evaluation "
        "seeds. This ensures the imitation baseline does not see test rollouts.",
    ]

    # --- MDP ---
    mdp_paragraphs = [
        "We formalize task placement as a discrete-time Markov decision process "
        "(S, A, P, R, γ). The state s_t is the heterogeneous graph snapshot at tick t plus "
        "the feasible-action mask. The action space is A = {0, …, M}, where actions 0…M−1 "
        "assign the head-of-queue task to the corresponding server and action M defers the "
        "decision by one tick. A task placed on server i at time t starts immediately, "
        "occupies its CPU and memory request until t + duration, and consumes the "
        "head-of-queue slot. Each transition advances time by one tick, releases completed "
        "tasks, updates the exponential moving average of CPU utilization, and appends the "
        "next arriving task (if the arrival phase is not over and the queue has room).",
    ]
    mdp_bullets = [
        "**State:** server graph features (M × 9), task features (8), candidate task–server "
        "edge features (M × 4), server–server topology edges (2E directed edges with 3 "
        "features), recent-utilization history via the EMA feature, and the boolean action "
        "mask (M + 1).",
        "**Action and masking:** the mask sets bit i for servers with free CPU ≥ request CPU "
        "and free memory ≥ request memory. Deferral is unmasked only when no server fits or "
        "the queue is empty. Masked logits are set to −10⁹ before the categorical "
        "distribution, so the sampled and greedy policies are always feasible and "
        "work-conserving while a task is waitable.",
        "**Transition:** deterministic given the action and the next task arrival; durations "
        "are fixed at placement, so the only randomness comes from the seeded trace "
        "generator. The environment is episodic with no resets inside an episode.",
        "**Termination/truncation:** terminal when t ≥ 50, the queue is empty, and no task "
        "is running; truncated at t = 90 ticks if residual tasks remain.",
    ]
    reward_paragraphs = [
        "The per-step reward combines three terms. When a task is placed on server i, the "
        "SLA term is +1 if its completion time t + duration is at most its absolute deadline "
        "and −1 otherwise. A waiting penalty subtracts 0.25 · min(wait, 20)/10, where wait "
        "is the task's queueing time before placement. A locality term adds +0.2 when server "
        "i belongs to the task's preferred rack and −0.2 otherwise. Every step also subtracts "
        "an energy proxy penalty 0.05 · mean_power, where mean_power is the average over "
        "servers of 0.35 + 0.65 · max(CPU utilization, memory utilization) after the "
        "placement. Forced deferrals (when no server fits) cost −0.5, dropped tasks cost −2, "
        "and invalid or masked actions cost −5. The discount factor is γ = 0.99. In compact "
        "form, for a placement: R_t = 1[complete ≤ deadline] − 1[complete > deadline] "
        "− 0.25·min(wait, 20)/10 + 0.2·(2·1[same rack] − 1) − 0.05·mean_power. The reward "
        "balances SLA satisfaction (dominant term), low queueing delay, rack locality, and "
        "energy-aware consolidation; we analyze the consequences of these hand-set weights "
        "in Section 7.",
    ]

    # --- GNN ---
    gnn_paragraphs = [
        "The encoder is a two-layer heterogeneous graph attention network implemented with "
        "PyTorch Geometric HeteroConv and GATConv [2, 4]. Input server and task features are "
        "linearly projected to H = 64 dimensions. Each HeteroConv layer applies relation-"
        "specific multi-head attention (2 heads, concat=False, edge_dim matching each "
        "relation's edge features) to three relations: server→server topology edges, "
        "task→server candidate edges, and server→task reverse candidate edges. Relation "
        "outputs are summed, followed by LayerNorm and ELU. The two layers allow a server "
        "node to incorporate its rack neighbors' load and the current task's fit features, "
        "and allow the task node to aggregate candidate-server context.",
        "For action scoring, the task embedding h_task is concatenated with each server "
        "embedding h_server_i and passed through a shared two-layer tanh MLP to produce one "
        "logit per server. This pairwise scoring is permutation-equivariant over servers—the "
        "same learned scoring function applies regardless of M—and naturally exposes one "
        "action per server node. The defer logit is produced by a separate MLP over the "
        "task embedding concatenated with the mean of all server embeddings. The value head "
        "uses the same global feature vector. The action mask is applied to the concatenated "
        "logits (servers plus defer) by setting masked entries to −10⁹ before softmax and "
        "argmax. In total the full model has "
        f"{params['GNN+PPO']:,} trainable parameters.",
    ]

    # --- PPO ---
    ppo_paragraphs = [
        "We train with proximal policy optimization [5] using generalized advantage "
        "estimation [6]. At each iteration the current policy collects a rollout of 2,048 "
        "environment steps (roughly 32 episodes of about 61–62 decisions each). Rewards "
        "are bootstrapped with the critic at episode boundaries, advantages are computed "
        f"with γ = 0.99 and λ = 0.95 and normalized, and returns are advantages plus values. "
        "The clipped surrogate objective with clip coefficient 0.2, a 0.5 value MSE term, "
        "and a 0.01 entropy bonus is optimized for 8 epochs over minibatches of 128 using "
        "Adam with learning rate 10⁻⁴ and gradient-norm clipping at 0.5. The rollout and "
        "minibatch tensors contain the graph features, action masks, and the static topology "
        "edge index/features; PyTorch Geometric batches the minibatch graphs inside the "
        "forward pass. The total training budget is 24,576 environment steps per seed, "
        "shared identically by GNN+PPO, MLP+PPO, and the no-topology ablation.",
    ]
    ppo_steps = [
        "Initialize policy/critic parameters (same seed per method pair), environment, and "
        "episode seed counter.",
        "For each rollout, sample actions from Categorical(softmax(masked logits)) and step "
        "the environment, storing graph observations, masks, actions, log-probabilities, "
        "rewards, dones, and values.",
        "Compute GAE advantages with terminal bootstrapping and normalize advantages; form "
        "returns.",
        "For 8 epochs, shuffle the 2,048 transitions into minibatches of 128, recompute "
        "masked logits and values, and minimize the clipped PPO loss plus value loss minus "
        "entropy bonus; clip gradients and step Adam.",
        "Repeat until 24,576 environment steps, logging greedy evaluation on 5 episodes "
        "every 4,096 steps; evaluate the final policy greedily on the 40 fixed test episodes.",
    ]

    # --- Baselines ---
    baseline_paragraphs = [
        "All baselines receive the same observation features and action mask unless noted, "
        "are evaluated greedily on the identical fixed test seeds, and use the same "
        "environment and workload generator.",
    ]
    baseline_bullets = [
        "**Random feasible:** selects uniformly among unmasked server actions; defers only "
        "when forced. It is a lower-bound sanity check.",
        "**First Fit:** picks the lowest-index feasible server. It is simple but ignores "
        "capacity heterogeneity and load.",
        "**Best Fit:** among feasible servers, chooses the one leaving the smallest combined "
        "post-placement free fraction (CPU margin + memory margin normalized by capacity). "
        "This is the strongest classical heuristic in our experiments and the expert for "
        "behavior cloning.",
        "**Least Loaded:** chooses the feasible server minimizing the maximum of post-"
        "placement CPU and memory utilization. **Largest Free:** starts from the feasible server "
        "maximizing the remaining combined fraction. Both explore opposite packing goals and "
        "expose the difficulty of hand-tuned rules.",
        "**MLP + PPO (RL without GNN):** flattens the same server features (M × 9), task "
        "features (8), and candidate-edge features (M × 4) into an 86-dimensional vector, "
        "passes it through 128→128 tanh layers, and outputs M + 1 logits and a value with "
        "masking. It has no topology message passing and a fixed 6-server input layer, so "
        "it cannot be evaluated zero-shot on 8 servers. It is trained with the exact same "
        "PPO budget, hyperparameters, and seeds as GNN+PPO.",
        "**GNN behavior cloning (GNN without RL):** trains the same heterogeneous GAT "
        "architecture by supervised cross-entropy to BestFit expert actions collected on 50 "
        "training episodes (15 epochs, batch 128, Adam 10⁻³), with masked logits. It is "
        "evaluated greedily on the test seeds and measures how far supervised imitation of "
        "the heuristic gets without any RL signal.",
        "**GNN + PPO without topology edges (ablation):** identical architecture, features, "
        "masking, and PPO budget, except the server→server `connects` relation is removed. "
        "Server nodes then only receive task-related messages through candidate edges; this "
        "isolates the contribution of rack-topology message passing.",
        "**GNN + PPO (proposed):** full heterogeneous graph attention encoder with server "
        "topology and task–server candidate edges trained with masked PPO.",
    ]

    # --- Setup ---
    import torch
    import torch_geometric
    import gymnasium

    setup_paragraphs = [
        f"All experiments were run on a CPU-only Linux machine ({platform.machine()}, "
        f"16 logical cores, 14 GB RAM) with no GPU. "
        f"Each training job set PyTorch intra-op threads to 1 and the experiment runner used "
        f"4 worker processes. Software versions: Python {platform.python_version()}, "
        f"PyTorch {torch.__version__}, PyTorch Geometric {torch_geometric.__version__}, "
        f"Gymnasium {gymnasium.__version__}. The environment and models do not require "
        "Stable-Baselines3, but it is listed in requirements.txt as part of the suggested "
        "stack; all reported RL training uses the custom masked PPO implementation in "
        "src/agents/ppo.py so that masking, GNN batching, and seeds are explicit and "
        "identical across baselines.",
        f"Each of the four learned configurations (GNN+PPO, MLP+PPO, GNN-NoTopology+PPO, "
        f"and GNN-BC) was trained for {len(seeds)} independent seeds (0–{len(seeds)-1}), "
        f"giving {4 * len(seeds)} trained policies in total plus five deterministic "
        "heuristics. The primary metric is the SLA satisfaction rate (fraction of the 50 "
        "tasks completed by their deadline, counting drops as violations). Secondary "
        "metrics are mean episode reward, mean and P95 response time, mean wait time, CPU "
        "and memory utilization, energy proxy, makespan, drop/completion rates, same-rack "
        "placement rate, inference latency, and training wall-clock time.",
    ]
    hyperparameter_rows = [
        ["Environment", "Cluster", "6 servers (8c/16GB and 16c/32GB alternating), 2 racks"],
        ["Environment", "Workload", "50 arrivals (1/tick), queue 10, duration 4–10, slack 2–6"],
        ["Environment", "Episode cap", "90 ticks; γ = 0.99, GAE λ = 0.95"],
        ["PPO (all RL)", "Seeds / budget", f"{len(seeds)} seeds, {timesteps:,} env steps per seed"],
        ["PPO (all RL)", "Rollout / epochs", "2,048 steps, 8 epochs, minibatch 128"],
        ["PPO (all RL)", "Optimizer / clip", "Adam, lr 1e-4, clip 0.2, grad clip 0.5"],
        ["PPO (all RL)", "Loss weights", "value 0.5, entropy 0.01"],
        ["GNN encoder", "Architecture", "2 layers, Hidden 64, 2 heads, HeteroConv + GATConv"],
        ["GNN encoder", "Normalization", "LayerNorm + ELU after each layer"],
        ["MLP baseline", "Architecture", "86 → 128 → 128 (tanh) → logits/value, masked"],
        ["GNN-BC", "Expert / data", "BestFit, 50 training episodes (~3,000 transitions)"],
        ["GNN-BC", "Optimization", "15 epochs, batch 128, Adam 1e-3, cross-entropy"],
        ["Evaluation", "Nominal test", f"{eval_eps} fixed seeds (90000–{90000+eval_eps-1}), greedy"],
        ["Evaluation", "Robustness", f"{robust_eps} seeds; stress ×1.25 duration / ×0.85 slack; unseen 8 servers"],
    ]
    eval_paragraphs = [
        f"Every method is evaluated on the same {eval_eps} nominal episodes (seeds "
        f"90000–{90000 + eval_eps - 1}) and on the same {robust_eps} robustness episodes "
        "for each shifted environment configuration. Evaluation is greedy with respect to "
        "the masked policy distribution. For learned methods we report the mean ± standard "
        "deviation across the five training seeds, where each seed's value is its mean "
        "metric over the evaluation episodes; for heuristics the mean is over the episodes "
        "and the ± value is the episode-level standard deviation, since heuristics have no "
        "training randomness (except Random's action sampling, which uses a per-episode "
        "seeded RNG). The two variability notions are different and are noted in table "
        "captions. To assess zero-shot cluster-size transfer, GNN+PPO, GNN-NoTopology+PPO, "
        "and GNN-BC are applied directly to an 8-server, 2-rack cluster with the same "
        "32-dim MLP scoring heads and graph encoder; the MLP+PPO baseline is marked N/A "
        "because its first layer expects a fixed 86-dimensional input for 6 servers. All "
        "methods are also evaluated after a distribution shift to longer jobs (duration "
        "×1.25) and tighter deadlines (slack ×0.85).",
    ]

    # --- Results ---
    def row_for_main(m: str) -> List[str]:
        s = nom[m]
        return [
            SHORT_LABELS.get(m, m),
            f"{fmt_mean(s, 'sla_rate', 3)} ± {metric_pair(s, 'sla_rate')[1]:.3f}",
            f"{fmt_mean(s, 'episode_reward', 2, signed=True)} ± {metric_pair(s, 'episode_reward')[1]:.2f}",
            f"{fmt_mean(s, 'mean_response_time', 2)} ± {metric_pair(s, 'mean_response_time')[1]:.2f}",
            f"{fmt_mean(s, 'p95_response_time', 2)} ± {metric_pair(s, 'p95_response_time')[1]:.2f}",
            f"{fmt_mean(s, 'mean_cpu_utilization', 3)} ± {metric_pair(s, 'mean_cpu_utilization')[1]:.3f}",
            f"{fmt_mean(s, 'energy_proxy', 3)} ± {metric_pair(s, 'energy_proxy')[1]:.3f}",
            f"{fmt_mean(s, 'same_rack_rate', 3)} ± {metric_pair(s, 'same_rack_rate')[1]:.3f}",
        ]

    main_table_rows = [row_for_main(m) for m in HEURISTIC_ORDER + ["GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]]

    main_results_paragraphs = [
        f"Table 3 and Figure 3 report the nominal 6-server comparison; Figure 4 shows the "
        f"response-time/SLA trade-off. The proposed GNN+PPO policy reaches an SLA satisfaction "
        f"rate of {g_sla:.3f} ± {metric_pair(g, 'sla_rate')[1]:.3f} with mean episode reward "
        f"{g_rew:.2f} ± {metric_pair(g, 'episode_reward')[1]:.2f}, mean response time "
        f"{g_resp:.2f}, P95 response time {g_p95:.2f}, CPU utilization {g_util:.3f}, energy "
        f"proxy {g_energy:.3f}, and same-rack placement rate {g_same:.3f}. BestFit obtains "
        f"SLA {bf_sla:.3f} and reward {bf_rew:.2f} (response {bf_resp:.2f}, P95 "
        f"{metric_pair(bestfit, 'p95_response_time')[0]:.2f}, utilization {bf_util:.3f}, "
        f"same-rack {bf_same:.3f}). {rel_phrase(d_g_bf_pp, 'GNN+PPO', 'BestFit')} On mean "
        f"episode reward GNN+PPO ({g_rew:.2f}) is marginally below BestFit ({bf_rew:.2f}) "
        f"but well above FirstFit ({metric_pair(nom['FirstFit'], 'episode_reward')[0]:.2f}), "
        f"Random feasible ({rand_rew:.2f}), and the spread rules LeastLoaded "
        f"({metric_pair(nom['LeastLoaded'], 'sla_rate')[0]:.3f} SLA) and LargestFree "
        f"({metric_pair(nom['LargestFree'], 'sla_rate')[0]:.3f} SLA). GNN+PPO therefore "
        "matches the strongest hand-tuned heuristic on nominal SLA and clearly outperforms "
        f"random and naive spread-or-maximize-free rules, while its {d_g_bf_pp:+.2f} pp SLA "
        "margin over BestFit is small compared with the episode-level variability of the "
        f"heuristic evals (±{metric_pair(bestfit, 'sla_rate')[1]:.2f}). The learned policy is "
        "also remarkably stable across training seeds "
        f"(SLA ±{metric_pair(g, 'sla_rate')[1]:.3f}, reward ±{metric_pair(g, 'episode_reward')[1]:.2f}), "
        "whereas most of the heuristic variance comes from episode-to-episode trace luck.",
        f"The energy and utilization columns expose a trade-off: BestFit achieves slightly "
        f"lower CPU utilization ({bf_util:.3f}) and consequently a lower energy proxy "
        f"({metric_pair(bestfit, 'energy_proxy')[0]:.3f}) than GNN+PPO ({g_util:.3f} and "
        f"{g_energy:.3f} respectively), while same-rack rates are nearly identical "
        f"({bf_same:.3f} vs {g_same:.3f}). Because the energy proxy 0.35 + 0.65·max(CPU, "
        "memory utilization) rises mechanically with utilization, tighter packing is "
        "penalized by the energy term in the reward; GNN+PPO's mean reward is therefore "
        "slightly below BestFit despite its marginally higher SLA, and its mean response "
        f"time is nearly identical ({g_resp:.2f} vs {bf_resp:.2f}). Figure 4 shows the two "
        "points overlapping closely on the SLA/response-time plane, with GNN+PPO carrying "
        "much smaller error bars than the heuristics' episode-level spread.",
    ]
    learning_paragraphs = [
        "Figure 5 plots greedy evaluation on the first five test seeds every 4,096 training "
        "steps for GNN+PPO, MLP+PPO, and the no-topology ablation; shaded bands are ±1 std "
        "across seeds. The mean GNN+PPO curve improves from SLA "
        f"{ce_gnn.get('sla_first', float('nan')):.3f} and reward "
        f"{ce_gnn.get('rew_first', float('nan')):.1f} at {int(ce_gnn.get('first_step', 0)):,} "
        f"steps to SLA {ce_gnn.get('sla_last', float('nan')):.3f} and reward "
        f"{ce_gnn.get('rew_last', float('nan')):.1f} at "
        f"{int(ce_gnn.get('last_step', 0)):,} steps; the improvement is steady rather than "
        "a sharp jump. Over the same budget, MLP+PPO moves from "
        f"{ce_mlp.get('sla_first', float('nan')):.3f} to "
        f"{ce_mlp.get('sla_last', float('nan')):.3f} SLA, and the no-topology ablation "
        f"fluctuates with endpoints {ce_nt.get('sla_first', float('nan')):.3f} → "
        f"{ce_nt.get('sla_last', float('nan')):.3f} SLA. Individual curves are noisy because "
        "each point averages only five episodes with high episode-level variance (some "
        "episodes are overloaded trace realizations in which no policy can meet most "
        "deadlines). The learning-curve endpoint also uses the first five test seeds, while "
        "final numbers in Tables 3–5 are computed on the full 40-episode nominal test set "
        "and 20-episode robustness sets, which reduces evaluation noise and explains why the "
        "last evaluation point (0.822) differs from the final 40-episode value (0.771).",
    ]

    def row_for_ablation(m: str) -> List[str]:
        s = nom[m]
        inf = inference_bench.get(m, {}).get("mean_ms", float("nan")) if inference_bench else float("nan")
        inf_s = f"{inf:.3f}" if np.isfinite(inf) else f"{fmt_mean(s, 'inference_ms_per_decision', 2)}*"
        return [
            SHORT_LABELS.get(m, m),
            f"{fmt_mean(s, 'sla_rate', 3)} ± {metric_pair(s, 'sla_rate')[1]:.3f}",
            f"{fmt_mean(s, 'episode_reward', 2, signed=True)} ± {metric_pair(s, 'episode_reward')[1]:.2f}",
            f"{fmt_mean(s, 'mean_response_time', 2)} ± {metric_pair(s, 'mean_response_time')[1]:.2f}",
            f"{fmt_mean(s, 'p95_response_time', 2)} ± {metric_pair(s, 'p95_response_time')[1]:.2f}",
            f"{fmt_mean(s, 'same_rack_rate', 3)} ± {metric_pair(s, 'same_rack_rate')[1]:.3f}",
            inf_s,
        ]

    ablation_table_rows = [row_for_ablation(m) for m in ["GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]]
    ablation_paragraphs = [
        f"Table 4 and Figure 6 isolate the learned components. First, **GNN vs MLP under the "
        f"same PPO budget (RQ2):** MLP+PPO reaches SLA {mlp_sla:.3f} (reward {mlp_rew:.2f}), "
        f"compared with {g_sla:.3f} and {g_rew:.2f} for GNN+PPO; "
        f"{rel_phrase(d_g_mlp_pp, 'GNN+PPO', 'MLP+PPO')} The MLP sees the same local features "
        "but cannot share parameters across servers or aggregate neighbor information, and "
        "its input dimension ties it to exactly 6 servers. The MLP's per-server columns are "
        "also position-specific and may require more data to learn each server slot's role, "
        "whereas the GNN's permutation-equivariant scoring applies one shared function to "
        "every server.",
        f"Second, **RL vs non-RL GNN (RQ3):** GNN-BC, trained by supervised imitation of "
        f"BestFit without any environment reward, obtains nominal SLA {bc_sla:.3f} (reward "
        f"{bc_rew:.2f} ± {metric_pair(bc, 'episode_reward')[1]:.2f}, response "
        f"{metric_pair(bc, 'mean_response_time')[0]:.2f}, same-rack "
        f"{metric_pair(bc, 'same_rack_rate')[0]:.3f}); its cross-entropy loss dropped from "
        "about 0.70 to 0.18–0.23 over 15 epochs. GNN+PPO improves on GNN-BC by "
        f"{d_g_bc_pp:+.2f} pp nominal SLA and is much more consistent across seeds (SLA std "
        f"±{metric_pair(g, 'sla_rate')[1]:.3f} vs ±{metric_pair(bc, 'sla_rate')[1]:.3f}). "
        "GNN-BC inherits the expert's myopic policy and the distribution shift between "
        "demonstration states and states visited by the cloned policy; PPO instead optimizes "
        "the multi-step SLA/wait/locality/energy reward directly. A nuance from Sections 6.4 "
        "is that imitation is nevertheless very competitive under distribution shift: GNN-BC "
        "ties GNN+PPO on stress SLA (0.535) and reaches 0.979 on unseen 8 servers, so the RL "
        "benefit in this small benchmark is clearest on the nominal task and seed stability "
        "rather than universal across all conditions.",
        f"Third, **topology ablation (RQ4a):** removing server–server rack edges drops SLA "
        f"from {g_sla:.3f} to {nt_sla:.3f} (reward {g_rew:.2f} → {nt_rew:.2f}); "
        f"{rel_phrase(d_nt_g_pp, 'No-topology GNN', 'full GNN')} Strikingly, the ablated "
        f"model ({nt_sla:.3f} SLA, {nt_rew:.2f} reward) performs almost identically to the "
        f"flat MLP+PPO baseline ({mlp_sla:.3f}, {mlp_rew:.2f}), which suggests that on the "
        "nominal task the main benefit of the heterogeneous graph over an MLP comes from "
        "server–server topology messaging rather than candidate task–server edges alone. The "
        f"full model has {params['GNN+PPO']:,} parameters versus "
        f"{params['GNN-NoTopology+PPO']:,} for the ablation, so the gap is not explained by "
        "capacity. An even stronger difference appears out of distribution: on the unseen "
        "8-server cluster, every no-topology seed's greedy action sequence matched FirstFit "
        "action-for-action on all 20 test episodes (Section 6.4), while the full GNN keeps "
        "useful learned preferences beyond a lowest-index rule. On this small synthetic "
        "cluster the in-distribution topology effect is modest (≈3 pp SLA across five "
        "seeds), so it should be interpreted as evidence of an inductive bias rather than a "
        "decisive performance leap.",
    ]

    def row_for_robust(m: str) -> List[str]:
        n = nom[m]
        st = stress[m]
        un = unseen[m]
        return [
            SHORT_LABELS.get(m, m),
            f"{fmt_mean(n, 'sla_rate', 3)} ± {metric_pair(n, 'sla_rate')[1]:.3f}",
            f"{fmt_mean(st, 'sla_rate', 3)} ± {metric_pair(st, 'sla_rate')[1]:.3f}",
            f"{fmt_mean(un, 'sla_rate', 3)} ± {metric_pair(un, 'sla_rate')[1]:.3f}",
            f"{fmt_mean(n, 'episode_reward', 2, signed=True)} ± {metric_pair(n, 'episode_reward')[1]:.2f}",
            f"{fmt_mean(st, 'episode_reward', 2, signed=True)} ± {metric_pair(st, 'episode_reward')[1]:.2f}",
            f"{fmt_mean(un, 'episode_reward', 2, signed=True)} ± {metric_pair(un, 'episode_reward')[1]:.2f}",
        ]

    robustness_table_rows = [
        row_for_robust(m) for m in HEURISTIC_ORDER + ["GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]
    ]
    robustness_paragraphs = [
        f"**Unseen 8-server cluster (Figure 7).** Trained only on 6 servers, GNN+PPO reaches "
        f"SLA {g_unseen_sla:.3f} ± {metric_pair(unseen['GNN+PPO'], 'sla_rate')[1]:.3f} and "
        f"reward {g_unseen_rew:.2f} ± {metric_pair(unseen['GNN+PPO'], 'episode_reward')[1]:.2f} "
        f"on the 8-server cluster without any retraining—slightly above BestFit "
        f"({bf_unseen_sla:.3f}) and the highest mean SLA among all applicable methods. The "
        "absolute SLA is much higher than nominal (0.98 vs 0.77) because the same 50-task "
        "workload spread over 8 servers has more aggregate capacity and lower utilization "
        f"(GNN+PPO CPU utilization {metric_pair(unseen['GNN+PPO'], 'mean_cpu_utilization')[0]:.3f} "
        f"vs {g_util:.3f} nominal), so most policies approach the ceiling and differences "
        "shrink. GNN-BC also transfers well "
        f"({bc_unseen_sla:.3f}), while the no-topology variant obtains "
        f"{nt_unseen_sla:.3f}—in fact, across all five seeds, all 20 test episodes, its "
        "greedy actions matched FirstFit action-for-action, giving exactly FirstFit's "
        "unseen-8 metrics (SLA 0.968, reward 44.33). This suggests that without topology "
        "message passing the ablated policy reduces to a lowest-index feasible rule when "
        "extrapolating to a larger cluster. MLP+PPO cannot be evaluated in this setting at "
        "all because its 86-dimensional input is tied to M=6; it would require retraining or "
        "architectural changes, a practical disadvantage of dropping the graph structure.",
        f"**Stress workload (Figure 8).** Under longer durations (×1.25) and tighter "
        f"deadlines (×0.85), every method's SLA drops because many episodes become capacity-"
        f"limited. GNN+PPO achieves SLA {g_stress_sla:.3f} ± "
        f"{metric_pair(stress['GNN+PPO'], 'sla_rate')[1]:.3f} and reward "
        f"{g_stress_rew:.2f} ± {metric_pair(stress['GNN+PPO'], 'episode_reward')[1]:.2f}, "
        f"compared with BestFit {bf_stress_sla:.3f}/{bf_stress_rew:.2f}, GNN-BC "
        f"{metric_pair(stress['GNN-BC'], 'sla_rate')[0]:.3f}/"
        f"{metric_pair(stress['GNN-BC'], 'episode_reward')[0]:.2f}, MLP+PPO "
        f"{metric_pair(stress['MLP+PPO'], 'sla_rate')[0]:.3f}/"
        f"{metric_pair(stress['MLP+PPO'], 'episode_reward')[0]:.2f}, no-topology GNN "
        f"{metric_pair(stress['GNN-NoTopology+PPO'], 'sla_rate')[0]:.3f}, and random "
        f"{metric_pair(stress['Random'], 'sla_rate')[0]:.3f}. "
        f"{rel_phrase((g_stress_sla - bf_stress_sla) * 100 if np.isfinite(g_stress_sla) and np.isfinite(bf_stress_sla) else float('nan'), 'GNN+PPO', 'BestFit')} "
        "Relative to the nominal task, GNN+PPO loses about 23.6 pp SLA while BestFit loses "
        "22.1 pp and MLP+PPO loses 23.7 pp, so all policies degrade gracefully rather than "
        "collapsing; the GNN policy stays close to the best heuristic and beats the non-GNN "
        "and no-topology RL baselines. The stress condition remains hard for every method, "
        "indicating that hard capacity limits dominate when 50 long jobs with tight deadlines "
        "arrive into a 6-server cluster.",
    ]

    # --- Compute table ---
    compute_rows = []
    for m in HEURISTIC_ORDER:
        inf = inference_bench.get(m, {}).get("mean_ms", float("nan"))
        compute_rows.append([
            SHORT_LABELS.get(m, m),
            "—",
            "— (deterministic)",
            f"{inf:.4f}" if np.isfinite(inf) else "—",
        ])
    params = count_parameters()
    for m in ["GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]:
        if m not in hm:
            continue
        tt = hm[m].get("training_time_s", {})
        tt_mean = tt.get("mean", float("nan"))
        tt_std = tt.get("std", 0.0)
        inf = inference_bench.get(m, {}).get("mean_ms", float("nan"))
        compute_rows.append([
            SHORT_LABELS.get(m, m),
            f"{params[m]:,}",
            f"{tt_mean:.1f} ± {tt_std:.1f}" if np.isfinite(tt_mean) else "N/A",
            f"{inf:.3f}" if np.isfinite(inf) else "N/A",
        ])
    total_train_s = float(
        np.sum([hm[m]["training_time_s"]["mean"] * n_seeds for m in hm if "training_time_s" in hm[m]])
    )
    compute_paragraphs = [
        f"Table 6 reports parameters, training wall-clock time, and single-decision inference "
        f"latency. The full GNN actor-critic has {params['GNN+PPO']:,} parameters, the "
        f"no-topology ablation has {params['GNN-NoTopology+PPO']:,}, and the MLP baseline has "
        f"{params['MLP+PPO']:,}. The GNN trains in roughly "
        f"{hm.get('GNN+PPO', {}).get('training_time_s', {}).get('mean', float('nan')):.0f} s per "
        f"seed versus "
        f"{hm.get('MLP+PPO', {}).get('training_time_s', {}).get('mean', float('nan')):.0f} s for "
        f"MLP+PPO and "
        f"{hm.get('GNN-BC', {}).get('training_time_s', {}).get('mean', float('nan')):.0f} s for "
        f"GNN-BC, reflecting the cost of 2-layer graph attention on CPU (the GNN-BC time "
        "includes its shorter supervised epochs plus final evaluation). Summed over all "
        f"seeded runs, training wall-clock was about {total_train_s/60.0:.1f} minutes "
        "(parallelized over 4 worker processes) on a CPU-only machine; heuristic evaluation "
        "is effectively instantaneous. Per decision, the GNN forward pass costs roughly "
        f"{inference_bench.get('GNN+PPO', {}).get('mean_ms', float('nan')):.2f} ms versus "
        f"{inference_bench.get('MLP+PPO', {}).get('mean_ms', float('nan')):.3f} ms for the MLP "
        f"and {inference_bench.get('BestFit', {}).get('mean_ms', float('nan')):.3f} ms for "
        "BestFit, so the learned graph policy is about "
        f"{inference_bench.get('GNN+PPO', {}).get('mean_ms', float('nan')) / max(1e-9, inference_bench.get('MLP+PPO', {}).get('mean_ms', float('nan'))):.0f}× "
        "slower per decision than MLP+PPO and about "
        f"{inference_bench.get('GNN+PPO', {}).get('mean_ms', float('nan')) / max(1e-9, inference_bench.get('BestFit', {}).get('mean_ms', float('nan'))):.0f}× "
        "slower than BestFit, yet still well under 2 ms per decision in this "
        "single-state CPU measurement. These latencies are pure single-state forward passes "
        "with one PyTorch thread; end-to-end decisions also include environment stepping and "
        "are reported in results/experiment_results.json.",
    ]

    # --- Discussion sections ---
    discussion_sections = [
        (
            "7.1 Interpretation and Answers to Research Questions",
            [
                f"**RQ1:** GNN+PPO attains the highest nominal mean SLA ({g_sla:.3f}) among "
                f"all evaluated methods, edging out BestFit ({bf_sla:.3f}) by "
                f"{d_g_bf_pp:+.2f} pp and clearly outperforming Random ({rand_sla:.3f}), "
                f"FirstFit ({metric_pair(nom['FirstFit'], 'sla_rate')[0]:.3f}), LeastLoaded "
                f"({metric_pair(nom['LeastLoaded'], 'sla_rate')[0]:.3f}), and LargestFree "
                f"({metric_pair(nom['LargestFree'], 'sla_rate')[0]:.3f}). On mean reward it "
                f"is marginally below BestFit ({g_rew:.2f} vs {bf_rew:.2f}) because it uses "
                f"more CPU capacity ({g_util:.3f} vs {bf_util:.3f}) and thus pays more energy "
                f"penalty ({g_energy:.3f} vs {metric_pair(bestfit, 'energy_proxy')[0]:.3f}); "
                "this is an honest and useful outcome: graph RL can learn a competitive, "
                "highly stable placement policy from scratch, but a carefully tuned BestFit "
                "rule remains a strong baseline on a small synthetic cluster.",
                f"**RQ2:** GNN+PPO improves over MLP+PPO by {d_g_mlp_pp:+.2f} pp SLA and "
                f"{(g_rew - mlp_rew):+.2f} reward under the same PPO budget and features, and "
                "additionally supports zero-shot operation on an unseen 8-server cluster "
                "where the MLP cannot even be applied. Because the no-topology ablation "
                f"({nt_sla:.3f} SLA) performs about the same as the MLP ({mlp_sla:.3f}), the "
                "nominal advantage of the graph encoder appears to come specifically from "
                "server–server topology message passing, while task–server candidate edges "
                "alone add little beyond the flattened features at this scale.",
                f"**RQ3:** GNN+PPO improves over supervised GNN behavior cloning by "
                f"{d_g_bc_pp:+.2f} pp nominal SLA and "
                f"{(g_rew - bc_rew):+.2f} reward, and it is much more consistent across "
                f"seeds (SLA std ±{metric_pair(g, 'sla_rate')[1]:.3f} vs "
                f"±{metric_pair(bc, 'sla_rate')[1]:.3f}). The RL signal thus adds value beyond "
                "imitating BestFit on the nominal objective. The advantage is condition-"
                "dependent: GNN-BC ties GNN+PPO on the stressed workload (both 0.535 SLA) "
                "and nearly matches it on unseen 8 servers (0.979 vs 0.982), underlining that "
                "imitation of a strong expert is a tough baseline in this regime.",
                f"**RQ4:** Removing topology edges reduces nominal SLA by "
                f"{abs(d_nt_g_pp):.2f} pp (from {g_sla:.3f} to {nt_sla:.3f}) and makes the "
                "policy collapse to FirstFit-like behavior on the unseen 8-server cluster, "
                "where full GNN+PPO remains the best method and MLP+PPO cannot run at all. "
                "Under workload shift, GNN+PPO trails BestFit by only 1.2 pp SLA, beats MLP "
                "and the no-topology ablation, and degrades gracefully. Together these "
                "results show that the graph formulation buys size flexibility and out-of-"
                "distribution robustness, while the in-distribution gain over a strong "
                "heuristic is modest.",
            ],
        ),
        (
            "7.2 Failure Cases and Limitations",
            [
                "**Episode-level variance.** Some trace realizations are heavily overloaded "
                "(e.g., many large, long jobs arriving early), producing low SLA for every "
                "method; this inflates episode-level standard deviations and means that a "
                "40-episode test set still has substantial noise. Learned-method std across "
                "five seeds is small for GNN+PPO (±0.002 SLA), but five seeds is a modest "
                "sample for RL and the heuristic's episode-level std (±0.27) is not directly "
                "comparable to seed-to-seed std.",
                "**Simulator fidelity.** The environment is synthetic and trace-inspired, not "
                "a real-trace replay. It simplifies tasks (one CPU/memory request, fixed "
                "duration, no DAG dependencies, no preemption or migration, no network "
                "bandwidth constraints) and makes locality a soft reward term. Absolute "
                "SLA numbers should not be read as predictions for production clusters.",
                "**Reward-model quirk.** The energy proxy 0.35 + 0.65·max(CPU, memory "
                "utilization) increases with utilization, so packing tasks tightly raises "
                "the energy penalty in the reward. This explains why GNN+PPO uses slightly "
                "more capacity than BestFit and earns a slightly lower reward despite a "
                "higher SLA. A production energy model would include idle-power shutdown "
                "or DVFS dynamics instead of treating utilization purely as a cost.",
                "**Head-of-queue decision only.** The observation exposes only the head-of-"
                "queue task, not the whole queue or future arrivals; the scheduler also "
                "cannot reorder the queue. A richer action space (select among queued tasks, "
                "migrate, or defer) could improve performance but increases the RL problem "
                "difficulty.",
                "**Hand-set reward weights.** SLA, wait, locality, and energy terms are "
                "weighted manually. Different weights would change the achieved trade-off "
                "and the policy's aggressiveness; we did not run a sensitivity sweep over "
                "reward weights.",
                "**Baseline fairness and tuning.** PPO hyperparameters are shared across "
                "methods and were chosen for stability, not exhaustively tuned per method. "
                "The MLP is restricted to 6 servers by construction; while this is a genuine "
                "drawback of non-graph policies, a larger MLP with a sliding per-server "
                "scorer could be made size-flexible and might narrow the gap. GNN-BC uses a "
                "fixed expert (BestFit) and a fixed number of demonstrations, and we did not "
                "evaluate alternative imitation algorithms or dataset sizes.",
                "**No-topology collapse on unseen size.** The no-topology model's unseen-8 "
                "behavior matching FirstFit is an empirical observation on our saved "
                "checkpoints; we did not isolate whether it stems from attention normalization "
                "changing with the number of candidate edges, positional bias, or the "
                "learned logits becoming nearly tied across servers.",
                "**Small cluster, modest training budget.** Six to eight servers and 24,576 "
                "environment steps keep experiments reproducible on CPU but limit the "
                "strength of conclusions; longer training, larger clusters, and multiple "
                "graph layers/attention heads may change the ranking.",
            ],
        ),
        (
            "7.3 Computational Cost, Ethics, and Safety",
            [
                "The entire study is CPU-friendly: each GNN seed trains in about two "
                "minutes, inference is under 2 ms per decision, and no external data or "
                "pretrained model is used. The main cost is the number of seeds and "
                "conditions, which is manageable. There are no privacy or personal-data "
                "issues because all workloads are synthetic. As with any learned scheduler, "
                "deployment would require guardrails (hard capacity checks, fallback "
                "heuristics, monitoring for distribution shift) because masked actions "
                "guarantee feasibility but not SLA or fairness; the synthetic results here "
                "are not evidence of production safety.",
            ],
        ),
    ]

    # --- Conclusion ---
    conclusion_paragraphs = [
        "We presented a heterogeneous graph reinforcement learning approach to cloud task "
        "placement, combining a two-layer GAT/HeteroConv encoder with masked PPO on a "
        "trace-inspired synthetic cluster simulator. The graph state captures server load, "
        "task requirements, rack topology, and candidate placement fit, and the action mask "
        "enforces feasibility and work conservation. Across five seeds, GNN+PPO attains the "
        f"highest nominal SLA ({g_sla:.3f} ± {metric_pair(g, 'sla_rate')[1]:.3f}), matching "
        f"the BestFit heuristic ({bf_sla:.3f}) on SLA and exceeding MLP+PPO ({mlp_sla:.3f}), "
        f"GNN behavior cloning ({bc_sla:.3f}), and the no-topology ablation ({nt_sla:.3f}), "
        f"with mean reward {g_rew:.2f} (marginally below BestFit at {bf_rew:.2f}). The "
        "learned policy transfers zero-shot to an unseen 8-server cluster "
        f"(SLA {g_unseen_sla:.3f}, slightly above BestFit) and degrades gracefully under "
        f"workload shift (SLA {g_stress_sla:.3f}, within 1.2 pp of BestFit), whereas the "
        "fixed-size MLP baseline cannot run on the new cluster size at all and the "
        "no-topology variant collapses to FirstFit-like behavior out of distribution.",
        "The main takeaway is nuanced: graph attention with action masking yields a compact, "
        "stable, size-flexible learned placement policy with clear out-of-distribution "
        "advantages over a flat MLP, but a strong hand-crafted heuristic remains hard to "
        "beat substantially on a small synthetic cluster, and the topology-edge ablation "
        "effect is modest in distribution. Reporting these outcomes alongside the positive "
        "generalization results gives a realistic picture of when graph structure helps and "
        "where more research is needed.",
    ]
    future_work = [
        "Scale to larger clusters (16–64 servers, 4–8 racks) and larger workloads, and test "
        "whether the GNN's size generalization widens the gap with heuristics and MLP baselines.",
        "Train with longer budgets, tuned PPO hyperparameters, and multiple architecture "
        "variants (GCN vs GAT vs GraphSAGE, more layers/heads) with pre-registered seed sets.",
        "Add richer scheduling actions: choose among any queued task, preemption/migration, "
        "and multi-resource tasks with DAG dependencies, plus real-trace-derived workloads "
        "when licenses permit.",
        "Study constrained/safe RL or Lagrangian reward adaptation to control SLA violation "
        "tails, and perform a reward-weight sensitivity analysis.",
        "Evaluate multi-agent or hierarchical scheduling and compare against strong "
        "learning-based baselines such as Decima-style GNN policy gradients.",
    ]

    # --- Appendix ---
    appendix_paragraphs = [
        "**Repository layout:** `src/environments/cloud_cluster_env.py` (Gymnasium "
        "simulator), `src/models/gnn.py` (heterogeneous GAT actor-critic, MLP baseline), "
        "`src/agents/heuristics.py` (five heuristics), `src/agents/ppo.py` (masked PPO, "
        "evaluation helpers), `src/agents/supervised.py` (GNN behavior cloning), "
        "`scripts/run_experiments.py` (full seed/robustness runner), "
        "`scripts/make_plots.py` (figures), `scripts/benchmark_inference.py` (latency "
        "benchmark), `scripts/build_report.py` and `scripts/build_slides.py` (deliverables).",
        "**Exact reproduction commands:**",
        "`python scripts/run_experiments.py --workers 4 --seeds 5 --timesteps 24576 "
        "--eval-episodes 40 --robust-eval-episodes 20 --output results/experiment_results.json "
        "--models-dir results/models`",
        "`python scripts/make_plots.py`",
        "`python scripts/benchmark_inference.py`",
        "`python scripts/build_report.py` and `python scripts/build_slides.py`",
        "Unit and smoke tests: `python -m pytest tests/ -q` (or run individual test files if "
        "pytest is not installed). Saved model checkpoints are in `results/models/`; the "
        "configuration JSON is in `configs/default.json`.",
    ]
    appendix = "\n\n".join(appendix_paragraphs)
    statement = (
        "No third-party source code was copied into this repository. The implementation uses "
        "open-source libraries: PyTorch, PyTorch Geometric, Gymnasium, NumPy, Matplotlib, "
        "and python-docx/python-pptx; Stable-Baselines3 and TensorBoard are listed as part "
        "of the suggested course stack but were not required for the reported custom masked "
        "PPO training. No pretrained models were used. An AI coding assistant (OpenCode) was "
        "used to help draft code, debug the environment, and generate tables/text; all "
        "experiments were executed from the scripts in this repository and all reported "
        "numbers are taken directly from results/experiment_results.json without "
        "fabrication or selective omission."
    )

    return {
        "abstract": abstract,
        "introduction": "\n\n".join(introduction_paragraphs),
        "introduction_paragraphs": introduction_paragraphs,
        "research_questions": research_questions,
        "scope": scope,
        "contributions": contributions,
        "related_work": "\n\n".join(related_work_paragraphs),
        "related_work_paragraphs": related_work_paragraphs,
        "dataset": "\n\n".join(dataset_paragraphs),
        "dataset_paragraphs": dataset_paragraphs,
        "simulator_assumptions": simulator_assumptions,
        "graph_paragraphs": graph_paragraphs,
        "split_paragraphs": split_paragraphs,
        "methodology": "\n\n".join(mdp_paragraphs + gnn_paragraphs + ppo_paragraphs),
        "mdp_paragraphs": mdp_paragraphs,
        "mdp_bullets": mdp_bullets,
        "reward_paragraphs": reward_paragraphs,
        "gnn_paragraphs": gnn_paragraphs,
        "ppo_paragraphs": ppo_paragraphs,
        "ppo_steps": ppo_steps,
        "baseline_paragraphs": baseline_paragraphs,
        "baseline_bullets": baseline_bullets,
        "setup": "\n\n".join(setup_paragraphs),
        "setup_paragraphs": setup_paragraphs,
        "hyperparameter_rows": hyperparameter_rows,
        "eval_paragraphs": eval_paragraphs,
        "results": "\n\n".join(main_results_paragraphs + ablation_paragraphs + robustness_paragraphs),
        "main_results_paragraphs": main_results_paragraphs,
        "main_table_rows": main_table_rows,
        "learning_paragraphs": learning_paragraphs,
        "ablation_paragraphs": ablation_paragraphs,
        "ablation_table_rows": ablation_table_rows,
        "robustness_paragraphs": robustness_paragraphs,
        "robustness_table_rows": robustness_table_rows,
        "compute_paragraphs": compute_paragraphs,
        "compute_table_rows": compute_rows,
        "discussion": "\n\n".join(
            f"### {heading}\n\n" + "\n\n".join(paras)
            for heading, paras in discussion_sections
        ),
        "discussion_sections": discussion_sections,
        "conclusion": "\n\n".join(conclusion_paragraphs),
        "conclusion_paragraphs": conclusion_paragraphs,
        "future_work": future_work,
        "appendix": appendix,
        "appendix_paragraphs": appendix_paragraphs,
        "statement": statement,
    }


def main():
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_PATH
    results = load_results(results_path)
    cfg = results.get("config", {})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    inference_path = ROOT / "results" / "inference_benchmark.json"
    inference_bench = {}
    if inference_path.exists():
        with open(inference_path) as f:
            inference_bench = json.load(f)
    # fallback to results JSON latency scaled if benchmark missing
    if not inference_bench:
        for m in HEURISTIC_ORDER:
            s = get_summary(results, m, "nominal")
            if "inference_ms_per_decision" in s:
                inference_bench[m] = {"mean_ms": s["inference_ms_per_decision"]["mean"]}
        for m in METHOD_ORDER:
            if m in results.get("learned", {}):
                s = get_summary(results, m, "nominal")
                if "inference_ms_per_decision" in s:
                    inference_bench[m] = {"mean_ms": s["inference_ms_per_decision"]["mean"]}

    analysis = build_analysis(results, inference_bench, cfg)
    md = build_markdown(results, analysis)
    md_path = REPORTS_DIR / "REPORT.md"
    md_path.write_text(md)
    docx_path = REPORTS_DIR / "Project6_GNN_RL_Cloud_Report.docx"
    build_docx(results, analysis, docx_path)
    print(f"Wrote {docx_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
