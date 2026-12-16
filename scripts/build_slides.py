"""Build the final presentation (reports/Project6_GNN_RL_Cloud_Presentation.pptx).

12 slides, 16:9, generated from results/experiment_results.json and
results/inference_benchmark.json so all numbers match the Word report.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_PATH = ROOT / "results" / "experiment_results.json"
BENCH_PATH = ROOT / "results" / "inference_benchmark.json"
PLOTS_DIR = ROOT / "results" / "plots"
OUT_PATH = ROOT / "reports" / "Project6_GNN_RL_Cloud_Presentation.pptx"

# Palette
NAVY = RGBColor(0x14, 0x2B, 0x4C)
BLUE = RGBColor(0x15, 0x65, 0xC0)
LIGHT_BLUE = RGBColor(0xE8, 0xF0, 0xFA)
MID_BLUE = RGBColor(0x2E, 0x54, 0x96)
ORANGE = RGBColor(0xEF, 0x6C, 0x00)
LIGHT_ORANGE = RGBColor(0xFF, 0xF3, 0xE0)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
LIGHT_GREEN = RGBColor(0xE8, 0xF5, 0xE9)
PURPLE = RGBColor(0x6A, 0x1B, 0x9A)
LIGHT_PURPLE = RGBColor(0xF3, 0xE5, 0xF5)
RED = RGBColor(0xC6, 0x28, 0x28)
LIGHT_RED = RGBColor(0xFD, 0xEB, 0xEC)
DARK = RGBColor(0x22, 0x2B, 0x33)
GREY = RGBColor(0x5A, 0x6B, 0x7B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
VERY_LIGHT = RGBColor(0xF6, 0xF8, 0xFB)
FONT = "Calibri"


def load_json(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def get_summary(results: Dict, method: str, setting: str = "nominal") -> Dict:
    if method in results.get("learned", {}):
        return results["learned"][method].get(setting, {}) or {}
    if method in results.get("heuristics", {}):
        return results["heuristics"][method].get(setting, {}) or {}
    return {}


def mv(summary: Dict, metric: str) -> Tuple[float, float]:
    if metric not in summary:
        return float("nan"), 0.0
    return float(summary[metric]["mean"]), float(summary[metric].get("std", 0.0))


def fmt(s: Dict, metric: str, digits: int = 3, signed: bool = False) -> str:
    m, sd = mv(s, metric)
    if not np.isfinite(m):
        return "N/A"
    sign = "+" if signed else ""
    return f"{m:{sign}.{digits}f} ± {sd:.{digits}f}"


# ------------------------------------------------------------------ #
# Basic slide helpers
# ------------------------------------------------------------------ #
def add_rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    return shp


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=16,
    color=DARK,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    italic=False,
    font=FONT,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    x,
    y,
    w,
    h,
    items: List,
    size=16,
    color=DARK,
    bullet_color=BLUE,
    spacing=6,
    line_spacing=1.0,
    bold_first=False,
):
    """items: list of strings or (bold_lead, rest, level) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    first = True
    for item in items:
        level = 0
        lead = None
        rest = item
        if isinstance(item, tuple):
            if len(item) == 3:
                lead, rest, level = item
            else:
                lead, rest = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(spacing)
        p.line_spacing = line_spacing
        p.level = level
        # manual bullet marker
        marker = "•  " if level == 0 else "–  "
        mr = p.add_run()
        mr.text = marker
        mr.font.name = FONT
        mr.font.size = Pt(size - (2 if level else 0))
        mr.font.color.rgb = bullet_color
        mr.font.bold = True
        if lead:
            r = p.add_run()
            r.text = lead
            r.font.name = FONT
            r.font.size = Pt(size - (2 if level else 0))
            r.font.bold = True
            r.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = rest
        r2.font.name = FONT
        r2.font.size = Pt(size - (2 if level else 0))
        r2.font.color.rgb = color
    return tb


def add_header(slide, title: str, subtitle: Optional[str] = None, idx: int = 1):
    add_rect(slide, 0, 0, 13.333, 0.88, NAVY)
    add_rect(slide, 0, 0.88, 13.333, 0.055, BLUE)
    add_text(slide, 0.45, 0.14, 11.6, 0.62, title, size=25, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_text(
        slide,
        12.25,
        0.22,
        0.85,
        0.45,
        f"{idx:02d}",
        size=14,
        color=RGBColor(0x9F, 0xC5, 0xF8),
        bold=True,
        align=PP_ALIGN.RIGHT,
    )
    if subtitle:
        add_text(slide, 0.5, 1.02, 12.3, 0.35, subtitle, size=12.5, color=GREY, italic=True)


def add_footer(slide, text="Project 6 — Graph RL for Cloud Computing Resource Allocation"):
    add_rect(slide, 0, 7.19, 13.333, 0.31, VERY_LIGHT)
    add_text(slide, 0.45, 7.23, 9.5, 0.23, text, size=9.5, color=GREY)
    add_text(
        slide,
        11.3,
        7.23,
        1.65,
        0.23,
        date.today().strftime("%b %d, %Y"),
        size=9.5,
        color=GREY,
        align=PP_ALIGN.RIGHT,
    )


def add_image_fit(slide, path: Path, x, y, w, h, border=True):
    if not path.exists():
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = w / h
    if aspect > box_aspect:
        dw = w
        dh = w / aspect
    else:
        dh = h
        dw = h * aspect
    dx = x + (w - dw) / 2
    dy = y + (h - dh) / 2
    pic = slide.shapes.add_picture(str(path), Inches(dx), Inches(dy), Inches(dw), Inches(dh))
    if border:
        pic.line.color.rgb = RGBColor(0xD5, 0xDD, 0xE6)
        pic.line.width = Pt(0.75)
    return pic


def add_card(slide, x, y, w, h, title, body, fill=LIGHT_BLUE, accent=BLUE, title_size=14, body_size=12, body_color=DARK):
    add_rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    add_rect(slide, x, y, 0.075, h, accent)
    add_text(slide, x + 0.16, y + 0.08, w - 0.26, 0.34, title, size=title_size, color=accent, bold=True)
    add_text(slide, x + 0.16, y + 0.42, w - 0.26, h - 0.48, body, size=body_size, color=body_color)


def set_cell(cell, text, size=10.5, bold=False, color=DARK, fill=None, align=PP_ALIGN.CENTER):
    cell.text = ""
    tf = cell.text_frame
    tf.word_wrap = True
    cell.margin_left = Inches(0.04)
    cell.margin_right = Inches(0.04)
    cell.margin_top = Inches(0.015)
    cell.margin_bottom = Inches(0.015)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = str(text)
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    else:
        cell.fill.background()


def add_table(slide, x, y, w, headers, rows, col_widths, font_size=10.5, header_size=11, row_height=0.33, highlight_rows=None):
    nrows = len(rows) + 1
    ncols = len(headers)
    total_h = row_height * nrows
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(total_h))
    table = shape.table
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    for i in range(nrows):
        table.rows[i].height = Inches(row_height)
    for j, h in enumerate(headers):
        set_cell(table.cell(0, j), h, size=header_size, bold=True, color=WHITE, fill=NAVY, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    highlight_rows = highlight_rows or set()
    for i, row in enumerate(rows, start=1):
        is_hl = (i - 1) in highlight_rows
        bg = LIGHT_BLUE if is_hl else (VERY_LIGHT if i % 2 == 0 else WHITE)
        for j, val in enumerate(row):
            set_cell(
                table.cell(i, j),
                val,
                size=font_size,
                bold=is_hl,
                color=NAVY if is_hl else DARK,
                fill=bg,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER,
            )
    return table


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------ #
# Build slides
# ------------------------------------------------------------------ #
def build_deck(results: Dict, bench: Dict) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    hm = results.get("learned", {})
    seeds = results.get("config", {}).get("training", {}).get("seeds", [0, 1, 2, 3, 4])
    n_seeds = len(seeds)
    eval_eps = results.get("config", {}).get("evaluation", {}).get("eval_episodes", 40)
    robust_eps = results.get("config", {}).get("evaluation", {}).get("robust_eval_episodes", 20)
    nominal = {m: get_summary(results, m, "nominal") for m in ["Random", "FirstFit", "BestFit", "LeastLoaded", "LargestFree", "GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]}
    stress = {m: get_summary(results, m, "stress") for m in nominal}
    unseen = {m: get_summary(results, m, "unseen_8") for m in nominal}
    g = nominal["GNN+PPO"]
    bf = nominal["BestFit"]
    g_sla, g_sla_sd = mv(g, "sla_rate")
    bf_sla, bf_sla_sd = mv(bf, "sla_rate")
    mlp_sla, _ = mv(nominal["MLP+PPO"], "sla_rate")
    nt_sla, _ = mv(nominal["GNN-NoTopology+PPO"], "sla_rate")
    bc_sla, _ = mv(nominal["GNN-BC"], "sla_rate")
    g_rew, _ = mv(g, "episode_reward")
    bf_rew, _ = mv(bf, "episode_reward")

    # ---------------- Slide 1: Title ----------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, 13.333, 7.5, NAVY)
    add_rect(s, 0, 0, 0.22, 7.5, BLUE)
    add_rect(s, 10.9, 0, 2.433, 7.5, RGBColor(0x19, 0x35, 0x5C))
    add_rect(s, 10.2, 0, 0.7, 7.5, BLUE)
    # decorative graph nodes
    add_rect(s, 11.35, 1.55, 0.075, 1.3, RGBColor(0x64, 0xB5, 0xF6))
    add_rect(s, 12.25, 1.55, 0.075, 1.3, RGBColor(0x64, 0xB5, 0xF6))
    add_rect(s, 11.35, 3.95, 0.075, 1.3, RGBColor(0xFB, 0x8C, 0x00))
    add_rect(s, 12.25, 3.95, 0.075, 1.3, RGBColor(0xFB, 0x8C, 0x00))
    for cx, cy, col in [(11.7, 2.2, "blue"), (12.6, 2.2, "blue"), (11.7, 4.6, "orange"), (12.6, 4.6, "orange")]:
        c = RGBColor(0x64, 0xB5, 0xF6) if col == "blue" else RGBColor(0xFB, 0x8C, 0x00)
        add_rect(s, cx - 0.22, cy - 0.22, 0.44, 0.44, c, shape=MSO_SHAPE.OVAL)
    add_rect(s, 11.48, 2.35, 0.5, 0.05, RGBColor(0x64, 0xB5, 0xF6))
    add_rect(s, 11.48, 4.75, 0.5, 0.05, RGBColor(0xFB, 0x8C, 0x00))
    add_rect(s, 11.7, 2.9, 0.05, 0.85, RGBColor(0xFB, 0x8C, 0x00))
    add_rect(s, 12.6, 2.9, 0.05, 0.85, RGBColor(0xFB, 0x8C, 0x00))

    add_rect(s, 0.75, 0.85, 2.35, 0.42, ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3)
    add_text(s, 0.85, 0.92, 2.2, 0.28, "PROJECT 6 · GNN + RL", size=12, color=WHITE, bold=True)
    add_text(s, 0.75, 1.75, 9.3, 1.85, "Graph RL for Cloud Computing Resource Allocation", size=36, color=WHITE, bold=True)
    add_text(
        s,
        0.78,
        3.55,
        9.1,
        1.1,
        "Heterogeneous Graph Attention + Masked PPO for Task Placement in a Rack-Topology Cluster",
        size=19,
        color=RGBColor(0xBD, 0xD7, 0xFE),
    )
    add_rect(s, 0.78, 4.95, 3.6, 0.04, ORANGE)
    add_text(s, 0.78, 5.18, 9.0, 0.4, "Graph Neural Networks + Reinforcement Learning — Course Project", size=14, color=RGBColor(0xE2, 0xE8, 0xF0))
    add_text(s, 0.78, 5.65, 9.0, 0.36, "Team member(s) / ID(s): [Name / Student ID]   ·   Instructor: [Instructor name]", size=12.5, color=RGBColor(0xC7, 0xD2, 0xDF))
    add_text(s, 0.78, 6.12, 9.0, 0.36, f"Repository: github.com/ahmedabdellmaksoud/gnn-rl-project   ·   {date.today().strftime('%B %d, %Y')}", size=12, color=RGBColor(0x9F, 0xB3, 0xC8))
    add_notes(
        s,
        "Good morning/afternoon. Today I present Project 6: Graph RL for Cloud Computing Resource "
        "Allocation. The proposed method combines a heterogeneous graph attention encoder with masked "
        "PPO for task placement in a small rack-topology cluster. I will cover the graph/MDP design, "
        "baselines, main results, ablation, robustness, and limitations.",
    )

    # ---------------- Slide 2: Motivation & RQs ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Motivation & Research Questions", "Why cloud placement is a graph-structured sequential decision problem", idx=2)
    add_text(s, 0.5, 1.48, 5.9, 0.35, "Problem", size=16, color=BLUE, bold=True)
    add_bullets(
        s,
        0.5,
        1.88,
        5.95,
        4.9,
        [
            ("Heterogeneous demand: ", "tasks differ in CPU, memory, duration, and deadline; servers differ in capacity and rack locality.", 0),
            ("Myopic heuristics: ", "FirstFit / BestFit / LeastLoaded are fast but ignore future arrivals and long-horizon trade-offs.", 0),
            ("Cloud state is a graph: ", "server nodes, a task node, rack-topology edges, and feasibility-aware task–server candidate edges.", 0),
            ("Why GNN + RL: ", "message passing captures topology; permutation-equivariant scoring handles a variable number of servers; PPO optimizes the long-run SLA/locality/energy objective.", 0),
            ("Scope: ", "synthetic trace-inspired simulator, 6 servers / 2 racks by default; no raw Google/Alibaba trace replay.", 0),
        ],
        size=15.5,
        spacing=10,
    )
    rq_cards = [
        ("RQ1 · Main performance", "Does GNN + masked PPO match or beat classical placement heuristics, especially BestFit?", LIGHT_BLUE, BLUE),
        ("RQ2 · Graph vs flat RL", "How does GNN+PPO compare with MLP+PPO under the same features and PPO budget?", LIGHT_ORANGE, ORANGE),
        ("RQ3 · RL vs imitation", "Does PPO add value over supervised GNN behavior cloning of BestFit (GNN-BC)?", LIGHT_GREEN, GREEN),
        ("RQ4 · Ablation & transfer", "What happens without topology edges, on an unseen 8-server cluster, and under workload stress?", LIGHT_PURPLE, PURPLE),
    ]
    x0, y0, cw, ch, gap = 6.75, 1.55, 6.1, 1.26, 0.13
    for i, (title, body, fill, accent) in enumerate(rq_cards):
        add_card(s, x0, y0 + i * (ch + gap), cw, ch, title, body, fill=fill, accent=accent, title_size=13.5, body_size=12.2)
    add_footer(s)
    add_notes(
        s,
        "Motivation: cloud placement couples heterogeneous resources, deadlines, and rack locality; "
        "heuristics are myopic. The graph formulation is natural and permits variable server counts. "
        "We state four research questions covering main performance, graph-vs-MLP, RL-vs-imitation, "
        "and ablation plus out-of-distribution generalization.",
    )

    # ---------------- Slide 3: Graph representation ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Graph Representation: Heterogeneous, Dynamic, Rack-Aware", "One graph snapshot per decision: server nodes + head-of-queue task node", idx=3)
    add_image_fit(s, PLOTS_DIR / "cluster_topology.png", 0.35, 1.35, 5.55, 4.85)
    add_text(s, 0.45, 6.25, 5.4, 0.65, "Default cluster: 6 servers in 2 racks; alternating 8c/16GB and 16c/32GB servers. Solid = intra-rack link, dashed = cross-rack link.", size=11.5, color=GREY, italic=True)
    add_bullets(
        s,
        6.15,
        1.36,
        6.75,
        5.5,
        [
            ("Server nodes (M × 9): ", "free/used CPU & memory fractions, running-task count, remaining work, recent CPU-utilization EMA, capacity composite, rack id.", 0),
            ("Task node (1 × 8): ", "present flag, CPU/memory request, duration, wait time, deadline slack, queue occupancy, preferred rack.", 0),
            ("Server–server edges (3): ", "same-rack flag, bandwidth, latency — static rack topology, bidirectional.", 0),
            ("Task–server candidate edges (4): ", "feasibility, CPU margin after placement, memory margin after placement, preferred-rack match; reverse edges feed server context back to the task.", 0),
            ("Dynamic & size-flexible: ", "node features and candidate edges change every tick; feature dimension is constant, only M changes.", 0),
        ],
        size=14.5,
        spacing=9,
    )
    add_footer(s)
    add_notes(
        s,
        "The state is a heterogeneous graph. Server and task features are listed on the right; rack "
        "topology is encoded as server-server edges with bandwidth/latency features, and every task-server "
        "pair has candidate placement edges carrying feasibility and resource margins. Because parameters "
        "are shared across server nodes, the encoder can process 8 servers without retraining.",
    )

    # ---------------- Slide 4: MDP ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "MDP Formulation", "State, masked action, transition, and multi-objective reward", idx=4)
    cards = [
        (0.45, 1.35, 6.15, 2.1, "State s_t", "Heterogeneous graph snapshot (server 9-d, task 8-d, candidate edges 4-d, rack edges 3-d) + boolean action mask of length M+1.", LIGHT_BLUE, BLUE),
        (6.73, 1.35, 6.15, 2.1, "Action a_t (masked)", "Assign head-of-queue task to any feasible server i ∈ {0…M−1}; action M defers only when no server fits (or queue is empty). Work-conserving mask prevents invalid placement.", LIGHT_ORANGE, ORANGE),
        (0.45, 3.6, 6.15, 2.1, "Transition", "Placing a task reserves CPU+memory until t+duration; each step completes finished jobs, updates utilization EMA, and appends the next arrival (1 task/tick, 50 arrivals).", LIGHT_GREEN, GREEN),
        (6.73, 3.6, 6.15, 2.1, "Reward (γ = 0.99)", "SLA ±1, wait penalty ∝ min(wait,20), rack locality ±0.2, energy −0.05·mean power, forced defer −0.5, drop −2, invalid/masked −5.", LIGHT_PURPLE, PURPLE),
    ]
    for x, y, w, h, title, body, fill, accent in cards:
        add_card(s, x, y, w, h, title, body, fill=fill, accent=accent, title_size=16, body_size=13.5)
    add_rect(s, 0.45, 5.98, 12.43, 0.82, VERY_LIGHT, line=RGBColor(0xD5, 0xDD, 0xE6), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    add_text(
        s,
        0.68,
        6.08,
        11.95,
        0.32,
        "R_t = 1[complete ≤ deadline] − 1[complete > deadline] − 0.25·min(wait, 20)/10 + 0.2·(2·1[same rack] − 1) − 0.05·mean_power",
        size=15,
        color=NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        s,
        0.68,
        6.43,
        11.95,
        0.27,
        "Episode: 50 tasks, queue cap 10; terminates when arrivals done, queue empty & no running tasks; truncated at 90 ticks. PPO uses γ=0.99, GAE λ=0.95.",
        size=11.5,
        color=GREY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(s)
    add_notes(
        s,
        "The mask is applied to the policy logits, so the policy never chooses infeasible servers and "
        "cannot needlessly defer. The reward balances SLA satisfaction with wait, locality, and energy. "
        "Each transition advances time, finishes tasks, and brings one new arrival for the first 50 ticks.",
    )

    # ---------------- Slide 5: Architecture ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Proposed Method: Heterogeneous GAT + Masked PPO", "2-layer HeteroConv/GAT encoder shared by actor and critic (PyTorch Geometric)", idx=5)
    add_image_fit(s, PLOTS_DIR / "architecture.png", 0.45, 1.32, 12.4, 4.2)
    bottom_cards = [
        (0.45, "Hetero GAT Encoder", "2 layers · 2 attention heads · hidden 64 · LayerNorm + ELU · relation-specific GATConv for server–server, task→server and server→task edges.", LIGHT_BLUE, BLUE),
        (4.72, "Discrete Masked Actor", "Pairwise score [h_server_i , h_task] per server + separate defer head over [h_task, mean(h_server)]; masked softmax; shared value head.", LIGHT_GREEN, GREEN),
        (8.99, "PPO Training", "2,048-step rollouts · 8 epochs · minibatch 128 · clip 0.2 · lr 1e-4 · 24,576 env steps per seed · 81,347 parameters.", LIGHT_ORANGE, ORANGE),
    ]
    for x, title, body, fill, accent in bottom_cards:
        add_card(s, x, 5.66, 3.89, 1.34, title, body, fill=fill, accent=accent, title_size=12.5, body_size=10.8)
    add_footer(s)
    add_notes(
        s,
        "The encoder uses PyTorch Geometric HeteroConv with GATConv per relation. Server embeddings are "
        "scored pairwise with the task embedding, which is permutation-equivariant and works for any "
        "number of servers. The shared encoder feeds the actor logits and a scalar value; PPO trains with "
        "GAE and action masking. Total model size is 81,347 parameters.",
    )

    # ---------------- Slide 6: Setup & baselines ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Experimental Setup & Baselines", "Fair comparison: same environment, fixed test seeds, identical PPO budget", idx=6)
    rows = [
        ["Heuristics", "Random, FirstFit, BestFit (expert), LeastLoaded, LargestFree — no learning"],
        ["MLP + PPO (no GNN)", "Flattened 86-d features → 128→128 tanh, masked PPO; fixed 6-server input"],
        ["GNN-BC (non-RL)", "Same GNN architecture; supervised cross-entropy to BestFit on 50 episodes"],
        ["GNN + PPO (proposed)", "Heterogeneous GAT + masked PPO; 2 layers, 2 heads, hidden 64"],
        ["GNN-NoTopology + PPO", "Ablation: remove server–server rack edges; all else identical"],
    ]
    add_table(
        s,
        0.45,
        1.45,
        6.4,
        ["Method", "Implementation"],
        rows,
        [1.72, 4.68],
        font_size=10.4,
        header_size=11,
        row_height=0.69,
        highlight_rows={3},
    )
    add_text(s, 0.5, 5.28, 6.2, 0.3, "Evaluation protocol", size=15, color=BLUE, bold=True)
    add_bullets(
        s,
        0.5,
        5.62,
        6.35,
        1.45,
        [
            f"{n_seeds} independent seeds (0–{n_seeds-1}); 24,576 env steps per RL seed; greedy evaluation.",
            f"{eval_eps} fixed nominal test episodes (seeds 90000–90039), separate from training seeds.",
            f"Robustness: {robust_eps} episodes on stress (duration ×1.25, slack ×0.85) and unseen 8-server cluster.",
        ],
        size=11.8,
        spacing=3,
    )
    add_text(s, 7.1, 1.45, 5.8, 0.3, "Evaluation metrics", size=15, color=BLUE, bold=True)
    add_bullets(
        s,
        7.1,
        1.8,
        5.8,
        2.25,
        [
            ("Primary: ", "SLA satisfaction rate (deadline met, drops count as violations) and episode reward.", 0),
            ("Performance: ", "mean / P95 / max response time, wait time, makespan, completion & drop rates.", 0),
            ("Efficiency & locality: ", "CPU/memory utilization, energy proxy, same-rack placement rate.", 0),
            ("Operations: ", "inference ms/decision, training wall-clock, parameter count, seed std.", 0),
        ],
        size=13.4,
        spacing=5,
    )
    add_text(s, 7.1, 4.28, 5.8, 0.3, "Compute & software", size=15, color=BLUE, bold=True)
    add_bullets(
        s,
        7.1,
        4.62,
        5.8,
        1.8,
        [
            ("Hardware: ", "CPU-only Linux machine, 16 logical cores / 14 GB RAM, 4 workers, 1 torch thread per job.", 0),
            ("Stack: ", "Python 3.14, PyTorch 2.11, PyTorch Geometric 2.8.1, Gymnasium 1.4, custom masked PPO.", 0),
            ("Training cost: ", "GNN+PPO ≈ 136 s/seed; MLP+PPO ≈ 15 s; GNN-BC ≈ 23 s; GNN-NoTopology ≈ 92 s.", 0),
            ("Inference: ", "GNN 1.83 ms vs MLP 0.049 ms vs BestFit 0.009 ms per decision.", 0),
        ],
        size=12.2,
        spacing=4,
    )
    add_footer(s)
    add_notes(
        s,
        "We compare five heuristics, MLP+PPO without graph structure, supervised GNN behavior cloning, "
        "our full GNN+PPO, and a topology-removal ablation. All RL methods get the exact same PPO budget "
        "and 5 seeds; evaluation uses 40 fixed nominal episodes and 20 robustness episodes. Everything ran "
        "on CPU only, with full training time and inference latency recorded.",
    )

    # ---------------- Slide 7: Main results table ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Main Results: Nominal 6-Server Cluster", f"{eval_eps} fixed test episodes · mean ± std across {n_seeds} seeds (learned) / episodes (heuristics)", idx=7)
    order = ["Random", "FirstFit", "BestFit", "GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]
    labels = {
        "Random": "Random feasible",
        "FirstFit": "First Fit",
        "BestFit": "Best Fit",
        "GNN-BC": "GNN-BC (non-RL)",
        "MLP+PPO": "MLP + PPO (no GNN)",
        "GNN-NoTopology+PPO": "GNN-NoTopology + PPO",
        "GNN+PPO": "GNN + PPO (proposed)",
    }
    table_rows = []
    for m in order:
        sm = nominal[m]
        table_rows.append([
            labels[m],
            fmt(sm, "sla_rate", 3),
            fmt(sm, "episode_reward", 2, signed=True),
            fmt(sm, "mean_response_time", 2),
            fmt(sm, "p95_response_time", 2),
            fmt(sm, "mean_cpu_utilization", 3),
            fmt(sm, "energy_proxy", 3),
            fmt(sm, "same_rack_rate", 3),
        ])
    add_table(
        s,
        0.45,
        1.42,
        12.43,
        ["Method", "SLA rate", "Reward", "Mean resp.", "P95 resp.", "CPU util.", "Energy", "Same-rack"],
        table_rows,
        [2.42, 1.43, 1.45, 1.3, 1.3, 1.25, 1.25, 1.4],
        font_size=10.1,
        header_size=10.8,
        row_height=0.42,
        highlight_rows={6},
    )
    add_text(s, 0.5, 4.95, 12.3, 0.3, "Also evaluated: LeastLoaded (SLA 0.580) and LargestFree (SLA 0.589) — naive spread/max-free rules underperform strongly.", size=11.5, color=GREY, italic=True)
    takeaways = [
        (0.45, "Highest mean SLA", f"{g_sla:.3f} ± {g_sla_sd:.3f} vs BestFit {bf_sla:.3f} (+0.27 pp); reward {g_rew:.2f} vs {bf_rew:.2f} (−0.14, higher energy/utilization).", LIGHT_BLUE, BLUE),
        (4.72, "Very seed-stable", f"GNN+PPO std ±{g_sla_sd:.3f} SLA and ±{mv(g, 'episode_reward')[1]:.2f} reward across 5 seeds; heuristics have ±0.24–0.27 episode-level SLA spread.", LIGHT_GREEN, GREEN),
        (8.99, "Graph beats flat RL", f"GNN+PPO {g_sla:.3f} vs MLP+PPO {mlp_sla:.3f} SLA (+2.79 pp) and vs GNN-BC {bc_sla:.3f} (+2.10 pp), using the same features and budget.", LIGHT_ORANGE, ORANGE),
    ]
    for x, t, b, fill, accent in takeaways:
        add_card(s, x, 5.42, 3.89, 1.55, t, b, fill=fill, accent=accent, title_size=13.5, body_size=11.4)
    add_footer(s)
    add_notes(
        s,
        "This is the main nominal comparison. GNN+PPO achieves 0.771 SLA, essentially tied with BestFit's "
        "0.768 (within 0.3 pp) and higher than all other heuristics; its reward is marginally below BestFit "
        "because it runs at higher utilization and therefore pays more energy proxy cost. It beats MLP+PPO "
        "by 2.8 pp SLA and GNN-BC by 2.1 pp. Notice the tiny seed-to-seed variance for GNN+PPO; the large "
        "± values for heuristics are episode-level variability across the 40 test episodes.",
    )

    # ---------------- Slide 8: Main comparison figure ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Comparison Across Metrics", "Nominal 6-server cluster: bars are means, error bars ±1 std", idx=8)
    add_image_fit(s, PLOTS_DIR / "main_comparison.png", 0.45, 1.3, 12.43, 4.95)
    add_rect(s, 0.45, 6.38, 12.43, 0.68, LIGHT_BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    add_text(
        s,
        0.65,
        6.46,
        12.05,
        0.52,
        f"Trade-off: GNN+PPO reaches SLA {g_sla:.3f} with response {mv(g, 'mean_response_time')[0]:.2f} vs BestFit {mv(bf, 'mean_response_time')[0]:.2f}, "
        f"but packs more CPU ({mv(g, 'mean_cpu_utilization')[0]:.3f} vs {mv(bf, 'mean_cpu_utilization')[0]:.3f}) → energy {mv(g, 'energy_proxy')[0]:.3f} vs {mv(bf, 'energy_proxy')[0]:.3f}.",
        size=13.3,
        color=NAVY,
        bold=False,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_footer(s)
    add_notes(
        s,
        "Six-panel comparison across SLA, reward, response time, P95, energy, and same-rack rate. The "
        "proposed GNN+PPO is competitive with BestFit on all task metrics and far above random/least-loaded/"
        "largest-free. The slightly higher utilization and energy reflect the reward trade-off in this "
        "simulator's energy proxy.",
    )

    # ---------------- Slide 9: Learning dynamics ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Learning Dynamics During PPO Training", "Greedy evaluation every 4,096 steps on 5 episodes; mean ± std across 5 seeds", idx=9)
    add_image_fit(s, PLOTS_DIR / "learning_curves.png", 1.15, 1.28, 11.0, 4.35)
    dyn_cards = [
        (0.45, "GNN + PPO improves", "Mean SLA rises from ≈0.737 at 4,096 steps to ≈0.822 at 24,576 steps (mean reward ≈18.5 → 29.1).", LIGHT_BLUE, BLUE),
        (4.72, "Baselines lag", "MLP+PPO moves ≈0.770 → 0.810 SLA; no-topology GNN fluctuates ≈0.756–0.777 without sustained gain.", LIGHT_ORANGE, ORANGE),
        (8.99, "Evaluation noise", "Each point uses only 5 episodes (overloaded traces cause drops); final numbers use 40-episode test set → 0.771 SLA.", LIGHT_GREEN, GREEN),
    ]
    for x, t, b, fill, accent in dyn_cards:
        add_card(s, x, 5.75, 3.89, 1.27, t, b, fill=fill, accent=accent, title_size=13, body_size=10.9)
    add_footer(s)
    add_notes(
        s,
        "Training progress on 5 greedy evaluation episodes every 4,096 steps. GNN+PPO's mean SLA rises "
        "from about 0.737 to 0.822 over the 24,576-step budget, while MLP+PPO improves less and the "
        "no-topology ablation stays noisy and flat. The final reported 0.771 comes from a larger 40-episode "
        "test set, so it differs slightly from the 5-episode learning-curve endpoint.",
    )

    # ---------------- Slide 10: Ablation ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Ablation & Non-GNN / Non-RL Baselines", "Separating graph structure, topology edges, and RL training", idx=10)
    add_image_fit(s, PLOTS_DIR / "ablation.png", 0.45, 1.28, 12.43, 3.65)
    cards = [
        (0.45, "GNN vs MLP: +2.79 pp SLA", f"GNN+PPO {g_sla:.3f} ({g_rew:.2f} reward) vs MLP+PPO {mlp_sla:.3f} ({mv(nominal['MLP+PPO'], 'episode_reward')[0]:.2f}); same features & PPO budget. MLP cannot share across servers or process M≠6.", LIGHT_BLUE, BLUE),
        (4.72, "RL vs imitation: +2.10 pp SLA", f"GNN+PPO vs GNN-BC {bc_sla:.3f} ({mv(nominal['GNN-BC'], 'episode_reward')[0]:.2f} reward); seed std ±0.002 vs ±0.018. BC ties PPO on stress and is close on unseen-8 — honest nuance.", LIGHT_GREEN, GREEN),
        (8.99, "Topology matters: −3.00 pp SLA", f"NoTopology {nt_sla:.3f} ≈ MLP {mlp_sla:.3f} on nominal. On unseen 8 servers every no-topology seed acts exactly like FirstFit (SLA 0.968); full GNN reaches 0.982.", LIGHT_ORANGE, ORANGE),
    ]
    for x, t, b, fill, accent in cards:
        add_card(s, x, 5.12, 3.89, 1.88, t, b, fill=fill, accent=accent, title_size=13.5, body_size=11.4)
    add_footer(s)
    add_notes(
        s,
        "Three ablations/baselines: first, under identical PPO budget the flat MLP gets 0.743 SLA vs "
        "0.771 for GNN+PPO. Second, supervised GNN behavior cloning gets 0.750, showing RL adds ~2 pp "
        "SLA and much lower seed variance on nominal, though BC is very competitive under stress/unseen. "
        "Third, removing server-server topology edges drops SLA to 0.741 — almost equal to MLP — and on "
        "the unseen 8-server cluster the ablated policy matches FirstFit action-for-action in all seeds.",
    )

    # ---------------- Slide 11: Robustness ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Robustness & Generalization", "Zero-shot unseen 8-server cluster and stressed workload (20 episodes each)", idx=11)
    add_text(s, 0.45, 1.25, 6.1, 0.3, "Zero-shot unseen 8-server cluster", size=13.5, color=BLUE, bold=True)
    add_text(s, 6.75, 1.25, 6.1, 0.3, "Distribution shift: duration ×1.25, slack ×0.85", size=13.5, color=BLUE, bold=True)
    add_image_fit(s, PLOTS_DIR / "robustness_unseen_size.png", 0.35, 1.58, 6.25, 2.65)
    add_image_fit(s, PLOTS_DIR / "robustness_stress.png", 6.73, 1.58, 6.25, 2.65)
    unseen_cards = [
        (0.45, "Unseen 8 servers", f"GNN+PPO {mv(unseen['GNN+PPO'], 'sla_rate')[0]:.3f} ± {mv(unseen['GNN+PPO'], 'sla_rate')[1]:.3f} SLA (best); BestFit {mv(unseen['BestFit'], 'sla_rate')[0]:.3f}, GNN-BC {mv(unseen['GNN-BC'], 'sla_rate')[0]:.3f}, NoTopology {mv(unseen['GNN-NoTopology+PPO'], 'sla_rate')[0]:.3f} = FirstFit; MLP+PPO N/A (fixed M=6).", LIGHT_GREEN, GREEN),
        (4.72, "Stress workload", f"GNN+PPO {mv(stress['GNN+PPO'], 'sla_rate')[0]:.3f} ± {mv(stress['GNN+PPO'], 'sla_rate')[1]:.3f} SLA; BestFit {mv(stress['BestFit'], 'sla_rate')[0]:.3f}, GNN-BC {mv(stress['GNN-BC'], 'sla_rate')[0]:.3f}, MLP+PPO {mv(stress['MLP+PPO'], 'sla_rate')[0]:.3f}, NoTopology {mv(stress['GNN-NoTopology+PPO'], 'sla_rate')[0]:.3f}, Random {mv(stress['Random'], 'sla_rate')[0]:.3f}.", LIGHT_ORANGE, ORANGE),
        (8.99, "Takeaway", "All policies degrade gracefully under stress; the GNN keeps a size-flexible policy within 1.2 pp SLA of BestFit, while the flat MLP cannot even run on 8 servers.", LIGHT_BLUE, BLUE),
    ]
    for x, t, b, fill, accent in unseen_cards:
        add_card(s, x, 4.45, 3.89, 2.05, t, b, fill=fill, accent=accent, title_size=13.5, body_size=12.0)
    add_footer(s)
    add_notes(
        s,
        "Two robustness tests. On the unseen 8-server cluster, GNN+PPO gets 0.982 SLA, actually slightly "
        "above BestFit (0.975); GNN-BC also does well (0.979). The no-topology ablation gets 0.968, which is "
        "exactly FirstFit — we verified all 5 seeds matched FirstFit actions across all 20 episodes. "
        "MLP+PPO cannot run on 8 servers at all due to its fixed 86-dim input. Under stress, GNN+PPO and "
        "GNN-BC both get 0.535, slightly below BestFit's 0.547 but above MLP and NoTopology; all methods "
        "drop by roughly 22–24 pp SLA.",
    )

    # ---------------- Slide 12: Conclusion ----------------
    s = prs.slides.add_slide(blank)
    add_header(s, "Conclusion, Limitations & Reproducibility", "What the results show — and what they do not", idx=12)
    add_text(s, 0.5, 1.42, 6.1, 0.32, "Key findings", size=16, color=BLUE, bold=True)
    add_bullets(
        s,
        0.5,
        1.8,
        6.15,
        3.5,
        [
            ("Competitive & stable: ", f"GNN+PPO reaches {g_sla:.3f} ± {g_sla_sd:.3f} SLA, matching BestFit ({bf_sla:.3f}) and beating MLP+PPO ({mlp_sla:.3f}), GNN-BC ({bc_sla:.3f}) and NoTopology ({nt_sla:.3f}).", 0),
            ("Graph representation matters: ", f"MLP+PPO trails by 2.8 pp; removing service topology edges drops SLA by 3.0 pp — topology message passing is the main nominal graph benefit.", 0),
            ("Size-flexible: ", "GNN policies run zero-shot on 8 servers (GNN+PPO 0.982 SLA, best); the fixed-size MLP cannot be applied at all.", 0),
            ("Honest caveat: ", "BestFit remains a very strong baseline; GNN+PPO's nominal reward (19.62) is slightly below BestFit (19.76) due to higher utilization/energy and RL-vs-BC gains are condition-dependent.", 0),
        ],
        size=13.2,
        spacing=7,
    )
    add_text(s, 6.95, 1.42, 5.9, 0.32, "Limitations & future work", size=16, color=ORANGE, bold=True)
    add_bullets(
        s,
        6.95,
        1.8,
        5.85,
        3.5,
        [
            "Synthetic trace-inspired simulator, not real trace replay; head-of-queue only; no preemption/migration.",
            "Hand-set reward weights; energy proxy penalizes high utilization mechanically.",
            "Small clusters (6–8 servers) and modest 24.5k-step PPO budget on CPU; 5 seeds.",
            "Future: larger clusters/real trace statistics, richer actions, tuned architectures, constrained/safe RL.",
        ],
        size=12.8,
        spacing=6,
        bullet_color=ORANGE,
    )
    add_rect(s, 0.45, 5.55, 12.43, 1.46, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    add_text(s, 0.7, 5.68, 11.95, 0.3, "Reproducibility", size=14, color=RGBColor(0x9F, 0xC5, 0xF8), bold=True)
    add_text(
        s,
        0.7,
        6.02,
        11.95,
        0.85,
        "Repository: github.com/ahmedabdellmaksoud/gnn-rl-project  ·  `configs/default.json`  ·  saved checkpoints in `results/models/`  ·  results/plots/report generated by scripts.\n"
        "Run: `python scripts/run_experiments.py --workers 4 --seeds 5 --timesteps 24576 --eval-episodes 40` → `make_plots.py` → `benchmark_inference.py` → `build_report.py` / `build_slides.py`.",
        size=10.8,
        color=WHITE,
    )
    add_footer(s)
    add_notes(
        s,
        "To summarize: GNN+PPO matches the strong BestFit heuristic on nominal SLA with very low seed "
        "variance, beats MLP+PPO and GNN behavior cloning, and generalizes zero-shot to an 8-server "
        "cluster where the flat MLP cannot run. The topology ablation shows the graph benefit comes "
        "largely from server-server message passing. Limitations include the synthetic simulator, small "
        "cluster, and hand-set reward weights. Everything is reproducible via the README and scripts. "
        "Thank you — questions welcome.",
    )

    return prs


def main():
    results = load_json(RESULTS_PATH)
    bench = load_json(BENCH_PATH) if BENCH_PATH.exists() else {}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = build_deck(results, bench)
    prs.save(OUT_PATH)
    print(f"Wrote {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
