#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM Workshop Demo
=================
Two models loaded simultaneously:
  • Qwen/Qwen3-8B               — reasoning model (enable_thinking=True)
  • meta-llama/Meta-Llama-3-8B-Instruct — standard model (no think block)

"Run Reasoning" updates only the Compare Answers tab.
"Run Standard"  updates Compare Answers + Tokenisation + Logit Lens + Attention.

Logit Lens shows the final layer's top-5 next-token predictions for every
*generated* token — so you can see exactly what the model was most likely
to say at each step.

Attention uses attn_implementation="eager" so attention weights are always
returned (flash-attention silently drops them).

Usage
-----
    pip install --upgrade "tokenizers>=0.21" "transformers>=4.51" accelerate gradio plotly torch
    python LLM_demo_workshop.py
    # open http://localhost:7860
"""

import re
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plotly.graph_objects as go
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
MODEL_R   = "Qwen/Qwen3-8B"                          # reasoning
MODEL_S   = "meta-llama/Meta-Llama-3-8B-Instruct"    # standard (no thinking)
APP_TITLE = "LLM Workshop · Reasoning vs Standard"
PORT      = 7860
ACCENT_R  = "#7C3AED"   # purple  — reasoning
ACCENT_S  = "#059669"   # green   — standard
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_Q = "How many r's are in the word strawberry?"

PASTEL = [
    "#FF9AA2", "#FFB347", "#FDFD96", "#77DD77", "#AEC6CF",
    "#C3B1E1", "#FFD1DC", "#B5EAD7", "#FFDAC1", "#E2F0CB",
    "#C7CEEA", "#B0E0E6", "#F0E6FF", "#FFFACD", "#E6E6FA",
]

# ──────────────────────────────────────────────────────────────
# Load models
# ──────────────────────────────────────────────────────────────
print(f"Loading reasoning model: {MODEL_R} …")
tokenizer_r = AutoTokenizer.from_pretrained(MODEL_R, trust_remote_code=True)
model_r = AutoModelForCausalLM.from_pretrained(
    MODEL_R, trust_remote_code=True, torch_dtype=torch.bfloat16,
).to(DEVICE)
model_r.eval()
if tokenizer_r.pad_token_id is None:
    tokenizer_r.pad_token_id = tokenizer_r.eos_token_id

NUM_LAYERS_R = model_r.config.num_hidden_layers
NUM_HEADS_R  = model_r.config.num_attention_heads
print(f"  Reasoning ready — {NUM_LAYERS_R} layers, {NUM_HEADS_R} heads")

print(f"Loading standard model: {MODEL_S} …")
tokenizer_s = AutoTokenizer.from_pretrained(MODEL_S)
model_s = AutoModelForCausalLM.from_pretrained(
    MODEL_S,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",   # required so output_attentions=True works
).to(DEVICE)
model_s.eval()
if tokenizer_s.pad_token_id is None:
    tokenizer_s.pad_token_id = tokenizer_s.eos_token_id

NUM_LAYERS_S = model_s.config.num_hidden_layers
NUM_HEADS_S  = model_s.config.num_attention_heads
print(f"  Standard ready  — {NUM_LAYERS_S} layers, {NUM_HEADS_S} heads")


# ──────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────
def _safe(s: str) -> str:
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace(" ", "·"))


# ──────────────────────────────────────────────────────────────
# 1. LLM inference
# ──────────────────────────────────────────────────────────────
def run_reasoning(question: str, max_new_tokens: int = 1024):
    """Qwen3 with enable_thinking=True. Returns (thoughts, answer)."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": question},
    ]
    prompt = tokenizer_r.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer_r([prompt], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out_ids = model_r.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=0.6, top_p=0.95,
            pad_token_id=tokenizer_r.eos_token_id,
        )
    full_txt = tokenizer_r.decode(
        out_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )
    m = re.search(r"<think>(.*?)</think>", full_txt, re.DOTALL)
    if m:
        thoughts = m.group(1).strip()
        answer   = re.sub(r"<think>.*?</think>", "", full_txt, flags=re.DOTALL).strip()
    else:
        thoughts = "*(no `<think>` block found)*"
        answer   = full_txt.strip()
    return thoughts, answer


def run_standard(question: str, max_new_tokens: int = 256):
    """Llama3 greedy decode. Returns (answer, full_ids_cpu, input_len)."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": question},
    ]
    prompt = tokenizer_s.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs   = tokenizer_s([prompt], return_tensors="pt").to(DEVICE)
    inp_len  = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out_ids = model_s.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None,
            pad_token_id=tokenizer_s.eos_token_id,
        )
    answer = tokenizer_s.decode(
        out_ids[0][inp_len:], skip_special_tokens=True
    ).strip()
    return answer, out_ids.cpu(), inp_len


# ──────────────────────────────────────────────────────────────
# 2. Tokenisation — question tokens + answer tokens, both visible
# ──────────────────────────────────────────────────────────────
def _chip_html(tok: str, tid: int, idx: int, pastel_offset: int = 0) -> str:
    col = PASTEL[(idx + pastel_offset) % len(PASTEL)]
    return (
        f"<span class='tok-chip' title='ID {tid}' "
        f"style='background:{col};border-radius:5px;padding:3px 7px;"
        f"margin:2px 3px;display:inline-block;cursor:default;'>"
        f"<strong>{_safe(tok)}</strong>"
        f"<br><small>#{tid}</small>"
        f"</span>"
    )


def tokenize_html(answer: str) -> str:
    if not answer.strip():
        return "<p style='color:#888;'>Run the standard model first.</p>"
    a_ids = tokenizer_s.encode(answer, add_special_tokens=False)
    a_dec = [tokenizer_s.decode([i]) for i in a_ids]
    chips = "".join(_chip_html(t, tid, i) for i, (t, tid) in enumerate(zip(a_dec, a_ids)))
    label = (
        f"<p style='color:#aaa;font-size:13px;margin:0 0 6px;'>"
        f"<strong>Generated answer</strong> — {len(a_ids)} tokens</p>"
    )
    wrap = (
        "<div style='font-family:monospace;font-size:15px;line-height:3;"
        "padding:12px;background:#12122a;border-radius:8px;overflow-x:auto;'>"
    )
    return label + wrap + chips + "</div>"


# ──────────────────────────────────────────────────────────────
# 3. Logit Lens — final layer, GENERATED tokens only, top-5 shown as heatmap
# ──────────────────────────────────────────────────────────────
def compute_logit_lens(full_ids: torch.Tensor, input_len: int):
    """
    Run forward pass on full sequence (input + generated).
    Return top-5 predictions for each *generated* token position.

    At generation step j, the model predicted token full_ids[input_len+j] from
    the logit at position (input_len + j - 1).  With greedy decode the top-1
    prediction matches the actual generated token.
    """
    full_ids_gpu = full_ids.to(DEVICE)
    full_len     = full_ids_gpu.shape[1]
    gen_len      = full_len - input_len

    if gen_len <= 0:
        return [], {}, []

    with torch.no_grad():
        out    = model_s(full_ids_gpu, output_hidden_states=True)
        normed = model_s.model.norm(out.hidden_states[-1][0])  # (full_len, hidden)
        logits = model_s.lm_head(normed)                       # (full_len, vocab)
        probs  = torch.softmax(logits.float(), dim=-1)

    # Logit at position (input_len-1 + j) predicted generated token j
    pred_probs = probs[input_len - 1 : full_len - 1]  # (gen_len, vocab)
    p5, i5     = torch.topk(pred_probs, 5, dim=-1)

    # Labels: actual generated tokens
    gen_ids   = full_ids_gpu[0, input_len:full_len].tolist()
    gen_strs  = [tokenizer_s.decode([t]).strip() or f"<{t}>" for t in gen_ids]

    top5_toks = [
        [tokenizer_s.decode([x.item()]).strip() or f"<{x.item()}>" for x in row]
        for row in i5
    ]
    return gen_strs, {"probs": p5.cpu().numpy(), "top5": top5_toks}, gen_ids


def plot_logit_lens(gen_strs, data):
    """
    5-row heatmap: rows = Top-1…Top-5 predictions, cols = generated token positions.
    The actual generated token is shown on the x-axis.  With greedy decode the
    Top-1 row should match the x-label at every column.
    """
    if not gen_strs or not data:
        return go.Figure()

    probs = data["probs"]   # (gen_len, 5)
    top5  = data["top5"]    # gen_len × list[5]
    n     = len(gen_strs)

    # z[rank][col] = probability,  texts[rank][col] = predicted token string
    z     = [[float(probs[j, r]) for j in range(n)] for r in range(5)]
    texts = [[top5[j][r][:12]    for j in range(n)] for r in range(5)]
    hover_row = [
        f"<b>Generated: '{gen_strs[j]}'</b>  step {j}<br>"
        + "<br>".join(f"#{rr+1}: '{top5[j][rr]}' ({probs[j,rr]:.3f})" for rr in range(5))
        for j in range(n)
    ]
    hover = [hover_row for _ in range(5)]

    fig = go.Figure(go.Heatmap(
        z=z,
        text=texts,
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        texttemplate="%{text}",
        x=[f"→{s}" for s in gen_strs],
        y=["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"],
        colorscale="RdYlGn", zmin=0, zmax=1,
        showscale=True,
        colorbar=dict(title="Prob", thickness=12),
        textfont=dict(size=9, color="black"),
    ))
    fig.update_layout(
        title=dict(
            text=(
                "Logit Lens — Top-5 Next-Token Predictions per Generated Token "
                "(Final Layer)<br>"
                "<sup>x-axis = token actually generated  ·  "
                "Top-1 row should match x-label for greedy decode  ·  "
                "green = high confidence</sup>"
            ),
            font=dict(size=13, color="white"),
        ),
        xaxis=dict(
            title="Generated token (→label)",
            tickangle=-40,
            tickfont=dict(size=10, color="white"),
            title_font=dict(color="white"),
        ),
        yaxis=dict(
            title="Rank",
            tickfont=dict(size=11, color="white"),
            title_font=dict(color="white"),
            autorange="reversed",
        ),
        height=max(320, n * 14 + 200),
        margin=dict(t=110, b=90, l=80, r=55),
        paper_bgcolor="#0f0f1a",
        plot_bgcolor="#0f0f1a",
        font=dict(color="white"),
    )
    return fig


# ──────────────────────────────────────────────────────────────
# 4. Attention — full sequence, layer/head interactive
# ──────────────────────────────────────────────────────────────
MAX_ATTN_TOKS = 40   # cap sequence length shown in attention matrix


def compute_attention(full_ids: torch.Tensor, input_len: int):
    """
    Forward pass with output_attentions=True on the full sequence (capped).
    Returns (tok_strs, attn_list, input_len_capped).
    """
    full_ids_gpu = full_ids.to(DEVICE)
    ids          = full_ids_gpu[:, :MAX_ATTN_TOKS]
    inp_cap      = min(input_len, MAX_ATTN_TOKS)

    with torch.no_grad():
        out = model_s(ids, output_attentions=True)

    if out.attentions is None:
        return [], [], 0

    tok_strs  = [tokenizer_s.decode([t]).strip() or f"<{t}>"
                 for t in ids[0].tolist()]
    attn_list = [a.cpu().float().numpy() for a in out.attentions]
    return tok_strs, attn_list, inp_cap


def plot_attention_heatmap(tok_strs, attn_list, layer: int, head: int, input_len_cap: int):
    if not tok_strs or not attn_list:
        return None
    layer = max(0, min(int(layer), len(attn_list) - 1))
    head  = max(0, min(int(head),  attn_list[layer].shape[1] - 1))
    mat   = attn_list[layer][0, head]   # (seq, seq) — lower triangular by causal masking
    n     = len(tok_strs)

    # Fixed figure size — 40 tokens at ~0.32 in/cell gives readable cells
    fig, ax = plt.subplots(figsize=(14, 12))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(mat, cmap="plasma", aspect="equal", vmin=0, vmax=mat.max() or 1)

    # All tick labels at a comfortable size
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tok_strs, rotation=55, ha="right", fontsize=10, color="white")
    ax.set_yticklabels(tok_strs, fontsize=10, color="white")
    ax.tick_params(colors="white", length=3)

    # Dashed lines separating prompt from generated tokens
    if 0 < input_len_cap < n:
        ax.axvline(input_len_cap - 0.5, color="white", linewidth=1.5,
                   linestyle="--", alpha=0.8)
        ax.axhline(input_len_cap - 0.5, color="white", linewidth=1.5,
                   linestyle="--", alpha=0.8)
        ax.text(input_len_cap + 0.2, -1.5, "generated →",
                color="white", fontsize=10, va="top")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(colors="white", labelsize=10)
    cbar.set_label("Attention weight", color="white", fontsize=11)

    ax.set_xlabel("Key tokens", color="white", fontsize=12)
    ax.set_ylabel("Query tokens", color="white", fontsize=12)
    ax.set_title(
        f"Attention Matrix — Layer {layer}, Head {head}   "
        f"(lower-triangular: each token attends only to earlier tokens)",
        color="white", fontsize=12, pad=12,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    plt.tight_layout()
    return fig


def plot_token_attention_bar(tok_strs, attn_list, layer: int, head: int, query_pos: int):
    if not tok_strs or not attn_list:
        return go.Figure()
    layer     = max(0, min(int(layer), len(attn_list) - 1))
    head      = max(0, min(int(head),  attn_list[layer].shape[1] - 1))
    query_pos = int(query_pos)
    if not (0 <= query_pos < len(tok_strs)):
        return go.Figure()
    vec   = attn_list[layer][0, head, query_pos, :]
    k     = min(20, len(tok_strs))
    top_i = np.argsort(vec)[-k:][::-1]
    vals  = [float(vec[i]) for i in top_i]
    labs  = [tok_strs[i] for i in top_i]
    mx    = max(vals) if vals else 1.0
    fig   = go.Figure(go.Bar(
        x=labs, y=vals,
        marker_color=[f"rgba(180,100,255,{v/mx:.2f})" for v in vals],
        marker_line_color="rgba(200,120,255,0.8)",
        marker_line_width=1,
        hovertemplate="Token: <b>%{x}</b><br>Attn: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(
            text=(
                f"Attention sources for \"{tok_strs[query_pos]}\" "
                f"(pos {query_pos}) · L{layer} · H{head}"
            ),
            font=dict(size=13, color="white"),
        ),
        xaxis=dict(tickangle=-40, tickfont=dict(size=10, color="white")),
        yaxis=dict(title="Attention weight",
                   tickfont=dict(color="white"),
                   title_font=dict(color="white")),
        height=340,
        margin=dict(t=55, b=80, l=55, r=30),
        paper_bgcolor="#0f0f1a", plot_bgcolor="#0f0f1a",
        font=dict(color="white"), bargap=0.15,
    )
    return fig


# ──────────────────────────────────────────────────────────────
# Combined run functions
# ──────────────────────────────────────────────────────────────
def do_run_reasoning(question, max_r_toks):
    thoughts, answer = run_reasoning(question, int(max_r_toks))
    return thoughts, answer


def do_run_standard(question, max_s_toks):
    answer, full_ids, input_len = run_standard(question, int(max_s_toks))
    tok_html                    = tokenize_html(answer)
    gen_strs, ll_data, _        = compute_logit_lens(full_ids, input_len)
    ll_fig                      = plot_logit_lens(gen_strs, ll_data)
    at_strs, at_data, inp_cap   = compute_attention(full_ids, input_len)
    at_fig = plot_attention_heatmap(at_strs, at_data, NUM_LAYERS_S // 2, 0, inp_cap)
    return (
        answer,
        tok_html,
        gen_strs, ll_data, ll_fig,
        at_strs, at_data, inp_cap, at_fig,
    )


# ──────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────
CSS = f"""
body, .gradio-container {{
    background: #0f0f1a !important;
    color: #e0e0f0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}
.tab-nav button {{
    background: #1a1a2e !important;
    color: #bbb !important;
    border: none !important;
    font-size: 14px !important;
    padding: 8px 18px !important;
    border-radius: 6px 6px 0 0 !important;
}}
.tab-nav button.selected {{
    background: {ACCENT_R} !important;
    color: #fff !important;
    font-weight: 700 !important;
}}
textarea, input[type=text] {{
    background: #1a1a2e !important;
    color: #e0e0f0 !important;
    border: 1px solid #333 !important;
    border-radius: 6px !important;
}}
.primary-btn {{
    background: {ACCENT_R} !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    font-size: 14px !important;
    cursor: pointer;
}}
.primary-btn:hover {{ opacity: 0.88 !important; }}
.run-r-btn {{
    background: linear-gradient(90deg, {ACCENT_R}, #a855f7) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 12px 28px !important;
    font-size: 15px !important;
    cursor: pointer;
    width: 100%;
}}
.run-r-btn:hover {{ opacity: 0.90 !important; }}
.run-s-btn {{
    background: linear-gradient(90deg, {ACCENT_S}, #34d399) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 12px 28px !important;
    font-size: 15px !important;
    cursor: pointer;
    width: 100%;
}}
.run-s-btn:hover {{ opacity: 0.90 !important; }}
#thinking-box {{
    background: #16162a;
    border: 1px solid #4a4a80;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 13px;
    line-height: 1.7;
    color: #c0c0e0;
    max-height: 320px;
    overflow-y: auto;
}}
#reasoning-ans-box {{
    background: #1a122e;
    border: 2px solid {ACCENT_R};
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 16px;
    line-height: 1.8;
    color: #f0f0ff;
    min-height: 60px;
}}
#standard-ans-box {{
    background: #0f1f15;
    border: 2px solid {ACCENT_S};
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 16px;
    line-height: 1.8;
    color: #f0fff0;
    min-height: 60px;
}}
/* Token chips — explicit dark text, overrides Gradio's inherited white */
.tok-chip {{
    color: #111 !important;
    font-family: monospace;
    font-size: 15px;
    line-height: 1;
}}
.tok-chip strong {{ color: #111 !important; }}
.tok-chip small  {{ color: #333 !important; font-size: 10px; }}
"""


# ──────────────────────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────────────────────
def build_app():
    with gr.Blocks(css=CSS, title="LLM Workshop") as demo:

        # ── Banner ──────────────────────────────────────────────
        gr.HTML(f"""
        <div style='background:linear-gradient(135deg,#12122a,#1e1050);
                    border-radius:12px;padding:20px 28px;margin-bottom:14px;
                    border:1px solid {ACCENT_R}55;'>
          <h1 style='margin:0;font-size:24px;color:#fff;'>{APP_TITLE}</h1>
          <p style='margin:8px 0 0;color:#bbb;font-size:13px;'>
            <span style='color:{ACCENT_R};font-weight:600;'>🧠 Reasoning:</span>
            {MODEL_R} &nbsp;·&nbsp; {NUM_LAYERS_R} layers &nbsp;·&nbsp;
            enable_thinking=True
            &emsp;
            <span style='color:{ACCENT_S};font-weight:600;'>⚡ Standard:</span>
            {MODEL_S} &nbsp;·&nbsp; {NUM_LAYERS_S} layers &nbsp;·&nbsp;
            no think block
          </p>
        </div>
        """)

        # ── Shared question + two run buttons ───────────────────
        with gr.Row(equal_height=True):
            with gr.Column(scale=4):
                question_in = gr.Textbox(
                    label="Question (shared across all tabs)",
                    value=DEFAULT_Q, lines=2,
                )
            with gr.Column(scale=1, min_width=180):
                max_r_sl = gr.Slider(128, 2048, value=1024, step=128,
                                     label="Reasoning max tokens")
                max_s_sl = gr.Slider(64, 512, value=256, step=64,
                                     label="Standard max tokens")

        with gr.Row():
            run_r_btn = gr.Button(
                f"🧠 Run Reasoning  ({MODEL_R.split('/')[-1]})",
                elem_classes="run-r-btn",
            )
            run_s_btn = gr.Button(
                f"⚡ Run Standard  ({MODEL_S.split('/')[-1]})",
                elem_classes="run-s-btn",
            )

        # ── Shared state ─────────────────────────────────────────
        s_gen_strs   = gr.State([])
        s_ll_data    = gr.State({})
        s_at_strs    = gr.State([])
        s_at_data    = gr.State([])
        s_at_inp_cap = gr.State(0)

        # ────────────────────────────────────────────────────────
        with gr.Tabs():

            # ════════════════════════════════════════════════════
            # TAB 1 — Compare Answers
            # ════════════════════════════════════════════════════
            with gr.TabItem("💬  Compare Answers"):
                gr.Markdown(
                    "### Same question — two very different answers\n"
                    f"**Reasoning** (`{MODEL_R.split('/')[-1]}`, `enable_thinking=True`) "
                    "generates a hidden `<think>…</think>` chain before answering. "
                    f"**Standard** (`{MODEL_S.split('/')[-1]}`) jumps straight to a reply. "
                    "Classic test: letter-counting in *strawberry* — the reasoning model "
                    "counts character-by-character inside its think block."
                )
                with gr.Row():
                    with gr.Column():
                        gr.HTML(
                            f"<div style='background:{ACCENT_R}22;border:1px solid {ACCENT_R};"
                            f"border-radius:8px;padding:10px 14px;margin-bottom:10px;'>"
                            f"<span style='color:{ACCENT_R};font-weight:700;font-size:15px;'>"
                            f"🧠 {MODEL_R.split('/')[-1]}</span>"
                            f"<span style='color:#aaa;font-size:12px;margin-left:10px;'>"
                            f"enable_thinking=True · temperature=0.6</span></div>"
                        )
                        gr.HTML("<div style='color:#aaa;font-size:13px;margin-bottom:4px;'>"
                                "Internal reasoning <code>&lt;think&gt;…&lt;/think&gt;</code></div>")
                        thinking_out = gr.Markdown(
                            value="*(click Run Reasoning above)*",
                            elem_id="thinking-box",
                        )
                        gr.HTML("<div style='color:#aaa;font-size:13px;"
                                "margin:10px 0 4px;'>Final answer</div>")
                        reasoning_ans_out = gr.Markdown(
                            value="", elem_id="reasoning-ans-box",
                        )

                    with gr.Column():
                        gr.HTML(
                            f"<div style='background:{ACCENT_S}22;border:1px solid {ACCENT_S};"
                            f"border-radius:8px;padding:10px 14px;margin-bottom:10px;'>"
                            f"<span style='color:{ACCENT_S};font-weight:700;font-size:15px;'>"
                            f"⚡ {MODEL_S.split('/')[-1]}</span>"
                            f"<span style='color:#aaa;font-size:12px;margin-left:10px;'>"
                            f"no thinking · greedy decode</span></div>"
                        )
                        gr.HTML("<div style='color:#aaa;font-size:13px;margin-bottom:4px;'>"
                                "Answer (no reasoning chain)</div>")
                        standard_ans_out = gr.Markdown(
                            value="", elem_id="standard-ans-box",
                        )
                        gr.HTML(
                            f"<p style='color:#f87171;font-size:13px;margin-top:16px;'>"
                            f"The standard model often answers the strawberry question wrong — "
                            f"without a think block it never explicitly counts characters.</p>"
                        )

            # ════════════════════════════════════════════════════
            # TAB 2 — Tokenisation
            # ════════════════════════════════════════════════════
            with gr.TabItem("🔤  Tokenisation"):
                gr.Markdown(
                    f"### How does *{MODEL_S.split('/')[-1]}* see the text?\n"
                    "Each coloured chip is one sub-word token from the **generated answer**. "
                    "Tokenisation depends on context and position, "
                    "which is why character-level counting is unreliable without explicit reasoning."
                )
                tok_out = gr.HTML(
                    value="<p style='color:#888;font-family:monospace;'>"
                          "Click <strong>Run Standard</strong> to tokenise.</p>"
                )

            # ════════════════════════════════════════════════════
            # TAB 3 — Logit Lens
            # ════════════════════════════════════════════════════
            with gr.TabItem("🔭  Logit Lens"):
                gr.Markdown(
                    "### What were the top alternatives at each generation step?\n"
                    "At every generated token the model assigns probabilities to the "
                    "entire vocabulary. This heatmap shows the **top-5** candidates "
                    "(rows) at each step (columns). The x-axis label is the token "
                    "that was *actually* generated — with greedy decode the "
                    "**Top-1 row always matches the x-label**. "
                    "Green = confident, red = uncertain."
                )
                ll_fig_out = gr.Plot(
                    label="Logit Lens — top-5 predictions per generated token (final layer)"
                )

            # ════════════════════════════════════════════════════
            # TAB 4 — Attention Heatmap
            # ════════════════════════════════════════════════════
            with gr.TabItem("🌡️  Attention Heatmap"):
                gr.Markdown(
                    "### Where does the model look when producing each token?\n"
                    "Each cell = how much a **query token** (row) attends to a "
                    "**key token** (column). The dashed white lines separate the "
                    "prompt tokens from the generated tokens. "
                    "Use the sliders to explore different layers and heads."
                )
                with gr.Row():
                    at_layer = gr.Slider(
                        0, NUM_LAYERS_S - 1, value=NUM_LAYERS_S // 2, step=1,
                        label=f"Layer (0 – {NUM_LAYERS_S - 1})",
                    )
                    at_head = gr.Slider(
                        0, NUM_HEADS_S - 1, value=0, step=1,
                        label=f"Head (0 – {NUM_HEADS_S - 1})",
                    )
                    at_map_btn = gr.Button("Update heatmap", elem_classes="primary-btn")

                at_heatmap = gr.Plot(label=f"Full attention matrix (prompt + generated, first {MAX_ATTN_TOKS} tokens)")

                gr.Markdown("#### Per-token attention bar")
                with gr.Row():
                    at_query   = gr.Slider(0, MAX_ATTN_TOKS - 1, value=0, step=1,
                                           label=f"Query token position (0 – {MAX_ATTN_TOKS-1})")
                    at_bar_btn = gr.Button("Update bar chart", elem_classes="primary-btn")
                at_bar = gr.Plot(label="Top attention sources for selected query token")

                at_map_btn.click(
                    fn=plot_attention_heatmap,
                    inputs=[s_at_strs, s_at_data, at_layer, at_head, s_at_inp_cap],
                    outputs=[at_heatmap],
                )
                at_bar_btn.click(
                    fn=plot_token_attention_bar,
                    inputs=[s_at_strs, s_at_data, at_layer, at_head, at_query],
                    outputs=[at_bar],
                )

        # ── Wire up run buttons ──────────────────────────────────
        run_r_btn.click(
            fn=do_run_reasoning,
            inputs=[question_in, max_r_sl],
            outputs=[thinking_out, reasoning_ans_out],
        )

        run_s_btn.click(
            fn=do_run_standard,
            inputs=[question_in, max_s_sl],
            outputs=[
                standard_ans_out,
                tok_out,
                s_gen_strs, s_ll_data, ll_fig_out,
                s_at_strs, s_at_data, s_at_inp_cap, at_heatmap,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_port=PORT, share=True)
