#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM Workshop Demo — Reasoning Edition
======================================
Model : Qwen/Qwen3-8B  (HuggingFace, enable_thinking=True)
Port  : 7860

Sections
--------
1. Tokenization Explorer  — colour-coded tokens + letter-count bug demo
2. Q&A with the Model     — ask a question, see the <think>…</think> chain
3. Logit Lens             — top-5 vocab predictions at every layer
4. Attention Heatmap      — full attention matrix + per-token bar chart

Usage
-----
    pip install transformers accelerate gradio plotly torch
    python LLM_demo_reasoning.py
    # open http://localhost:7860
"""

import re
import torch
import numpy as np
import plotly.graph_objects as go
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# ──────────────────────────────────────────────────────────────
# 0. Configuration
# ──────────────────────────────────────────────────────────────
MODEL_ID       = "Qwen/Qwen3-8B"
ENABLE_THINKING = True
APP_TITLE       = "LLM Workshop · Reasoning Model (Qwen3-8B)"
PORT            = 7860
ACCENT          = "#7C3AED"   # purple
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

PASTEL = [
    "#FF9AA2","#FFB347","#FDFD96","#77DD77","#AEC6CF",
    "#C3B1E1","#FFD1DC","#B5EAD7","#FFDAC1","#E2F0CB",
    "#C7CEEA","#B0E0E6","#F0E6FF","#FFFACD","#E6E6FA",
]

# ──────────────────────────────────────────────────────────────
# 1. Load model
# ──────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
).to(DEVICE)
model.eval()

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

NUM_LAYERS = model.config.num_hidden_layers
NUM_HEADS  = model.config.num_attention_heads
print(f"Model ready — {NUM_LAYERS} layers, {NUM_HEADS} heads, device={DEVICE}")


# ──────────────────────────────────────────────────────────────
# 2. Tokenisation helpers
# ──────────────────────────────────────────────────────────────
def _safe(s: str) -> str:
    """HTML-escape and make spaces visible."""
    return (s.replace("&","&amp;").replace("<","&lt;")
             .replace(">","&gt;").replace(" ","·"))

def tokenize_html(text: str) -> str:
    """Return styled HTML showing each token as a coloured chip."""
    if not text.strip():
        return "<p style='color:#888;font-family:monospace;'>Enter text above.</p>"
    ids      = tokenizer.encode(text, add_special_tokens=False)
    decoded  = [tokenizer.decode([i]) for i in ids]
    parts = [
        "<div style='font-family:monospace;font-size:15px;line-height:3;"
        "padding:12px;background:#12122a;border-radius:8px;overflow-x:auto;'>"
    ]
    for i,(tid,tok) in enumerate(zip(ids,decoded)):
        col = PASTEL[i % len(PASTEL)]
        parts.append(
            f"<span title='ID {tid}' style='background:{col};color:#111;"
            f"border-radius:5px;padding:3px 7px;margin:2px 3px;"
            f"display:inline-block;cursor:default;'>"
            f"<strong>{_safe(tok)}</strong>"
            f"<br><small style='font-size:10px;color:#333;'>#{tid}</small>"
            f"</span>"
        )
    parts.append("</div>")
    n = len(ids)
    c = len(text)
    parts.append(
        f"<p style='color:#aaa;font-size:13px;margin-top:6px;'>"
        f"{c} chars → <strong>{n} tokens</strong> "
        f"(ratio {c/n:.1f}×)</p>"
    )
    return "".join(parts)


def letter_analysis_html(word: str, letter: str) -> str:
    """Show how letter counting via token-strings can fail."""
    if not word.strip() or not letter.strip():
        return ""
    letter = letter.strip()[0].lower()
    ids     = tokenizer.encode(word, add_special_tokens=False)
    decoded = [tokenizer.decode([i]) for i in ids]
    actual  = word.lower().count(letter)
    per_tok = [t.lower().count(letter) for t in decoded]
    naive   = sum(per_tok)

    parts = [
        "<div style='font-family:sans-serif;padding:14px;"
        "background:#12122a;border-radius:8px;color:#eee;'>"
        f"<h3 style='margin-top:0;'>\"<em>{_safe(word)}</em>\" — "
        f"how many <strong>'{letter}'</strong>?</h3>"
        f"<p>✅ Actual count: "
        f"<strong style='color:#77DD77;font-size:18px;'>{actual}</strong></p>"
        "<p>Tokens:</p>"
    ]
    for tok, cnt in zip(decoded, per_tok):
        border = "#77DD77" if cnt>0 else "#555"
        label  = f"+{cnt}×'{letter}'" if cnt else "none"
        parts.append(
            f"<span style='border:2px solid {border};border-radius:5px;"
            f"padding:4px 10px;margin:4px;display:inline-block;"
            f"background:#1e1e3a;'>"
            f"<code style='font-size:14px;'>{_safe(tok)}</code>"
            f"<span style='color:{border};margin-left:8px;font-size:12px;'>"
            f"{label}</span></span>"
        )
    ok  = naive == actual
    col = "#77DD77" if ok else "#FF6B6B"
    msg = "✅ matches!" if ok else "❌ WRONG — the model sees tokens, not characters!"
    parts.append(
        f"<p style='margin-top:12px;font-size:16px;'>"
        f"Token-visible total: <strong style='color:{col};font-size:20px;'>"
        f"{naive}</strong> {msg}</p></div>"
    )
    return "".join(parts)


# ──────────────────────────────────────────────────────────────
# 3. LLM inference
# ──────────────────────────────────────────────────────────────
def run_model(question: str, max_new_tokens: int = 1024):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_ids  = out_ids[0][inputs["input_ids"].shape[-1]:]
    full_txt = tokenizer.decode(new_ids, skip_special_tokens=True)

    think_re = re.search(r"<think>(.*?)</think>", full_txt, re.DOTALL)
    if think_re:
        thoughts = think_re.group(1).strip()
        answer   = re.sub(r"<think>.*?</think>","", full_txt, flags=re.DOTALL).strip()
    else:
        thoughts = "*(No explicit `<think>` block — model may have skipped reasoning.)*"
        answer   = full_txt.strip()
    return thoughts, answer


# ──────────────────────────────────────────────────────────────
# 4. Logit Lens
# ──────────────────────────────────────────────────────────────
def compute_logit_lens(text: str, max_toks: int = 35):
    """Forward pass → hidden states → project each layer to vocab → top-5."""
    if not text.strip():
        return [], []

    ids = tokenizer(text, return_tensors="pt",
                    add_special_tokens=True)["input_ids"].to(DEVICE)
    ids = ids[:, :max_toks]

    with torch.no_grad():
        out = model(ids, output_hidden_states=True)

    hs_all = out.hidden_states   # tuple of (1, seq_len, hidden_dim), length = num_layers+1
    seq_len = ids.shape[1]
    tok_strs = [tokenizer.decode([t]).strip() or f"<{t}>" for t in ids[0].tolist()]

    results = []
    for hs in hs_all:
        chunk = hs[0]   # (seq_len, hidden_dim)
        with torch.no_grad():
            normed = model.model.norm(chunk)
            logits = model.lm_head(normed)                  # (seq_len, vocab)
            probs  = torch.softmax(logits.float(), dim=-1)  # (seq_len, vocab)
        p5, i5 = torch.topk(probs, 5, dim=-1)
        top5_toks = [
            [tokenizer.decode([x.item()]).strip() or f"<{x.item()}>" for x in row]
            for row in i5
        ]
        results.append({
            "probs": p5.cpu().numpy(),   # (seq_len, 5)
            "top5":  top5_toks,
        })
    return tok_strs, results


def plot_logit_lens_overview(tok_strs, results, step: int = 4):
    """Heatmap: sampled layers × tokens — colour = top-1 prob, text = top-1 token."""
    if not tok_strs or not results:
        return go.Figure()

    n_layers = len(results)
    n_toks   = len(tok_strs)
    idxs = list(range(0, n_layers, step))
    if (n_layers-1) not in idxs:
        idxs.append(n_layers-1)

    z, texts, hover = [], [], []
    for li in idxs:
        row_z, row_t, row_h = [], [], []
        for ti in range(n_toks):
            p1  = float(results[li]["probs"][ti, 0])
            t1  = results[li]["top5"][ti][0]
            row_z.append(p1)
            row_t.append(t1[:10])
            lines = "<br>".join(
                f"#{r+1}: '{results[li]['top5'][ti][r]}' "
                f"({results[li]['probs'][ti,r]:.3f})"
                for r in range(5)
            )
            row_h.append(
                f"<b>Input: '{tok_strs[ti]}'</b>  pos {ti}<br>"
                f"Layer {li}<br>{lines}"
            )
        z.append(row_z)
        texts.append(row_t)
        hover.append(row_h)

    fig = go.Figure(go.Heatmap(
        z=z,
        text=texts,
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        texttemplate="%{text}",
        x=tok_strs,
        y=[f"L{i}" for i in idxs],
        colorscale="RdYlGn",
        zmin=0, zmax=1,
        showscale=True,
        colorbar=dict(title="Prob", thickness=12),
        textfont=dict(size=9, color="black"),
    ))
    fig.update_layout(
        title=dict(
            text="Logit Lens — Top-1 Predicted Token at Each Layer<br>"
                 "<sup>Hover for top-5 · green = high confidence</sup>",
            font=dict(size=14, color="white"),
        ),
        xaxis=dict(title="Input Token", tickangle=-40,
                   tickfont=dict(size=10, color="white"),
                   title_font=dict(color="white")),
        yaxis=dict(title="Layer", tickfont=dict(size=10, color="white"),
                   title_font=dict(color="white")),
        height=max(320, len(idxs)*28 + 160),
        margin=dict(t=80, b=80, l=55, r=55),
        paper_bgcolor="#0f0f1a",
        plot_bgcolor="#0f0f1a",
        font=dict(color="white"),
    )
    return fig


def plot_logit_lens_detail(tok_strs, results, token_pos: int):
    """
    For one token position: heatmap of top-5 predictions across ALL layers.
    Rows = rank 1..5, Cols = layers.
    """
    if not tok_strs or not results:
        return go.Figure()
    token_pos = int(token_pos)
    if not (0 <= token_pos < len(tok_strs)):
        return go.Figure()

    n_layers = len(results)
    top_k = 5
    z     = np.zeros((top_k, n_layers))
    texts = np.empty((top_k, n_layers), dtype=object)

    for li in range(n_layers):
        pr = results[li]["probs"][token_pos]
        tk = results[li]["top5"][token_pos]
        for r in range(top_k):
            z[r, li]     = float(pr[r])
            texts[r, li] = (tk[r][:10] if r < len(tk) else "")

    fig = go.Figure(go.Heatmap(
        z=z,
        text=texts,
        texttemplate="%{text}",
        x=[f"L{i}" for i in range(n_layers)],
        y=[f"#{r+1}" for r in range(top_k)],
        colorscale="Viridis",
        zmin=0, zmax=1,
        showscale=True,
        colorbar=dict(title="Prob", thickness=12),
        textfont=dict(size=8, color="white"),
    ))
    fig.update_layout(
        title=dict(
            text=f"Top-5 Predictions Across All Layers<br>"
                 f"<sup>Position {token_pos}: \"{tok_strs[token_pos]}\"</sup>",
            font=dict(size=13, color="white"),
        ),
        xaxis=dict(title="Layer", tickfont=dict(size=8, color="white"),
                   title_font=dict(color="white")),
        yaxis=dict(title="Rank", tickfont=dict(size=10, color="white"),
                   title_font=dict(color="white")),
        height=320,
        margin=dict(t=70, b=50, l=55, r=55),
        paper_bgcolor="#0f0f1a",
        plot_bgcolor="#0f0f1a",
        font=dict(color="white"),
    )
    return fig


# ──────────────────────────────────────────────────────────────
# 5. Attention
# ──────────────────────────────────────────────────────────────
def compute_attention(text: str, max_toks: int = 50):
    if not text.strip():
        return [], []
    ids = tokenizer(text, return_tensors="pt",
                    add_special_tokens=False)["input_ids"].to(DEVICE)
    ids = ids[:, :max_toks]
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    tok_strs  = [tokenizer.decode([t]).strip() or f"<{t}>"
                 for t in ids[0].tolist()]
    attn_list = [a.cpu().float().numpy() for a in out.attentions]
    return tok_strs, attn_list


def plot_attention_heatmap(tok_strs, attn_list, layer: int, head: int):
    if not tok_strs or not attn_list:
        return go.Figure()
    layer = max(0, min(int(layer), len(attn_list)-1))
    att   = attn_list[layer]
    head  = max(0, min(int(head), att.shape[1]-1))
    mat   = att[0, head]   # (seq, seq)

    fig = go.Figure(go.Heatmap(
        z=mat, x=tok_strs, y=tok_strs,
        colorscale="Plasma",
        showscale=True,
        colorbar=dict(title="Attn", thickness=12),
        hovertemplate="Query: <b>%{y}</b><br>Key: <b>%{x}</b><br>Weight: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(
            text=f"Attention Matrix — Layer {layer}, Head {head}",
            font=dict(size=14, color="white"),
        ),
        xaxis=dict(title="Key tokens", tickangle=-45,
                   tickfont=dict(size=9, color="white"),
                   title_font=dict(color="white")),
        yaxis=dict(title="Query tokens", autorange="reversed",
                   tickfont=dict(size=9, color="white"),
                   title_font=dict(color="white")),
        height=560,
        margin=dict(t=60, b=80, l=80, r=60),
        paper_bgcolor="#0f0f1a",
        plot_bgcolor="#0f0f1a",
        font=dict(color="white"),
    )
    return fig


def plot_token_attention_bar(tok_strs, attn_list, layer: int, head: int, query_pos: int):
    if not tok_strs or not attn_list:
        return go.Figure()
    layer     = max(0, min(int(layer), len(attn_list)-1))
    att       = attn_list[layer]
    head      = max(0, min(int(head), att.shape[1]-1))
    query_pos = int(query_pos)
    if not (0 <= query_pos < len(tok_strs)):
        return go.Figure()

    vec   = att[0, head, query_pos, :]   # (seq_len,)
    k     = min(20, len(tok_strs))
    top_i = np.argsort(vec)[-k:][::-1]
    vals  = [float(vec[i]) for i in top_i]
    labs  = [tok_strs[i] for i in top_i]

    mx = max(vals) if vals else 1.0
    bar_cols = [
        f"rgba(180,100,255,{v/mx:.2f})"  for v in vals
    ]

    fig = go.Figure(go.Bar(
        x=labs, y=vals,
        marker_color=bar_cols,
        marker_line_color="rgba(200,120,255,0.8)",
        marker_line_width=1,
        hovertemplate="Token: <b>%{x}</b><br>Attn: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(
            text=f"Attention Sources for \"{tok_strs[query_pos]}\" "
                 f"(L{layer} · H{head})",
            font=dict(size=13, color="white"),
        ),
        xaxis=dict(tickangle=-40, tickfont=dict(size=10, color="white"),
                   title_font=dict(color="white")),
        yaxis=dict(title="Attention Weight",
                   tickfont=dict(color="white"),
                   title_font=dict(color="white")),
        height=340,
        margin=dict(t=55, b=80, l=55, r=30),
        paper_bgcolor="#0f0f1a",
        plot_bgcolor="#0f0f1a",
        font=dict(color="white"),
        bargap=0.15,
    )
    return fig


# ──────────────────────────────────────────────────────────────
# 6. Gradio UI
# ──────────────────────────────────────────────────────────────
CSS = f"""
/* ── global ── */
body, .gradio-container {{
    background: #0f0f1a !important;
    color: #e0e0f0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}
/* ── tabs ── */
.tab-nav button {{
    background: #1a1a2e !important;
    color: #bbb !important;
    border: none !important;
    font-size: 14px !important;
    padding: 8px 18px !important;
    border-radius: 6px 6px 0 0 !important;
}}
.tab-nav button.selected {{
    background: {ACCENT} !important;
    color: #fff !important;
    font-weight: 700 !important;
}}
/* ── inputs / textareas ── */
textarea, input[type=text] {{
    background: #1a1a2e !important;
    color: #e0e0f0 !important;
    border: 1px solid #333 !important;
    border-radius: 6px !important;
}}
/* ── buttons ── */
.primary-btn {{
    background: {ACCENT} !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    font-size: 14px !important;
    cursor: pointer;
}}
.primary-btn:hover {{
    opacity: 0.88 !important;
}}
/* ── thinking box ── */
#thinking-box {{
    background: #16162a;
    border: 1px solid #4a4a80;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 14px;
    line-height: 1.7;
    color: #c0c0e0;
    max-height: 340px;
    overflow-y: auto;
}}
/* ── answer box ── */
#answer-box {{
    background: #1a1a2e;
    border: 2px solid {ACCENT};
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 16px;
    line-height: 1.8;
    color: #f0f0ff;
}}
/* ── section cards ── */
.card {{
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
}}
.section-title {{
    color: {ACCENT};
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 8px;
}}
"""

BANNER_HTML = f"""
<div style='background:linear-gradient(135deg,#12122a,#1e1050);
            border-radius:12px;padding:20px 28px;margin-bottom:8px;
            border:1px solid {ACCENT}55;'>
  <h1 style='margin:0;font-size:26px;color:#fff;'>
    🧠 {APP_TITLE}
  </h1>
  <p style='margin:6px 0 0;color:#bbb;font-size:14px;'>
    Qwen3-8B · HuggingFace · Reasoning mode ON ·
    {NUM_LAYERS} layers · {NUM_HEADS} attn heads
  </p>
</div>
"""


def build_app():
    with gr.Blocks(css=CSS, title=APP_TITLE) as demo:

        # ── Banner ──────────────────────────────────────────
        gr.HTML(BANNER_HTML)

        # ── Shared state ────────────────────────────────────
        s_ll_toks = gr.State([])     # logit-lens input token strings
        s_ll_data = gr.State([])     # logit-lens layer results
        s_at_toks = gr.State([])     # attention token strings
        s_at_data = gr.State([])     # attention layer results

        with gr.Tabs():

            # ══════════════════════════════════════════════════
            # TAB 1 — Tokenisation
            # ══════════════════════════════════════════════════
            with gr.TabItem("🔤  Tokenisation"):
                gr.Markdown(
                    "### How does the model *see* text?\n"
                    "Words are split into **sub-word tokens** before the model "
                    "processes them. This causes surprising failures on tasks like "
                    "letter-counting because the model works with tokens, not chars."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        tok_input = gr.Textbox(
                            label="Text to tokenise",
                            value="strawberry",
                            lines=3,
                            placeholder="Type anything…",
                        )
                        with gr.Row():
                            letter_in = gr.Textbox(
                                label="Letter to count",
                                value="r",
                                max_lines=1,
                                scale=1,
                            )
                            tok_btn = gr.Button(
                                "Tokenise", elem_classes="primary-btn", scale=2
                            )
                    with gr.Column(scale=2):
                        tok_out    = gr.HTML(label="Token visualisation")
                        letter_out = gr.HTML(label="Letter-count analysis")

                tok_btn.click(
                    fn=lambda t, l: (tokenize_html(t), letter_analysis_html(t, l)),
                    inputs=[tok_input, letter_in],
                    outputs=[tok_out, letter_out],
                )
                # Fire on load with defaults
                demo.load(
                    fn=lambda t, l: (tokenize_html(t), letter_analysis_html(t, l)),
                    inputs=[tok_input, letter_in],
                    outputs=[tok_out, letter_out],
                )

            # ══════════════════════════════════════════════════
            # TAB 2 — Q&A  (reasoning model)
            # ══════════════════════════════════════════════════
            with gr.TabItem("💬  Ask the Model"):
                gr.Markdown(
                    "### Reasoning model — `enable_thinking=True`\n"
                    "The model uses a **`<think>…</think>` chain** before "
                    "giving its final answer. Watch how it counts letters!"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        q_input = gr.Textbox(
                            label="Your question",
                            value="How many r's are in the word strawberry?",
                            lines=4,
                        )
                        max_tok_sl = gr.Slider(
                            128, 2048, value=1024, step=128,
                            label="Max new tokens",
                        )
                        ask_btn = gr.Button("Run Model", elem_classes="primary-btn")

                    with gr.Column(scale=2):
                        gr.HTML(
                            "<div class='section-title'>🧩 Internal Reasoning Chain "
                            "<code>&lt;think&gt;…&lt;/think&gt;</code></div>"
                        )
                        thinking_out = gr.Markdown(elem_id="thinking-box")
                        gr.HTML("<div class='section-title' style='margin-top:12px;'>"
                                "💬 Final Answer</div>")
                        answer_out   = gr.Markdown(elem_id="answer-box")

                ask_btn.click(
                    fn=run_model,
                    inputs=[q_input, max_tok_sl],
                    outputs=[thinking_out, answer_out],
                )

            # ══════════════════════════════════════════════════
            # TAB 3 — Logit Lens
            # ══════════════════════════════════════════════════
            with gr.TabItem("🔭  Logit Lens"):
                gr.Markdown(
                    "### What is the model *thinking* at each layer?\n"
                    "The **logit lens** projects intermediate hidden states "
                    "through the final LM head to reveal the model's evolving "
                    "predictions. Each cell = top-1 predicted *next* token "
                    "if inference stopped at that layer. "
                    "**Hover** for the full top-5.**"
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        ll_input = gr.Textbox(
                            label="Text to analyse (keep short for speed)",
                            value="How many r's are in the word strawberry?",
                            lines=3,
                        )
                    with gr.Column(scale=1):
                        ll_step  = gr.Slider(1, 8, value=4, step=1,
                                             label="Layer sampling step "
                                                   "(overview heatmap)")
                        ll_btn   = gr.Button("Compute Logit Lens",
                                             elem_classes="primary-btn")

                ll_overview = gr.Plot(label="Overview — all tokens × sampled layers")

                gr.Markdown("#### Drill-down: top-5 at a single token position "
                            "across ALL layers")
                with gr.Row():
                    ll_pos_sl = gr.Slider(
                        0, 34, value=0, step=1,
                        label="Token position to inspect",
                    )
                    ll_detail_btn = gr.Button("Show detail",
                                              elem_classes="primary-btn")
                ll_detail = gr.Plot(label="Top-5 predictions per layer for selected position")

                # compute
                def do_ll(text, step):
                    toks, data = compute_logit_lens(text)
                    fig = plot_logit_lens_overview(toks, data, int(step))
                    return toks, data, fig

                ll_btn.click(
                    fn=do_ll,
                    inputs=[ll_input, ll_step],
                    outputs=[s_ll_toks, s_ll_data, ll_overview],
                )
                ll_detail_btn.click(
                    fn=plot_logit_lens_detail,
                    inputs=[s_ll_toks, s_ll_data, ll_pos_sl],
                    outputs=[ll_detail],
                )

            # ══════════════════════════════════════════════════
            # TAB 4 — Attention Heatmap
            # ══════════════════════════════════════════════════
            with gr.TabItem("🌡️  Attention Heatmap"):
                gr.Markdown(
                    "### Where does the model *look* when processing each token?\n"
                    "Each cell shows how much a **query token** (row) attends "
                    "to a **key token** (column) in a given layer and head."
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        at_input = gr.Textbox(
                            label="Text to analyse",
                            value="How many r's are in the word strawberry?",
                            lines=3,
                        )
                    with gr.Column(scale=1):
                        at_btn = gr.Button("Compute Attention",
                                           elem_classes="primary-btn")

                with gr.Row():
                    at_layer = gr.Slider(0, NUM_LAYERS-1, value=NUM_LAYERS//2,
                                         step=1, label=f"Layer (0 – {NUM_LAYERS-1})")
                    at_head  = gr.Slider(0, NUM_HEADS-1,  value=0,
                                         step=1, label=f"Head  (0 – {NUM_HEADS-1})")
                    at_map_btn = gr.Button("Update heatmap",
                                           elem_classes="primary-btn")

                at_heatmap = gr.Plot(label="Full attention matrix")

                gr.Markdown("#### Per-token attention: top sources")
                with gr.Row():
                    at_query = gr.Slider(0, 49, value=0, step=1,
                                          label="Query token position")
                    at_bar_btn = gr.Button("Show attention bar chart",
                                           elem_classes="primary-btn")
                at_bar = gr.Plot(label="Attention sources for selected query token")

                # compute attention
                def do_attn(text, layer, head):
                    toks, data = compute_attention(text)
                    fig = plot_attention_heatmap(toks, data, layer, head)
                    return toks, data, fig

                at_btn.click(
                    fn=do_attn,
                    inputs=[at_input, at_layer, at_head],
                    outputs=[s_at_toks, s_at_data, at_heatmap],
                )
                at_map_btn.click(
                    fn=plot_attention_heatmap,
                    inputs=[s_at_toks, s_at_data, at_layer, at_head],
                    outputs=[at_heatmap],
                )
                at_bar_btn.click(
                    fn=plot_token_attention_bar,
                    inputs=[s_at_toks, s_at_data, at_layer, at_head, at_query],
                    outputs=[at_bar],
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_port=PORT, share=False)
