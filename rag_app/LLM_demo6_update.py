#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Demo 6: LLM Reasoning + Attention Visualization

Run:
    python LLM_demo6.py
Then open the link shown in the terminal in your browser.
"""

import re
import torch
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================================================
# 0. Load local Qwen3 model (for BOTH reasoning & attention)
# =========================================================
QWEN_PATH = "/models/qwen3-8b"   # ← change to your own path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer_reason = AutoTokenizer.from_pretrained(
    QWEN_PATH,
    trust_remote_code=True,
    cache_dir="/models/yuanzheli/hf_cache",
)

model_reason = AutoModelForCausalLM.from_pretrained(
    QWEN_PATH,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,          # or torch.float16
    cache_dir="/models/yuanzheli/hf_cache",
    output_attentions=True,
).to(DEVICE)
model_reason.eval()

if tokenizer_reason.pad_token_id is None:
    tokenizer_reason.pad_token_id = tokenizer_reason.eos_token_id

# number of layers / heads for sliders
NUM_LAYERS = getattr(model_reason.config, "num_hidden_layers", None) or getattr(
    model_reason.config, "n_layer"
)
NUM_HEADS = getattr(model_reason.config, "num_attention_heads", None) or getattr(
    model_reason.config, "n_head"
)


# =========================================================
# 1. Reasoning part: Qwen + <think> reasoning chain
# =========================================================
def call_reasoning_llm(question: str):
    messages = [
        {"role": "system", "content": "You are a helpful reasoning assistant."},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer_reason.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        tokenize=True,
    ).to(model_reason.device)

    with torch.no_grad():
        gen_ids = model_reason.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer_reason.eos_token_id,
        )

    # Only decode newly generated tokens (exclude prompt)
    new_tokens = gen_ids[0][inputs["input_ids"].shape[-1]:]
    full_text = tokenizer_reason.decode(new_tokens, skip_special_tokens=True)

    # ====== Extract <think> section ======
    think_match = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL)

    if think_match:
        thoughts = think_match.group(1).strip()
        final_answer = re.sub(
            r"<think>.*?</think>",
            "",
            full_text,
            flags=re.DOTALL,
        ).strip()
    else:
        thoughts = "(No explicit <think> reasoning found)"
        final_answer = full_text.strip()

    return thoughts, final_answer


# =========================================================
# 2. Attention extraction
# =========================================================
def clean_tokens(tok_list):
    # 去掉常见前缀符号，让显示更友好
    return [t.replace("Ġ", " ").replace("▁", " ") for t in tok_list]


def get_attention_data(text: str):
    """
    Run a forward pass with output_attentions=True.

    Returns:
        tokens: List[str]
        attentions: List[np.ndarray], length = num_layers,
            attentions[l].shape = (1, num_heads, seq_len, seq_len)
    """
    if not text.strip():
        return [], []

    # 不加 special tokens，方便做 question + answer 对齐
    inputs = tokenizer_reason(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids = inputs["input_ids"].to(DEVICE)

    with torch.no_grad():
        outputs = model_reason(
            input_ids,
            output_attentions=True,
        )

    raw_tokens = tokenizer_reason.convert_ids_to_tokens(input_ids[0])
    tokens = clean_tokens(raw_tokens)
    attentions = [att.cpu().to(torch.float32).numpy() for att in outputs.attentions]
    return tokens, attentions


# =========================================================
# 3. Heatmap for full sequence (question + answer)
# =========================================================
def make_attention_plot(tokens, attentions, layer_idx, head_idx):
    """
    Draw full attention matrix heatmap for a given layer & head.
    """
    if not tokens or not attentions:
        return None

    layer_idx = int(layer_idx)
    head_idx = int(head_idx)

    # clip layer / head indices
    layer_idx = max(0, min(layer_idx, len(attentions) - 1))
    att = attentions[layer_idx]          # (1, num_heads, seq_len, seq_len)

    num_heads = att.shape[1]
    head_idx = max(0, min(head_idx, num_heads - 1))

    seq_len = att.shape[2]

    # 当前 head 的完整 attention 矩阵: (seq_len, seq_len)
    mat = att[0, head_idx, :, :]         # query × key

    # 为了图不要太挤，可以只显示前 max_tokens 个 token
    max_tokens = 40
    show_len = min(seq_len, max_tokens)
    mat = mat[:show_len, :show_len]
    show_tokens = tokens[:show_len]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, aspect="auto")

    ax.set_xticks(np.arange(show_len))
    ax.set_yticks(np.arange(show_len))
    ax.set_xticklabels(show_tokens, rotation=90)
    ax.set_yticklabels(show_tokens)

    ax.set_xlabel("Key positions")
    ax.set_ylabel("Query positions")
    ax.set_title(f"Layer {layer_idx}, Head {head_idx} — attention matrix")

    fig.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    return fig


# =========================================================
# 4. Per-answer-token attention (bar chart)
# =========================================================
def inspect_answer_token(selected_option, layer_idx, head_idx,
                         tokens_full, attentions, ans_tokens, ans_start):
    """
    给定：回答里的某个 token（下拉框选择），
    输出：
      - 一张柱状图：这个 token 在生成时最关注前面哪些 token
      - 一段文字说明（Top-k attention 源）
    """
    if (not selected_option) or (not tokens_full) or (not attentions):
        return None, "No attention data yet. Please run reasoning first."

    # 解析下拉框 "3: token" 里的 index
    try:
        ans_pos = int(str(selected_option).split(":")[0])
    except Exception:
        return None, "Cannot parse selected token index."

    # 这个 token 在整体序列中的绝对位置
    pos = ans_start + ans_pos

    if pos <= 0 or pos >= len(tokens_full):
        return None, "Selected token index out of range."

    layer_idx = int(layer_idx)
    head_idx = int(head_idx)

    # clip layer / head indices
    layer_idx = max(0, min(layer_idx, len(attentions) - 1))
    att = attentions[layer_idx]          # (1, num_heads, seq_len, seq_len)

    num_heads = att.shape[1]
    head_idx = max(0, min(head_idx, num_heads - 1))

    # 这一步生成该 token 时，对前面所有 token 的注意力
    vec = att[0, head_idx, pos, :pos]    # (pos,) 只看之前的 token
    if vec.size == 0:
        return None, "This is the first token, no previous tokens to attend to."

    prev_tokens = tokens_full[:pos]

    # 取前 k 个最强 attention
    k = min(8, len(prev_tokens))
    top_idx = np.argsort(vec)[-k:][::-1]   # 从大到小

    # --- 柱状图 ---
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [prev_tokens[i] for i in top_idx]
    vals = vec[top_idx]

    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Attention weight")
    ax.set_title(
        f'Attention when generating "{ans_tokens[ans_pos]}" '
        f'(layer {layer_idx}, head {head_idx})'
    )
    fig.tight_layout()

    # --- 文本解释 ---
    lines = [
        f'Top attention sources for token **"{ans_tokens[ans_pos]}"** '
        f'(layer {layer_idx}, head {head_idx}):'
    ]
    for i in top_idx:
        lines.append(f"- `{prev_tokens[i]}`  (position {i}, weight {vec[i]:.3f})")

    md = "\n".join(lines)
    return fig, md


# =========================================================
# 5. Gradio glue
# =========================================================
def run_reasoning_and_attention(question):
    """
    1) 调用 LLM 得到思考 + 最终回答
    2) 在 'question + answer' 上跑一次 forward 得到 attention
    3) 计算 answer 在整体 token 序列中的起始位置 & token 列表，用于下拉框
    """
    thoughts, final_answer = call_reasoning_llm(question)

    combined_text = (question.strip() + " " + final_answer).strip()
    tokens_full, attentions = get_attention_data(combined_text)

    # 对 answer 单独做一次编码，用来定位在整体序列中的起点
    ans_inputs = tokenizer_reason(
        final_answer,
        return_tensors="pt",
        add_special_tokens=False,
    )
    ans_ids = ans_inputs["input_ids"][0]
    ans_raw_tokens = tokenizer_reason.convert_ids_to_tokens(ans_ids)
    ans_tokens = clean_tokens(ans_raw_tokens)

    # 假设 answer 的 token 序列刚好是 combined_text 的后缀
    ans_len = len(ans_tokens)
    ans_start = len(tokens_full) - ans_len
    if ans_start < 0:
        # 极端情况下对不上，就退化成从 0 开始
        ans_start = 0

    # 下拉框的选项： "0: The", "1: capital", ...
    dropdown_choices = [f"{i}: {tok}" for i, tok in enumerate(ans_tokens)]
    dropdown_update = gr.update(
        choices=dropdown_choices,
        value=dropdown_choices[0] if dropdown_choices else None,
    )

    return (
        thoughts,
        final_answer,
        tokens_full,
        attentions,
        ans_tokens,
        ans_start,
        dropdown_update,
    )


def update_attention_heatmap(layer, head, tokens, attentions):
    fig = make_attention_plot(tokens, attentions, layer, head)
    return fig


def build_llm_demo():
    with gr.Blocks(css="""
    #thoughts-box {
        font-size: 16px !important;
        line-height: 1.6;
        color: #444;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        border: 2px solid #bbb;
        border-radius: 8px;
        padding: 10px 14px;
        background-color: #f8f8f8;
    }

    #final-answer {
        font-size: 18px !important;
        line-height: 1.8;
        color: #111;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        border: 2px solid #888;
        border-radius: 8px;
        padding: 10px 14px;
        background-color: #ffffff;
    }

    .divider {
        text-align: center;
        font-weight: bold;
        font-size: 17px;
        color: #333;
        margin: 10px 0 10px 0;
    }
    """) as demo:
        gr.Markdown("# Demo 6: LLM Reasoning & Attention Visualization")

        with gr.Row():
            # 左侧：输入 + 控制
            with gr.Column(scale=1):
                gr.Markdown("### Input Question")
                question_in = gr.Textbox(
                    label="Question",
                    lines=6,
                    placeholder="Enter a reasoning question, e.g.\n"
                                "Mary gave John a gift because he was sad. "
                                "Who does \"he\" refer to?",
                )
                run_btn = gr.Button("Run Reasoning", variant="primary")

                gr.Markdown("### Attention Control (Qwen3-8B)")
                layer_slider = gr.Slider(
                    minimum=0,
                    maximum=max(0, NUM_LAYERS - 1),
                    step=1,
                    value=max(0, NUM_LAYERS - 1),
                    label=f"Layer index (0 ~ {NUM_LAYERS-1})"
                )
                head_slider = gr.Slider(
                    minimum=0,
                    maximum=max(0, NUM_HEADS - 1),
                    step=1,
                    value=0,
                    label=f"Head index (0 ~ {NUM_HEADS-1})"
                )
                update_btn = gr.Button("Update Full Attention Heatmap")

            # 右侧：结果 + 可视化
            with gr.Column(scale=2):
                gr.Markdown("### Model Reasoning Output (Qwen3-8B)")

                gr.HTML("<div class='divider'>🧩 Model Internal Reasoning</div>")
                thoughts_out = gr.Markdown(
                    label="Internal Thinking",
                    elem_id="thoughts-box"
                )

                gr.HTML("<div class='divider'>💬 Model's Final Answer</div>")
                answer_out = gr.Markdown(
                    label="Final Answer",
                    elem_id="final-answer"
                )

                # 在 Final answer 后面加一个下拉框，让用户选择回答中的 token
                token_select = gr.Dropdown(
                    label="Select a token in the final answer to inspect its attention",
                    choices=[],
                    interactive=True,
                )
                inspect_btn = gr.Button("Show attention for selected token")

                gr.Markdown("### Internal Attention Visualization (Qwen3-8B)")
                att_plot = gr.Plot(label="Full-sequence attention heatmap")

                gr.Markdown("### Attention sources for selected answer token")
                token_att_plot = gr.Plot(label="Per-token attention to previous tokens")
                token_att_text = gr.Markdown(label="Top attention sources")

        # 状态：保存 full tokens / attentions / answer tokens / answer start
        state_tokens = gr.State()
        state_att = gr.State()
        state_ans_tokens = gr.State()
        state_ans_start = gr.State()

        # 运行推理 + 计算 attention
        run_btn.click(
            fn=run_reasoning_and_attention,
            inputs=[question_in],
            outputs=[
                thoughts_out,
                answer_out,
                state_tokens,
                state_att,
                state_ans_tokens,
                state_ans_start,
                token_select,   # 更新下拉框选项
            ],
        )

        # 更新整体 heatmap（question+answer）
        update_btn.click(
            fn=update_attention_heatmap,
            inputs=[layer_slider, head_slider, state_tokens, state_att],
            outputs=[att_plot],
        )

        # 针对 Final Answer 里选中的 token，显示它的注意力来源柱状图
        inspect_btn.click(
            fn=inspect_answer_token,
            inputs=[
                token_select,
                layer_slider,
                head_slider,
                state_tokens,
                state_att,
                state_ans_tokens,
                state_ans_start,
            ],
            outputs=[token_att_plot, token_att_text],
        )

    return demo


if __name__ == "__main__":
    demo = build_llm_demo()
    demo.launch(share=True)
