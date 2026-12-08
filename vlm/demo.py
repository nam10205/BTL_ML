"""Giao diện web để thử model: gửi 2 ảnh, xem R8 trả lời cạnh R5 hoặc R1.

  python demo.py                                  # mở http://127.0.0.1:7860
  python demo.py --runs ../server_work/runs --models R8,R5,R1 --device mps

Chỉ nạp SigLIP2 và Qwen3 một lần. Khi đổi model, demo thay phần đã train (fusion, projector, LoRA,
vis_marks) và cách mã hoá vị trí (1D hoặc MRoPE), nên chạy 3 model chỉ tốn bộ nhớ của khoảng 1 model.
Thiết bị: tự chọn CUDA, rồi MPS (Mac), rồi CPU.
"""
import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
import torch  # noqa: E402

from common import LLM_NAME, SFT_RUNS, VISION_NAME, build_rope  # noqa: E402
from data import Collator, build_tokenizer, encode, is_nochange  # noqa: E402
from common import load_image  # noqa: E402
from model import DiffVLM, Fusion  # noqa: E402

INFO = {
    "R8": ("1D RoPE + phép trừ", "CIDEr 197.1, nhận ra 89% cặp giống nhau"),
    "R5": ("MRoPE + phép trừ", "CIDEr 194.3, mạnh ở CLEVR, nhận ra 79% cặp giống nhau"),
    "R1": ("1D RoPE, không fusion", "CIDEr 194.7, nhận ra 88% cặp giống nhau"),
}
PAIRS = {"R8 vs R5": ["R8", "R5"], "R8 vs R1": ["R8", "R1"], "Cả ba": ["R8", "R5", "R1"]}
DEFAULT_Q = "What is the difference between the two images?"
EX_DIR = os.path.join(HERE, "demo_examples")


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Bank:
    """Một model nền dùng chung, cộng phần đã train của từng run để thay vào khi cần."""

    def __init__(self, runs_dir, names, device, bf16=None):
        self.device = device
        # CUDA: phần đóng băng ở bf16, phần đã train giữ fp32 và chạy trong autocast, giống eval.py.
        # MPS: mặc định fp32, vì bf16 trên MPS đôi khi sinh câu lỗi (vd "I\n\nThere is ..."). CPU: fp32.
        self.amp = device.type == "cuda" if bf16 is None else bf16
        base_dtype = torch.bfloat16 if self.amp else torch.float32
        self.tok, self.tok_ids = build_tokenizer(LLM_NAME)
        t0 = time.time()
        self.model = DiffVLM(VISION_NAME, LLM_NAME, self.tok_ids, pe="1d", fusion="none", lora_r=16,
                             dtype=base_dtype)
        self.model.to(device).eval()
        print(f"nạp model nền xong sau {time.time() - t0:.0f} giây ({device}, {base_dtype})", flush=True)

        self.runs, self.active = {}, None
        for n in names:
            ck = os.path.join(runs_dir, n, "best.pt")
            if not os.path.isfile(ck):
                print(f"!! bỏ qua {n}: không thấy {ck}", flush=True)
                continue
            rc = SFT_RUNS[n]
            sd = torch.load(ck, map_location="cpu")
            fusion = Fusion(rc["fusion"], self.model.vision.config.hidden_size).to(device).eval()
            pos_fn, rotary = build_rope(rc["pe"], self.model.lm.config)
            self.runs[n] = dict(sd=sd, fusion=fusion, pos_fn=pos_fn, rotary=rotary.to(device), pe=rc["pe"],
                                collate=Collator(self.tok.pad_token_id, self.tok_ids, rc["pe"], "left"))
            print(f"đã có {n}: pe={rc['pe']}, fusion={rc['fusion']}", flush=True)
        assert self.runs, f"không nạp được checkpoint nào trong {runs_dir}"

    def use(self, name):
        if self.active == name:
            return
        r, m = self.runs[name], self.model
        m.fusion, m.pe, m.pos_fn = r["fusion"], r["pe"], r["pos_fn"]
        m.lm.model.rotary_emb = r["rotary"]
        miss = m.load_trainable(r["sd"], name)
        assert not miss, f"{name}: checkpoint thiếu {miss[:5]}"
        self.active = name

    @torch.no_grad()
    def answer(self, name, img1, img2, question, max_new_tokens=160):
        self.use(name)
        user = f"Image 1: <image>\nImage 2: <image>\n{question.strip() or DEFAULT_Q}"
        ids, labels = encode(self.tok, user, 2)
        b = self.runs[name]["collate"]([dict(input_ids=ids, labels=labels, id="demo", source="demo", ref="",
                                             pixel_values=[load_image(img1), load_image(img2)])])
        bt = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in b.items()}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            g = self.model.generate(**bt, max_new_tokens=max_new_tokens)[0]
        return self.tok.decode(g, skip_special_tokens=True).strip()


def card(name, text, secs, ref):
    title, note = INFO.get(name, (SFT_RUNS[name]["fusion"], ""))
    tag = ("<span class='tag nc'>nói là không có khác biệt</span>" if is_nochange(text)
           else "<span class='tag ch'>nói là có khác biệt</span>")
    if ref:
        tag += (" <span class='tag ok'>đúng như đáp án</span>" if is_nochange(text) == is_nochange(ref)
                else " <span class='tag bad'>ngược với đáp án</span>")
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (f"<div class='ans'><div class='hd'><b>{name}</b> · {title}</div><div class='note'>{note}</div>"
            f"<p>{esc}</p><div>{tag}</div><div class='note'>{secs:.1f} giây</div></div>")


CSS = """
.ans{border:1px solid var(--border-color-primary);border-radius:10px;padding:12px 14px;margin-bottom:10px}
.ans .hd{font-size:16px}.ans p{font-size:16px;line-height:1.5;margin:8px 0}
.ans .note{color:var(--body-text-color-subdued);font-size:13px}
.tag{display:inline-block;border-radius:999px;padding:2px 9px;font-size:12px;margin:2px 4px 2px 0}
.nc{background:#e0ecff;color:#1d4ed8}.ch{background:#fff1d6;color:#92400e}
.ok{background:#dcfce7;color:#166534}.bad{background:#fde2e2;color:#991b1b}
"""


def build_ui(bank):
    import gradio as gr

    examples, ex_rows = [], []
    ex_file = os.path.join(EX_DIR, "examples.json")
    if os.path.isfile(ex_file):
        with open(ex_file, encoding="utf-8") as f:
            ex_rows = json.load(f)
        examples = [[os.path.join(EX_DIR, e["images"][0]), os.path.join(EX_DIR, e["images"][1]),
                     e["question"], e["pair"], e["ref"], f"{e['source']}: {e['why']}"] for e in ex_rows]

    def run(img1, img2, question, pair, ref):
        if img1 is None or img2 is None:
            return "<p>Cần chọn đủ 2 ảnh.</p>"
        names = [n for n in PAIRS[pair] if n in bank.runs]
        html = []
        for n in names:
            t0 = time.time()
            text = bank.answer(n, img1, img2, question)
            html.append(card(n, text, time.time() - t0, (ref or "").strip()))
        return "".join(html)

    with gr.Blocks(title="So sánh model mô tả khác biệt") as ui:
        gr.Markdown("## Mô tả khác biệt giữa hai ảnh\nChọn 2 ảnh (hoặc bấm một ảnh mẫu bên dưới), chọn cặp model "
                    "rồi bấm **So sánh**. Model trả lời bằng tiếng Anh, sinh câu kiểu greedy nên cùng ảnh luôn ra cùng câu.")
        with gr.Row():
            img1 = gr.Image(type="pil", label="Ảnh 1", height=320)
            img2 = gr.Image(type="pil", label="Ảnh 2", height=320)
        with gr.Row():
            question = gr.Textbox(DEFAULT_Q, label="Câu hỏi", scale=3)
            pair = gr.Radio(list(PAIRS), value="R8 vs R5", label="So sánh", scale=2)
        with gr.Row():
            ref = gr.Textbox(label="Câu đáp án (chỉ có với ảnh mẫu)", scale=3)
            why = gr.Textbox(label="Vì sao chọn mẫu này", scale=2, interactive=False)
        btn = gr.Button("So sánh", variant="primary")
        out = gr.HTML()
        if examples:
            gr.Examples(examples, [img1, img2, question, pair, ref, why], label="Ảnh mẫu từ tập test",
                        examples_per_page=12)
        # đổi sang ảnh của mình thì xoá đáp án của ảnh mẫu
        for im in (img1, img2):
            im.upload(lambda: ("", ""), None, [ref, why])
        btn.click(run, [img1, img2, question, pair, ref], out)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(REPO, "server_work", "runs"))
    ap.add_argument("--models", default="R8,R5,R1")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps hoặc cpu")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                    help="ép bật/tắt bf16 (mặc định: bật trên CUDA, tắt trên MPS và CPU)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời của Gradio")
    a = ap.parse_args()
    bank = Bank(a.runs, a.models.split(","), pick_device(a.device), a.bf16)
    build_ui(bank).queue().launch(server_name="127.0.0.1", server_port=a.port, share=a.share, css=CSS)


if __name__ == "__main__":
    main()
