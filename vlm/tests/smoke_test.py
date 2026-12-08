"""Kiểm tra logic bằng model tí hon (chạy được trên CPU, ~1-2 phút). Không cần GPU.

  python tests/smoke_test.py            # tạo model tí hon trong $WORK_DIR/tiny rồi chạy các kiểm tra
In "ALL OK" nếu mọi thứ đúng.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import GRID, LLM_NAME, N_IMG_TOK, PE_CONFIGS, env_path  # noqa: E402
from data import Collator, PairDataset, PromptOnly, build_tokenizer, encode, is_nochange  # noqa: E402
from model import DiffVLM, Fusion, Projector  # noqa: E402

torch.manual_seed(0)


def make_tiny(root):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, SiglipVisionConfig, SiglipVisionModel
    v, l = os.path.join(root, "vision"), os.path.join(root, "llm")
    if not os.path.exists(os.path.join(l, "config.json")):
        SiglipVisionModel(SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                             num_attention_heads=4, image_size=384, patch_size=16)).save_pretrained(v)
        tok = AutoTokenizer.from_pretrained(LLM_NAME)
        cfg = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
                          num_key_value_heads=1, head_dim=128, vocab_size=len(tok), rope_theta=1e6,
                          tie_word_embeddings=True, max_position_embeddings=4096)
        Qwen3ForCausalLM(cfg).save_pretrained(l)
        tok.save_pretrained(l)
    return v, l


def check_positions(tok, tok_ids, pos_fns):
    ids, _ = encode(tok, "Image 1: <image>\nImage 2: <image>\nWhat changed?", 2, "A car left.")
    x = torch.tensor([ids])
    img = (x[0] == tok_ids["image"]).nonzero().squeeze(1)
    i1, i2 = img[:N_IMG_TOK], img[N_IMG_TOK:]
    for pe, fn in pos_fns.items():
        pos, delta = fn(_owner(tok_ids), input_ids=x,
                        image_grid_thw=torch.tensor([[1, GRID, GRID]] * 2), attention_mask=torch.ones_like(x))
        p = pos[:, 0]
        t1, t2 = p[0, i1], p[0, i2]
        assert (t1 == t1[0]).all() or pe == "1d", pe
        if pe == "1d":
            assert (p[0] == p[1]).all() and (p[0][1:] > p[0][:-1]).all(), "1d phải tăng đều, 3 trục bằng nhau"
        else:
            g = GRID // 2
            hh = torch.arange(g).repeat_interleave(g)
            ww = torch.arange(g).repeat(g)
            for im in (i1, i2):
                h, w = p[1, im], p[2, im]
                assert ((h - h[0]) == hh).all() and ((w - w[0]) == ww).all(), f"{pe}: h/w không theo hàng-cột"
            assert t2[0] > t1[0], f"{pe}: t của ảnh 2 phải lớn hơn ảnh 1"
            if pe == "mrope-i-reset":
                assert p[1, i1[0]] == 0 and p[1, i2[0]] == 0 and p[2, i2[0]] == 0, "reset: h,w mỗi ảnh bắt đầu từ 0"
            else:
                assert p[1, i2[0]] > p[1, i1[-1]], f"{pe}: không reset thì h ảnh 2 nối tiếp ảnh 1"
        # text sau ảnh tăng dần, 3 trục bằng nhau
        tail = p[:, -5:]
        assert (tail[0] == tail[1]).all() and (tail[0][1:] - tail[0][:-1] == 1).all()
        assert int(delta) == int(p.max()) + 1 - x.shape[1]
        print(f"  [pos] {pe:14s} ảnh1 t={int(t1[0])} h0={int(p[1, i1[0]])}  ảnh2 t={int(t2[0])} h0={int(p[1, i2[0]])}  max={int(p.max())} len={x.shape[1]}")


def _owner(tok_ids):
    from common import rope_owner
    return rope_owner(tok_ids)


def check_projector_order():
    pr = Projector(4, 8)
    x = torch.zeros(1, GRID, GRID, 4)
    x[0, 2, 4] = 1.0  # patch (h=2, w=4) -> token (1, 2) -> index 1*12+2
    pr.ln = torch.nn.Identity()
    pr.mlp = torch.nn.Identity()
    y = pr(x.view(1, GRID * GRID, 4))
    nz = (y[0].abs().sum(-1) > 0).nonzero().flatten().tolist()
    assert nz == [1 * (GRID // 2) + 2], nz
    print("  [projector] thứ tự gộp 2x2 đúng (hàng trước cột sau)")


def check_fusion():
    for kind in ("sub", "subcat", "xattn"):
        f = Fusion(kind, 64, 4)
        a, b = torch.randn(3, 576, 64), torch.randn(3, 576, 64)
        o1, o2 = f(a, b)
        assert torch.equal(o1, a) and torch.equal(o2, b), "gate=0 phải giữ nguyên"
        (o1.sum() + o2.sum()).backward()
        assert f.gate.grad is not None and f.gate.grad.abs() > 0, "gate phải có gradient lúc khởi tạo"
        f.gate.data.fill_(0.5)
        s1, s2 = f(b, a)
        o1, o2 = f(a, b)
        assert torch.allclose(s1, o2, atol=1e-5) and torch.allclose(s2, o1, atol=1e-5), "đổi chỗ 2 ảnh phải đối xứng"
        assert abs(Fusion(kind, 64, 4, gate_init=0.1).gate.item() - 0.1) < 1e-6
        print(f"  [fusion] {kind}: gate=0 là identity, gate có grad, đối xứng 2 chiều; {sum(p.numel() for p in f.parameters())} tham số (dim 64)")


def check_1d_equals_qwen(v, l, tok, tok_ids):
    """PE '1d' của repo phải cho kết quả y hệt Qwen3 gốc trên chuỗi chỉ có text."""
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(l, dtype=torch.float32).eval()
    m = DiffVLM(v, l, tok_ids, pe="1d", fusion="none", dtype=torch.float32).eval()
    x = torch.tensor([tok("hello world, this is a test of rope", add_special_tokens=False)["input_ids"]])
    pos = torch.arange(x.shape[1])[None].expand(3, 1, -1)
    with torch.no_grad():
        a = ref(input_ids=x).logits
        b = m.lm(input_ids=x, position_ids=pos).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    print("  [rope] PE 1d của Multimodal-RoPEs khớp Qwen3 gốc")


def check_model(v, l, tok, tok_ids, rows_ds):
    for pe, fus in [("mrope-i-reset", "xattn"), ("1d", "sub"), ("1d", "subcat"), ("mrope", "none"), ("mrope-i", "xattn")]:
        m = DiffVLM(v, l, tok_ids, pe=pe, fusion=fus, lora_r=4, dtype=torch.float32)
        m.train()
        col = Collator(tok.pad_token_id, tok_ids, m.pe, "right")
        b = col([rows_ds[i] for i in range(3)])
        loss = m(**b)
        loss.backward()
        assert torch.isfinite(loss)
        got = {n.split(".")[0] if "lora_" not in n else "lora" for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}
        need = {"projector", "vis_marks", "lora"} | ({"fusion"} if fus != "none" else set())
        assert need <= got, (need, got)
        assert all(not p.requires_grad for n, p in m.named_parameters() if n.startswith("vision.") or ("lm." in n and "lora_" not in n))
        # loss không đổi khi thêm padding (mask + vị trí đúng)
        m.eval()
        with torch.no_grad():
            solo = m(**col([rows_ds[0]]))
            padded = col([rows_ds[0], rows_ds[1]])
            l0 = m(**{**padded, "labels": torch.cat([padded["labels"][:1], torch.full_like(padded["labels"][1:], -100)])})
        assert torch.allclose(solo, l0, atol=1e-4), (pe, float(solo), float(l0))
        # sinh câu theo batch (pad trái) == sinh từng mẫu
        gcol = Collator(tok.pad_token_id, tok_ids, m.pe, "left")
        pds = PromptOnly(rows_ds)
        gb = m.generate(**gcol([pds[0], pds[1], pds[2]]), max_new_tokens=8)
        gs = [m.generate(**gcol([pds[i]]), max_new_tokens=8)[0] for i in range(3)]
        assert gb == gs, (pe, gb, gs)
        print(f"  [model] {pe:14s} + {fus:5s}: loss {float(loss):.3f}, grad đủ nhóm, padding không đổi loss, generate batch == từng mẫu")
    # lưu / nạp
    sd = m.trainable_state()
    m2 = DiffVLM(v, l, tok_ids, pe="mrope-i", fusion="xattn", lora_r=4, dtype=torch.float32)
    assert not m2.load_trainable(sd)
    print("  [ckpt] lưu/nạp tham số trainable khớp")


def check_nochange(dd):
    from common import read_jsonl
    for s in ("train", "val", "test"):
        rows = read_jsonl(os.path.join(dd, f"{s}.jsonl"))
        nc = [r for r in rows if r["source"] == "no-change"]
        assert all(is_nochange(r["messages"][1]["content"]) for r in nc), s
        fp = sum(is_nochange(r["messages"][1]["content"]) for r in rows if r["source"] != "no-change")
        print(f"  [no-change] {s}: bắt {len(nc)}/{len(nc)} mẫu no-change, {fp} mẫu nguồn khác cũng là 'không khác'")


def main():
    work = env_path("WORK_DIR")
    dd = env_path("DATA_DIR")
    v, l = make_tiny(os.path.join(work, "tiny"))
    tok, tok_ids = build_tokenizer(l)
    from common import build_rope
    from transformers import AutoConfig
    pos_fns = {pe: build_rope(pe, AutoConfig.from_pretrained(l))[0] for pe in PE_CONFIGS}
    check_positions(tok, tok_ids, pos_fns)
    check_projector_order()
    check_fusion()
    check_1d_equals_qwen(v, l, tok, tok_ids)
    ds = PairDataset(os.path.join(dd, "val.jsonl"), env_path("IMG_ROOT", dd), tok, limit=8)
    check_model(v, l, tok, tok_ids, ds)
    check_nochange(dd)
    print("ALL OK")


if __name__ == "__main__":
    main()
