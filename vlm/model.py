"""SigLIP2 (đóng băng) -> Fusion -> Projector (gộp 2x2 + MLP) -> Qwen3 (LoRA), PE thay bằng Multimodal-RoPEs."""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import GRID, MERGE, N_IMG_TOK, build_rope

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Fusion(nn.Module):
    """Trộn thông tin 2 ảnh trên 576 patch (trước bước gộp 2x2), cập nhật đối xứng, dùng chung trọng số:
        f1' = f1 + gate * F(f1, f2),   f2' = f2 + gate * F(f2, f1)
    gate là 1 số, mặc định khởi tạo 0 -> lúc đầu model y hệt bản không có fusion.
    Không zero-init lớp cuối của F: nếu cả gate lẫn F đều ra 0 thì gradient của cả hai bằng 0.

    kind: "none"
          "sub"    F = MLP(LN(x - y))
          "subcat" F = MLP(LN([x; x - y])): MLP thấy cả đặc trưng gốc, tự quyết khi nào hiệu có nghĩa
          "xattn"  x cross-attention sang y, rồi MLP
    """

    def __init__(self, kind: str, dim: int = 1152, heads: int = 16, gate_init: float = 0.0):
        super().__init__()
        assert kind in ("none", "sub", "subcat", "xattn"), kind
        self.kind = kind
        if kind == "none":
            return
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        if kind == "sub":
            self.norm = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        elif kind == "subcat":
            self.norm = nn.LayerNorm(2 * dim)
            self.mlp = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        else:
            self.norm_q, self.norm_kv, self.norm_mlp = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def delta(self, x, y):
        if self.kind == "sub":
            return self.mlp(self.norm(x - y))
        if self.kind == "subcat":
            return self.mlp(self.norm(torch.cat([x, x - y], -1)))
        kv = self.norm_kv(y)
        a = self.attn(self.norm_q(x), kv, kv, need_weights=False)[0]
        return a + self.mlp(self.norm_mlp(a))

    def forward(self, f1, f2):
        if self.kind == "none":
            return f1, f2
        # chạy 2 chiều trong 1 lần gọi: [f1; f2] nhìn sang [f2; f1]
        x, y = torch.cat([f1, f2]), torch.cat([f2, f1])
        out = x + self.gate.to(x.dtype) * self.delta(x, y)
        return out.chunk(2)


class Projector(nn.Module):
    """(N, 576, 1152) -> LN -> gộp 2x2 patch kề nhau -> (N, 144, 4608) -> MLP -> (N, 144, hidden LLM).
    Thứ tự token: hàng trước cột sau (h ngoài, w trong), khớp với h_index/w_index của Multimodal-RoPEs."""

    def __init__(self, vdim: int, odim: int):
        super().__init__()
        self.ln = nn.LayerNorm(vdim)
        self.mlp = nn.Sequential(nn.Linear(vdim * MERGE * MERGE, odim), nn.GELU(), nn.Linear(odim, odim))

    def forward(self, x):
        n, _, c = x.shape
        g = GRID // MERGE
        x = self.ln(x).view(n, g, MERGE, g, MERGE, c).permute(0, 1, 3, 2, 4, 5).reshape(n, g * g, MERGE * MERGE * c)
        return self.mlp(x)


class DiffVLM(nn.Module):
    def __init__(self, vision_name, llm_name, tok_ids, pe="mrope-i-reset", fusion="none", lora_r=0,
                 dtype=torch.bfloat16, attn="sdpa", gate_init=0.0):
        super().__init__()
        from transformers import AutoModelForCausalLM, SiglipVisionModel
        self.tok_ids, self.dtype, self.pe = tok_ids, dtype, pe

        self.vision = SiglipVisionModel.from_pretrained(vision_name, dtype=dtype, attn_implementation=attn)
        self.lm = AutoModelForCausalLM.from_pretrained(llm_name, dtype=dtype, attn_implementation=attn)
        self.vision.requires_grad_(False)
        self.lm.requires_grad_(False)

        # PE: thay rotary embedding của Qwen3 bằng bản của Multimodal-RoPEs
        self.pos_fn, rotary = build_rope(pe, self.lm.config)
        self.lm.model.rotary_emb = rotary

        vdim, hdim = self.vision.config.hidden_size, self.lm.config.hidden_size
        self.fusion = Fusion(fusion, vdim, gate_init=gate_init)
        self.projector = Projector(vdim, hdim)
        # embedding của <|vision_start|>, <|vision_end|> cho học riêng (Qwen3 text có thể chưa train 2 token này)
        emb = self.lm.get_input_embeddings().weight
        self.vis_marks = nn.Parameter(emb[[tok_ids["vstart"], tok_ids["vend"]]].detach().float().clone())

        if lora_r > 0:
            from peft import LoraConfig, inject_adapter_in_model
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS)
            inject_adapter_in_model(cfg, self.lm)
            for n, p in self.lm.named_parameters():
                p.requires_grad_("lora_" in n)
                if "lora_" in n:
                    p.data = p.data.float()

    # ------------------------------------------------------------ helpers
    def trainable_state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, sd, what="ckpt"):
        own = dict(self.named_parameters())
        bad = [k for k in sd if k not in own]
        assert not bad, f"{what}: key lạ {bad[:5]}"
        for k, v in sd.items():
            own[k].data.copy_(v.to(own[k].dtype))
        miss = [k for k, p in own.items() if p.requires_grad and k not in sd]
        logging.info("Nạp %d tensor từ %s (%d tham số trainable chưa có trong ckpt, giữ khởi tạo)", len(sd), what, len(miss))
        return miss

    def gates(self):
        return {"fusion_gate": self.fusion.gate.item()} if self.fusion.kind != "none" else {}

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()  # encoder luôn đóng băng
        return self

    # ------------------------------------------------------------ forward
    def embed(self, input_ids, pixel_values):
        B = input_ids.shape[0]
        with torch.no_grad():
            feats = self.vision(pixel_values=pixel_values.to(self.dtype)).last_hidden_state  # (N, 576, C)
        feats = feats.to(self.projector.ln.weight.dtype)  # fp32 vào phần trainable (autocast sẽ hạ xuống bf16)
        n_per = feats.shape[0] // B
        if n_per == 2:
            f1, f2 = self.fusion(feats[0::2], feats[1::2])
            feats = torch.stack([f1, f2], 1).flatten(0, 1)  # trả về đúng thứ tự [s0i0, s0i1, s1i0, ...]
        tokens = self.projector(feats)  # (N, 144, hidden)

        emb = self.lm.get_input_embeddings()(input_ids)
        mask = input_ids == self.tok_ids["image"]
        assert int(mask.sum()) == tokens.shape[0] * N_IMG_TOK, "số token ảnh không khớp số ảnh"
        emb = emb.masked_scatter(mask[..., None], tokens.to(emb.dtype))
        for j, key in enumerate(("vstart", "vend")):
            emb = torch.where((input_ids == self.tok_ids[key])[..., None], self.vis_marks[j].to(emb.dtype), emb)
        return emb

    def forward(self, input_ids, attention_mask, position_ids, pixel_values, labels, **_):
        emb = self.embed(input_ids, pixel_values)
        h = self.lm.model(inputs_embeds=emb, attention_mask=attention_mask, position_ids=position_ids,
                          use_cache=False).last_hidden_state
        # chỉ tính logits ở vị trí có nhãn (câu trả lời) -> tiết kiệm 2-4 GB so với logits toàn chuỗi
        tgt = labels[:, 1:]
        sel = tgt != -100
        logits = self.lm.lm_head(h[:, :-1][sel]).float()
        return F.cross_entropy(logits, tgt[sel])

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, position_ids, pixel_values, rope_deltas, max_new_tokens=160, **_):
        """Greedy decode. Batch phải pad bên trái. Vị trí token sinh thứ k = L + k + rope_delta (3 trục bằng nhau)."""
        from transformers import DynamicCache
        B, L = input_ids.shape
        cache = DynamicCache(config=self.lm.config)
        emb = self.embed(input_ids, pixel_values)
        out = self.lm.model(inputs_embeds=emb, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=cache, use_cache=True)
        logits = self.lm.lm_head(out.last_hidden_state[:, -1])
        eos = self.tok_ids["im_end"]
        done = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        gen = []
        for k in range(max_new_tokens):
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            gen.append(nxt)
            done |= nxt == eos
            if bool(done.all()):
                break
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(B, 1)], 1)
            pos = (L + k + rope_deltas).view(1, B, 1).expand(3, B, 1)
            out = self.lm.model(inputs_embeds=self.lm.get_input_embeddings()(nxt[:, None]),
                                attention_mask=attention_mask, position_ids=pos,
                                past_key_values=cache, use_cache=True)
            logits = self.lm.lm_head(out.last_hidden_state[:, -1])
        gen = torch.stack(gen, 1).tolist()
        return [g[:g.index(eos)] if eos in g else g for g in gen]
