"""Đọc data, dựng chuỗi token theo khuôn ChatML của Qwen3, gom batch và tính position_ids 3D."""
import os
import re

import torch
from torch.utils.data import Dataset

from common import (IMAGE_PAD, N_IMG_TOK, VIDEO_PAD, VISION_END, VISION_START, GRID,
                    load_image, pos_fn_for, read_jsonl, rope_owner)

IMG_BLOCK = VISION_START + IMAGE_PAD * N_IMG_TOK + VISION_END
# Qwen3 ở chế độ không suy nghĩ: assistant mở đầu bằng khối <think> rỗng
ASSIST_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def build_tokenizer(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    ids = {k: tok.convert_tokens_to_ids(v) for k, v in
           dict(vstart=VISION_START, vend=VISION_END, image=IMAGE_PAD, video=VIDEO_PAD, im_end="<|im_end|>").items()}
    for k, v in ids.items():
        assert v is not None and v != tok.unk_token_id, f"tokenizer thiếu token {k}"
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    return tok, ids


def prompt_text(user_content: str, n_images: int) -> str:
    """'Image 1: <image>\\n...' -> chuỗi ChatML với mỗi <image> thay bằng 144 token ảnh."""
    assert user_content.count("<image>") == n_images, (user_content, n_images)
    body = user_content.replace("<image>", IMG_BLOCK)
    return f"<|im_start|>user\n{body}<|im_end|>\n{ASSIST_PREFIX}"


def encode(tok, user_content, n_images, answer=None):
    ids = tok(prompt_text(user_content, n_images), add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    if answer is not None:
        a = tok(answer.strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids, labels = ids + a, labels + a
    return ids, labels


class PairDataset(Dataset):
    """Data so sánh 2 ảnh (processed/{split}.jsonl). Mỗi dòng: images[2], messages[user, assistant]."""

    def __init__(self, jsonl, image_root, tok, limit=None):
        self.rows = read_jsonl(jsonl)[:limit] if limit else read_jsonl(jsonl)
        self.root, self.tok = image_root, tok
        miss = [p for r in self.rows for p in r["images"] if not os.path.exists(os.path.join(image_root, p))]
        assert not miss, f"thiếu {len(miss)} ảnh trong {image_root} (vd {miss[0]}). Đã chạy scripts/resize_images.py chưa?"

    def __len__(self):
        return len(self.rows)

    def item(self, i, with_answer=True):
        r = self.rows[i]
        user = r["messages"][0]["content"]
        ans = r["messages"][1]["content"]
        ids, labels = encode(self.tok, user, len(r["images"]), ans if with_answer else None)
        imgs = [load_image(os.path.join(self.root, p)) for p in r["images"]]
        return dict(input_ids=ids, labels=labels, pixel_values=imgs, id=r["id"], source=r["source"], ref=ans)

    def __getitem__(self, i):
        return self.item(i, True)


class PromptOnly(Dataset):
    """Bọc PairDataset để sinh câu trả lời (không có đáp án trong input)."""

    def __init__(self, base: PairDataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.base.item(i, False)


class AlignDataset(Dataset):
    """LLaVA-Pretrain (1 ảnh + caption). File jsonl do scripts/prep_llava.py tạo: {image, question, caption}."""

    def __init__(self, jsonl, image_root, tok, limit=None):
        self.rows = read_jsonl(jsonl)[:limit] if limit else read_jsonl(jsonl)
        self.root, self.tok = image_root, tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ids, labels = encode(self.tok, r["question"], 1, r["caption"])
        return dict(input_ids=ids, labels=labels, pixel_values=[load_image(os.path.join(self.root, r["image"]))],
                    id=str(i), source="llava", ref=r["caption"])


class Collator:
    """Pad batch + tính position_ids (3, B, L) bằng hàm của Multimodal-RoPEs.

    padding_side="right" khi train, "left" khi sinh câu.
    """

    def __init__(self, pad_id, tok_ids, pe, padding_side="right", max_len=1024):
        self.pad_id, self.pe, self.side, self.max_len = pad_id, pe, padding_side, max_len
        self.owner = rope_owner(tok_ids)
        self.pos_fn = None

    def __getstate__(self):  # gửi sang worker không kèm closure
        return {**self.__dict__, "pos_fn": None}

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        assert L <= self.max_len, f"chuỗi dài {L} > max_len {self.max_len}"
        B = len(batch)
        input_ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            sl = slice(0, n) if self.side == "right" else slice(L - n, L)
            input_ids[i, sl] = torch.tensor(b["input_ids"])
            labels[i, sl] = torch.tensor(b["labels"])
            attn[i, sl] = 1
        pixel_values = torch.stack([im for b in batch for im in b["pixel_values"]])
        grid_thw = torch.tensor([[1, GRID, GRID]] * pixel_values.shape[0], dtype=torch.long)
        if self.pos_fn is None:
            self.pos_fn = pos_fn_for(self.pe)
        position_ids, deltas = self.pos_fn(self.owner, input_ids=input_ids, image_grid_thw=grid_thw,
                                           attention_mask=attn)
        return dict(input_ids=input_ids, labels=labels, attention_mask=attn, pixel_values=pixel_values,
                    position_ids=position_ids, rope_deltas=deltas.view(B, 1),
                    ids=[b["id"] for b in batch], sources=[b["source"] for b in batch],
                    refs=[b["ref"] for b in batch])


# ---------------------------------------------------------------- chấm "không có khác biệt"
_FIRST = re.compile(r"^(.*?[.!?])(\s|$)", re.S)
_NEG = re.compile(
    r"^(there (is|are) no (visible |meaningful |noticeable )?(difference|change)s?"
    r"|(the )?(two )?images (show|are) (the same|identical)"
    r"|both images (show|are) (the same|identical)"
    r"|i (do not|don't|can't|cannot) see any (meaningful |visible )?(difference|change)s?"
    r"|nothing (has )?changed|no (difference|change)s?)\b", re.I)


def is_nochange(ans: str) -> bool:
    """Chỉ xét câu đầu tiên, khớp từ đầu câu (bắt từ khoá ở giữa câu sẽ dính 'the rest is the same')."""
    ans = ans.strip()
    m = _FIRST.match(ans)
    return bool(_NEG.match(m.group(1) if m else ans))
