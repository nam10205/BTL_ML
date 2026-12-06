r"""
Bước 3a: LỌC CHẤT LƯỢNG câu trả lời.
Vào : data/interim/checked.jsonl
Ra  : data/interim/filtered.jsonl  + reports/filter_report.txt (lý do loại + ví dụ, để người kiểm tra lại)

Các luật (mỗi mẫu bị loại vì luật ĐẦU TIÊN nó vi phạm):
 R1 refusal     : model viết lại nhãn từ chối trả lời ("I cannot answer...")      -> nhãn hỏng
 R2 no_diff     : TOÀN BỘ câu trả lời nói "không có khác biệt"/"cùng loài"        -> sai sự thật:
                  Spot-the-Diff được xây sao cho MỌI cặp đều có thay đổi; cặp chim là 2 bức ảnh khác nhau
 R3 too_short   : < 4 từ ("A blue truck.")                                       -> không đủ thông tin
 R4 too_long    : > 100 từ (top ~0.5%)                                           -> tốn token, hay bị cắt cụt
 R5 duplicate   : cùng một câu trả lời xuất hiện quá MAX_SAME lần                  -> model học thuộc 1 câu "mặc định"
"""
import json, os, re, random, collections

DATA = r"D:\VLM\data"
IN = os.path.join(DATA, "interim", "checked.jsonl")
OUT = os.path.join(DATA, "interim", "filtered.jsonl")
REPORT = r"D:\VLM\reports\filter_report.txt"
MIN_WORDS, MAX_WORDS, MAX_SAME = 4, 100, 3
random.seed(0)

REFUSAL = re.compile(r"\b(i cannot|i can't|unable to (determine|answer)|without (more )?context|not possible to (tell|determine))\b", re.I)
NO_DIFF_SENT = re.compile(
    r"^(no,?\s*)?(there (is|are|seems to be) no( visible| noticeable| other)? (difference|change)s?"
    r"|(both|the two) images (are|look) (identical|the same|exactly the same)"
    r"|(these|the) (animals|birds) are (the same species|identical)"
    r"|nothing (has )?changed|no (visible )?(difference|change)s?)\b", re.I)


def all_sentences_no_diff(t):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
    return all(NO_DIFF_SENT.search(s) for s in sents)


R = [json.loads(l) for l in open(IN, encoding="utf-8")]
random.shuffle(R)  # để khi giới hạn trùng lặp, bản được giữ là ngẫu nhiên, không thiên về đầu file
dropped = collections.defaultdict(list); kept = []; seen = collections.Counter()
for r in R:
    a = r["messages"][1]["content"]; n = len(a.split())
    if REFUSAL.search(a): why = "R1_refusal"
    elif all_sentences_no_diff(a): why = "R2_no_diff"
    elif n < MIN_WORDS: why = "R3_too_short"
    elif n > MAX_WORDS: why = "R4_too_long"
    elif seen[a.lower()] >= MAX_SAME: why = "R5_duplicate"
    else:
        seen[a.lower()] += 1; kept.append(r); continue
    dropped[why].append(r)

kept.sort(key=lambda r: r["id"])
with open(OUT, "w", encoding="utf-8") as f:
    for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")

os.makedirs(os.path.dirname(REPORT), exist_ok=True)
with open(REPORT, "w", encoding="utf-8") as f:
    f.write(f"Input {len(R)} -> kept {len(kept)} (dropped {len(R) - len(kept)})\n")
    for src in sorted({r['source'] for r in R}):
        f.write(f"  {src}: {sum(r['source'] == src for r in R)} -> {sum(r['source'] == src for r in kept)}\n")
    for why in sorted(dropped):
        rs = dropped[why]
        f.write(f"\n=== {why}: {len(rs)} ({dict(collections.Counter(r['source'] for r in rs))})\n")
        for r in rs[:8]: f.write(f"   - {r['messages'][1]['content'][:150]}\n")
print(open(REPORT, encoding="utf-8").read())
