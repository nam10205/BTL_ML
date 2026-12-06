r"""
Bước 7b: chuyển CÂU LỆNH sửa ảnh của MagicBrush thành CÂU MÔ TẢ khác biệt, bằng LUẬT (template).
  "add a plate of meat"                 -> "The second image now contains a plate of meat."
  "remove the yellow flowers"           -> "The second image no longer contains the yellow flowers."
  "replace the truck with a bus"        -> "In the second image, the truck has been replaced with a bus."
  "change the green ball to blue"       -> "In the second image, the green ball has been changed to blue."
  "let the man be angry"                -> "In the second image, the man is angry."
  "what if the man was bald"            -> "In the second image, the man is bald."
Câu nào KHÔNG khớp luật nào -> bỏ (không đoán bừa). Câu chứa đại từ mơ hồ ("it", "them") -> bỏ,
vì "it" trỏ tới lượt sửa trước, đứng một mình thì vô nghĩa.
Vào: data/raw/MagicBrush/labels.jsonl   Ra: data/interim/magicbrush_rewritten.jsonl + reports/magicbrush_rewrite_report.txt
"""
import json, os, re, random, collections

RAW = r"D:\VLM\data\raw\MagicBrush"
OUT = r"D:\VLM\data\interim\magicbrush_rewritten.jsonl"
REPORT = r"D:\VLM\reports\magicbrush_rewrite_report.txt"

NP = r"(?P<x>.+?)"
NP2 = r"(?P<x2>.+?)"
COLORS = ("red|orange|yellow|green|blue|purple|pink|brown|black|white|gray|grey|gold|golden|silver|beige|violet|"
          "cyan|turquoise|tan|navy|maroon|rainbow|colorful|colourful|transparent|striped|spotted|checkered|plaid")
ADJS = (COLORS + "|angry|happy|sad|smiling|crying|bigger|smaller|larger|taller|shorter|longer|older|younger|wet|dry|"
        "empty|full|open|closed|broken|dirty|clean|wooden|metal|metallic|plastic|glass|bald|old|new|young|tiny|huge|"
        "giant|small|big|large|tall|short|long|bright|dark|darker|brighter|snowy|rainy|sunny|cloudy|frozen|"
        "burning|on fire|cooked|raw|rotten|ripe|furry|fluffy|shiny|rusty|messy|neat|cartoon|cartoonish|realistic|"
        "night|nighttime|daytime|autumn|winter|summer|spring|black and white|gray-haired|blonde|blond|naked|sleeping")
ADJP = rf"(?:(?:all|completely|very|more|less|fully|totally) )?(?:{ADJS})(?: (?:and|or) (?:{ADJS}))?"
VERBS = ("wear|have|hold|carry|eat|drink|ride|sit|stand|lie|lay|sleep|look|smile|cry|fly|jump|run|walk|swim|play|"
         "read|gallop|dance|sing|talk|laugh|smoke|kiss|hug|fight|wave|point|throw|catch|kick|chase|climb|cook|"
         "drive|use|watch|face|stare|bark|roar|graze|lean|rest|float|sink|burn|melt|glow|shine|stick|show|touch|"
         "grab|lick|bite|pull|push|sniff|feed|wag|wink|yawn|surf|skate|ski|fish|hide|kneel|crawl|hang|reach|hit|"
         "peek|spray|pour|blow|paint|write|type|tear|break|explode|frown|scream|yell|shout")
DOUBLE = {"sit", "run", "swim", "hug", "get", "put", "cut", "dig", "stop", "jog", "nap", "wag", "grin", "hit",
          "set", "beg", "chat", "clap", "hop", "skip", "spin", "step", "win", "skip", "shop", "drop", "grab", "wink"}


def ing(v):
    v = v.lower()
    if v in ("lie", "die", "tie"): return v[:-2] + "ying"
    if v in DOUBLE: return v + v[-1] + "ing"
    if v.endswith("e") and not v.endswith(("ee", "ye", "oe")): return v[:-1] + "ing"
    return v + "ing"


def be(x):
    x = re.split(r" (?:of|in|on|with|at|near|next to|from|behind|under|inside|above|beside|that|which|who) ", x, maxsplit=1)[0]
    w = x.lower().split()
    plural = (" and " in f" {x.lower()} ") or (w[-1].endswith("s") and not w[-1].endswith(("ss", "us", "is", "'s"))
                                               and w[0] not in ("a", "an", "one")) or w[-1] in ("people", "children", "men", "women", "teeth", "feet", "mice", "geese")
    return "are" if plural else "is"


def has(x): return "have" if be(x) == "are" else "has"


PREP_MAP = {"to": "in", "into": "in", "onto": "on"}
# (tên, regex, hàm tạo câu)   — thứ tự quan trọng: luật cụ thể đứng trước
RULES = [
    ("change_to", rf"^(?:(?:change|turn|transform|convert) {NP} (?:to|into)|make {NP2} into) (?:be )?(?P<y>.+)$",
     lambda g: f"In the second image, {g['x']} {has(g['x'])} been changed to {g['y']}."),
    ("replace", rf"^(?:replace|swap|switch|exchange|substitute|change|trade) {NP} (?:with|for|by) (?P<y>.+)$",
     lambda g: f"In the second image, {g['x']} {has(g['x'])} been replaced with {g['y']}."),
    ("instead_of", r"^(?:have|put|add|make it|let there be) (?P<x>.+?) instead of (?P<y>.+)$",
     lambda g: f"In the second image, {g['y']} {has(g['y'])} been replaced with {g['x']}."),
    ("disappear", rf"^(?:let|make|have) {NP} (?:disappear|vanish|go away|be gone|be removed)$",
     lambda g: f"The second image no longer contains {g['x']}."),
    ("let_be", rf"^(?:let|have|make) {NP} (?:be|become|turn|look|get) (?P<y>.+)$",
     lambda g: f"In the second image, {g['x']} {be(g['x'])} {g['y']}."),
    ("should", rf"^{NP} should (?P<v>be|have) (?P<y>.+)$",
     lambda g: f"In the second image, {g['x']} {be(g['x']) if g['v'].lower() == 'be' else has(g['x'])} {g['y']}."),
    ("what_if", rf"^what if {NP} (?P<v>was|were|is|are|had|has|have) (?P<y>.+)$",
     lambda g: f"In the second image, {g['x']} {has(g['x']) if g['v'].lower() in ('had', 'has', 'have') else be(g['x'])} {g['y']}."),
    ("remove", rf"^(?:remove|delete|erase|take away|take out|get rid of|eliminate|take off) {NP}$",
     lambda g: f"The second image no longer contains {g['x']}."),
    ("add_to", rf"^(?:add|put|place|insert|draw) {NP}(?<!next)(?<!close) (?P<p>to|into|onto) (?P<y>(?:the|a|an|his|her|their) .+)$",
     lambda g: f"The second image now contains {g['x']} {PREP_MAP[g['p'].lower()]} {g['y']}."),
    ("add", rf"^(?:add|put|place|insert|include|draw|let there be|there should be|have there be|show|make there be) {NP}$",
     lambda g: f"The second image now contains {g['x']}."),
    ("give_to", r"^give (?P<y>.+?) to (?P<x>(?:the|a|an|his|her|their|all|every|each) .+)$",
     lambda g: f"In the second image, {g['x']} {has(g['x'])} {g['y']}."),
    ("give", r"^give (?P<x>(?:the |a |an |his |her |their )?[\w'-]+(?: [\w'-]+){0,2}?) "
             r"(?P<y>(?:a|an|some|more|two|three|four|big|long|short|small|large|[\w-]+s)\b.*)$",
     lambda g: f"In the second image, {g['x']} {has(g['x'])} {g['y']}."),
    ("make_adj", rf"^(?:make|turn|paint|colou?r|dye) {NP} (?P<y>{ADJP})$",
     lambda g: f"In the second image, {g['x']} {be(g['x'])} {g['y']}."),
    ("state", r"^(?P<v>close|open|empty|fill|light|turn on|turn off|switch on|switch off|shut)(?: up| in| out)? (?P<x>.+?)(?: with (?P<y>.+))?$",
     lambda g: (f"In the second image, {g['x']} {be(g['x'])} "
                + {"close": "closed", "open": "open", "empty": "empty", "fill": "filled", "light": "lit",
                   "turn on": "turned on", "turn off": "turned off", "switch on": "switched on",
                   "switch off": "switched off", "shut": "shut"}[g['v'].lower()]
                + (f" with {g['y']}" if g.get('y') else "") + ".")),
    ("turn_onoff", r"^(?:turn|switch) (?P<x>.+?) (?P<v>on|off)$",
     lambda g: f"In the second image, {g['x']} {be(g['x'])} turned {g['v'].lower()}."),
    ("let_verb", rf"^(?:let|have|make) {NP} (?P<v>{VERBS})\b(?P<rest>.*)$",
     lambda g: (f"In the second image, {g['x']} {has(g['x'])} {g['rest']}." if g['v'].lower() == "have"
                else f"The second image shows {g['x']} {ing(g['v'])} {g['rest']}.")),
    ("make_noun", r"^make (?P<x>(?:the|his|her|their|its) .+?) (?P<y>(?:a|an) .+)$",
     lambda g: f"In the second image, {g['x']} {has(g['x'])} been changed to {g['y']}."),
    ("have_state", r"^have (?P<x>.+?) (?P<v>[\w-]+(?:ing|ed))\b(?P<rest>.*)$",
     lambda g: f"The second image shows {g['x']} {g['v']} {g['rest']}."),
    ("have_place", r"^have (?P<x>.+?) (?P<p>in|on|at|near|next to|under|behind|inside|above|beside) (?P<rest>.+)$",
     lambda g: f"The second image now contains {g['x']} {g['p']} {g['rest']}."),
]
AMBIGUOUS = re.compile(r"\b(it|them|they|this|that one|these|those|one of them)\b", re.I)
COMPOUND = re.compile(r"\b(?:and|then) (?:put|add|make|change|replace|remove|let|turn|have|give|place)\b", re.I)
PRONOUN_SUBJ = re.compile(r"^(?:he|she|him|you|we|i|me|us)$", re.I)
TYPOS = {r"\binsted\b": "instead", r"\bwiht\b": "with", r"\bwtih\b": "with", r"\bteh\b": "the", r"\bdesapear\b": "disappear"}


def norm(s):
    s = s.strip().rstrip(".!?").strip().strip('"').strip()
    for p, r in TYPOS.items(): s = re.sub(p, r, s, flags=re.I)
    for _ in range(3):  # bỏ các tiền tố lịch sự / không mang nghĩa, có thể chồng nhau ("can you please ...")
        s = re.sub(r"^(please|can you|could you|can we|could we|would you|we should|we need to|i want to|"
                   r"i would like to|i'd like to|let's|lets|let us|now|then|and|edit the image to|edit the image so)\s+",
                   "", s, flags=re.I)
    return re.sub(r"\s+", " ", s)


def rewrite(instr):
    s = norm(instr)
    if COMPOUND.search(s):  # nhiều lệnh trong một câu -> luật đơn không xử lý đúng
        return None, "compound"
    for name, pat, fn in RULES:
        m = re.match(pat, s, re.I)
        if not m: continue
        g = {k: (v.strip() if v else v) for k, v in m.groupdict().items()}
        if g.get("x2"): g["x"] = g.pop("x2")
        if g.get("x") and not g["x"].startswith("I "):
            g["x"] = g["x"][0].lower() + g["x"][1:]          # "There is" -> "there is" giữa câu
        vals = [v for v in g.values() if v]
        if any(re.search(r"\b(a|an|the)$", v, re.I) for v in vals):
            continue                                          # cắt sai chỗ ("the apple an") -> thử luật sau
        if any(AMBIGUOUS.search(v) for v in vals) or any(len(v.split()) > 15 for v in vals) \
                or not g.get("x") or PRONOUN_SUBJ.match(g["x"]) or re.search(r"\binstead$", s, re.I):
            return None, "ambiguous_or_long"
        out = re.sub(r"\s+", " ", fn(g)).replace(" .", ".")
        out = re.sub(r"\ba ([aeiou])", r"an \1", out)          # "a open door" -> "an open door"
        out = re.sub(r"\bthere is (?=(?:two|three|four|five|six|many|several|lots|\w+[^s\W]s)\b)", "there are ", out)  # "there is birds"
        if not 5 <= len(out.split()) <= 40:
            return None, "bad_length"
        return out[0].upper() + out[1:], name
    return None, "no_rule"


if __name__ == "__main__":
    L = [json.loads(l) for l in open(os.path.join(RAW, "labels.jsonl"), encoding="utf-8")]
    stats = collections.Counter(); ex = collections.defaultdict(list); out = []
    for r in L:
        txt, why = rewrite(r["instruction"])
        stats[why] += 1; ex[why].append((r["instruction"], txt))
        if txt:
            out.append({**r, "description": txt})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    random.seed(0)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(f"total {len(L)} -> rewritten {len(out)} ({len(out) / len(L):.0%})\n")
        for k, n in stats.most_common():
            f.write(f"\n=== {k}: {n} ({n / len(L):.0%})\n")
            for a, b in random.sample(ex[k], min(10, len(ex[k]))): f.write(f"   {a!r}\n      -> {b}\n")
    print(open(REPORT, encoding="utf-8").read())
