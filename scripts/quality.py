#!/usr/bin/env python3
"""质量门禁 + 确定性规则层（移植自 ai-text-humanizer, MIT License）。
- judge/score/gate: 每个 LLM 采样按「长度比 + 数字/术语保真 + AI 词密度」打分，只收合格稿
- rules_post: 零依赖确定性后处理（填充词清理/等价替换/长句切分/段落参差），语义无损可回滚
用法: python3 quality.py --in a.md --out b.md [--no-split] [--no-para]
"""
import argparse, re

AI_ZH = ['随着', '至关重要', '值得注意的是', '综上所述', '赋能', '抓手', '闭环', '沉淀', '底层逻辑', '助力',
         '全新升级', '一站式', '全方位', '深入探讨', '显著提升', '在很大程度上', '不仅', '而且', '首先', '其次',
         '最后', '总而言之', '与此同时', '毋庸置疑', '不可否认', '日益', '极大地', '进一步', '亟待', '据悉',
         '扎实推进', '切实', '稳步', '蓬勃发展']
AI_EN = ['pivotal', 'crucial', 'delve', 'foster', 'underscore', 'landscape', 'moreover', 'furthermore',
         'in conclusion', 'it is worth noting', 'stakeholders', 'paradigm', 'leverage', 'seamless',
         'robust', 'holistic', 'testament', 'navigate', 'realm', 'tapestry']


def cnt(text, lang='zh'):
    return len(re.sub(r'\s', '', text)) if lang == 'zh' else len(text.split())


def lang_of(t):
    return 'en' if sum(1 for c in t if '\u4e00' <= c <= '\u9fff') / max(len(t), 1) < 0.15 else 'zh'


# ---- 保真硬门：数字/百分比/英文专名/引号术语/缩写必须保留 ----
NUM_RE = re.compile(r'\d+(?:[.,]\d+)*%?|[A-Za-z][A-Za-z0-9\-_.]{1,}')
QUOTED_RE = re.compile(r'[「『“"]([^」』”"]{2,30})[」』”"]')
ABBR_RE = re.compile(r'\b[A-Z]{2,6}\b')


def fidelity(src, out):
    keys = set(NUM_RE.findall(src)) | set(QUOTED_RE.findall(src)) | set(ABBR_RE.findall(src))
    if not keys:
        return 1.0
    return sum(1 for k in keys if k in out) / len(keys)


def ai_density(text, lang):
    words = AI_ZH if lang == 'zh' else AI_EN
    t = text.lower()
    hits = sum(t.count(w.lower()) for w in words)
    n = max(cnt(text, lang), 1)
    return hits * 100.0 / (n / 100 if lang == 'zh' else n)


def score(ratio, fid, dens, base_dens):
    return (0.30 * min(ratio / 0.95, 1.0) + 0.30 * fid
            + 0.40 * (1 - min(dens / max(base_dens, 0.1), 1)))


def gate(ratio, fid):
    return 0.72 <= ratio <= 1.45 and fid >= 0.85


def _bigrams(t, lang):
    if lang == 'zh':
        t = re.sub(r'\s', '', t)
        return {t[i:i + 2] for i in range(len(t) - 1)}
    ws = re.findall(r'[a-z0-9]+', t.lower())
    return set(zip(ws, ws[1:]))


def relevance(src, out, lang):
    """跑题防线：源文 bigram 在输出中的覆盖率。跑题生成（内容漂移）此值骤降。"""
    bs = _bigrams(src, lang)
    if not bs:
        return 1.0
    return len(bs & _bigrams(out, lang)) / len(bs)


def lang_match(out, lang):
    """中英翻转守卫（官方文档已知缺陷）：短英文草稿可能整段输出中文，反之亦然。"""
    zh = sum(1 for c in out if '\u4e00' <= c <= '\u9fff')
    if lang == 'zh':
        return zh / max(len(out), 1) >= 0.3
    return zh <= max(2, int(len(out) * 0.05))


def judge(src, out, lang):
    """单采样评分；空输出/语言翻转返回 None。"""
    n = cnt(out, lang)
    if n == 0 or not lang_match(out, lang):
        return None
    ratio = n / max(cnt(src, lang), 1)
    fid = fidelity(src, out)
    rel = relevance(src, out, lang)
    dens = ai_density(out, lang)
    ok = gate(ratio, fid) and rel >= 0.45
    return {'text': out, 'ratio': ratio, 'fid': fid, 'rel': round(rel, 3),
            'dens': dens, 'ok': ok,
            'score': score(ratio, fid, dens, ai_density(src, lang))}


# ---- WIKI 语料伪影清理（deai 系模型 SFT 语料来源标记）----
WIKI_ART = [(' @-@ ', '-'), (' @,@ ', ', '), (' @.@ ', '. ')]


def postfix(t):
    for a, b in WIKI_ART:
        t = t.replace(a, b)
    t = re.sub(r'[ \t]{2,}', ' ', t)
    t = re.sub(r'\s+([,.;:!?，。；：！？])', r'\1', t)
    t = re.sub(r'\(\s*', '(', t)
    t = re.sub(r'\s*\)', ')', t)
    return t.strip()


# ---- 确定性规则层 ----
FILLER_PREFIX = ['综上所述，', '综上所述,', '总而言之，', '总的来说，', '由此可见，', '毋庸置疑，',
                 '不可否认，', '值得注意的是，', '需要指出的是，', '值得一提的是，', '显而易见，']
FILLER_STANDALONE = ['综上所述。', '总而言之。', '由此可见。']
REPLACE = [
    ('在很大程度上', '基本'), ('显著提升', '明显提高'), ('极大地', '大大'),
    ('深入探讨', '细究'), ('至关重要', '很关键'), ('亟待', '急需'),
    ('赋能', '帮到'), ('助力', '帮助'), ('全方位', '各个层面'),
    ('一站式', '一条龙'), ('底层逻辑', '根本原因'), ('抓手', '入手点'),
    ('闭环', '完整流程'), ('全新的可能性', '新可能'), ('蓬勃发展', '发展得很快'),
    ('扎实推进', '推进'), ('切实', '实际'), ('稳步', '稳定地'),
]
SEQ_WORDS = [('首先，', ''), ('其次，', ''), ('再次，', ''), ('最后，', ''),
             ('首先,', ''), ('其次,', ''), ('再次,', ''), ('最后,', '')]


def clean_filler(t):
    for s in FILLER_STANDALONE:
        t = t.replace(s, '')
    for p in FILLER_PREFIX:
        t = re.sub(r'(^|\n)' + re.escape(p), r'\1', t)
    for a, b in REPLACE:
        t = t.replace(a, b)
    for a, b in SEQ_WORDS:
        t = t.replace(a, b)
    return re.sub(r'\n{3,}', '\n\n', t)


def split_long(t, max_len=62):
    """超长句在逗号处切成两句，提升句长 CV（人类节奏）。仅正文，跳过 Markdown/代码/引用行。"""
    out_lines = []
    for line in t.split('\n'):
        if line.startswith('#') or line.startswith('```') or line.startswith('>'):
            out_lines.append(line)
            continue
        new = []
        for s in [s for s in re.split(r'(?<=[。！？!?])', line) if s.strip()]:
            if len(re.sub(r'\s', '', s)) <= max_len:
                new.append(s)
                continue
            buf = ''
            parts = s.split('，')
            for i, p in enumerate(parts):
                piece = p + ('，' if i < len(parts) - 1 else '')
                if len(re.sub(r'\s', '', buf + piece)) > max_len * 0.75 and buf:
                    new.append(buf.rstrip('，') + '。')
                    buf = piece
                else:
                    buf += piece
            if buf.strip():
                new.append(buf)
        out_lines.append(''.join(new))
    return '\n'.join(out_lines)


def vary_paras(t, max_chars=340):
    """段落过长时在句界一分为二，制造段落长度参差。"""
    new = []
    for p in [p for p in re.split(r'\n\s*\n', t) if p.strip()]:
        if len(re.sub(r'\s', '', p)) > max_chars and not p.startswith('#'):
            half, buf = len(re.sub(r'\s', '', p)) // 2, ''
            for s in [s for s in re.split(r'(?<=[。！？!?])', p) if s.strip()]:
                buf += s
                if len(re.sub(r'\s', '', buf)) >= half:
                    new.append(buf)
                    buf = ''
            if buf.strip():
                new.append(buf)
        else:
            new.append(p)
    return '\n\n'.join(new)


def rules_post(t, split=True, para=True):
    t = clean_filler(t)
    if split:
        t = split_long(t)
    if para:
        t = vary_paras(t)
    return re.sub(r'\n{3,}', '\n\n', t).strip()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-split', action='store_true')
    ap.add_argument('--no-para', action='store_true')
    a = ap.parse_args()
    src = open(a.inp, encoding='utf-8').read()
    open(a.out, 'w', encoding='utf-8').write(
        rules_post(src, not a.no_split, not a.no_para) + '\n')
    print('rules applied ->', a.out)
