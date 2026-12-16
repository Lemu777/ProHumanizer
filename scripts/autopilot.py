#!/usr/bin/env python3
"""AIGC 自动驾驶主循环：检测 → 定向改写 → 复检 → 升级手段 → 通关。
状态全部外置落盘（state.json），逐段串行处理，任意时刻可杀进程并 --resume 续跑，
进度零丢失 —— 这是「跑一个星期也不 OOM、不丢进度」的根基。

用法:
  python3 autopilot.py --input paper.txt --workdir run1 [--target 0.10] [--max-rounds 8]
  python3 autopilot.py --workdir run1 --resume
  python3 autopilot.py --workdir run1 --calib-human human.txt --calib-ai ai.txt  # 可选：本地校准阈值
输出: workdir/final.txt + workdir/report.json + workdir/state.json(断点)
"""
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_cand = [os.path.normpath(os.path.join(HERE, "..", "models")), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
LOG = os.path.join(HERE, "..", ".wip", "autopilot.log")


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, file=sys.stderr)


def sh_json(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"error": r.stderr[-500:] or r.stdout[-500:]}


# ---------- 切分 ----------
def split_sentences(text):
    parts = re.split(r"(?<=[。！？；!?;])\s*|(?<=[.])\s+(?=[A-Z])", text)
    return [p.strip() for p in parts if p.strip()]


def split_segments(text, lang):
    limit = 300 if lang == "zh" else 1800
    segs, buf, cur = [], [], 0
    paras = [p for p in text.split("\n") if p.strip()]
    for pi, para in enumerate(paras):
        for s in split_sentences(para):
            buf.append(s); cur += len(s)
            if cur >= limit:
                segs.append(buf); buf, cur = [], 0
        if buf:
            segs.append(buf); buf, cur = [], 0
    return [{"id": i, "text": "".join(x) if lang == "zh" else " ".join(x)}
            for i, x in enumerate(segs)]


def detect_lang(text):
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if cjk > len(text) * 0.05 else "en"


# ---------- 状态 ----------
def load_state(wd):
    p = os.path.join(wd, "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_state(wd, st):
    tmp = os.path.join(wd, "state.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(wd, "state.json"))  # 原子写：断电不损状态


# ---------- 检测 ----------
def run_detect(st, segs=None):
    segs = segs or [{"id": s["id"], "text": s.get("cur", s["text"])} for s in st["segments"]]
    sf = os.path.join(st["workdir"], "_segs.json")
    with open(sf, "w", encoding="utf-8") as f:
        json.dump(segs, f, ensure_ascii=False)
    out = sh_json([sys.executable, os.path.join(HERE, "detector.py"),
                   "--lang", st["lang"], "--segments-file", sf,
                   "--threshold", str(st["threshold"])])
    if "segments" not in out:
        raise RuntimeError(f"detector failed: {out.get('error')}")
    by_id = {r["id"]: r for r in out["segments"]}
    for s in st["segments"]:
        r = by_id[s["id"]]
        s["score"], s["nll"], s["is_ai"] = r["score"], r["nll"], r["is_ai"]
    st["ai_rate"] = out["ai_rate"]
    return out


# ---------- 改写 ----------
def rewrite_one(st, s, level, temp):
    pf = os.path.join(st["workdir"], "profile.json")
    out = sh_json([sys.executable, os.path.join(HERE, "rewriter.py"),
                   "--text", s["cur"], "--instruction", level,
                   "--temperature", str(temp), "--profile-file", pf])
    new = out.get("rewritten", "")
    if not new or out.get("error"):
        raise RuntimeError(f"rewriter failed: {str(out.get('error'))[:200]}")
    # 保护机制：改写后长度塌缩 >40% 视为失败，保留原文
    if len(new) < len(s["cur"]) * 0.6:
        raise RuntimeError("rewrite too short, keep original")
    return new


# ---------- 主循环 ----------
def autopilot(st):
    st["status"] = "running"
    save_state(st["workdir"], st)
    level_seq = ["medium", "strong", "strong"]
    temp_seq = [0.75, 0.9, 1.05]

    while st["round"] < st["max_rounds"]:
        r = st["round"] + 1
        flagged = [s for s in st["segments"] if s.get("is_ai")]
        for s in st["segments"]:
            s.setdefault("cur", s["text"])
        log(f"round={r} flagged={len(flagged)}/{len(st['segments'])} rate={st.get('ai_rate')}")
        if not flagged:
            log("PASS: no flagged segments")
            break

        for i, s in enumerate(flagged):
            tries = s.get("tries", 0)
            level = level_seq[min(tries, 2)]
            temp = temp_seq[min(tries, 2)]
            # 攻不下的段：拆小再改（末端手段）
            if tries >= 3 and len(s["cur"]) > 120:
                subs = split_segments(s["cur"], st["lang"])
                if len(subs) > 1:
                    rewritten = []
                    for sub in subs:
                        sc = dict(s); sc["cur"] = sub["text"]; sc["tries"] = 0
                        try:
                            sc["cur"] = rewrite_one(st, sc, "strong", 1.0)
                        except Exception as e:
                            log(f"seg{s['id']} sub{sub['id']} fallback: {e}")
                        rewritten.append(sc["cur"])
                    s["cur"] = ("。".join(rewritten) if st["lang"] == "zh"
                                else " ".join(rewritten))
                    s["tries"] = 1
                    log(f"seg{s['id']} split-rewrite done")
                    save_state(st["workdir"], st)
                    continue
            try:
                old = s["cur"]
                s["cur"] = rewrite_one(st, s, level, temp)
                s["tries"] = tries + 1
                log(f"seg{s['id']} [{i+1}/{len(flagged)}] {level} t={temp} ok")
            except Exception as e:
                s["tries"] = tries + 1
                log(f"seg{s['id']} rewrite fail keep: {str(e)[:100]}")
            save_state(st["workdir"], st)  # 每段落盘

        # 复检
        run_detect(st)
        st["history"].append({"round": r, "ai_rate": st["ai_rate"],
                              "flagged": sum(s["is_ai"] for s in st["segments"]),
                              "ts": time.time()})
        save_state(st["workdir"], st)
        st["round"] = r
        if st["ai_rate"] <= st["target"]:
            log(f"PASS: ai_rate={st['ai_rate']} <= {st['target']}")
            break
    st["status"] = "pass" if st["ai_rate"] <= st["target"] else "exhausted"
    save_state(st["workdir"], st)


def finalize(st):
    joiner = "" if st["lang"] == "zh" else " "
    final = "\n".join(s["cur"] for s in st["segments"])
    with open(os.path.join(st["workdir"], "final.txt"), "w", encoding="utf-8") as f:
        f.write(final)
    report = {"status": st["status"], "rounds": st["round"], "ai_rate": st["ai_rate"],
              "target": st["target"], "threshold_nll": st["threshold"],
              "lang": st["lang"], "segments": len(st["segments"]),
              "profile": st["profile"]["profile"],
              "history": st["history"]}
    with open(os.path.join(st["workdir"], "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f"FINAL: {st['status']} rate={st['ai_rate']} -> {st['workdir']}/final.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input"); ap.add_argument("--workdir", required=True)
    ap.add_argument("--target", type=float, default=0.10)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--calib-human"); ap.add_argument("--calib-ai")
    a = ap.parse_args()

    os.makedirs(a.workdir, exist_ok=True)
    st = load_state(a.workdir) if a.resume else None

    # 可选：本地语料校准阈值（人写 vs AI 样本各一），写入 models/calib.json 全局生效
    if a.calib_human and a.calib_ai:
        for lang_name, f in (("h", a.calib_human), ("a", a.calib_ai)):
            pass  # 由 calibrate 子流程处理，见 prepare_detector.py --calib
        calib = sh_json([sys.executable, os.path.join(HERE, "detector.py"),
                         "--lang", detect_lang(open(a.calib_human).read()),
                         "--text-file", a.calib_human])
        calib2 = sh_json([sys.executable, os.path.join(HERE, "detector.py"),
                          "--lang", detect_lang(open(a.calib_ai).read()),
                          "--text-file", a.calib_ai])
        thr = (calib["segments"][0]["nll"] + calib2["segments"][0]["nll"]) / 2
        lang = detect_lang(open(a.calib_human).read())
        cp = os.path.join(MODELS, "calib.json")
        c = json.load(open(cp)) if os.path.exists(cp) else {}
        c[lang] = round(thr, 3)
        with open(cp, "w") as f:
            json.dump(c, f, indent=1)
        log(f"calibrated threshold[{lang}]={thr:.3f}")

    if st is None:
        if not a.input:
            sys.exit("--input required for fresh run")
        text = open(a.input, encoding="utf-8").read()
        lang = detect_lang(text)
        pr = sh_json([sys.executable, os.path.join(HERE, "env_probe.py"), MODELS])
        with open(os.path.join(a.workdir, "profile.json"), "w") as f:
            json.dump(pr, f, indent=1)
        sys.path.insert(0, HERE)
        from detector import load_calib as lc
        st = {"workdir": os.path.abspath(a.workdir), "lang": lang,
              "threshold": lc(lang), "target": a.target,
              "max_rounds": a.max_rounds, "round": 0, "ai_rate": 1.0,
              "history": [], "profile": pr, "status": "init",
              "segments": split_segments(text, lang)}
        log(f"init: profile={pr['profile']} lang={lang} segs={len(st['segments'])} thr={st['threshold']}")
        save_state(a.workdir, st)
        run_detect(st)
        st["history"].append({"round": 0, "ai_rate": st["ai_rate"],
                              "flagged": sum(s["is_ai"] for s in st["segments"]),
                              "ts": time.time()})
        save_state(a.workdir, st)

    autopilot(st)
    finalize(st)


if __name__ == "__main__":
    main()
