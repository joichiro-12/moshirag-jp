"""シナリオ（s01）から、1 ターンの会話（ユーザの質問 1 つ → モシの応答）を LLM で作る。

MoshiRAG 論文（arXiv:2604.12928）の single-turn subset に合わせた工程。論文は、QA データセットの質問を
ユーザの発話にし、参照（reference LLM）とモシの応答（Moshi LLM）を LLM で作った（§4.1.2・付録 A）。
ここでは s02 と同じく、日本語 Wikipedia の記事から s01 が作ったシナリオを入力にして、ユーザの質問も 01 で作る。
複数ターンの会話（s02）は挨拶や前置きから始まることがあるが、この工程の会話は挨拶なしで質問から始まる。

1 会話の工程は s02 の 1 往復目と同じで、話し始めのパターンを「質問」に固定する:
    01 ユーザの質問 → 02 検索の要否（--need judge のときだけ）→ 02-1 lead → 02-2 参照チャンク → 03 body → 04 相づち
プロンプトも出力の形（<stem>.json と <stem>.txt）も s02 と同じなので、s03 以降はそのまま使える。

<ret> の無い会話（--no_ret_ratio、既定 0.3）:
    その割合の会話は、話し始めのパターンを、constants/openings.json で search が false のもの（挨拶だけ・前置き・
    雑談など）から重みで選び、s02 の 1 往復目と同じく検索せずに、そのパターンの応じ方でモシが応答する
    01 ユーザの発話 → 03 応答 → 04 相づち
    どの会話を <ret> の無い会話にするかは、seed と会話の番号で決まる（再開しても同じ）。
    01 には記事の話題と知識を渡さない。渡すのは人物と、記事の題を含まない状況だけで、目的・関心・記事は渡さない。
    冒頭の発話は --noret_max_chars 字（既定 30）以内とし、超えたときと記事の題が入ったときは作り直す
    （2026-12-02 の試作で、話題の入った発話「さっきの話なんだけど、〇〇さんの経歴をまとめた紹介文を書いてくれるかな。」
    が、<ret> を出すべき会話と区別しにくく、長すぎたため）。

ユーザの目的（--goals・--exclude_goals）:
    既定では読解を使わない。1 ターンでは、ユーザの発話が「今から読むから聞いてて」のような予告で終わりやすい
    （2026-11-28 の試作 19 件で 2 件）。

検索の要否（--need）:
    always  すべて検索する（既定。論文の single-turn subset は、どの会話にも参照がある）
    judge   s02 と同じ 02 の判定に従う（不要なら参照なしで応答する。比較用）

Usage:
    python moshirag_data/text_dialogue/s02s_single_turn.py \\
        --input_file <s01 のシナリオの jsonl> --wiki_dir <ja_wiki の *.jsonl.gz のディレクトリ> \\
        --output_dir <出力先> --model "$NAME" --llm_base_url "http://localhost:${PORT}/v1" \\
        --num_samples 1000 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from libs.llm import call, first_line, strip_label
from libs.persona import (MOSHI_KNOWLEDGE, MOSHI_NAME_ROLE, MOSHI_PERSONA, SPOKEN_STYLE, USER_GOALS,
                          render_fillers, render_persona, render_scenario)
from libs.wiki import read_articles
from s02_dialogue import (BACKCHANNEL_ROLE, BODY_ROLE, CLARIFY_RULE, CODE_COMMIT, CODE_DIRTY,
                          LEAD_ROLE, NEED_ROLE, OPENINGS, REF_ROLE, USER_ROLE, build_script,
                          parse_need, parse_need_kind, parse_ref, pick_passage, plain_script,
                          render_history, render_lines, render_script, turn_lines)

_print_lock = threading.Lock()

# 話し始めのパターンは「質問」に固定する（constants/openings.json）。モシの応じ方もそこから取る
OPENING = "質問"
# <ret> の無い会話の話し始めのパターン：search が false のもの（s02 では 1 往復目に検索しない）
NORET_OPENINGS = [k for k, v in OPENINGS.items() if not v.get("search", False)]
# <ret> の無い会話の 01 に渡す終了条件（目的の終了条件は話題に触れるものがあるので使わない）
NORET_END = "話したいことを話し終えたら終える"


def mentions_title(text: str, title: str) -> bool:
    """text に記事の題（括弧の補足を除き、中黒と空白を無視する）が入っているか。"""
    base = re.sub(r"\s*[（(].*$", "", title or "").strip()
    flat = re.sub(r"[\s・]", "", text)
    return any(len(c) >= 2 and c in flat for c in {base, re.sub(r"[\s・]", "", base)})


def pick_mode(i: int, seed: int, no_ret_ratio: float) -> tuple[bool, str]:
    """会話の番号 i から、<ret> の無い会話にするかと、話し始めのパターンを決める（再開しても同じ）。"""
    rng = random.Random(f"single-{seed}-{i}")
    if rng.random() < no_ret_ratio:
        return True, rng.choices(NORET_OPENINGS, weights=[OPENINGS[k]["weight"] for k in NORET_OPENINGS])[0]
    return False, OPENING


def generate(sc: dict, article: str, client, model, args, no_ret: bool = False,
             opening: str = OPENING) -> dict:
    goal = sc["user_goal"]
    goal_def = USER_GOALS[goal]

    # ---- 01 ユーザの発話 ---------------------------------------------------------------
    passage, situation = "", ""
    if no_ret:
        # 記事の話題と知識を渡さない。人物と、記事の題を含まない状況だけを渡し、長さの上限を指定する
        user_sys = USER_ROLE.format(moshi=MOSHI_NAME_ROLE, end_condition=NORET_END, spoken_style=SPOKEN_STYLE)
        user_head = f"人物: {render_persona(sc['persona'])}\n"
        situation = str(sc.get("scenario", {}).get("状況", ""))
        if situation and not mentions_title(situation, sc["title"]):
            user_head += f"状況: {situation}\n"
        else:
            situation = ""
        form = (f"最初の発話の形: {opening}（{OPENINGS[opening]['user']}）\n"
                f"この発話の決まり: {args.noret_max_chars} 字以内。人物・作品・場所・出来事などの具体的な話題や知識は言わない\n")
    else:
        # s02 の 1 往復目と同じ入力で、最初の発話の形を opening にする
        user_sys = USER_ROLE.format(moshi=MOSHI_NAME_ROLE, end_condition=goal_def["end_condition"],
                                    spoken_style=SPOKEN_STYLE)
        user_head = f"人物: {render_persona(sc['persona'])}\nユーザの目的: {goal}\n"
        if goal_def.get("user_rule"):
            user_head += f"この目的での話し方: {goal_def['user_rule']}\n"
        user_head += f"シナリオ:\n{render_scenario(sc['scenario'])}\n"
        if goal_def.get("passage"):   # 読解：記事の一節を読み上げて質問する（s02 と同じ）
            passage = pick_passage(article, sc["wiki_id"])
            if not passage:
                raise RuntimeError("読み上げる一節を記事から作れない")
            user_head += f"読み上げる文章: {passage}\n"
        form = f"最初の発話の形: {opening}（{OPENINGS[opening]['user']}）\n"
    u = first_line(call(client, model, user_sys,
                        f"{user_head}{form}ここまでの会話:\n{render_history([])}\n人:", args.effort_user))
    u = strip_label(u, "人", "ユーザ", "人間").rstrip()
    if u.endswith("EOC"):
        u = u[:-3].rstrip("　 ")
    if not u:
        raise RuntimeError("ユーザの発話が空")
    if no_ret:   # 決まりに合わなければ、この会話を作り直す（work が 3 回まで試す）
        n_chars = len(re.sub(r"\s", "", u))
        if n_chars > args.noret_max_chars:
            raise RuntimeError(f"冒頭の発話が長い（{n_chars} 字）")
        if mentions_title(u, sc["title"]):
            raise RuntimeError("冒頭の発話に記事の題が入った")
    hist: list[tuple[str, str]] = [("user", u)]
    turn: dict = {"user": u}

    # ---- 02 検索の要否 ------------------------------------------------------------------
    if no_ret:   # s02 の 1 往復目で search が false のパターンと同じく、検索せずにパターンの応じ方で応答する
        turn.update(need=False, need_raw=f"（1 ターン・{opening}：検索しない）")
    elif args.need == "always":
        turn.update(need=True, need_raw="（1 ターンの質問：常に検索する）", need_kind="")
    else:
        need_raw = call(client, model, NEED_ROLE.format(knowledge=MOSHI_KNOWLEDGE),
                        f"会話:\n{render_history(hist)}\n判定:", args.effort_need)
        verdict = parse_need(need_raw)
        turn.update(need=verdict == "要", need_raw=need_raw)
        if turn["need"]:
            turn["need_kind"] = parse_need_kind(need_raw)
        if verdict == "聞き返し":
            turn.update(clarify=True, reply_rule=CLARIFY_RULE)
    if not turn.get("reply_rule") and OPENINGS[opening].get("moshi"):
        turn["reply_rule"] = OPENINGS[opening]["moshi"]

    lead = ref = ""
    basis: list[str] = []
    if turn["need"]:
        # ---- 02-1 lead -------------------------------------------------------------------
        lead_sys = LEAD_ROLE.format(persona=MOSHI_PERSONA, spoken_style=SPOKEN_STYLE,
                                    fillers=render_fillers())
        lead = strip_label(first_line(call(client, model, lead_sys,
                                           f"ここまでの会話:\n{render_history(hist)}\n前置き:",
                                           args.effort_lead)), "前置き", "モシ")
        # ---- 02-2 参照チャンク：記事と会話（lead は見せない）。s02 と同じ ---------------------------
        ref, basis = parse_ref(call(client, model, REF_ROLE,
                                    f"記事タイトル: {sc['title']}\n記事: {article}\n"
                                    f"会話:\n{render_history(hist)}\n参照チャンク:",
                                    args.effort_ref))
        if not lead or not ref:
            raise RuntimeError("lead か参照チャンクが空")

    # ---- 03 body / 応答 ---------------------------------------------------------------------
    body_sys = BODY_ROLE.format(persona=MOSHI_PERSONA, spoken_style=SPOKEN_STYLE)
    p = f"参照チャンク: {ref or 'なし'}\n"
    if turn.get("reply_rule"):
        p += f"応じ方: {turn['reply_rule']}\n"
    p += f"ここまでの会話:\n{render_history(hist)}\n"
    if lead:
        p += f"モシ（話し始めている前置き）: {lead}\n"
    body = strip_label(first_line(call(client, model, body_sys, p + "続き:", args.effort_body)),
                       "続き", "モシ")
    if not body:
        raise RuntimeError("モシの応答が空")
    turn.update(lead=lead, reference=ref, body=body, ref_has_unknown="不明" in ref, ref_basis=basis)

    # ---- 04 相づち（s02 と同じ。失敗したら相づち無し）----------------------------------------
    lines = turn_lines(0, turn)
    if args.backchannel:
        try:
            raw = call(client, model, BACKCHANNEL_ROLE,
                       f"ここまでの会話:\n{render_script([])}\n\nこの往復の台本:\n{render_lines(lines)}\n\n出力:",
                       args.effort_backchannel)
            script, rejected, dropped = build_script(lines, raw)
            failed = False
        except Exception as e:  # noqa: BLE001
            raw, script, rejected, dropped, failed = f"（失敗）{e}", plain_script(lines), [], [], True
    else:
        raw, script, rejected, dropped, failed = "（相づちなし）", plain_script(lines), [], [], False
    turn["backchannel"] = {"raw": raw, "failed": failed, "n_lines": len(lines),
                           "n_backchannel": sum(1 for x in script if x["role"] == "backchannel"),
                           "rejected_lines": rejected, "dropped": dropped}

    record = [f"Human: {u}"]
    if turn["need"]:
        record += ["(augmented)", f"moshi (lead): {lead}", f"Reference: {ref}", f"moshi (body): {body}"]
    else:
        record += ["(unaugmented)", f"moshi: {body}"]

    return {
        "single_turn": True,
        "wiki_id": sc["wiki_id"],
        "title": sc["title"],
        "url": sc.get("url"),
        "source": sc.get("source", ""),
        "topic": sc["title"],                 # s03 が struct.json に写す
        "persona": sc["persona"],             # s03 が性別を struct.json の user_gender に写し、s04 が声を選ぶ
        "user_goal": goal,
        "opening": opening,
        "no_ret": no_ret,
        "noret_situation": situation,         # <ret> の無い会話の 01 に渡した状況（渡さなければ空）
        "scenario": sc["scenario"],
        "passage": passage,
        "article_chars": len(article),
        "chunks": [ref] if turn["need"] else [],
        "turns": [turn],
        "record": record,
        "script": script,
        "n_backchannel": sum(1 for x in script if x["role"] == "backchannel"),
        "n_user_turns": 1,
        "n_augmented": int(turn["need"]),
        "n_clarify": int(bool(turn.get("clarify"))),
        "ended_by_eoc": False,
        "need_mode": args.need,
        "model": model,
        "code_commit": CODE_COMMIT,
        "code_dirty": CODE_DIRTY,
    }


def main(args) -> None:
    from openai import OpenAI

    client = OpenAI(api_key=args.api_key or os.getenv("OPENAI_API_KEY") or "dummy",
                    base_url=args.llm_base_url or None)
    run(args, client)


def run(args, client) -> dict:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rej = out / "rejected"
    with Path(args.input_file).open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    # 使う目的を絞る（--goals が空ならすべて）。そこから --exclude_goals を除く（既定は読解）
    keep = {g.strip() for g in args.goals.split(",") if g.strip()} or set(USER_GOALS)
    drop = {g.strip() for g in args.exclude_goals.split(",") if g.strip()}
    unknown = (keep | drop) - set(USER_GOALS)
    if unknown:
        raise SystemExit(f"constants/user_goals.json に無い目的: {sorted(unknown)}")
    rows = [r for r in rows if r["user_goal"] in keep - drop]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.num_samples]
    # シャード分割。添字 i は分割前のものを保つ（stem が i から決まるため）
    targets = [(i, sc) for i, sc in enumerate(rows) if i % args.nshard == args.shard]
    print(f"  シャード {args.shard}/{args.nshard}: 担当 {len(targets)} 件 / 全 {len(rows)} 件", flush=True)
    articles = read_articles(args.wiki_dir, {sc["wiki_id"] for _, sc in targets},
                             max([sc.get("article_chars", args.article_chars) for _, sc in targets],
                                 default=args.article_chars))
    print(f"  記事 {len(articles)} 件を読んだ", flush=True)

    def work(i: int, sc: dict):
        # s02 と同じシナリオから作っても名前が重ならないように、_single_ を付ける
        stem = f"{Path(args.input_file).stem}_single_{i:06d}"
        pj, pt = out / f"{stem}.json", out / f"{stem}.txt"
        if args.resume and (pj.exists() or (rej / f"{stem}.json").exists()):
            return stem, "skip"
        if sc["wiki_id"] not in articles:
            return stem, "FAIL 記事が見つからない"
        # 記事は s01 がシナリオを作ったときと同じ長さに切る
        article = articles[sc["wiki_id"]][: sc.get("article_chars", args.article_chars)]
        for attempt in range(3):
            try:
                no_ret, opening = pick_mode(i, args.seed, args.no_ret_ratio)
                conv = generate(sc, article, client, args.model, args, no_ret, opening)
                conv["stem"] = stem
                pj.write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding="utf-8")
                pt.write_text("\n".join(conv["record"]) + "\n", encoding="utf-8")
                return stem, f"ok aug={conv['n_augmented']} opening={conv['opening']} bc={conv['n_backchannel']}"
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return stem, f"FAIL {e}"
        return stem, "FAIL"

    n = {"ok": 0, "skip": 0, "FAIL": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i, sc) for i, sc in targets]
        for fu in as_completed(futs):
            stem, msg = fu.result()
            n[msg.split()[0]] += 1
            with _print_lock:
                print(f"[{msg.split()[0]}] {stem} {msg}", flush=True)
    print(f"\nDone: 作成 {n['ok']} / 既存 {n['skip']} / 失敗 {n['FAIL']} -> {out}")
    return n


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_file", required=True, help="s01 の出力（シナリオの jsonl）")
    p.add_argument("--wiki_dir", required=True, help="ja_wiki の *.jsonl.gz を置いたディレクトリ（01・02-2 用）")
    p.add_argument("--article_chars", type=int, default=6000,
                   help="シナリオに article_chars が無いときに使う記事の長さ")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--need", choices=("always", "judge"), default="always",
                   help="always: すべて検索する（論文の single-turn subset と同じ）／ judge: 02 の判定に従う")
    p.add_argument("--goals", default="",
                   help="使うユーザの目的をコンマで並べる（例: 目的達成,好奇心,確認）。空ならすべて")
    p.add_argument("--exclude_goals", default="読解",
                   help="使わないユーザの目的をコンマで並べる。既定は読解（1 ターンでは読み上げの予告で終わりやすい）")
    p.add_argument("--no_ret_ratio", type=float, default=0.3,
                   help="<ret> の無い会話の割合。search が false の話し始めのパターンで、検索せずに応答する")
    p.add_argument("--noret_max_chars", type=int, default=30,
                   help="<ret> の無い会話の冒頭の発話の長さの上限（空白を除く字数）。超えたら作り直す")
    p.add_argument("--no_backchannel", dest="backchannel", action="store_false",
                   help="04 の相づちを書き足さない")
    p.add_argument("--shard", type=int, default=0, help="担当するシャード番号（0 起算）")
    p.add_argument("--nshard", type=int, default=1,
                   help="シャード総数。i %% nshard == shard の会話だけを生成する")
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--model", default="llm-jp-4-32b-a3b-thinking")
    p.add_argument("--llm_base_url", default="http://localhost:8000/v1")
    p.add_argument("--api_key", default="")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effort_user", default="high")
    p.add_argument("--effort_need", default="low")
    p.add_argument("--effort_lead", default="low")
    p.add_argument("--effort_ref", default="low")
    p.add_argument("--effort_body", default="low")
    p.add_argument("--effort_backchannel", default="low")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
