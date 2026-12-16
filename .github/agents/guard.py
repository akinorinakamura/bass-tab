"""事前チェック：重いセットアップの前に『今回やることがあるか』を数秒で判定する（Actionsの実行時間節約）。

  python guard.py --roles developer,reviewer --need-queue
  → GITHUB_OUTPUT に ok=true / ok=false を書き出す
"""
from __future__ import annotations

import argparse
import os
import sys

import automerge
import lib


def queue_has_work() -> bool:
    items = lib.gh_json("issue", "list", "--label", "approved", "--state", "open",
                        "--json", "number,labels", "--limit", "50") or []
    busy = {"agent:pr-open", "agent:failed", lib.CONTROL_LABEL}
    return any(not ({lb["name"] for lb in i["labels"]} & busy) for i in items)


def cooldown_left_minutes() -> int:
    hours = float((lib.CONFIG.get("refill") or {}).get("cooldown_hours_when_empty", 6))
    entries, _ = lib.load_state()
    last = [e for e in entries if e.get("kind") == "refill"]
    if not last or last[-1].get("created", 1) > 0:
        return 0
    left = lib.parse_iso(last[-1]["ts"]) + lib.dt.timedelta(hours=hours) - lib.now()
    return max(0, int(left.total_seconds() // 60) + 1)


def wait_minutes(st: dict, reasons: list[str], work: bool, refill: bool) -> int:
    """何もできない回のあと、次に起動するまで待つ分数。0 なら連鎖を止める（イベントか定期実行で再開）。"""
    if work or refill:
        return 60  # 作業できる状態なのに何も進まなかったとき用（通常は連鎖ですぐ次が起動する）
    if lib.control_paused():
        return 0  # 手動停止中。ラベルを外したときのイベントで再開する
    if st.get("paused_until"):
        return max(5, int((st["paused_until"] - lib.now()).total_seconds() // 60) + 1)
    if any("週の予算" in r for r in reasons):
        return 360
    if any("5時間枠" in r for r in reasons):
        return 60
    if lib.pr_limit_reached():
        return 360
    left = cooldown_left_minutes()
    if left:
        return left
    return 60 if (lib.CONFIG.get("refill") or {}).get("enabled") else 0


def refill_cooling_down() -> bool:
    """前回の補充で1件も起票できなかったら、しばらく補充を休む（むだな消費を防ぐ）。"""
    hours = float((lib.CONFIG.get("refill") or {}).get("cooldown_hours_when_empty", 6))
    entries, _ = lib.load_state()
    last = [e for e in entries if e.get("kind") == "refill"]
    if not last or last[-1].get("created", 1) > 0:
        return False
    if lib.parse_iso(last[-1]["ts"]) > lib.now() - lib.dt.timedelta(hours=hours):
        lib.log(f"前回の補充で新しい提案が出なかったので、{hours:.0f}時間は補充を休みます")
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="developer,reviewer")
    ap.add_argument("--need-queue", action="store_true")
    a = ap.parse_args()
    lib.ensure_basics()
    just_approved = 0
    if a.need_queue:
        # マージとIssueの承認はトークンを使わないので、予算に関係なく毎回行う
        automerge.sweep()
        just_approved = automerge.approve_owner_issues()
        # 実装待ちが空なら、上限のせいで承認されずに残った提案・指摘を先に拾う（補充より安い）
        if not just_approved and not queue_has_work():
            just_approved = automerge.approve_backlog()
    ok, reasons, st = lib.guard(*[r for r in a.roles.split(",") if r])
    work, refill = ok, False
    if work and a.need_queue and lib.pr_limit_reached():
        work = False
    # 付けたばかりのラベルは一覧に反映されるまで少しかかるので、今承認したものがあれば作業ありとみなす
    if work and a.need_queue and not just_approved and not queue_has_work():
        work = False
        refill = bool((lib.CONFIG.get("refill") or {}).get("enabled")) and not refill_cooling_down()
        lib.log("実装待ちの承認済みIssueがありません" + ("。提案・監査で補充します" if refill else ""))
    lib.log(f"週 ${st['week']:.2f}/${st['week_limit']:.2f}　5時間 ${st['h5']:.2f}/${st['h5_limit']:.2f}"
            f"　→ ok={work} refill={refill}")
    wait = wait_minutes(st, reasons, work, refill) if a.need_queue else 0
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"ok={'true' if work else 'false'}\nrefill={'true' if refill else 'false'}\nwait={wait}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
