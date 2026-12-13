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
    ok, reasons, st = lib.guard(*[r for r in a.roles.split(",") if r])
    if ok and a.need_queue and lib.pr_limit_reached():
        ok = False
    # 付けたばかりのラベルは一覧に反映されるまで少しかかるので、今承認したものがあれば作業ありとみなす
    if ok and a.need_queue and not just_approved and not queue_has_work():
        ok = False
        lib.log("実装待ちの承認済みIssueがないので、今回は何もしません")
    lib.log(f"週 ${st['week']:.2f}/${st['week_limit']:.2f}　5時間 ${st['h5']:.2f}/${st['h5_limit']:.2f}　→ ok={ok}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"ok={'true' if ok else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
