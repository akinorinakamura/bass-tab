"""エージェントD：使用量の監視と操作パネルの更新（LLMは使わない＝トークンを消費しない）。

  python report.py           # 操作パネルIssueの本文を最新の状態に更新
  python report.py --daily   # 上に加えて、1日のまとめをコメント投稿（スマホに通知が届く）
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

import lib

ROLE_NAMES = {"developer": "A 開発", "reviewer": "B レビュー", "auditor": "B 監査", "proposer": "C 企画"}


def pct(a: float, b: float) -> str:
    return f"{(a / b * 100):.0f}%" if b else "—"


def bar(a: float, b: float, width: int = 10) -> str:
    if not b:
        return ""
    filled = min(width, round(a / b * width))
    return "█" * filled + "░" * (width - filled)


def role_table(entries: list[dict], at: dt.datetime) -> list[str]:
    since = at - dt.timedelta(days=7)
    rows = ["| ロール | 実行回数 | 失敗 | コスト（7日） |", "|---|---:|---:|---:|"]
    for role, name in ROLE_NAMES.items():
        es = [e for e in lib.usage_entries(entries) if e.get("role") == role and lib.parse_iso(e["ts"]) >= since]
        if not es:
            continue
        cost = sum(float(e.get("cost", 0) or 0) for e in es)
        fails = sum(1 for e in es if not e.get("ok") and not e.get("limit_hit"))
        rows.append(f"| {name} | {len(es)} | {fails} | ${cost:.2f} |")
    return rows if len(rows) > 2 else ["（直近7日の実行はありません）"]


def build_report(entries: list[dict], queue: dict, paused_manual: bool, repo: str,
                 at: dt.datetime | None = None) -> tuple[str, dict]:
    at = at or lib.now()
    st = lib.budget_status(entries, at)
    ok, reasons, _ = lib.evaluate_guard(entries, 0.0, paused_manual, at)
    state = "🟢 稼働中" if ok else "⏸ 停止中"
    fails_24h = [e for e in lib.usage_entries(entries)
                 if not e.get("ok") and not e.get("limit_hit") and lib.parse_iso(e["ts"]) >= at - dt.timedelta(hours=24)]
    limits_7d = [e for e in lib.usage_entries(entries)
                 if e.get("limit_hit") and lib.parse_iso(e["ts"]) >= at - dt.timedelta(days=7)]
    base = f"https://github.com/{repo}"

    lines = [
        f"# {lib.CONTROL_TITLE}",
        f"最終更新：{at.astimezone(lib.JST):%Y-%m-%d %H:%M} JST　／　状態：**{state}**",
    ]
    if reasons:
        lines += [""] + [f"> {r}" for r in reasons]
    lines += [
        "",
        "## 使用量（API換算コスト・目安）",
        "| 期間 | 使用 | 予算 | 使用率 | 停止ライン |",
        "|---|---:|---:|---|---:|",
        f"| 直近5時間 | ${st['h5']:.2f} | ${st['h5_budget']:.2f} | {bar(st['h5'], st['h5_budget'])} {pct(st['h5'], st['h5_budget'])} | ${st['h5_limit']:.2f} |",
        f"| 直近7日 | ${st['week']:.2f} | ${st['week_budget']:.2f} | {bar(st['week'], st['week_budget'])} {pct(st['week'], st['week_budget'])} | ${st['week_limit']:.2f} |",
        "",
        f"直近24時間の失敗：{len(fails_24h)} 件　／　直近7日の上限到達：{len(limits_7d)} 回",
        "",
        "## ロール別",
        *role_table(entries, at),
        "",
        "## キュー（タップで一覧）",
        f"- 🗳 承認待ちの提案（C）：**{queue.get('proposal', 0)}** 件 → [一覧]({base}/issues?q=is%3Aopen+label%3Aproposal+-label%3Aapproved)",
        f"- 🔍 承認待ちの指摘（B）：**{queue.get('audit', 0)}** 件 → [一覧]({base}/issues?q=is%3Aopen+label%3Aaudit+-label%3Aapproved)",
        f"- 🛠 実装待ち（approved）：**{queue.get('approved', 0)}** 件 → [一覧]({base}/issues?q=is%3Aopen+label%3Aapproved+-label%3Aagent%3Apr-open)",
        f"- 👀 確認待ちのPR：**{queue.get('prs', 0)}** 件（うちドラフト {queue.get('drafts', 0)}）→ [一覧]({base}/pulls?q=is%3Aopen+head%3Aagent%2F)",
        f"- ⚠️ 失敗したIssue：**{queue.get('failed', 0)}** 件 → [一覧]({base}/issues?q=is%3Aopen+label%3Aagent%3Afailed)",
        "",
        "## 操作方法",
        "- **全停止**：このIssueに `agent:paused` ラベルを付ける（外すと再開）",
        "- **実装を許可**：提案・指摘のIssueに `approved` ラベルを付ける（小〜中規模の提案は1日の上限まで自動承認。止めたいIssueは `approved` を外すかクローズ）",
        "- **指示を出す**：Issueを立てるだけで実装されます（実装させないメモには `no-agent`）",
        "- **PRの修正依頼**：PRにコメントを書いて `agent:revise` ラベルを付ける",
        "- **自動マージを止める**：PRに `agent:hold` を付ける。マージ済みの変更はPR画面の Revert で戻せます",
        "- **失敗の再挑戦**：Issueを補足して `agent:failed` ラベルを外す",
        "",
        "<details><summary>キャリブレーション（予算の合わせ方）</summary>",
        "",
        "ここの金額は claude CLI が報告するAPI換算コストで、Proの枠そのものではありません。",
        "週に1回、手元の Claude Code で `/usage` を実行し、週の使用率（%）を確認してください。",
        f"`weekly_usd ≒ 直近7日の使用 ÷ (使用率 / 100)` です。現在の直近7日は **${st['week']:.2f}** なので、",
        f"例えば `/usage` が 40% なら weekly_usd ≒ **${st['week'] / 0.4:.1f}**、60% なら ≒ **${st['week'] / 0.6:.1f}** です。",
        "求めた値を `.github/agents/config.json` の `budget.weekly_usd` に設定してください（5時間枠も同様）。",
        "チャットでの利用分もこの使用率に含まれるため、結果は少し控えめな（安全側の）値になります。",
        "</details>",
    ]
    summary = {"ok": ok, "reasons": reasons, "status": st, "fails_24h": len(fails_24h), "limits_7d": len(limits_7d)}
    return "\n".join(lines), summary


def collect_queue() -> dict:
    def count(*args: str) -> int:
        return len(lib.gh_json("issue", "list", "--state", "open", "--json", "number", "--limit", "200", *args) or [])

    approved = lib.gh_json("issue", "list", "--state", "open", "--label", "approved",
                           "--json", "number,labels", "--limit", "200") or []
    busy = {"agent:pr-open", "agent:failed", "agent:in-progress"}
    prs = [p for p in (lib.gh_json("pr", "list", "--state", "open", "--json", "number,headRefName,isDraft",
                                   "--limit", "100") or []) if p["headRefName"].startswith("agent/")]

    def unapproved(label: str) -> int:
        items = lib.gh_json("issue", "list", "--state", "open", "--label", label,
                            "--json", "number,labels", "--limit", "200") or []
        return sum(1 for i in items if "approved" not in {lb["name"] for lb in i["labels"]})

    return {
        "proposal": unapproved("proposal"),
        "audit": unapproved("audit"),
        "approved": sum(1 for i in approved if not ({lb["name"] for lb in i["labels"]} & busy)),
        "prs": len(prs),
        "drafts": sum(1 for p in prs if p.get("isDraft")),
        "failed": count("--label", "agent:failed"),
        "needs_human": len(lib.gh_json("pr", "list", "--state", "open", "--label", "agent:needs-human",
                                       "--json", "number", "--limit", "50") or []),
    }


def merged_last_24h() -> list[dict]:
    prs = lib.gh_json("pr", "list", "--state", "merged", "--json", "number,title,mergedAt,headRefName",
                      "--limit", "50") or []
    since = lib.now() - dt.timedelta(hours=24)
    out = []
    for p in prs:
        if not p["headRefName"].startswith("agent/") or not p.get("mergedAt"):
            continue
        t = dt.datetime.fromisoformat(p["mergedAt"].replace("Z", "+00:00"))
        if t >= since:
            out.append(p)
    return out


def daily_comment(summary: dict, queue: dict) -> str:
    st = summary["status"]
    limit = int(lib.CONFIG["pipeline"].get("max_open_prs", 0) or 0)
    state = "🟢 稼働中" if summary["ok"] else "⏸ 停止中"
    merged = queue.get("merged", [])
    merged_md = "\n".join(f"  - #{p['number']} {p['title']}" for p in merged) or "  - なし"
    return (f"☀️ **デイリーレポート**（{lib.now().astimezone(lib.JST):%m/%d}）　{state}\n\n"
            f"**この24時間にマージされた成果（{len(merged)}件）**\n{merged_md}\n\n"
            f"- 人間の確認待ちのPR（agent:needs-human）：{queue.get('needs_human', 0)} 件\n"
            f"- 週の使用：${st['week']:.2f} / ${st['week_budget']:.2f}（{pct(st['week'], st['week_budget'])}）\n"
            f"- 未承認の提案 {queue['proposal']}・指摘 {queue['audit']}（size:L など自動承認の対象外のもの）／開いているPR {queue['prs']}\n"
            f"- 実装待ちキュー：{queue['approved']} 件　／　24時間の失敗：{summary['fails_24h']} 件\n"
            + ("\n⚠️ 実装待ちが0件です。提案を承認しないと開発エージェントの枠が余ります。" if queue["approved"] == 0 else "")
            + (f"\n⚠️ 未マージのPRが上限（{limit}件）に達しているため、新しい実装を止めています。PRを確認・マージしてください。"
               if limit and queue["prs"] >= limit else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true")
    a = ap.parse_args()
    lib.ensure_labels()  # ラベルの色・説明を最新に保つ
    number = lib.ensure_basics()
    entries, _ = lib.load_state()
    queue = collect_queue()
    queue["merged"] = merged_last_24h() if a.daily else []
    body, summary = build_report(entries, queue, lib.control_paused(), lib.REPO)
    lib.gh("issue", "edit", str(number), "--body-file", "-", input=body)
    lib.log("操作パネルを更新しました")
    if a.daily:
        lib.gh("issue", "comment", str(number), "--body-file", "-", input=daily_comment(summary, queue))
        lib.log("デイリーレポートを投稿しました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
