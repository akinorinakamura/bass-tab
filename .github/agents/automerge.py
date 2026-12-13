"""自動マージと、人間が立てたIssueの自動承認。LLMは使わない。

自動マージの条件（すべて満たすときだけ）:
- エージェントのブランチ（agent/）のPRで、ドラフトでない（＝Bが APPROVE、テストも失敗していない）
- `agent:hold` / `agent:needs-human` ラベルが付いていない
- 変更行数が auto_merge.max_changed_lines 以下
- 保護パス（.github/ .claude/ CLAUDE.md）に触れていない
競合したPRはクローズし、元のIssueを作り直し待ちに戻す。
"""
from __future__ import annotations

import re
import time

import lib

HOLD_LABELS = {"agent:hold", "agent:needs-human"}


def cfg() -> dict:
    return lib.CONFIG.get("auto_merge") or {}


def _issue_of(pr: dict) -> int | None:
    m = re.search(r"(?:Closes|Refs)\s+#(\d+)", pr.get("body") or "")
    return int(m.group(1)) if m else None


def _needs_human(number: int, reason: str) -> str:
    lib.gh("pr", "edit", str(number), "--add-label", "agent:needs-human", check=False)
    lib.gh("pr", "comment", str(number), "--body",
           f"🙋 自動マージせず、人間の確認待ちにしました：{reason}\n"
           "問題なければ手動でマージしてください。`agent:needs-human` を外すと、次回の実行で自動マージを再試行します。",
           check=False)
    lib.log(f"PR #{number}：人間の確認待ち（{reason}）")
    return "needs-human"


def try_merge(number: int, wait_for_mergeable: bool = False) -> str:
    c = cfg()
    if not c.get("enabled"):
        return "disabled"
    fields = "number,title,body,isDraft,labels,headRefName,mergeable,additions,deletions,state"
    pr = lib.gh_json("pr", "view", str(number), "--json", fields)
    if not pr or pr.get("state") != "OPEN" or not pr["headRefName"].startswith("agent/"):
        return "skip"
    if pr.get("isDraft"):
        return "draft"
    if {lb["name"] for lb in pr.get("labels", [])} & HOLD_LABELS:
        return "hold"

    changed = int(pr.get("additions") or 0) + int(pr.get("deletions") or 0)
    limit = int(c.get("max_changed_lines", 600))
    if changed > limit:
        return _needs_human(number, f"変更が {changed} 行あり、自動マージの上限（{limit} 行）を超えています")
    files = lib.gh("pr", "diff", str(number), "--name-only").stdout.split()
    protected = lib.CONFIG["pipeline"].get("protected_paths", [])
    touched = [f for f in files if any(f == p.rstrip("/") or f.startswith(p) for p in protected)]
    if touched:
        return _needs_human(number, f"保護されたファイルに触れています（{', '.join(touched)}）")

    state = pr.get("mergeable")
    tries = 12 if wait_for_mergeable else 1
    while state == "UNKNOWN" and tries > 1:
        time.sleep(5)
        tries -= 1
        state = (lib.gh_json("pr", "view", str(number), "--json", "mergeable") or {}).get("mergeable")

    if state == "CONFLICTING":
        issue = _issue_of(pr)
        lib.gh("pr", "close", str(number), "--delete-branch", "--comment",
               "⚠️ 他の変更と競合したため、このPRを閉じて最新の main から作り直します。", check=False)
        if issue:
            lib.gh("issue", "edit", str(issue), "--remove-label", "agent:pr-open", check=False)
        lib.log(f"PR #{number}：競合のためクローズ、Issue #{issue} を作り直し待ちに戻しました")
        return "conflict"
    if state != "MERGEABLE":
        lib.log(f"PR #{number}：マージ可否が未確定（{state}）。次回に再試行します")
        return "pending"

    method = c.get("method", "squash")
    r = lib.gh("pr", "merge", str(number), f"--{method}", "--delete-branch", check=False)
    if r.returncode != 0:
        lib.log(f"PR #{number}：マージに失敗しました：{r.stderr[-500:]}")
        return "error"
    lib.log(f"PR #{number} を自動マージしました：{pr['title']}")
    issue = _issue_of(pr)
    if issue:
        _close_issue(issue, number)
    lib.append_state({"kind": "merge", "pr": number, "title": pr["title"], "run": lib.run_url()})
    lib.mark_work(f"merge #{number}")
    return "merged"


def _close_issue(issue: int, pr_number: int) -> None:
    lib.gh("issue", "close", str(issue), "--comment", f"✅ PR #{pr_number} で実装し、マージしました。", check=False)
    lib.gh("issue", "edit", str(issue), "--remove-label", "agent:pr-open", check=False)
    lib.log(f"Issue #{issue} を閉じました（PR #{pr_number}）")


def close_merged_issues() -> int:
    """PRがマージ済みなのに開いたままのIssue（agent:pr-open）を閉じる。"""
    stale = lib.gh_json("issue", "list", "--state", "open", "--label", "agent:pr-open",
                        "--json", "number", "--limit", "100") or []
    if not stale:
        return 0
    merged = lib.gh_json("pr", "list", "--state", "merged", "--json", "number,body,headRefName",
                         "--limit", "100") or []
    by_issue = {}
    for p in merged:
        if p["headRefName"].startswith("agent/"):
            n = _issue_of(p)
            if n:
                by_issue.setdefault(n, p["number"])
    open_prs = {(_issue_of(p) or 0) for p in
                (lib.gh_json("pr", "list", "--state", "open", "--json", "number,body,headRefName",
                             "--limit", "100") or []) if p["headRefName"].startswith("agent/")}
    closed = 0
    for it in stale:
        n = it["number"]
        if n in by_issue and n not in open_prs:
            _close_issue(n, by_issue[n])
            closed += 1
    return closed


def sweep() -> dict:
    """開いているエージェントPRを順に自動マージする。"""
    results: dict[str, int] = {}
    if not cfg().get("enabled"):
        return results
    for pr in sorted(lib.open_agent_prs(), key=lambda p: p["number"]):
        if pr.get("isDraft"):
            continue
        # main が更新された直後は GitHub がマージ可否を計算中（UNKNOWN）のことが多いので待つ
        status = try_merge(pr["number"], wait_for_mergeable=True)
        results[status] = results.get(status, 0) + 1
    close_merged_issues()
    return results


def approve_owner_issues() -> int:
    """承認者（あなた）が立てたIssueを、ラベルなしでも実装対象にする。"""
    if not (lib.CONFIG.get("auto_approve") or {}).get("owner_issues", False):
        return 0
    items = lib.gh_json("issue", "list", "--state", "open", "--json", "number,author,labels",
                        "--limit", "100") or []
    skip = {"approved", "no-agent", lib.CONTROL_LABEL, "agent:failed", "agent:pr-open", "agent:in-progress"}
    count = 0
    for it in items:
        if (it.get("author") or {}).get("login") not in lib.approvers():
            continue
        if {lb["name"] for lb in it.get("labels", [])} & skip:
            continue
        lib.gh("issue", "edit", str(it["number"]), "--add-label", "approved", check=False)
        lib.log(f"あなたが立てたIssue #{it['number']} を実装対象にしました")
        lib.mark_work(f"approve #{it['number']}")
        count += 1
    return count
