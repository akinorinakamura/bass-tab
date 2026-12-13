"""提案・監査：Issue を起票するだけ（コードは変更しない）。

  python propose.py --mode propose   # C：新機能・改善の提案 → label: proposal
  python propose.py --mode audit     # B：コードベース監査による問題点の指摘 → label: audit

起票された Issue は、人間が `approved` ラベルを付けるまで実装されない。
"""
from __future__ import annotations

import argparse
import sys

import lib

MODES = {
    "propose": {"role": "proposer", "label": "proposal", "prefix": "[提案]"},
    "audit": {"role": "auditor", "label": "audit", "prefix": "[指摘]"},
}


def existing_titles() -> list[str]:
    items = lib.gh_json("issue", "list", "--state", "all", "--json", "title", "--limit", "200") or []
    return [i["title"] for i in items]


def open_count(label: str) -> int:
    items = lib.gh_json("issue", "list", "--label", label, "--state", "open",
                        "--json", "number", "--limit", "100") or []
    return len(items)


def propose_prompt(n: int, titles: list[str]) -> str:
    listing = "\n".join(f"- {t}" for t in titles[:150]) or "（なし）"
    return f"""リポジトリのコードと CLAUDE.md（特に「プロダクトの方針」）を読んだうえで、
次に取り組むべき新機能・改善を最大{n}件提案してください。

## 既存のIssue（重複しないこと）
{listing}

## 出力形式
説明文は不要です。次の形式のJSON配列だけを ```json ブロックで出力してください。
```json
[
  {{
    "title": "短いタイトル（30文字以内）",
    "background": "なぜ今これが必要か（ユーザー視点で2〜3文）",
    "proposal": "何を作るか（具体的に。変更しそうなファイルも挙げる）",
    "acceptance_criteria": ["テスト可能な完了条件1", "完了条件2"],
    "size": "S | M | L のどれか",
    "risk": "懸念点や注意点（なければ空文字）"
  }}
]
```
"""


def audit_prompt(n: int, titles: list[str]) -> str:
    listing = "\n".join(f"- {t}" for t in titles[:150]) or "（なし）"
    return f"""コードベース全体を監査し、修正すべき問題を重要なものから最大{n}件指摘してください。
観点：バグ、セキュリティ（入力検証・パストラバーサル・インジェクション・秘密情報・CORS・アップロード処理）、
エラー処理の欠落、テストの欠落、性能上の明らかな問題、保守性を大きく損なう構造。
好みのスタイルの問題は含めないでください。問題が見つからなければ空配列 [] を出力してください。

## 既存のIssue（重複しないこと）
{listing}

## 出力形式
説明文は不要です。次の形式のJSON配列だけを ```json ブロックで出力してください。
```json
[
  {{
    "title": "短いタイトル（30文字以内）",
    "severity": "high | medium | low",
    "location": "ファイルパス:行（わかる範囲で）",
    "problem": "何が問題で、どんな影響があるか",
    "suggestion": "どう直すか",
    "acceptance_criteria": ["修正が完了したと判断できる条件"],
    "size": "S | M | L のどれか"
  }}
]
```
"""


def issue_body(mode: str, it: dict) -> str:
    ac = "\n".join(f"- [ ] {c}" for c in it.get("acceptance_criteria", []) if c) or "- [ ] （未記載）"
    if mode == "propose":
        main = (f"## 背景\n{it.get('background', '')}\n\n## 提案内容\n{it.get('proposal', '')}\n\n"
                f"## 受け入れ条件\n{ac}\n\n## 懸念点\n{it.get('risk') or 'なし'}")
        who = "企画エージェント（C）"
    else:
        main = (f"## 重要度\n{it.get('severity', '')}\n\n## 該当箇所\n`{it.get('location', '')}`\n\n"
                f"## 問題\n{it.get('problem', '')}\n\n## 修正案\n{it.get('suggestion', '')}\n\n"
                f"## 受け入れ条件\n{ac}")
        who = "レビューエージェント（B）の監査"
    return (f"{main}\n\n---\n🤖 {who}による起票です。\n"
            f"- 実装してよければ `approved` ラベルを付けてください（必要なら本文を編集してから）。\n"
            f"- 不要ならクローズしてください。\n\n{lib.run_url()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=[*MODES.keys(), "auto"], required=True)
    a = ap.parse_args()
    lib.ensure_basics()
    if a.mode != "auto":
        run_mode(a.mode)
        return 0
    entries, _ = lib.load_state()
    last = [e for e in entries if e.get("kind") == "refill"]
    first = "audit" if last and last[-1].get("mode") == "propose" else "propose"
    second = "propose" if first == "audit" else "audit"
    created = run_mode(first)
    if created == 0:
        lib.log(f"{first} で起票できなかったので {second} を試します")
        created = run_mode(second)
    lib.append_state({"kind": "refill", "mode": first, "created": created, "run": lib.run_url()})
    if created:
        lib.mark_work(f"refill {created}")
    return 0


def run_mode(mode: str) -> int:
    """起票した件数を返す。"""
    m = MODES[mode]

    max_open = int(lib.CONFIG["proposals"]["max_open"])
    current = open_count(m["label"])
    if current >= max_open:
        lib.log(f"未処理の {m['label']} が {current} 件あるので起票しません（上限 {max_open}）")
        return 0
    n = min(int(lib.CONFIG["proposals"]["per_run"]), max_open - current)

    ok, _, _ = lib.guard(m["role"])
    if not ok:
        return 0

    titles = existing_titles()
    prompt = propose_prompt(n, titles) if mode == "propose" else audit_prompt(n, titles)
    res = lib.run_claude(m["role"], prompt, ["Read", "Glob", "Grep"], mode)
    if not res.ok:
        lib.log(f"Claudeの実行に失敗しました：{res.text[:500]}")
        return 0

    items = lib.extract_json_array(res.text)
    seen = {lib.normalize_title(t) for t in titles}
    entries, _ = lib.load_state()
    approve_left = lib.auto_approve_left(entries)
    created = 0
    for it in items:
        title = str(it.get("title", "")).strip()[:80]
        if not title or lib.normalize_title(title) in seen:
            continue
        seen.add(lib.normalize_title(title))
        size = str(it.get("size", "")).strip().upper()[:1]
        args = ["issue", "create", "--title", f"{m['prefix']} {title}", "--label", m["label"], "--body-file", "-"]
        if size in ("S", "M", "L"):
            args += ["--label", f"size:{size}"]
        url = lib.gh(*args, input=issue_body(mode, it)).stdout.strip()
        lib.log(f"起票：{url}")
        if approve_left > 0 and lib.auto_approve_eligible(m["label"], size, str(it.get("severity", ""))):
            number = url.rstrip("/").split("/")[-1]
            lib.gh("issue", "edit", number, "--add-label", "approved")
            lib.gh("issue", "comment", number, "--body",
                   "🤖 自動承認しました（設定：auto_approve）。実装させたくない場合は `approved` を外すか、クローズしてください。")
            lib.append_state({"kind": "auto_approve", "issue": int(number), "run": lib.run_url()})
            approve_left -= 1
            lib.log(f"  → 自動承認：#{number}")
        created += 1
        if created >= n:
            break
    lib.log(f"{created} 件起票しました（候補 {len(items)} 件）")
    return created


if __name__ == "__main__":
    sys.exit(main())
