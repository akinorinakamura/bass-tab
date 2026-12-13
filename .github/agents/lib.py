"""エージェント共通ライブラリ。

Python標準ライブラリ + gh CLI + claude CLI だけで動く。
- 使用量の記録先：リポジトリの `agent-state` ブランチにある usage.jsonl（GitHub Contents API 経由）
- 操作パネル：`agent:control` ラベルの付いた Issue（エージェントD＝report.py が更新）
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AGENTS_DIR = ROOT / ".claude" / "agents"
CONFIG: dict = json.loads((HERE / "config.json").read_text(encoding="utf-8"))

REPO = os.environ.get("GITHUB_REPOSITORY", "")
if REPO:
    os.environ.setdefault("GH_REPO", REPO)
STATE_BRANCH = CONFIG.get("state_branch", "agent-state")
STATE_FILE = "usage.jsonl"
STATE_RETENTION_DAYS = 14
JST = dt.timezone(dt.timedelta(hours=9))

CONTROL_LABEL = "agent:control"
CONTROL_TITLE = "🤖 Agent Control Panel"

LABELS: dict[str, tuple[str, str]] = {
    "approved": ("0e8a16", "承認済み：エージェントが実装してよい"),
    "proposal": ("1d76db", "企画エージェント(C)からの提案。承認するなら approved を付ける"),
    "audit": ("d93f0b", "レビューエージェント(B)の監査による指摘。承認するなら approved を付ける"),
    "agent:in-progress": ("fbca04", "エージェントが作業中"),
    "agent:pr-open": ("c5def5", "エージェントがPRを作成済み"),
    "agent:failed": ("b60205", "エージェントが失敗。外すと再挑戦する"),
    "agent:revise": ("5319e7", "PRに付けると、PRのコメントを元にエージェントが修正する"),
    "agent:paused": ("000000", "操作パネルIssueに付けると全エージェントが停止する"),
    "agent:hold": ("e99695", "PRに付けると自動マージしない"),
    "agent:needs-human": ("f9d0c4", "自動マージの条件外。人間の確認待ち"),
    "no-agent": ("cccccc", "あなたが立てたIssueのうち、エージェントに実装させないもの"),
    CONTROL_LABEL: ("ededed", "エージェント操作パネル"),
    "size:S": ("e6e6e6", "小さい変更"),
    "size:M": ("bfbfbf", "中くらいの変更"),
    "size:L": ("8c8c8c", "大きい変更（分割を検討）"),
}


# ---------------------------------------------------------------- 基本ユーティリティ
def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def log(msg: str) -> None:
    print(f"[agents] {msg}", flush=True)


def run(cmd: list[str], check: bool = True, input: str | None = None,
        env: dict | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=ROOT, input=input, capture_output=True, text=True,
                       env=env, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"コマンド失敗 ({r.returncode}): {' '.join(cmd[:4])} ...\n{r.stderr[-2000:]}")
    return r


def git(*args: str, check: bool = True, input: str | None = None) -> subprocess.CompletedProcess:
    return run(["git", *args], check=check, input=input)


def gh(*args: str, check: bool = True, input: str | None = None,
       token: str | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if token:
        env["GH_TOKEN"] = token
    return run(["gh", *args], check=check, input=input, env=env)


def gh_json(*args: str, token: str | None = None):
    out = gh(*args, token=token).stdout
    return json.loads(out) if out.strip() else None


def gh_api(path: str, method: str = "GET", body: dict | None = None,
           check: bool = True, token: str | None = None):
    args = ["api", path, "-X", method, "-H", "Accept: application/vnd.github+json"]
    inp = None
    if body is not None:
        args += ["--input", "-"]
        inp = json.dumps(body)
    r = gh(*args, check=check, input=inp, token=token)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout) if r.stdout.strip() else {}


def run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    rid = os.environ.get("GITHUB_RUN_ID")
    return f"{server}/{REPO}/actions/runs/{rid}" if rid and REPO else "(local)"


def approvers() -> set[str]:
    configured = [a for a in CONFIG.get("approvers", []) if a]
    if configured:
        return set(configured)
    owner = os.environ.get("GITHUB_REPOSITORY_OWNER", "")
    return {owner} if owner else set()


def default_branch() -> str:
    data = gh_json("repo", "view", "--json", "defaultBranchRef")
    return data["defaultBranchRef"]["name"]


def setup_git_identity() -> None:
    git("config", "user.name", "claude-agent[bot]")
    git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")


# ---------------------------------------------------------------- 使用量の記録（agent-state ブランチ）
def _state_token() -> str | None:
    # 状態ブランチへの書き込みは、PATではなく GITHUB_TOKEN（STATE_TOKEN）で行う
    return os.environ.get("STATE_TOKEN") or None


def ensure_state_branch() -> None:
    t = _state_token()
    if gh_api(f"repos/{REPO}/git/ref/heads/{STATE_BRANCH}", check=False, token=t) is not None:
        return
    log(f"状態ブランチ {STATE_BRANCH} を作成します")
    tree = gh_api(f"repos/{REPO}/git/trees", "POST",
                  {"tree": [{"path": STATE_FILE, "mode": "100644", "type": "blob", "content": "\n"}]},
                  token=t)
    commit = gh_api(f"repos/{REPO}/git/commits", "POST",
                    {"message": "init agent state", "tree": tree["sha"], "parents": []}, token=t)
    gh_api(f"repos/{REPO}/git/refs", "POST",
           {"ref": f"refs/heads/{STATE_BRANCH}", "sha": commit["sha"]}, token=t)


def parse_state(content: str) -> list[dict]:
    entries = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict) and "ts" in e:
            entries.append(e)
    return entries


def load_state() -> tuple[list[dict], str | None]:
    r = gh_api(f"repos/{REPO}/contents/{STATE_FILE}?ref={STATE_BRANCH}", check=False, token=_state_token())
    if not r:
        ensure_state_branch()
        return [], None
    content = base64.b64decode(r.get("content", "")).decode("utf-8")
    return parse_state(content), r.get("sha")


def append_state(entry: dict) -> None:
    entry.setdefault("ts", iso(now()))
    for _ in range(4):
        entries, sha = load_state()
        cutoff = now() - dt.timedelta(days=STATE_RETENTION_DAYS)
        entries = [e for e in entries if parse_iso(e["ts"]) >= cutoff]
        entries.append(entry)
        content = "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n"
        body = {"message": f"state: {entry.get('kind')} {entry.get('role', '')}".strip(),
                "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                "branch": STATE_BRANCH}
        if sha:
            body["sha"] = sha
        if gh_api(f"repos/{REPO}/contents/{STATE_FILE}", "PUT", body, check=False,
                  token=_state_token()) is not None:
            return
        log("状態の書き込みが競合したので再試行します")
    log("警告：使用量を記録できませんでした")


# ---------------------------------------------------------------- 予算とガード（エージェントDの判定部分）
def usage_entries(entries: list[dict]) -> list[dict]:
    return [e for e in entries if e.get("kind") == "usage"]


def sum_cost(entries: list[dict], hours: float, at: dt.datetime | None = None) -> float:
    at = at or now()
    since = at - dt.timedelta(hours=hours)
    return round(sum(float(e.get("cost", 0) or 0) for e in usage_entries(entries)
                     if parse_iso(e["ts"]) >= since), 4)


def budget_status(entries: list[dict], at: dt.datetime | None = None) -> dict:
    at = at or now()
    b = CONFIG["budget"]
    ratio = float(b.get("target_ratio", 0.9))
    pauses = [parse_iso(e["until"]) for e in entries
              if e.get("kind") == "pause" and e.get("until") and parse_iso(e["until"]) > at]
    return {
        "week": sum_cost(entries, 24 * 7, at),
        "week_budget": float(b["weekly_usd"]),
        "week_limit": round(float(b["weekly_usd"]) * ratio, 4),
        "h5": sum_cost(entries, 5, at),
        "h5_budget": float(b["window_5h_usd"]),
        "h5_limit": round(float(b["window_5h_usd"]) * ratio, 4),
        "paused_until": max(pauses) if pauses else None,
    }


def estimate_cost(role: str, entries: list[dict]) -> float:
    recent = [float(e.get("cost", 0) or 0) for e in usage_entries(entries)
              if e.get("role") == role and e.get("ok") and float(e.get("cost", 0) or 0) > 0][-10:]
    if recent:
        return round(sum(recent) / len(recent), 4)
    return float(CONFIG["roles"][role].get("default_cost_usd", 1.0))


def is_peak_hour(at: dt.datetime | None = None) -> bool:
    """米国太平洋時間の平日朝（夏時間・冬時間の両方をカバーするため UTC 12〜19時）。"""
    at = (at or now()).astimezone(dt.timezone.utc)
    return at.weekday() < 5 and 12 <= at.hour < 19


def evaluate_guard(entries: list[dict], reserve: float, manual_paused: bool,
                   at: dt.datetime | None = None) -> tuple[bool, list[str], dict]:
    """純粋関数：状態から『次の実行をしてよいか』を判定する。"""
    at = at or now()
    st = budget_status(entries, at)
    reasons = []
    if manual_paused:
        reasons.append("操作パネルに agent:paused ラベルが付いています（手動停止）")
    if st["paused_until"]:
        reasons.append(f"上限到達のため {st['paused_until'].astimezone(JST):%m/%d %H:%M} JST まで待機中")
    if st["week"] + reserve > st["week_limit"]:
        reasons.append(f"週の予算に達します（${st['week']:.2f} + 見込み${reserve:.2f} > ${st['week_limit']:.2f}）")
    if st["h5"] + reserve > st["h5_limit"]:
        reasons.append(f"5時間枠の予算に達します（${st['h5']:.2f} + 見込み${reserve:.2f} > ${st['h5_limit']:.2f}）")
    if CONFIG.get("skip_peak_hours") and is_peak_hour(at):
        reasons.append("米国のピーク時間帯なので見送ります（skip_peak_hours）")
    return (not reasons, reasons, st)


def guard(*roles: str) -> tuple[bool, list[str], dict]:
    entries, _ = load_state()
    reserve = sum(estimate_cost(r, entries) for r in roles)
    ok, reasons, st = evaluate_guard(entries, reserve, control_paused())
    if not ok:
        log("実行を見送ります：" + " / ".join(reasons))
    return ok, reasons, st


# ---------------------------------------------------------------- 操作パネル Issue
def find_control_issue() -> dict | None:
    items = gh_json("issue", "list", "--label", CONTROL_LABEL, "--state", "open",
                    "--json", "number,labels,title", "--limit", "5") or []
    return items[0] if items else None


def control_paused() -> bool:
    issue = find_control_issue()
    if not issue:
        return False
    return any(lb["name"] == "agent:paused" for lb in issue.get("labels", []))


def ensure_labels() -> None:
    for name, (color, desc) in LABELS.items():
        gh("label", "create", name, "--color", color, "--description", desc, "--force", check=False)


def ensure_basics() -> int:
    """ラベル・操作パネル・状態ブランチを用意し、操作パネルの番号を返す（冪等）。"""
    issue = find_control_issue()
    if issue:
        return issue["number"]
    log("初回セットアップ：ラベル・操作パネル・状態ブランチを作成します")
    ensure_labels()
    ensure_state_branch()
    url = gh("issue", "create", "--title", CONTROL_TITLE, "--label", CONTROL_LABEL,
             "--body", "初期化中です。エージェントD（agent-report）が次回の実行で内容を更新します。").stdout.strip()
    return int(url.rstrip("/").split("/")[-1])


# ---------------------------------------------------------------- 連鎖実行のための「作業した」印
def mark_work(what: str = "") -> None:
    """この実行で何か進んだことを記録する。ワークフローの最後に、次の実行をすぐ起動するかの判断に使う。"""
    path = os.environ.get("AGENT_WORK_FILE")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{what}\n")


# ---------------------------------------------------------------- PR数の上限と自動承認
BOT_LOGINS = {"github-actions[bot]", "github-actions", "app/github-actions"}


def open_agent_prs() -> list[dict]:
    prs = gh_json("pr", "list", "--state", "open", "--json", "number,headRefName,isDraft",
                  "--limit", "100") or []
    return [p for p in prs if p["headRefName"].startswith("agent/")]


def pr_limit_reached() -> bool:
    limit = int(CONFIG["pipeline"].get("max_open_prs", 0) or 0)
    if limit <= 0:
        return False
    n = len(open_agent_prs())
    if n >= limit:
        log(f"未マージのエージェントPRが {n} 件あるので、新しい実装は始めません（上限 {limit}）")
        return True
    return False


def auto_approve_eligible(label: str, size: str, severity: str = "") -> bool:
    aa = CONFIG.get("auto_approve") or {}
    if not aa.get("enabled"):
        return False
    if label not in aa.get("labels", []):
        return False
    if size not in aa.get("sizes", []):
        return False
    if severity and severity.lower() in [s.lower() for s in aa.get("skip_severities", [])]:
        return False
    return True


def auto_approvals_today(entries: list[dict], at: dt.datetime | None = None) -> int:
    at = at or now()
    since = at - dt.timedelta(hours=24)
    return sum(1 for e in entries if e.get("kind") == "auto_approve" and parse_iso(e["ts"]) >= since)


def auto_approve_left(entries: list[dict]) -> int:
    aa = CONFIG.get("auto_approve") or {}
    return max(0, int(aa.get("max_per_day", 0)) - auto_approvals_today(entries))


# ---------------------------------------------------------------- Claude 実行
LIMIT_PATTERN = re.compile(
    r"(usage limit|rate.?limit|limit reached|limit will reset|5-hour limit|weekly limit|"
    r"reached your|out of extra usage|too many requests|\b429\b)", re.I)


@dataclass
class ClaudeResult:
    text: str
    ok: bool
    cost: float
    tokens: int
    turns: int
    limit_hit: bool
    subtype: str


def load_agent_prompt(agent: str) -> str:
    text = (AGENTS_DIR / f"{agent}.md").read_text(encoding="utf-8")
    m = re.match(r"^---\n.*?\n---\n", text, re.S)
    return text[m.end():] if m else text


def parse_claude_output(stdout: str, stderr: str, returncode: int) -> ClaudeResult:
    """`claude -p --output-format json` の出力を解釈する（形式の揺れに強くしてある）。"""
    data = None
    try:
        data = json.loads(stdout)
    except (json.JSONDecodeError, ValueError):
        for line in reversed(stdout.strip().splitlines()):
            try:
                data = json.loads(line)
                break
            except (json.JSONDecodeError, ValueError):
                continue
    if isinstance(data, list):
        results = [d for d in data if isinstance(d, dict) and d.get("type") == "result"]
        data = results[-1] if results else None
    if not isinstance(data, dict):
        data = {}

    text = str(data.get("result") or "")
    usage = data.get("usage") or {}
    tokens = 0
    for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens"):
        try:
            tokens += int(usage.get(k) or 0)
        except (TypeError, ValueError):
            pass
    try:
        cost = float(data.get("total_cost_usd") or data.get("cost_usd") or 0)
    except (TypeError, ValueError):
        cost = 0.0
    subtype = str(data.get("subtype") or ("unknown" if not data else ""))
    is_error = bool(data.get("is_error")) if data else True
    if returncode != 0 and not text:
        is_error = True
    blob = f"{text}\n{stdout[-3000:]}\n{stderr[-3000:]}"
    limit_hit = is_error and bool(LIMIT_PATTERN.search(blob))
    if is_error and not text:
        text = (stderr or stdout)[-2000:]
    return ClaudeResult(text=text, ok=not is_error, cost=cost, tokens=tokens,
                        turns=int(data.get("num_turns") or 0), limit_hit=limit_hit, subtype=subtype)


def run_claude(role: str, prompt: str, tools: list[str], ref: str = "") -> ClaudeResult:
    rc = CONFIG["roles"][role]
    cmd = [
        "claude", "-p",
        "--output-format", "json",
        "--model", rc["model"],
        "--max-turns", str(rc["max_turns"]),
        "--append-system-prompt", load_agent_prompt(rc["agent"]),
        "--allowedTools", ",".join(tools),
        "--disallowedTools", "WebFetch,WebSearch",
        "--permission-mode", "acceptEdits",
    ]
    log(f"Claude実行：role={role} model={rc['model']} max_turns={rc['max_turns']}")
    try:
        r = subprocess.run(cmd, cwd=ROOT, input=prompt, capture_output=True, text=True,
                           timeout=int(rc.get("timeout_min", 30)) * 60)
        res = parse_claude_output(r.stdout, r.stderr, r.returncode)
    except subprocess.TimeoutExpired:
        res = ClaudeResult(text="タイムアウトしました", ok=False, cost=0.0, tokens=0, turns=0,
                           limit_hit=False, subtype="timeout")
    log(f"  → ok={res.ok} cost=${res.cost:.3f} tokens={res.tokens} turns={res.turns} limit={res.limit_hit}")

    append_state({"kind": "usage", "role": role, "cost": res.cost, "tokens": res.tokens,
                  "turns": res.turns, "ok": res.ok, "limit_hit": res.limit_hit,
                  "subtype": res.subtype, "ref": ref, "run": run_url()})
    if res.limit_hit:
        minutes = int(CONFIG["budget"].get("pause_minutes_on_limit", 60))
        append_state({"kind": "pause", "until": iso(now() + dt.timedelta(minutes=minutes)),
                      "reason": "Claudeの使用上限に到達", "run": run_url()})
    return res


def bash_tools() -> list[str]:
    return [f"Bash({p}:*)" for p in CONFIG["pipeline"]["allowed_bash_prefixes"]]


# ---------------------------------------------------------------- テスト実行
@dataclass
class TestResult:
    passed: bool | None  # None = テスト未設定
    tail: str


def run_tests() -> TestResult:
    cmd = CONFIG["pipeline"].get("test_command", "").strip()
    if not cmd:
        return TestResult(passed=None, tail="（test_command が未設定のためテストは実行していません）")
    log(f"テスト実行：{cmd}")
    try:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True,
                           timeout=int(CONFIG["pipeline"].get("test_timeout_min", 15)) * 60)
        out = (r.stdout + "\n" + r.stderr).strip()
        if r.returncode == 5 and "pytest" in cmd:  # pytest：テストが1件もない
            return TestResult(passed=None, tail="（テストがまだ1件もありません）\n" + out[-1000:])
        return TestResult(passed=r.returncode == 0, tail=out[-3000:] or "（出力なし）")
    except subprocess.TimeoutExpired:
        return TestResult(passed=False, tail="テストがタイムアウトしました")


# ---------------------------------------------------------------- テキスト処理
def extract_json_array(text: str) -> list[dict]:
    candidates = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.S)
    if not candidates:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            candidates = [text[start:end + 1]]
    for c in reversed(candidates):
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    return []


def parse_verdict(text: str) -> str:
    found = re.findall(r"VERDICT:\s*\**\s*(APPROVE|REQUEST_CHANGES)", text, re.I)
    return found[-1].upper() if found else "REQUEST_CHANGES"


def normalize_title(t: str) -> str:
    t = re.sub(r"^\[[^\]]*\]\s*", "", t or "")
    return re.sub(r"[\s　、。・,.!！?？\-_:：「」『』()（）]", "", t).lower()
