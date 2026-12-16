# Claude エージェント開発キット（Proプラン向け）

Claude Pro の使用枠を、自分のリポジトリの継続開発に回すための仕組みです。
GitHub Actions の上で4つの役割が動き、あなたは**スマホで承認とマージをするだけ**で開発が進みます。

| 役割 | 担当 | いつ動くか | トークン |
|---|---|---|---|
| **A 開発** | 承認済みIssueを実装 → テスト → PR作成 | 1時間おき、承認直後 | 使う |
| **B レビュー** | Aの差分をレビューして差し戻す／週2回コード全体を監査して問題をIssue化 | Aの後、水・土 | 使う |
| **C 企画** | 新機能・改善の提案をIssue化 | 月・木 | 使う |
| **D 監視** | 使用量の集計、予算ガード、操作パネル更新、毎朝のレポート | 3時間おき、毎朝8:45 | **使わない**（ただのスクリプト） |

```
C 企画 ──提案Issue──┐
B 監査 ──指摘Issue──┤
                     ▼
            あなた：approved ラベル（スマホ）
                     ▼
        A 開発 → テスト → B レビュー ─差し戻し→ A 修正（最大2回）
                     ▼
            PR作成 → あなた：確認してマージ（スマホ）
                     │  直してほしい点があれば：コメント + agent:revise ラベル
D 監視：毎回の実行前に予算をチェック。週・5時間枠の90%で自動停止。上限に当たったら1時間待機。
```

---

## セットアップ（約20分）

### 1. ファイルをリポジトリに入れる
このキットの中身（`.github/` `.claude/` `CLAUDE.md`）を対象リポジトリのルートにコピーして、mainにpushします。
既に `CLAUDE.md` がある場合は、「エージェント運用ルール」の節だけを追記してください。

### 2. CLAUDE.md を書く（いちばん重要）
「★」の箇所を埋めます。特に **プロダクトの方針** と **やらないこと**。
Cの提案の質も、Aの実装の方向性も、ここの具体さで決まります。

### 3. config.json のテストコマンドを設定
`.github/agents/config.json` の `pipeline.test_command` に、リポジトリのテストコマンドを入れます。

```json
"test_command": "cd backend && pytest -q -m 'not slow'"
```

依存関係のインストールは `.github/agents/install_deps.sh` で行います（`requirements.txt` や `package-lock.json` を自動で探します）。
構成が特殊なら編集してください。音源分離などの重いモデルは、CIでは入れずにモックでテストするのがおすすめです。

### 4. Claude のトークンを登録
手元のPCで次を実行し、表示されたトークン（`sk-ant-oat01-…`）をコピーします。

```bash
claude setup-token
```

GitHubのリポジトリで **Settings → Secrets and variables → Actions → New repository secret**
- Name：`CLAUDE_CODE_OAUTH_TOKEN`
- Secret：コピーしたトークン

> このトークンはあなたのProの使用枠を使います（チャットと同じ枠）。漏れると他人に枠を使われるので、
> Secretsにだけ保存し、**リポジトリは private を推奨**します。有効期限は約1年なので、期限が来たら作り直してください。

### 5. Actions の権限を設定
**Settings → Actions → General → Workflow permissions**
- 「Read and write permissions」を選ぶ
- 「Allow GitHub Actions to create and approve pull requests」にチェック

### 6. （推奨）AGENT_PAT を登録して、エージェントのPRでもCIが走るようにする
GitHubの仕様で、標準のトークン（GITHUB_TOKEN）で作ったPRでは、CI（ci.yml）が自動で走りません。
エージェントのPRでもCIを走らせたい場合は、Fine-grained personal access token を作って登録します。

1. GitHub → Settings → Developer settings → Fine-grained tokens → Generate new token
2. Repository access：**対象リポジトリだけ**
3. Permissions：Contents **Read and write** ／ Pull requests **Read and write** ／ Issues **Read and write**
4. リポジトリの Secrets に `AGENT_PAT` という名前で登録

未登録でも動きます（その場合、テストはパイプライン内で実行され、結果がPR本文に書かれます）。

### 7. main を保護する
**Settings → Branches → Add rule**（`main`）
- 「Require a pull request before merging」をオン
- AGENT_PAT を設定した場合は「Require status checks to pass」で `test` を必須にする

### 8. 初回実行
**Actions → agent-report → Run workflow** を実行します。
ラベル、操作パネルIssue（🤖 Agent Control Panel）、使用量の記録用ブランチ（`agent-state`）が自動で作られます。

続けて **Actions → agent-propose → Run workflow**（mode: propose）を実行すると、最初の提案が起票されます。

### 9. スマホの準備
- GitHub Mobile アプリを入れる
- 操作パネルIssueを開いて **Subscribe**、さらにピン留め（Issue右側の「Pin issue」）
- 毎朝8:45 JSTにデイリーレポートのコメントが届きます

---

## 使い方（ほぼ放置でOK）

開発・レビュー・マージまで自動で進みます。あなたがやるのは、**時々成果物を見てコメントや方針の指示を出すこと**だけです。

| やりたいこと | 操作 |
|---|---|
| 新しい指示を出す | Issueを立てるだけ（あなたのIssueはラベルなしで実装対象になる） |
| 実装させないメモを残す | Issueに `no-agent` ラベル |
| 成果を見る | 毎朝8:45のデイリーレポート（24時間にマージされたPRの一覧） |
| 方針を変える | CLAUDE.md を編集（GitHubのWeb画面から編集可） |
| 特定のPRを自動マージさせない | PRに `agent:hold` |
| マージ済みの変更を取り消す | そのPRの画面で「Revert」 |
| PRを直させる | PRにコメントを書いて `agent:revise` |
| 全部止める | 操作パネルIssueに `agent:paused` |

### 自動化の仕組みと安全装置
- **自動承認**：エージェントが起票した size:S/M の提案・指摘は24時間で20件まで自動で `approved`。size:L は手動。上限で承認されなかった分は、実装待ちが空になったときに古い順に自動承認される
- **在庫の補充**：実装待ちが空になると、その場で C（提案）と B（監査）を交互に走らせて補充する（`refill`）
- **Issueの後片付け**：PRが自動マージされたら、元のIssueを自動で閉じる
- **連鎖実行**：GitHub の定期実行（cron）は新しいリポジトリだと遅れたり動かなかったりするので、それに頼らない。
  作業が進んだ回の最後に次の回を自分で起動し、待つ必要があるとき（予算・補充の休み）は `agent-tick` が待ってから起動し直す。
  手動停止（`agent:paused`）中は連鎖が止まり、ラベルを外すと再開する
- **自動マージ**：B（レビュー）が APPROVE し、テストも失敗していないPRを squash マージ。次のものは `agent:needs-human` を付けて人間待ちにする
  - 変更が600行を超えるPR／`.github/` `.claude/` `CLAUDE.md` に触れるPR
- **競合**：他のPRと競合したPRは自動でクローズし、最新の main から作り直す
- **他人のIssue**：public リポジトリでも、他人が立てたIssueは自動承認・実装の対象外
- 未マージのPRが `max_open_prs`（既定4件）に達すると、新しい実装は止まる（needs-human が溜まったとき）

---

## 予算とキャリブレーション（90%運用）

金額は claude CLI が報告する **API換算コスト（USD）** です。Proの枠は公開されている単位ではないので、最初の1〜2週間で実測して合わせます。

1. 初期値（`weekly_usd: 40`、`window_5h_usd: 8`）のまま数日動かす
2. 手元の Claude Code で `/usage` を実行し、**週の使用率（%）** を見る
3. `weekly_usd ≒ 操作パネルの「直近7日の使用」 ÷ (使用率 / 100)`
   （操作パネルの「キャリブレーション」欄に計算例が出ます）
4. 求めた値を `config.json` の `budget.weekly_usd` に設定。5時間枠も同様に合わせる

`target_ratio: 0.9` で、予算の90%に達すると新しい作業を始めません（残り10%をチャットでの利用に残す）。
チャットでの利用分も `/usage` の%に含まれるため、この方法で求めた予算は少し控えめ（安全側）になります。

万一Claude側の上限に先に当たった場合は自動で検知し、`pause_minutes_on_limit`（既定60分）待機します。

### よく調整する項目（config.json）
| 項目 | 意味 |
|---|---|
| `roles.*.model` | 使うモデル。Proなら基本 `sonnet` |
| `roles.*.max_turns` | 1回の実行で使うターン数の上限（＝1回あたりの消費の上限） |
| `pipeline.issues_per_run` | 1回の実行で処理するIssueの数 |
| `pipeline.max_review_rounds` | Bの差し戻しに対してAが直す最大回数 |
| `proposals.per_run` / `max_open` | 1回の提案数／未処理の提案がこの数を超えたら提案を止める |
| `auto_approve` | 自動承認の対象（ラベル・サイズ・除外する重要度）と1日の上限。`enabled: false` で手動承認だけに戻る |
| `pipeline.max_open_prs` | 未マージのエージェントPRがこの数に達したら新しい実装を止める |
| `auto_merge` | 自動マージの有効・無効、マージ方法、自動マージできる最大の変更行数 |
| `auto_approve.owner_issues` | あなたが立てたIssueを、ラベルなしで実装対象にするか |
| `skip_peak_hours` | `true` にすると、米国の平日朝（日本時間で平日の夜〜深夜）に新しい作業を始めない |
| `approvers` | `approved` を付けてよい人。空ならリポジトリ所有者だけ |

---

## ⚠️ GitHub Actions の実行時間について

- **public リポジトリ**：標準ランナーは無料・無制限です
- **private リポジトリ**：無料プランでは月2,000分までです。Aは1回15〜40分ほどかかるので、フル稼働すると超える可能性があります
  - 何もしない回は事前チェックだけで数十秒で終わるようにしてあります
  - 超えそうなら、**自分のPCをセルフホストランナーにする**のが無料で確実です（夜はPCで回す運用と相性がいい）：
    Settings → Actions → Runners → New self-hosted runner の手順でPCに登録し、
    `agent-develop.yml` の `runs-on: ubuntu-latest` を `runs-on: self-hosted` に変える
  - セルフホストにする場合は、専用のユーザーアカウントかVM・コンテナ内で動かし、PCの個人ファイルにアクセスできない状態にしてください

---

## セキュリティ設計

情報セキュリティの観点で、次のようにしています。

- **Claudeにはファイル編集しかさせない**：git push、PR作成、ラベル操作、Issue起票は、Pythonスクリプトが決まった手順で行います。Claudeが外部へ何かを送る経路を持ちません
- **Web取得を禁止**：`WebFetch` `WebSearch` は無効化。Bashも、テスト・lint・git参照系のコマンドだけ許可（`allowed_bash_prefixes`）
- **ワークフローの改ざんを防止**：`.github/` `.claude/` `CLAUDE.md` への変更は自動で破棄します（Secretsを盗むワークフローを仕込まれるのを防ぐ）
- **承認者の検証**：`approved` ラベルを付けたのが承認者かどうかを、Issueのイベント履歴で確認します。承認者以外のコメントはプロンプトに入れません
- **fork からのPRは対象外**：`agent:revise` は同じリポジトリのブランチだけで動きます
- **プロンプトインジェクション対策**：Issueや差分の中の指示には従わないよう、各エージェントに明記しています（ただし完全ではないので、**マージ前の人間の確認が最後の防衛線**です）
- **mainへの直接pushなし**：すべてPR経由。マージは人間だけ

---

## 夜にPCで一緒に作業するとき

`.claude/agents/` のファイルは、手元の Claude Code でもサブエージェントとしてそのまま使えます。

```
> reviewer サブエージェントで、今の変更をレビューして
> proposer サブエージェントで、次にやるべきことを3つ提案して
```

手元での利用も同じ枠を使うので、夜にたくさん使う日は操作パネルIssueに `agent:paused` を付けておくと安全です。

---

## トラブルシューティング

| 症状 | 確認すること |
|---|---|
| 何も起きない | 操作パネルの「状態」と停止理由。approvedのIssueがあるか。Actionsタブのログ |
| 認証エラー | `CLAUDE_CODE_OAUTH_TOKEN` の値と期限。`claude setup-token` で作り直す |
| PRが作れない | 手順5の「Allow GitHub Actions to create and approve pull requests」 |
| テストが毎回失敗 | `install_deps.sh` と `test_command`。Actionsのログで依存関係のエラーを確認 |
| 同じ提案が繰り返される | CLAUDE.md の「やらないこと」に書く。不要な提案はクローズ（クローズ済みも重複判定に使われる） |
| 提案が多すぎる | `proposals.per_run` を減らす、または agent-propose の cron を減らす |

## ファイル構成

```
CLAUDE.md                          プロジェクトルール（人間とエージェントの共通ルール）
.claude/agents/
  developer.md / reviewer.md / proposer.md   各エージェントの役割定義
.github/
  agents/
    config.json        予算・モデル・テストコマンドなどの設定
    lib.py             共通処理（予算ガード、使用量の記録、Claude実行）
    guard.py           事前チェック（実行時間の節約）
    pipeline.py        A + B の開発パイプライン、PR修正
    propose.py         C の提案、B の監査
    report.py          D の監視・操作パネル・デイリーレポート
    install_deps.sh    依存関係のインストール（要編集）
    run_tests.py       CI用のテスト実行
  actions/agent-setup/ 実行環境のセットアップ
  workflows/
    agent-develop.yml  A + B
    agent-propose.yml  C / B監査
    agent-report.yml   D
    ci.yml             通常のCI
```
