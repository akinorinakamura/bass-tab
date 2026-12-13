#!/usr/bin/env bash
# プロジェクトの依存関係をインストールする（エージェントがテストを実行できるようにするため）。
# プロジェクトの構成に合わせて編集してください。見つかったものだけを自動でインストールします。
set -euo pipefail

python -m pip install --upgrade pip >/dev/null

for req in requirements.txt requirements-dev.txt backend/requirements.txt backend/requirements-dev.txt; do
  if [ -f "$req" ]; then
    echo "pip install -r $req"
    pip install -r "$req"
  fi
done

for dir in . frontend web; do
  if [ -f "$dir/package-lock.json" ]; then
    echo "npm ci ($dir)"
    (cd "$dir" && npm ci)
  fi
done

# 例：音源分離などの重いモデルはCIではインストールしない（テストはモックで行う）
# pip install demucs basic-pitch   ← CIでは入れない
