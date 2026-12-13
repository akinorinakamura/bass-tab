# bass-tab

曲の音源（WAV）からベースパートを抜き出し、ベースのTAB譜を自動で作るツールです。
無料のOSSだけで、ローカル環境で完結します（Demucs / Basic Pitch / music21 / PyGuitarPro）。

- 開発方針・ルール：[CLAUDE.md](CLAUDE.md)
- Claude エージェントによる自動開発の仕組みとセットアップ：[AGENTS_README.md](AGENTS_README.md)

## 開発

```bash
pip install -r requirements-dev.txt
python -m pytest -q -m "not slow"
```

## モデルを使う場合の導入手順

実際に Demucs / Basic Pitch を動かす場合は、`ml` の追加依存を入れます。

- Python 3.11 を推奨します（3.13 以降は tensorflow が入らないことがあります）
- `ml` には `numpy<2` が含まれます（basic-pitch 0.4 が使う tensorflow 2.14 が numpy 2 に未対応のため）
- GPU がない環境では、先に CPU 版の torch / torchaudio を入れます

```bash
# GPU がない場合のみ（先に実行）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[ml]"

# 動作確認
python -c "import basic_pitch.inference, demucs, librosa; print('OK')"
```
