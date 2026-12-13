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
