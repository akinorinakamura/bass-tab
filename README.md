# bass-tab

曲の音源（WAV）からベースパートを抜き出し、ベースのTAB譜を自動で作るツールです。
無料のOSSだけで、ローカル環境で完結します（Demucs / Basic Pitch / librosa / pretty_midi）。

- 開発方針・ルール：[CLAUDE.md](CLAUDE.md)
- Claude エージェントによる自動開発の仕組みとセットアップ：[AGENTS_README.md](AGENTS_README.md)

## 使い方

```bash
bass-tab input.wav -o out.txt
```

WAV を渡すと、ベースを分離して音程を検出し、テキストのTAB譜を作ります。
`-o` を省略すると標準出力に出ます。進捗は標準エラー出力に出ます。

### 注意

- **自分で用意した音源だけを使ってください。** このツールは、自分の練習のために音源を処理する道具です
- **音源は外部に送信しません。** 処理はすべてあなたのPCの中で行われます（クラウドのAPIは使いません）
- 生成したTAB譜を他人に配布・公開することは想定していません

### オプション

| オプション | 説明 |
|---|---|
| `input` | 入力のWAVファイル |
| `-o`, `--output` | 出力ファイルのパス（省略時は標準出力） |
| `--force` | 既存の出力ファイルを上書きする |
| `--bpm` | BPMを手動で指定する。省略時は自動検出。倍・半分に検出されたときはこれで直す |
| `--time-signature` | 拍子（例: `3/4`, `6/8`。既定: `4/4`。自動検出はしない） |
| `--strings` | 弦数のプリセット（5弦は B0 E1 A1 D2 G2） |
| `--tuning` | 開放弦を低い弦から音名のカンマ区切りで指定（例: `B0,E1,A1,D2,G2`）。`--strings` とは同時に指定できない |
| `--grid` | 量子化の細かさ（全音符の分割数 8 / 12 / 16。12 は3連系。既定 16） |
| `--fold-octave` | 弾ける音域の外の音を1オクターブずつ動かして収める |
| `--min-confidence` | 音の確からしさ（0〜1）がこれ未満のノートを除く。既定 0（除かない）。pYIN 方式のときだけ有効 |
| `--start` | 処理を始める位置（秒）。TABの時刻はこの位置を 0 として数える |
| `--end` | 処理を終える位置（秒） |
| `--engine` | 音程検出の方式（`--help` で選択肢を確認できる） |
| `--debug-dir` | 途中経過（bass.wav・ノートCSV・MIDI・summary.txt）を保存するディレクトリ |
| `--no-separate` | 音源分離を行わず、入力WAVをベース単体のものとして扱う（ベース単体のWAV用）。`--debug-dir` が保存した `bass.wav` を入力にすれば、分離をやり直さずにBPMや `--engine` を変えて試せる（例: `bass-tab dbg/bass.wav --no-separate --bpm 120`） |
| `--from-notes` | `--debug-dir` が保存したノートCSV（`notes_clean.csv` 等）から、分離・検出を飛ばしてTABだけ作る。WAVとは同時に指定できず、`--bpm` が必須 |
| `-q`, `--quiet` | 進捗表示を出さない |
| `--max-size-mb` | 入力ファイルのサイズ上限（MB） |
| `--version` | バージョンを表示する |

詳しくは `bass-tab --help` を見てください。

### 出力例

高い弦（G）から順に並び、数字がフレット、`|` が小節の区切りです（イメージ。実際の出力は曲によって変わります）。

```
   1
G |--------------------------------|
D |--------------------------------|
A |--------------------------------|
E |0-------3-------................|
```

### 終了コード

| コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 予期しないエラー |
| 2 | 入力が不正（ファイルの形式・サイズ・パス、オプションの値、出力先が既にある など） |
| 3 | ベースの分離に失敗 |
| 4 | 音程検出に失敗 |
| 5 | 出力に失敗（TAB譜の作成、ファイルの書き込み など） |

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
