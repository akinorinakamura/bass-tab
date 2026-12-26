"""入力音源（WAV / FLAC / OGG / MP3）・出力先パスの検証。"""
from __future__ import annotations

import contextlib
import importlib
import mmap
import os
import shutil
import stat
import struct
import sys
import tempfile
import wave
from array import array
from collections.abc import Iterator
from pathlib import Path

# サイズ上限の既定値（バイト）。200MB
DEFAULT_MAX_SIZE_BYTES = 200 * 1024 * 1024
# 再生時間の上限の既定値（秒）。30分。圧縮形式はサイズが小さくても長時間になり得る
DEFAULT_MAX_DURATION_SEC = 30 * 60


# 受け付ける fmt チャンクの形式コード: PCM / IEEE float / WAVE_FORMAT_EXTENSIBLE
_ACCEPTED_FORMAT_CODES = {1, 3, 0xFFFE}
# fmt チャンクを探すときに辿るチャンク数の上限（悪意あるファイルで長く走査しないため）
_MAX_HEADER_CHUNKS = 1000


# 入力に使える拡張子（ここ1か所で管理する）。WAV以外は先頭のマジックバイトも検証する
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")
SUPPORTED_FORMATS_TEXT = " / ".join(AUDIO_EXTENSIONS)
_MAGIC_BYTES = {".flac": b"fLaC", ".ogg": b"OggS"}


class InputValidationError(ValueError):
    """入力の検証に失敗したときの例外。メッセージはユーザーに見せる日本語。"""


class TooLongError(InputValidationError):
    """再生時間が上限を超えたときの例外。"""


class MissingSoundFileError(InputValidationError):
    """区間の切り出しに必要な soundfile が使えないときの例外。"""


def _has_valid_wav_header(f) -> bool:
    """RIFF/WAVE のマジックと、fmt チャンクの形式コードを確認する。"""
    head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return False
    try:
        file_size = os.fstat(f.fileno()).st_size
    except (AttributeError, OSError, ValueError):
        pos = f.tell()
        file_size = f.seek(0, os.SEEK_END)
        f.seek(pos)
    pos = 12
    for _ in range(_MAX_HEADER_CHUNKS):
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return False
        chunk_id = hdr[:4]
        (chunk_size,) = struct.unpack("<I", hdr[4:])
        body = pos + 8
        if body + chunk_size > file_size:
            return False
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                return False
            (code,) = struct.unpack("<H", f.read(2))
            return code in _ACCEPTED_FORMAT_CODES
        pos = body + chunk_size + (chunk_size & 1)
    return False


def _has_valid_mp3_header(f) -> bool:
    """ID3v2 タグ、または MPEG Layer III のフレーム同期で始まるかを確認する。"""
    head = f.read(10)
    if head[:3] == b"ID3":
        # バージョンは 2.2〜2.4。タグの長さ（4バイト）は、各バイトの最上位ビットが 0
        return len(head) == 10 and head[3] in (2, 3, 4) and all(b < 0x80 for b in head[6:10])
    if len(head) < 4 or head[0] != 0xFF or head[1] & 0xE0 != 0xE0:
        return False
    version = (head[1] >> 3) & 3  # 1 は予約
    layer = (head[1] >> 1) & 3  # 1 が Layer III
    bitrate_index = head[2] >> 4  # 15 は不正
    rate_index = (head[2] >> 2) & 3  # 3 は予約
    return version != 1 and layer == 1 and bitrate_index != 15 and rate_index != 3


def _has_valid_header(f, suffix: str) -> bool:
    """拡張子に応じて、中身のヘッダー（WAV: RIFF/WAVE+fmt、FLAC: fLaC、OGG: OggS、MP3: ID3 かフレーム同期）を確認する。"""
    if suffix == ".wav":
        return _has_valid_wav_header(f)
    if suffix == ".mp3":
        return _has_valid_mp3_header(f)
    return f.read(4) == _MAGIC_BYTES[suffix]


def _reject_parent_refs(path: Path, label: str) -> None:
    if ".." in path.parts:
        raise InputValidationError(f"{label}に '..' を含めることはできません: {path}")


def validate_audio_path(path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES) -> Path:
    """入力WAVを検証し、解決済み（シンボリックリンクを辿った後）のパスを返す。

    シンボリックリンクは解決後のパスに対して、拡張子・種類・サイズ・ヘッダーを検証する。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "入力パス")
    if raw.suffix.lower() not in AUDIO_EXTENSIONS:
        raise InputValidationError(f"入力ファイルの拡張子は {SUPPORTED_FORMATS_TEXT} のいずれかにしてください: {raw}")
    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        raise InputValidationError(f"入力ファイルが見つかりません: {raw}") from None
    except (OSError, RuntimeError) as e:
        raise InputValidationError(f"入力パスを解決できません: {raw} ({e})") from None
    suffix = resolved.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise InputValidationError(
            f"リンク先の拡張子が {SUPPORTED_FORMATS_TEXT} のいずれでもありません: {resolved}"
        )
    if not resolved.is_file():
        raise InputValidationError(f"通常のファイルではありません（ディレクトリ等）: {raw}")
    try:
        size = resolved.stat().st_size
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {raw} ({e})") from None
    if size > max_size_bytes:
        raise InputValidationError(
            f"ファイルサイズが上限を超えています: {size} バイト（上限 {max_size_bytes} バイト）"
        )
    try:
        with open(resolved, "rb") as f:
            ok = _has_valid_header(f, suffix)
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {raw} ({e})") from None
    if not ok:
        label = suffix[1:].upper()
        raise InputValidationError(f"{label}ファイルとして読めません（中身が{label}ではありません）: {raw}")
    return resolved


NOTES_SUFFIXES = (".csv", ".json")


def validate_notes_path(path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES) -> Path:
    """--from-notes のノートCSVを検証し、解決済みのパスを返す（WAV入力と同じ方針）。"""
    raw = Path(path)
    _reject_parent_refs(raw, "ノートCSVのパス")
    if raw.suffix.lower() not in NOTES_SUFFIXES:
        raise InputValidationError(f"ノートファイルの拡張子は .csv か .json にしてください: {raw}")
    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        raise InputValidationError(f"ノートCSVが見つかりません: {raw}") from None
    except (OSError, RuntimeError) as e:
        raise InputValidationError(f"ノートCSVのパスを解決できません: {raw} ({e})") from None
    if resolved.suffix.lower() not in NOTES_SUFFIXES:
        raise InputValidationError(f"リンク先の拡張子が .csv / .json ではありません: {resolved}")
    if not resolved.is_file():
        raise InputValidationError(f"通常のファイルではありません（ディレクトリ等）: {raw}")
    try:
        size = resolved.stat().st_size
    except OSError as e:
        raise InputValidationError(f"ノートCSVを読めません: {raw} ({e})") from None
    if size > max_size_bytes:
        raise InputValidationError(
            f"ファイルサイズが上限を超えています: {size} バイト（上限 {max_size_bytes} バイト）"
        )
    return resolved


_UNSUPPORTED_SEGMENT_MSG = (
    "区間の切り出しに対応していないWAV形式です（対応: 16/24/32bit PCM、32/64bit float）: {detail}"
)


def _read_float_wav_info(path: str | os.PathLike[str]) -> tuple[int, int, int, int, int] | None:
    """IEEE float のWAV（形式コード3、または EXTENSIBLE の float）なら
    (チャンネル数, サンプルレート, ビット数, dataの開始位置, dataのバイト数) を返す。それ以外は None。"""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            fmt = None
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                chunk_id = hdr[:4]
                (size,) = struct.unpack("<I", hdr[4:])
                if chunk_id == b"fmt ":
                    fmt = f.read(min(size, 64))
                    f.seek(size - len(fmt) + (size & 1), os.SEEK_CUR)
                elif chunk_id == b"data":
                    if fmt is None or len(fmt) < 16:
                        return None
                    code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
                    if code == 0xFFFE and len(fmt) >= 26:
                        (code,) = struct.unpack("<H", fmt[24:26])
                    if code != 3 or bits not in (32, 64) or channels < 1 or rate <= 0:
                        return None
                    start = f.tell()
                    size = min(size, os.fstat(f.fileno()).st_size - start)
                    return channels, rate, bits, start, size
                else:
                    f.seek(size + (size & 1), os.SEEK_CUR)
    except (OSError, struct.error):
        return None


def _trim_float_wav(
    info: tuple[int, int, int, int, int], src_path: str | os.PathLike[str], out_path: Path, start_s: float, end_s: float
) -> None:
    """float WAV の指定区間を 16bit PCM の WAV として書き出す。"""
    channels, rate, bits, offset, size = info
    frame = channels * (bits // 8)
    total = size // frame
    first = min(int(round(start_s * rate)), total)
    last = min(int(round(end_s * rate)), total)
    typecode = "f" if bits == 32 else "d"
    with open(src_path, "rb") as src, wave.open(str(out_path), "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        src.seek(offset + first * frame)
        remaining = last - first
        while remaining > 0:
            raw = src.read(min(remaining, 65536) * frame)
            raw = raw[: len(raw) // frame * frame]
            if not raw:
                break
            samples = array(typecode)
            samples.frombytes(raw)
            if sys.byteorder == "big":
                samples.byteswap()
            out = array("h", (int(max(-1.0, min(1.0, v)) * 32767) if v == v else 0 for v in samples))
            if sys.byteorder == "big":
                out.byteswap()
            dst.writeframes(out.tobytes())
            remaining -= len(raw) // frame


def _pcm_frame_count(w: wave.Wave_read, path: str | os.PathLike[str]) -> int:
    """PCM WAV のフレーム数。パイプ出力は data 長が未確定（0xFFFFFFFF）のことがあるので、実ファイルサイズで頭打ちにする。"""
    return min(w.getnframes(), os.path.getsize(path) // (w.getnchannels() * w.getsampwidth()))


_UNFINISHED_WAV_MSG = "WAVのヘッダに音声の長さが書かれていません（書き込みが完了していない可能性があります）: {path}"


def _reject_unfinished_wav(path: str | os.PathLike[str]) -> None:
    """data 長が 0 なのに後ろにデータがある WAV を拒否する（長さ 0 秒として上限検査を通さないため）。"""
    try:
        with open(path, "rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            pos = 12
            for _ in range(_MAX_HEADER_CHUNKS):
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    return
                (size,) = struct.unpack("<I", hdr[4:])
                if hdr[:4] == b"data":
                    if size == 0 and file_size > pos + 8:
                        raise InputValidationError(_UNFINISHED_WAV_MSG.format(path=path))
                    return
                pos += 8 + size + (size & 1)
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {path} ({e})") from None


def wav_duration_seconds(path: str | os.PathLike[str]) -> float:
    """WAV の長さ（秒）。PCM は標準ライブラリ wave、float は自前で読む。読めない形式は InputValidationError。"""
    _reject_unfinished_wav(path)
    info = _read_float_wav_info(path)
    if info is not None:
        channels, rate, bits, _, size = info
        return size // (channels * (bits // 8)) / rate
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            if rate <= 0:
                raise InputValidationError(f"WAVのサンプルレートが不正です: {path}")
            return _pcm_frame_count(w, path) / rate
    except (wave.Error, EOFError) as e:
        raise InputValidationError(_UNSUPPORTED_SEGMENT_MSG.format(detail=e)) from None
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {path} ({e})") from None


_UNKNOWN_DURATION_MSG = "音源の長さを調べられません（壊れているか、対応していない形式です）: {path}"


_TOO_LONG_HINT = "--start / --end（WAV / FLAC / OGG のみ）で区間を指定するか、--max-duration-min で上限を変えてください"


_UNREADABLE_MP3_MSG = (
    "MP3を読み込めません: {path}（{detail}）。ファイルが壊れているか、この環境がMP3に対応していません。"
    "対処: libsndfile 1.1 以上を使う soundfile を入れる（pip install -U soundfile）か、"
    "WAVに変換してから指定してください（例: ffmpeg -i input.mp3 output.wav）"
)


# MPEG Layer III のビットレート（kbps）。添字はヘッダーの値（0 は自由形式）
_MP3_BITRATES_V1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_MP3_BITRATES_V2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
# サンプルレート（Hz）。キーはヘッダーの版（3: MPEG1、2: MPEG2、0: MPEG2.5）
_MP3_SAMPLE_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


def _mp3_frame_seconds(path: str | os.PathLike[str], limit: float) -> float:
    """MP3 のフレームヘッダーを辿って長さ（秒）を数える。limit を超えた時点で打ち切る。

    libsndfile は Xing ヘッダーが示す長さまでしか読まないので、長さを偽ったファイルはこちらで見つける。
    """
    seconds = 0.0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0
        if data[:3] == b"ID3" and len(data) >= 10:  # タグの中身（画像など）は数えない
            pos = 10 + (data[6] << 21 | data[7] << 14 | data[8] << 7 | data[9])
        while 0 <= pos <= len(data) - 4 and seconds <= limit:
            b0, b1, b2 = data[pos : pos + 3]
            version, layer = (b1 >> 3) & 3, (b1 >> 1) & 3
            bitrate_index, rate_index = b2 >> 4, (b2 >> 2) & 3
            if (
                b0 != 0xFF
                or b1 & 0xE0 != 0xE0
                or version == 1
                or layer != 1
                or bitrate_index in (0, 15)
                or rate_index == 3
            ):
                pos = data.find(b"\xff", pos + 1)  # 次の同期位置を探す
                continue
            rate = _MP3_SAMPLE_RATES[version][rate_index]
            bitrate = (_MP3_BITRATES_V1 if version == 3 else _MP3_BITRATES_V2)[bitrate_index] * 1000
            samples = 1152 if version == 3 else 576
            seconds += samples / rate
            pos += samples // 8 * bitrate // rate + ((b2 >> 1) & 1)
    return seconds


def _open_sequential(soundfile, path: str):
    """シークせず先頭から順に読む SoundFile を開く。"""

    class SequentialSoundFile(soundfile.SoundFile):
        def seekable(self) -> bool:  # 長さ不明のファイルは、読むたびのシークが失敗し得る
            return False

    return SequentialSoundFile(path)


def _count_frames(soundfile,path: str, limit: float) -> int:
    """先頭から順に読んでフレーム数を数える。limit を超えた時点で打ち切る。"""
    total = 0
    with _open_sequential(soundfile, path) as f:
        buffer = bytearray(65536 * f.channels * 2)  # int16
        while total <= limit:
            read = f.buffer_read_into(buffer, dtype="int16")
            if read <= 0:
                break
            total += read
    return total


def audio_duration_seconds(path: str | os.PathLike[str], max_seconds: float | None = None) -> float | None:
    """音源の長さ（秒）を調べる（音声全体をメモリに読み込まない）。

    WAV は wav_duration_seconds、FLAC/OGG などは soundfile を使う。ヘッダに長さがなければ
    順に読んで数え、max_seconds を超えた時点で打ち切って InputValidationError にする。
    MP3 はヘッダの長さが推定値や不正な値のことがあるので、常に順に読んで数える。
    soundfile が使えない環境では None（MP3 は InputValidationError）。読めなければ InputValidationError。
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".wav":
        _reject_unfinished_wav(path)
        with contextlib.suppress(InputValidationError):
            return wav_duration_seconds(path)
    try:
        soundfile = importlib.import_module("soundfile")
    except (ImportError, OSError) as e:  # OSError: libsndfile が無い
        if suffix == ".mp3":  # 長さの上限を検査できないまま、処理を進めない
            raise InputValidationError(_UNREADABLE_MP3_MSG.format(path=path, detail=e)) from None
        return None
    limit = float("inf") if max_seconds is None else max_seconds
    try:
        info = soundfile.info(str(path))
        frames, rate = info.frames, info.samplerate
        # 長さ不明のとき libsndfile はフレーム数に巨大な値（または0）を返す
        counted = rate > 0 and (suffix == ".mp3" or not 0 < frames < 2**62)
        if counted:
            frames = _count_frames(soundfile, str(path), limit * rate)
    except (RuntimeError, OSError, ValueError) as e:
        if suffix == ".mp3":
            raise InputValidationError(_UNREADABLE_MP3_MSG.format(path=path, detail=e)) from None
        raise InputValidationError(f"{_UNKNOWN_DURATION_MSG.format(path=path)} ({e})") from None
    if rate <= 0 or frames <= 0:
        if suffix == ".mp3":
            raise InputValidationError(_UNREADABLE_MP3_MSG.format(path=path, detail="音声がありません"))
        raise InputValidationError(_UNKNOWN_DURATION_MSG.format(path=path))
    seconds = frames / rate
    if suffix == ".mp3":
        try:
            seconds = max(seconds, _mp3_frame_seconds(path, limit))
        except (OSError, ValueError) as e:
            raise InputValidationError(_UNREADABLE_MP3_MSG.format(path=path, detail=e)) from None
    if counted and seconds > limit:  # 打ち切ったので正確な長さは分からない
        raise InputValidationError(f"音源が長すぎます（上限 {limit:g} 秒を超えています）。{_TOO_LONG_HINT}")
    return seconds


def check_duration(seconds: float, max_seconds: float) -> None:
    """再生時間が上限を超えていれば InputValidationError。"""
    if seconds > max_seconds:
        raise TooLongError(
            f"音源が長すぎます: {seconds:.1f} 秒（上限 {max_seconds:g} 秒）。{_TOO_LONG_HINT}"
        )


# 音量の警告。閾値は誤警告を避けるため保守的にする（ピーク -40dBFS 未満 / RMS -60dBFS 未満）
LOW_PEAK_THRESHOLD = 0.01
LOW_RMS_THRESHOLD = 0.001
WARNING_LOW_VOLUME = (
    "警告: 音量がとても小さい（または無音の）音源です。ノートが検出されない、"
    "精度が落ちるなどの可能性があります。音量を上げた音源を試してください"
)


# 音量測定で読む区間。短い曲は全体、長い曲は等間隔の区間だけを読む（全サンプルの走査を避ける）
LEVEL_WINDOW_FRAMES = 16384
LEVEL_WINDOW_COUNT = 32


def _level_windows(total_frames: int) -> list[tuple[int, int]]:
    """測定する (開始フレーム, フレーム数) の一覧。全体が小さければ全体を1区間で返す。"""
    if total_frames <= LEVEL_WINDOW_FRAMES * LEVEL_WINDOW_COUNT:
        return [(0, total_frames)]
    span = total_frames - LEVEL_WINDOW_FRAMES
    return [(span * i // (LEVEL_WINDOW_COUNT - 1), LEVEL_WINDOW_FRAMES) for i in range(LEVEL_WINDOW_COUNT)]


def _iter_float_samples(path: str | os.PathLike[str]) -> Iterator[list[float]] | None:
    """WAV の全チャンネル混在のサンプル列（-1.0〜1.0 目安）を塊ごとに返す。読めない形式は None。

    長い WAV は等間隔の区間だけを読む（RMS とピークの推定用）。
    """
    info = _read_float_wav_info(path)
    if info is not None:
        channels, _, bits, offset, size = info
        typecode = "f" if bits == 32 else "d"
        width = bits // 8
        frame = channels * width
        windows = _level_windows(size // frame)

        def gen_float() -> Iterator[list[float]]:
            with open(path, "rb") as f:
                for start, count in windows:
                    f.seek(offset + start * frame)
                    raw = f.read(count * frame)
                    raw = raw[: len(raw) // width * width]
                    if not raw:
                        continue
                    samples = array(typecode)
                    samples.frombytes(raw)
                    if sys.byteorder == "big":
                        samples.byteswap()
                    yield [v if v == v else 0.0 for v in samples]

        return gen_float()
    try:
        w = wave.open(str(path), "rb")
    except (wave.Error, EOFError, OSError):
        return None
    width = w.getsampwidth()
    if width not in (1, 2, 3, 4):
        w.close()
        return None

    windows = _level_windows(_pcm_frame_count(w, path))

    def gen_pcm() -> Iterator[list[float]]:
        with w:
            for start, count in windows:
                w.setpos(start)
                raw = w.readframes(count)
                if not raw:
                    continue
                raw = raw[: len(raw) // width * width]
                if width == 1:
                    yield [(b - 128) / 128 for b in raw]
                elif width == 2:
                    s = array("h")
                    s.frombytes(raw)
                    if sys.byteorder == "big":
                        s.byteswap()
                    yield [v / 32768 for v in s]
                elif width == 3:
                    yield [int.from_bytes(raw[i : i + 3], "little", signed=True) / 8388608 for i in range(0, len(raw), 3)]
                else:
                    s = array("i")
                    s.frombytes(raw)
                    if sys.byteorder == "big":
                        s.byteswap()
                    yield [v / 2147483648 for v in s]

    return gen_pcm()


def measure_wav_levels(path: str | os.PathLike[str]) -> tuple[float, float] | None:
    """WAV の (RMS, ピーク) を 0.0〜1.0 目安で返す。WAV以外・読めない形式・空は None。"""
    if Path(path).suffix.lower() != ".wav":
        return None
    try:
        chunks = _iter_float_samples(path)
        if chunks is None:
            return None
        total = 0
        square_sum = 0.0
        peak = 0.0
        for chunk in chunks:
            total += len(chunk)
            square_sum += sum(v * v for v in chunk)
            peak = max(peak, max(abs(v) for v in chunk))
    except (OSError, wave.Error, EOFError, struct.error):
        return None
    if total == 0:
        return None
    return (square_sum / total) ** 0.5, peak


def low_volume_warning(path: str | os.PathLike[str]) -> str | None:
    """音量が極端に小さい（無音を含む）WAVなら警告文、そうでなければ None。"""
    levels = measure_wav_levels(path)
    if levels is None:
        return None
    rms, peak = levels
    if peak < LOW_PEAK_THRESHOLD or rms < LOW_RMS_THRESHOLD:
        return WARNING_LOW_VOLUME
    return None


def check_segment(duration: float, start: float | None, end: float | None) -> tuple[float, float]:
    """開始・終了秒を検証し、(開始, 終了) を返す。None は曲の先頭・末尾。"""
    start_s = 0.0 if start is None else start
    end_s = duration if end is None else end
    if start_s < 0:
        raise InputValidationError(f"開始位置は 0 秒以上にしてください: {start_s:g}")
    if end_s > duration:
        raise InputValidationError(f"終了位置が曲の長さ（{duration:.2f} 秒）を超えています: {end_s:g}")
    if end_s <= start_s:
        raise InputValidationError(f"終了位置は開始位置より後にしてください: {start_s:g}〜{end_s:g}")
    return start_s, end_s


# soundfile で区間を切り出す形式
_SOUNDFILE_SEGMENT_EXTENSIONS = (".flac", ".ogg")
SEGMENT_EXTENSIONS = (".wav", *_SOUNDFILE_SEGMENT_EXTENSIONS)


def _import_soundfile_for_segment():
    try:
        return importlib.import_module("soundfile")
    except (ImportError, OSError) as e:  # OSError: libsndfile が無い
        raise MissingSoundFileError(
            f"FLAC / OGG の区間指定（--start / --end）には soundfile が必要です（{e}）。"
            "`pip install soundfile` で導入するか、WAVに変換してから指定してください"
        ) from None


def _trim_with_soundfile(
    soundfile, path: str, out_path: Path, start: float | None, end: float | None, end_s: float
) -> None:
    """FLAC / OGG を順に読み、指定区間だけを 16bit PCM の WAV に書き出す。

    開始位置より前は読み捨てる（曲全体はメモリに展開しない）。
    """
    with _open_sequential(soundfile, path) as src, wave.open(str(out_path), "wb") as dst:
        rate, channels = src.samplerate, src.channels
        dst.setnchannels(channels)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        first = int(round((start or 0.0) * rate))
        last = int(round(end_s * rate))
        frame = channels * 4  # float32
        buffer = bytearray(65536 * frame)
        view = memoryview(buffer)
        pos = 0
        while pos < last:
            read = src.buffer_read_into(view[: min(last - pos, 65536) * frame], dtype="float32")
            if read <= 0:
                break
            skip = max(first - pos, 0)
            if skip < read:
                samples = array("f")
                samples.frombytes(buffer[skip * frame : read * frame])
                out = array("h", (int(max(-1.0, min(1.0, v)) * 32767) if v == v else 0 for v in samples))
                dst.writeframes(out.tobytes())
            pos += read
        if pos < last or pos <= first:  # ヘッダの長さより実際の音声が短い
            check_segment(pos / rate, start, end)


@contextlib.contextmanager
def trimmed_wav(
    path: str | os.PathLike[str],
    start: float | None = None,
    end: float | None = None,
    max_seconds: float | None = None,
) -> Iterator[Path]:
    """検証済みの音源（WAV / FLAC / OGG）の指定区間を一時WAVに切り出す。ブロックを抜けたら一時ファイルを削除する。

    元のファイルは変更しない。切り出した WAV の先頭が 0 秒になる。
    max_seconds は FLAC / OGG にだけ使う。圧縮形式は展開すると大きくなるので、書き出す前に区間の長さを検査する。
    """
    suffix = Path(path).suffix.lower()
    if suffix not in SEGMENT_EXTENSIONS:
        raise InputValidationError("区間の切り出し（--start / --end）はWAV / FLAC / OGG ファイルだけに対応しています")
    soundfile = None
    if suffix in _SOUNDFILE_SEGMENT_EXTENSIONS:
        soundfile = _import_soundfile_for_segment()
        start_s, end_s = check_segment(audio_duration_seconds(path), start, end)
        if max_seconds is not None:
            check_duration(end_s - start_s, max_seconds)
    else:
        start_s, end_s = check_segment(wav_duration_seconds(path), start, end)
    tmp_dir = tempfile.mkdtemp(prefix="bass_tab_seg_")
    try:
        out_path = Path(tmp_dir) / "segment.wav"
        float_info = None if soundfile else _read_float_wav_info(path)
        try:
            if soundfile:
                _trim_with_soundfile(soundfile, str(path), out_path, start, end, end_s)
            elif float_info is not None:
                _trim_float_wav(float_info, path, out_path, start_s, end_s)
            else:
                _trim_pcm_wav(path, out_path, start_s, end_s)
        except (wave.Error, EOFError) as e:
            raise InputValidationError(_UNSUPPORTED_SEGMENT_MSG.format(detail=e)) from None
        except OSError as e:
            raise InputValidationError(f"区間の切り出しに失敗しました: {e}") from None
        except InputValidationError:  # ValueError の派生なので、下で包み直さない
            raise
        except (RuntimeError, ValueError) as e:  # soundfile の読み込み失敗
            raise InputValidationError(f"区間の切り出しに失敗しました: {e}") from None
        yield out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _trim_pcm_wav(path: str | os.PathLike[str], out_path: Path, start_s: float, end_s: float) -> None:
    with wave.open(str(path), "rb") as src:
        rate = src.getframerate()
        first = min(int(round(start_s * rate)), src.getnframes())
        last = min(int(round(end_s * rate)), src.getnframes())
        src.setpos(first)
        with wave.open(str(out_path), "wb") as dst:
            dst.setnchannels(src.getnchannels())
            dst.setsampwidth(src.getsampwidth())
            dst.setframerate(rate)
            remaining = last - first
            while remaining > 0:
                chunk = src.readframes(min(remaining, 65536))
                if not chunk:
                    break
                dst.writeframes(chunk)
                remaining -= len(chunk) // (src.getnchannels() * src.getsampwidth())


def validate_output_path(
    path: str | os.PathLike[str],
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    """出力先を検証し、絶対パスを返す。

    親ディレクトリが存在し、出力先がディレクトリ・シンボリックリンク・入力ファイルでないこと。
    既存ファイルは force=True のときだけ上書きを許す。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "出力パス")
    if not raw.name:
        raise InputValidationError("出力パスが空です")
    full = Path.cwd() / raw
    parent = full.parent.resolve()
    if not parent.is_dir():
        raise InputValidationError(f"出力先の親ディレクトリが存在しません: {parent}")
    target = parent / full.name
    if target.is_symlink():
        raise InputValidationError(f"出力先がシンボリックリンクです: {raw}")
    if target.is_dir():
        raise InputValidationError(f"出力先がディレクトリです: {raw}")
    if input_path is not None:
        try:
            same = target.resolve() == Path(input_path).resolve()
        except (OSError, RuntimeError):
            same = False
        if same:
            raise InputValidationError(f"出力先が入力ファイルと同じです: {raw}")
    if target.exists() and not force:
        raise InputValidationError(f"出力先に既にファイルがあります（上書きするには --force）: {raw}")
    return target


def write_output_atomic(
    path: str | os.PathLike[str],
    text: str | bytes,
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> None:
    """出力先を書き込み直前に再検証し、同じディレクトリの一時ファイル経由で置き換える。

    書き込みに失敗しても既存ファイルは壊れず、一時ファイルも残らない。
    """
    target = validate_output_path(path, input_path=input_path, force=force)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        if isinstance(text, bytes):
            f = os.fdopen(fd, "wb")
        else:
            f = os.fdopen(fd, "w", encoding="utf-8")
        with f:
            f.write(text)
        if os.name == "posix":
            try:
                mode = stat.S_IMODE(os.stat(target).st_mode)
            except OSError:
                umask = os.umask(0)
                os.umask(umask)
                mode = 0o666 & ~umask
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


DEBUG_FILE_NAMES = (
    "bass.wav",
    "stem_meta.json",
    "notes_raw.csv",
    "notes_clean.csv",
    "notes_clean.json",
    "notes.mid",
    "summary.txt",
)


def validate_debug_dir(
    path: str | os.PathLike[str],
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    """--debug-dir を検証し、絶対パスを返す（ディレクトリは作らない）。

    親ディレクトリが存在し、指定先がファイル・シンボリックリンクでないこと。
    中の保存対象ファイルは、入力ファイルと同じ・既存（force なし）のものを許さない。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "デバッグ出力先")
    if not raw.name:
        raise InputValidationError("デバッグ出力先が空です")
    full = Path.cwd() / raw
    parent = full.parent.resolve()
    if not parent.is_dir():
        raise InputValidationError(f"デバッグ出力先の親ディレクトリが存在しません: {parent}")
    target = parent / full.name
    if target.is_symlink():
        raise InputValidationError(f"デバッグ出力先がシンボリックリンクです: {raw}")
    if target.exists():
        if not target.is_dir():
            raise InputValidationError(f"デバッグ出力先がディレクトリではありません: {raw}")
        for name in DEBUG_FILE_NAMES:
            validate_output_path(target / name, input_path=input_path, force=force)
    return target
