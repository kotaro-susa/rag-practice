import base64
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import faiss
import fitz  # PyMuPDF
import streamlit as st
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

# === 設定 ===
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5-mini"  # GPT-5系モデル（コスト重視で mini）
VISION_MODEL = "gpt-5-mini"  # PDFページ画像の読み取りに使う Vision 対応モデル（コスト重視で mini）
VISION_TIMEOUT = 120.0  # Vision 1ページ読み取りのタイムアウト（秒）
VISION_REASONING_EFFORT = "low"  # 表の書き起こしに深い推論は不要。low で内容を保ちつつ高速化
VISION_CONCURRENCY = 4  # Vision API を並列で叩く数（速度とレート制限のバランス）
TOP_K = 3  # 何件のドキュメントを参照するか
PDF_RENDER_SCALE = 2.0  # PDFページを画像化する倍率（2.0 ≒ 144DPI、OCR精度のため）
# このテンプレートのページ設定（fit-to-width 等）を変換前に全シートへ適用し、コンテンツのちぎれを防ぐ
PAGE_SETUP_TEMPLATE = "templates/pdf_page_setup.xlsx"

# 埋め込みモデルの入力上限は 8192 トークン。安全マージンを取って分割する
EMBED_MAX_TOKENS = 8192
CHUNK_MAX_TOKENS = 1000  # 1チャンクあたりの目安トークン数（検索精度のため小さめ）
CHUNK_OVERLAP_TOKENS = 100  # チャンク間のオーバーラップ（文脈の途切れを緩和）

# 変換方式（フロントから選択）
CONVERT_METHODS = ["Markdown", "CSV", "TSV", "JSON", "HTML", "PDF", "STC"]

# === OpenAIクライアントの初期化 ===
load_dotenv()
try:
    # .env の OPENAI_API_KEY を読む
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception as e:
    st.error(f"OpenAI APIキーの読み込みに失敗しました。.envファイルを確認してください。: {e}")
    st.stop()


# === トークン処理（埋め込みの上限対策）===
@st.cache_resource(show_spinner=False)
def _get_encoder():
    """埋め込みモデルに対応するトークナイザを取得（取得失敗時は cl100k_base）。"""
    try:
        return tiktoken.encoding_for_model(EMBEDDING_MODEL)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """テキストのトークン数を返す。"""
    return len(_get_encoder().encode(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """テキストを max_tokens 以内に切り詰める（埋め込みAPIの 400 を防ぐ最終防衛線）。"""
    enc = _get_encoder()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return enc.decode(tokens[:max_tokens])


def split_text_by_tokens(text: str, max_tokens: int, overlap: int = 0):
    """長いテキストをトークン数ベースでチャンク分割する。"""
    enc = _get_encoder()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    step = max(1, max_tokens - overlap)
    chunks = []
    for start in range(0, len(tokens), step):
        chunk = tokens[start : start + max_tokens]
        chunks.append(enc.decode(chunk))
        if start + max_tokens >= len(tokens):
            break
    return chunks


# === DataFrame → テキスト変換 ===
def df_to_text(df: pd.DataFrame, method: str) -> str:
    """
    選択された変換方式に応じて DataFrame をテキスト化する。
    DataFrame は header=None で読み込まれている前提（報告書のような帳票では
    1行目を列名扱いすると "Unnamed: N" が量産されるため）。よって列名は出さない。
    """
    if method == "CSV":
        return df.to_csv(index=False, header=False)
    if method == "TSV":
        return df.to_csv(index=False, sep="\t", header=False)
    if method == "JSON":
        # 意味のある列名が無いので、行＝セルの配列の配列として出す
        return json.dumps(df.values.tolist(), ensure_ascii=False, indent=2)
    # デフォルト: Markdown 表（ヘッダー行は空にして "Unnamed" を出さない）
    return df.to_markdown(index=False, headers=[""] * df.shape[1])


# === HTML 変換（openpyxl で色・スタイル・結合セルを保持）===
def _cell_style(cell) -> str:
    """セルの背景色 / 太字 / 文字色を CSS 文字列にする。"""
    styles = []
    fill = cell.fill
    if fill is not None and getattr(fill, "patternType", None) == "solid":
        rgb = getattr(fill.fgColor, "rgb", None)
        # ARGB（先頭2桁はアルファ）。白背景はノイズなので除外
        if isinstance(rgb, str) and len(rgb) == 8 and rgb[2:].upper() != "FFFFFF":
            styles.append(f"background-color:#{rgb[2:]}")
    font = cell.font
    if font is not None:
        if font.bold:
            styles.append("font-weight:bold")
        color = getattr(font, "color", None)
        rgb = getattr(color, "rgb", None) if color is not None else None
        if isinstance(rgb, str) and len(rgb) == 8 and rgb[2:].upper() != "000000":
            styles.append(f"color:#{rgb[2:]}")
    return ";".join(styles)


def _build_merge_maps(ws):
    """結合セルの「アンカー（左上）→範囲」と「被覆セル→アンカー」のマップを作る。"""
    anchors = {}  # (r, c) -> (max_r, max_c)
    covered = {}  # (r, c) -> (anchor_r, anchor_c)
    for rng in ws.merged_cells.ranges:
        anchor = (rng.min_row, rng.min_col)
        anchors[anchor] = (rng.max_row, rng.max_col)
        for r in range(rng.min_row, rng.max_row + 1):
            for c in range(rng.min_col, rng.max_col + 1):
                if (r, c) != anchor:
                    covered[(r, c)] = anchor
    return anchors, covered


def _rows_to_html(ws, display_rows, header_row, max_col, anchors, covered):
    """指定行（ヘッダー + チャンク行）を結合セル・スタイル付き HTML テーブルにする。"""
    display_set = set(display_rows)
    last_row = display_rows[-1]
    out = ['<table border="1">']
    for r in display_rows:
        out.append("<tr>")
        for c in range(1, max_col + 1):
            # この表示範囲内に出るアンカーに被覆されているセルはスキップ
            if (r, c) in covered and covered[(r, c)][0] in display_set:
                continue
            cell = ws.cell(row=r, column=c)
            span = ""
            if (r, c) in anchors:
                max_r, max_c = anchors[(r, c)]
                rowspan = min(max_r, last_row) - r + 1  # チャンク境界でクランプ
                colspan = max_c - c + 1
                if rowspan > 1:
                    span += f' rowspan="{rowspan}"'
                if colspan > 1:
                    span += f' colspan="{colspan}"'
            style = _cell_style(cell)
            style_attr = f' style="{style}"' if style else ""
            val = "" if cell.value is None else str(cell.value)
            tag = "th" if r == header_row else "td"
            out.append(f"<{tag}{span}{style_attr}>{val}</{tag}>")
        out.append("</tr>")
    out.append("</table>")
    return "\n".join(out)


def _rows_to_text(ws, display_rows, max_col, covered) -> str:
    """指定行をタブ区切りのプレーンテキストにする（埋め込み用：タグ・スタイルを含めない）。"""
    display_set = set(display_rows)
    lines = []
    for r in display_rows:
        cells = []
        for c in range(1, max_col + 1):
            # 表示範囲内のアンカーに被覆されるセルは重複なので飛ばす（_rows_to_html と同じ判定）
            if (r, c) in covered and covered[(r, c)][0] in display_set:
                continue
            cell = ws.cell(row=r, column=c)
            cells.append("" if cell.value is None else str(cell.value))
        line = "\t".join(cells).rstrip("\t")
        if line.strip():
            lines.append(line)
    return "\n".join(lines)


def _chunk_rows_by_tokens(ws, header_row, data_rows, max_col, covered, max_tokens=CHUNK_MAX_TOKENS):
    """
    データ行を、ヘッダー行込みのプレーンテキストが max_tokens を超えない行ブロックに分割する。
    巨大シートでも検索粒度を保つため。データ行が無ければ空ブロック [[]] を返す。
    """
    header_tokens = count_tokens(_rows_to_text(ws, [header_row], max_col, covered))
    budget = max(1, max_tokens - header_tokens)

    blocks = []
    current = []
    current_tokens = 0
    for r in data_rows:
        rt = count_tokens(_rows_to_text(ws, [r], max_col, covered))
        if current and current_tokens + rt > budget:
            blocks.append(current)
            current = []
            current_tokens = 0
        current.append(r)
        current_tokens += rt
    if current or not blocks:
        blocks.append(current)
    return blocks


def _load_excel_html(name: str, source):
    """
    openpyxl で .xlsx を読み、シートを行ブロック単位でチャンク化して返す。
    - embed_text: タグを除いたプレーンテキスト（埋め込み＝検索精度のため）
    - text: 色・スタイル・結合セルを保持した HTML（表示／LLM コンテキスト用）
    """
    docs = []
    try:
        wb = openpyxl.load_workbook(source, data_only=True)
    except Exception as e:
        st.warning(f"Excel {name} の読み込みに失敗しました: {e}")
        return docs

    for ws in wb.worksheets:
        if ws.max_row < 1 or ws.max_column < 1:
            continue
        anchors, covered = _build_merge_maps(ws)
        header_row = 1
        max_col = ws.max_column
        header = f"ファイル: {name} / シート: {ws.title}"

        # ヘッダー行を各チャンクに残しつつ、データ行をトークン予算で分割する
        data_rows = list(range(header_row + 1, ws.max_row + 1))
        row_blocks = _chunk_rows_by_tokens(ws, header_row, data_rows, max_col, covered)

        multi = len(row_blocks) > 1
        for i, block in enumerate(row_blocks):
            rows = [header_row] + block
            html = _rows_to_html(ws, rows, header_row, max_col, anchors, covered)
            plain = _rows_to_text(ws, rows, max_col, covered)
            suffix = f"#part{i + 1}" if multi else ""
            docs.append(
                {
                    "id": f"{name}#{ws.title}{suffix}",
                    "path": name,
                    "text": f"{header}\n{html}",
                    "embed_text": f"{header}\n{plain}",
                }
            )
    return docs


# === トークン上限を超えたチャンクの自動再分割 ===
def _split_oversized_doc(doc: dict, max_tokens: int = EMBED_MAX_TOKENS):
    """
    チャンクが埋め込みの上限を超える場合、出典ヘッダー（先頭行）を
    各サブチャンクに残したままトークン数ベースで再分割する。
    上限内ならそのまま [doc] を返す。
    """
    if count_tokens(doc["text"]) <= max_tokens:
        return [doc]

    # 先頭行は「ファイル: ... / シート: ...」等の出典情報なので各片に残す
    header, _, body = doc["text"].partition("\n")
    budget = max(1, max_tokens - count_tokens(header + "\n"))
    pieces = split_text_by_tokens(body, budget, CHUNK_OVERLAP_TOKENS)
    return [
        {**doc, "id": f"{doc['id']}#part{i + 1}", "text": f"{header}\n{piece}"}
        for i, piece in enumerate(pieces)
    ]


# === Excel → PDF 変換（LibreOffice headless）===
def _find_soffice():
    """LibreOffice の soffice 実行ファイルを探す（PATH と macOS の標準パス）。"""
    for cand in ("soffice", "libreoffice"):
        path = shutil.which(cand)
        if path:
            return path
    mac_path = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    return mac_path if os.path.exists(mac_path) else None


def _read_source_bytes(source) -> bytes:
    """Path / BytesIO / bytes のいずれの source からも生バイトを取り出す。"""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "read"):  # BytesIO 等
        source.seek(0)
        return source.read()
    return Path(source).read_bytes()


def _apply_page_setup_from_template(wb) -> None:
    """
    テンプレートxlsxのページ設定（向き・用紙・fit-to-width・余白）を全シートに適用する。
    単純な soffice 変換だと横長シートが複数ページにちぎれるため、列幅を1ページに収める。
    テンプレートが無ければ何もしない（従来どおりの変換）。
    """
    tpl_path = Path(PAGE_SETUP_TEMPLATE)
    if not tpl_path.exists():
        return
    try:
        tpl_ws = openpyxl.load_workbook(tpl_path).worksheets[0]
    except Exception as e:
        st.warning(f"ページ設定テンプレートの読み込みに失敗しました（既定設定で変換します）: {e}")
        return

    tps = tpl_ws.page_setup
    for ws in wb.worksheets:
        ws.page_setup.orientation = tps.orientation
        ws.page_setup.paperSize = tps.paperSize
        ws.page_setup.fitToWidth = tps.fitToWidth
        ws.page_setup.fitToHeight = tps.fitToHeight
        ws.page_setup.scale = None  # fitToPage 有効時は scale を無効化（排他のため）
        ws.sheet_properties.pageSetUpPr = copy.copy(tpl_ws.sheet_properties.pageSetUpPr)
        ws.page_margins = copy.copy(tpl_ws.page_margins)


def _flatten_formulas(wb, raw: bytes) -> None:
    """
    数式セルを Excel が保存済みの計算結果（キャッシュ値）に置き換える。
    openpyxl で保存し直すと数式しか残らず、soffice の再計算で未知の関数が #NAME?
    になるため、再計算を不要にして表示崩れを防ぐ。
    """
    try:
        cached = openpyxl.load_workbook(io.BytesIO(raw), data_only=True)
    except Exception:
        return  # キャッシュ値が読めなければ何もしない（従来どおり soffice が再計算）

    for ws in wb.worksheets:
        if ws.title not in cached.sheetnames:
            continue
        cws = cached[ws.title]
        for row in ws.iter_rows():
            for cell in row:
                # 数式セル（"=..." 文字列）をキャッシュ値に置換
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    cached_value = cws[cell.coordinate].value
                    if cached_value is not None:
                        cell.value = cached_value


def _excel_to_pdf_bytes(name: str, source, only_sheet: str | None = None):
    """LibreOffice で .xlsx を PDF に変換し、PDF のバイト列を返す（失敗時 None）。

    変換前にテンプレートのページ設定を適用し、横長シートのコンテンツがちぎれるのを防ぐ。
    数式は計算済みの値に置換して #NAME? などの再計算エラーを防ぐ。
    only_sheet を指定すると、そのシートだけを残して PDF 化する（1シート1PDF）。
    """
    soffice = _find_soffice()
    if not soffice:
        st.warning(
            f"「PDF」変換方式には LibreOffice が必要です。"
            f"`brew install --cask libreoffice` を実行してください（{name} はスキップしました）。"
        )
        return None

    raw = _read_source_bytes(source)
    with tempfile.TemporaryDirectory() as tmp:
        xlsx_path = Path(tmp) / "input.xlsx"
        try:
            # openpyxl で開いてページ設定を適用してから保存（その後 soffice で PDF 化）
            wb = openpyxl.load_workbook(io.BytesIO(raw))
            if only_sheet is not None:
                # 対象シート以外を削除して 1シート1PDF にする
                for s in list(wb.sheetnames):
                    if s != only_sheet:
                        del wb[s]
                wb[only_sheet].sheet_state = "visible"  # 非表示シートだと保存できないため
            _flatten_formulas(wb, raw)  # 数式 → 計算済み値（#NAME? 防止）
            _apply_page_setup_from_template(wb)
            wb.save(xlsx_path)
        except Exception as e:
            if only_sheet is not None:
                st.warning(f"Excel {name} / シート {only_sheet} の PDF 変換準備に失敗しました: {e}")
                return None
            st.warning(f"Excel {name} のページ設定適用に失敗したため、元データのまま変換します: {e}")
            xlsx_path.write_bytes(raw)
        try:
            subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(xlsx_path)],
                check=True,
                capture_output=True,
                timeout=180,
            )
        except Exception as e:
            st.warning(f"Excel {name} の PDF 変換に失敗しました: {e}")
            return None

        pdf_path = Path(tmp) / "input.pdf"
        if not pdf_path.exists():
            st.warning(f"Excel {name} の PDF 変換結果が見つかりませんでした。")
            return None
        return pdf_path.read_bytes()


# === Excel 読み込み（PDF方式: 1シート1PDF → 1シート1チャンク）===
def _load_excel_pdf(name: str, source):
    """
    各シートを個別に PDF 化し、Vision で読み取って「1シート1チャンク」にまとめる。
    シートが複数ページに分かれても、そのシートの全ページを結合して1チャンクにする。
    """
    raw = _read_source_bytes(source)
    try:
        sheet_names = openpyxl.load_workbook(io.BytesIO(raw), read_only=True).sheetnames
    except Exception as e:
        st.warning(f"Excel {name} の読み込みに失敗しました: {e}")
        return []

    docs = []
    for sheet_name in sheet_names:
        pdf_bytes = _excel_to_pdf_bytes(name, raw, only_sheet=sheet_name)
        if pdf_bytes is None:
            continue
        page_texts = _pdf_to_page_texts(f"{name} / {sheet_name}", pdf_bytes)
        # シート内の全ページを結合して 1チャンクに
        text = "\n".join(page_texts[p] for p in sorted(page_texts) if page_texts[p].strip())
        if not text.strip():
            continue
        header = f"ファイル: {name} / シート: {sheet_name}"
        docs.extend(
            _split_oversized_doc(
                {
                    "id": f"{name}#{sheet_name}",
                    "path": name,
                    "text": f"{header}\n{text}",
                }
            )
        )
    return docs


# === STC: Structure-Aware Tabular Chunking（arXiv:2605.00318）===
# 論文の手法を実装。表データを「行＝Key-Valueブロック」として符号化し、
# トークン予算内で重複なし（overlap-free）に貪欲マージして密なチャンクを作る。
def _stc_headers(df: pd.DataFrame):
    """先頭行を見出し（Key）として扱う。pandas が付ける "Unnamed: N" は列番号に置換。"""
    headers = []
    for i, col in enumerate(df.columns):
        name = str(col)
        if name.startswith("Unnamed"):
            name = f"列{i + 1}"
        headers.append(name)
    return headers


def _row_to_kv_block(headers, values) -> str:
    """
    1行を Key-Value ブロックに符号化する（論文の Row エンコーディング）。
    例) ヘッダー[氏名, 年齢] 値[Alice, 30] -> "氏名: Alice\n年齢: 30"
    空セルは行く先のノイズになるため出力しない。各行が自己記述的になるのが要点。
    """
    lines = []
    for h, v in zip(headers, values):
        if pd.isna(v) or str(v).strip() == "":
            continue
        lines.append(f"{h}: {str(v).strip()}")
    return "\n".join(lines)


def _stc_greedy_merge(blocks, header: str, max_tokens: int = CHUNK_MAX_TOKENS):
    """
    Key-Value ブロック列を、トークン予算内で重複なしに貪欲マージする（論文の核）。
    各チャンクの先頭には出典ヘッダー（ファイル/シート）を繰り返して自己完結させる。
    overlap を一切作らないことで、密で冗長のないチャンクになる。
    """
    header_tokens = count_tokens(header)
    chunks = []
    current = []
    current_tokens = header_tokens
    for block in blocks:
        bt = count_tokens(block)
        # 予算超過なら現チャンクを確定し、ヘッダー分から数え直す（重複ブロックは持ち越さない）
        if current and current_tokens + bt > max_tokens:
            chunks.append(current)
            current = []
            current_tokens = header_tokens
        current.append(block)
        current_tokens += bt
    if current:
        chunks.append(current)
    return chunks


def _load_excel_stc(name: str, source):
    """
    STC（arXiv:2605.00318）で .xlsx をチャンク化する。
    先頭行を見出し（Key）として各データ行を Key-Value ブロックに符号化し、
    トークン予算内で overlap-free に貪欲マージして複数ドキュメントにする。
    """
    docs = []
    try:
        # header=0: STC は先頭行を見出し（Key）として使う前提
        sheets = pd.read_excel(source, sheet_name=None, header=0)
    except Exception as e:
        st.warning(f"Excel {name} の読み込みに失敗しました: {e}")
        return docs

    for sheet_name, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        headers = _stc_headers(df)
        # 各行を Key-Value ブロックへ。空行（全セル空）は捨てる
        blocks = []
        for values in df.itertuples(index=False, name=None):
            block = _row_to_kv_block(headers, values)
            if block.strip():
                blocks.append(block)
        if not blocks:
            continue

        header = f"ファイル: {name} / シート: {sheet_name}"
        row_blocks = _stc_greedy_merge(blocks, header)
        multi = len(row_blocks) > 1
        for i, chunk_blocks in enumerate(row_blocks):
            # 行ブロック間は空行で区切り、各行が独立して読めるようにする
            body = "\n\n".join(chunk_blocks)
            suffix = f"#part{i + 1}" if multi else ""
            docs.extend(
                _split_oversized_doc(
                    {
                        "id": f"{name}#{sheet_name}{suffix}",
                        "path": name,
                        "text": f"{header}\n{body}",
                    }
                )
            )
    return docs


# === Excel 読み込み（1シート1チャンク）===
def load_excel(name: str, source, method: str):
    """
    1つの .xlsx を「1シート1チャンク」で複数ドキュメントに分割して返す。
    トークン上限を超えるシートは _split_oversized_doc が自動で再分割する。
    source は Path でも BytesIO でも可（pandas / openpyxl が両方扱える）。
    """
    if method == "PDF":
        # 1シート1PDF にして Vision 読み取り → 1シート1チャンク
        return _load_excel_pdf(name, source)

    if method == "HTML":
        return _load_excel_html(name, source)

    if method == "STC":
        # Structure-Aware Tabular Chunking（arXiv:2605.00318）
        return _load_excel_stc(name, source)

    docs = []
    try:
        # header=None: 1行目を列名扱いしない（帳票では "Unnamed: N" の原因になるため）
        sheets = pd.read_excel(source, sheet_name=None, header=None)
    except Exception as e:
        st.warning(f"Excel {name} の読み込みに失敗しました: {e}")
        return docs

    for sheet_name, df in sheets.items():
        # 全セルが空の行・列を捨ててから、残った空セルは "nan" を出さないよう空文字に
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        df = df.fillna("")
        # 検索ヒット率向上のため出典情報を先頭に埋め込む
        header = f"ファイル: {name} / シート: {sheet_name}"
        text = f"{header}\n{df_to_text(df, method)}"
        docs.extend(
            _split_oversized_doc(
                {
                    "id": f"{name}#{sheet_name}",
                    "path": name,
                    "text": text,
                }
            )
        )
    return docs


# === テキストファイルのチャンク化 ===
def load_text(name: str, path: str, text: str):
    """テキストをトークン数ベースで分割し、複数ドキュメントとして返す。"""
    pieces = split_text_by_tokens(text, CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS)
    if len(pieces) == 1:
        return [{"id": name, "path": path, "text": pieces[0]}]
    return [
        {"id": f"{name}#part{i + 1}", "path": path, "text": piece}
        for i, piece in enumerate(pieces)
    ]


# === PDF 読み込み（全ページを画像化 → Vision で読み取り）===
def _extract_page_text(image_b64: str) -> str:
    """1ページ分の画像を Vision モデルに渡し、本文を Markdown で抽出する。"""
    # 1回の呼び出しが詰まって永久に待つのを防ぐためタイムアウトを設定
    resp = client.with_options(timeout=VISION_TIMEOUT).responses.create(
        model=VISION_MODEL,
        reasoning={"effort": VISION_REASONING_EFFORT},
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "これはPDFの1ページの画像です。ページ内のテキスト・表・箇条書きを"
                            "省略せず、読み取れる順に Markdown で書き起こしてください。"
                            "表は Markdown テーブルにし、図の説明文も含めてください。"
                            "前置きや要約は不要で、本文の内容だけを出力してください。"
                        ),
                    },
                    {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}"},
                ],
            }
        ],
    )
    return resp.output_text or ""


def _pdf_to_page_texts(label: str, pdf_bytes: bytes) -> dict:
    """
    PDF バイト列を全ページ画像化し、Vision で並列読み取りして {ページ番号: テキスト} を返す。
    label は進捗表示・警告メッセージに使う表示名。
    """
    try:
        pdf = fitz.open(stream=bytes(pdf_bytes), filetype="pdf")
    except Exception as e:
        st.warning(f"{label} の読み込みに失敗しました: {e}")
        return {}

    matrix = fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE)
    total = pdf.page_count

    # 1) 全ページを画像化（fitz は速いのでメインスレッドで一括）
    images = []  # (page_no, base64png)
    with pdf:
        for page in pdf:
            try:
                images.append(
                    (page.number + 1, base64.b64encode(page.get_pixmap(matrix=matrix).tobytes("png")).decode())
                )
            except Exception as e:
                st.warning(f"{label} の {page.number + 1} ページ目の画像化に失敗しました: {e}")

    # 2) Vision 読み取りを並列実行（1ページ数十秒かかるため並列で短縮）
    status = st.empty()
    page_texts = {}  # page_no -> text
    done = 0
    status.write(f"📄 {label} を読み取り中… 0%（0/{total} ページ）")
    with ThreadPoolExecutor(max_workers=VISION_CONCURRENCY) as ex:
        futures = {ex.submit(_extract_page_text, b64): page_no for page_no, b64 in images}
        for fut in as_completed(futures):  # 完了順（st 呼び出しはメインスレッドなので安全）
            page_no = futures[fut]
            done += 1
            status.write(f"📄 {label} を読み取り中… {done / total * 100:.0f}%（{done}/{total} ページ）")
            try:
                page_texts[page_no] = fut.result()
            except Exception as e:
                st.warning(f"{label} の {page_no} ページ目の読み取りに失敗しました: {e}")
    status.empty()
    return page_texts


def load_pdf(name: str, source):
    """
    PDF の全ページを画像化し、Vision モデルでテキスト化してチャンク分割して返す（1ページ1チャンク）。
    source は Path でも bytes でも可。
    """
    pdf_bytes = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    page_texts = _pdf_to_page_texts(name, pdf_bytes)

    docs = []
    for page_no in sorted(page_texts):
        text = page_texts[page_no]
        if not text.strip():
            continue
        header = f"ファイル: {name} / ページ: {page_no}"
        # ページ単位でさらにトークン分割（長いページ対策）
        pieces = split_text_by_tokens(text, CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS)
        for i, piece in enumerate(pieces):
            suffix = f"#part{i + 1}" if len(pieces) > 1 else ""
            docs.append(
                {
                    "id": f"{name}#page{page_no}{suffix}",
                    "path": name,
                    "text": f"{header}\n{piece}",
                }
            )
    return docs


# === ドキュメント読み込み ===
def load_documents(method: str, uploaded_files=None, data_dir: str = "data"):
    """
    data/ 配下の .txt / .xlsx / .pdf と、フロントからアップロードされたファイルを読み込む。
    """
    docs = []
    base = Path(data_dir)

    # 1) data/ ディレクトリ
    if base.exists():
        for p in sorted(base.glob("*.txt")):
            try:
                docs.extend(load_text(p.name, str(p), p.read_text(encoding="utf-8")))
            except Exception as e:
                st.warning(f"ファイル {p.name} の読み込みに失敗しました: {e}")
        for p in sorted(base.glob("*.xlsx")):
            docs.extend(load_excel(p.name, p, method))
        for p in sorted(base.glob("*.pdf")):
            docs.extend(load_pdf(p.name, p))

    # 2) アップロードされたファイル
    for uf in uploaded_files or []:
        name = uf.name
        data = uf.getvalue()
        if name.lower().endswith(".txt"):
            try:
                docs.extend(load_text(name, name, data.decode("utf-8")))
            except Exception as e:
                st.warning(f"ファイル {name} の読み込みに失敗しました: {e}")
        elif name.lower().endswith(".xlsx"):
            docs.extend(load_excel(name, io.BytesIO(data), method))
        elif name.lower().endswith(".pdf"):
            docs.extend(load_pdf(name, data))

    return docs


# === 埋め込み生成 ===
def embed_texts(texts):
    """
    OpenAIの埋め込みAPIを利用して、テキストリストをベクトル化
    """
    try:
        # 上限を超える入力は API が 400 を返すため、念のため切り詰める
        safe_texts = [truncate_to_tokens(t, EMBED_MAX_TOKENS) for t in texts]
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=safe_texts,
        )
        embeddings = [d.embedding for d in resp.data]
        return np.array(embeddings, dtype="float32")
    except Exception as e:
        st.error(f"Embeddingの生成に失敗しました: {e}")
        return None


# === ベクトルインデックスの構築 ===
@st.cache_resource(show_spinner="ドキュメントをベクトル化しています...")
def build_index(method: str, cache_key, _uploaded_files):
    """
    ドキュメントを読み込み、ベクトル化し、Faissインデックスを構築する。
    method / cache_key が変わると自動で再構築される。
    （_uploaded_files は先頭アンダースコアでハッシュ対象から除外し、cache_key で同一性を判定）
    """
    docs = load_documents(method, _uploaded_files)
    if not docs:
        return None, None, []

    # 埋め込みは embed_text（あればタグ除去テキスト）を優先。表示・コンテキストは text を使う
    texts = [d.get("embed_text", d["text"]) for d in docs]
    embeddings = embed_texts(texts)
    if embeddings is None:
        return None, None, docs

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)  # L2距離（ユークリッド距離）
    index.add(embeddings)

    return index, embeddings, docs


# === 検索（Retrieval） ===
def search_similar_docs(query: str, index, docs, k: int = TOP_K):
    """
    質問文をベクトル化し、Faissで類似ドキュメントを検索する
    """
    query_emb = embed_texts([query])  # shape: (1, dim)
    if query_emb is None:
        return []

    k = min(k, len(docs))
    distances, indices = index.search(query_emb, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        doc = docs[int(idx)]
        results.append(
            {
                "score": float(dist),
                "doc_id": doc["id"],
                "path": doc["path"],
                "text": doc["text"],
            }
        )
    return results


# === プロンプト組み立て ===
def build_rag_prompt(question: str, retrieved_docs):
    """
    検索結果と質問文を組み合わせて、LLMへのプロンプトを作成する
    """
    # HTML 等は冗長なので、本文がタグで埋まって切り落とされないよう広めに取る
    max_chars = 4000
    context_parts = []
    for r in retrieved_docs:
        t = r["text"]
        if len(t) > max_chars:
            t = t[:max_chars] + "\n...(以下略)"
        context_parts.append(f"[{r['doc_id']}]\n{t}")

    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "あなたは社内ドキュメントに基づいて回答するアシスタントです。"
        "コンテキストに書かれていないことは推測せず、「分かりません」と答えてください。"
    )

    user_prompt = f"""以下は社内ドキュメントから抽出したコンテキストです。

# コンテキスト
{context}

---
# ユーザーからの質問
{question}

---
上記コンテキストの内容だけを根拠に、日本語で丁寧に回答してください。
コンテキストに十分な情報がない場合は、その旨を正直に伝えてください。
"""

    return system_prompt, user_prompt


# === 回答生成（Generation） ===
def generate_answer(system_prompt: str, user_prompt: str):
    """
    OpenAI Responses APIを叩いて回答を生成する
    """
    try:
        resp = client.responses.create(
            model=CHAT_MODEL,
            instructions=system_prompt,
            input=user_prompt,
            # GPT-5は temperature 固定なので指定しない
        )
        return resp.output_text
    except Exception as e:
        st.error(f"OpenAI APIの呼び出しに失敗しました: {e}")
        return None


# === Streamlit UI ===
def main():
    st.set_page_config(page_title="RAGをゼロから実装する【2025年版】", page_icon="📄", layout="wide")

    st.write(
        "ローカルの `data/` フォルダ内のファイルに加え、下の **アップロード** から "
        "`.xlsx` / `.txt` / `.pdf` を追加して検索対象にできます。Excel は選択した方式でテキスト化し、"
        "PDF は全ページを画像化して Vision モデルで読み取ります。"
    )

    # --- サイドバー（設定はインデックス構築より前に取得する）---
    with st.sidebar:
        st.header("設定")

        method = st.selectbox(
            "Excel の変換方式",
            CONVERT_METHODS,
            help=(
                "Markdown=表形式 / CSV・TSV=区切り / JSON=行をレコード化 / "
                "HTML=色・スタイル・結合セルを保持 / "
                "PDF=シートをPDF化して全ページをVisionで読み取り（要LibreOffice）/ "
                "STC=行をKey-Valueブロック化しトークン予算内で重複なし貪欲マージ（arXiv:2605.00318）"
            ),
        )
        top_k = st.slider("参照するドキュメント数", 1, 10, TOP_K)

        st.markdown("### 資料のアップロード")
        uploaded_files = st.file_uploader(
            "Excel / テキスト / PDF を追加",
            type=["xlsx", "txt", "pdf"],
            accept_multiple_files=True,
        )

    # cache_key: 方式・アップロードファイルの同一性で再構築を判定
    cache_key = (
        method,
        tuple(sorted((uf.name, uf.size) for uf in (uploaded_files or []))),
    )

    # インデックス構築
    try:
        index, embeddings, docs = build_index(method, cache_key, uploaded_files)
    except Exception as e:
        st.error(f"インデックスの構築に失敗しました。: {e}")
        st.stop()

    with st.sidebar:
        st.markdown("### 読み込まれたチャンク一覧")
        if docs:
            st.caption(f"合計 {len(docs)} チャンク")
            for d in docs:
                st.markdown(f"- `{d['id']}`")
        else:
            st.warning("検索対象がありません。data/ にファイルを置くかアップロードしてください。")

    if not docs:
        st.info("左のサイドバーから資料をアップロードするか、`data/` にファイルを追加してください。")
        st.stop()

    question = st.text_input("質問を入力してください（例：ナレッジセンスとは？）")
    run = st.button("RAGに聞いてみる")

    if run and question:
        with st.spinner("検索 & 回答生成中..."):
            retrieved = search_similar_docs(question, index, docs, k=top_k)
            if not retrieved:
                st.error("検索に失敗しました。")
                st.stop()

            system_prompt, user_prompt = build_rag_prompt(question, retrieved)
            answer = generate_answer(system_prompt, user_prompt)

        if answer:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("🤖 回答")
                st.write(answer)
            with col2:
                st.subheader("📚 検索されたコンテキスト")
                for r in retrieved:
                    with st.expander(f"`{r['doc_id']}`（類似スコア: {r['score']:.4f}）"):
                        st.text(r["text"][:1500])
        else:
            st.error("回答の生成に失敗しました。")

    elif run and not question:
        st.warning("質問を入力してください。")


if __name__ == "__main__":
    main()
