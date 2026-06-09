import io
import os
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import faiss
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# === 設定 ===
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5"  # GPT-5系モデル
TOP_K = 3  # 何件のドキュメントを参照するか
ROWS_PER_CHUNK = 30  # Excel をチャンク分割する行数

# 変換方式（フロントから選択）
CONVERT_METHODS = ["Markdown", "CSV", "TSV", "JSON", "HTML"]

# === OpenAIクライアントの初期化 ===
load_dotenv()
try:
    # .env の OPENAI_API_KEY を読む
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception as e:
    st.error(f"OpenAI APIキーの読み込みに失敗しました。.envファイルを確認してください。: {e}")
    st.stop()


# === DataFrame → テキスト変換 ===
def df_to_text(df: pd.DataFrame, method: str) -> str:
    """
    選択された変換方式に応じて DataFrame をテキスト化する。
    各チャンクは列名（ヘッダー）を含むので、途中チャンクでも列の意味が保たれる。
    """
    if method == "CSV":
        return df.to_csv(index=False)
    if method == "TSV":
        return df.to_csv(index=False, sep="\t")
    if method == "JSON":
        # 行=レコードの配列。日本語をそのまま出すため force_ascii=False
        return df.to_json(orient="records", force_ascii=False, indent=2)
    # デフォルト: Markdown 表
    return df.to_markdown(index=False)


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


def _load_excel_html(name: str, source, rows_per_chunk: int):
    """openpyxl で .xlsx を読み、シート単位 → 行チャンク単位で HTML 化して返す。"""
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
        data_rows = list(range(2, ws.max_row + 1))
        # データ行をチャンク化（ヘッダーのみのシートも1チャンク出す）
        chunks = [data_rows[i : i + rows_per_chunk] for i in range(0, len(data_rows), rows_per_chunk)] or [[]]
        for ci, chunk in enumerate(chunks):
            display_rows = [header_row] + chunk
            html = _rows_to_html(ws, display_rows, header_row, ws.max_column, anchors, covered)
            start, end = ci * rows_per_chunk + 1, ci * rows_per_chunk + len(chunk)
            header = f"ファイル: {name} / シート: {ws.title} / 行: {start}-{end}"
            docs.append(
                {
                    "id": f"{name}#{ws.title}#rows{start}-{end}",
                    "path": name,
                    "text": f"{header}\n{html}",
                }
            )
    return docs


# === Excel 読み込み（シート単位 + 行チャンク分割）===
def load_excel(name: str, source, method: str, rows_per_chunk: int):
    """
    1つの .xlsx を「シート単位 → 行チャンク単位」で複数ドキュメントに分割して返す。
    source は Path でも BytesIO でも可（pandas / openpyxl が両方扱える）。
    """
    if method == "HTML":
        return _load_excel_html(name, source, rows_per_chunk)

    docs = []
    try:
        sheets = pd.read_excel(source, sheet_name=None)  # 全シートを dict で取得
    except Exception as e:
        st.warning(f"Excel {name} の読み込みに失敗しました: {e}")
        return docs

    for sheet_name, df in sheets.items():
        df = df.dropna(how="all")  # 全列が空の行は捨てる
        if df.empty:
            continue
        for i in range(0, len(df), rows_per_chunk):
            chunk = df.iloc[i : i + rows_per_chunk]
            start, end = i + 1, i + len(chunk)
            # 検索ヒット率向上のため出典情報を先頭に埋め込む
            header = f"ファイル: {name} / シート: {sheet_name} / 行: {start}-{end}"
            text = f"{header}\n{df_to_text(chunk, method)}"
            docs.append(
                {
                    "id": f"{name}#{sheet_name}#rows{start}-{end}",
                    "path": name,
                    "text": text,
                }
            )
    return docs


# === ドキュメント読み込み ===
def load_documents(method: str, rows_per_chunk: int, uploaded_files=None, data_dir: str = "data"):
    """
    data/ 配下の .txt / .xlsx と、フロントからアップロードされたファイルを読み込む。
    """
    docs = []
    base = Path(data_dir)

    # 1) data/ ディレクトリ
    if base.exists():
        for p in sorted(base.glob("*.txt")):
            try:
                docs.append({"id": p.name, "path": str(p), "text": p.read_text(encoding="utf-8")})
            except Exception as e:
                st.warning(f"ファイル {p.name} の読み込みに失敗しました: {e}")
        for p in sorted(base.glob("*.xlsx")):
            docs.extend(load_excel(p.name, p, method, rows_per_chunk))

    # 2) アップロードされたファイル
    for uf in uploaded_files or []:
        name = uf.name
        data = uf.getvalue()
        if name.lower().endswith(".txt"):
            try:
                docs.append({"id": name, "path": name, "text": data.decode("utf-8")})
            except Exception as e:
                st.warning(f"ファイル {name} の読み込みに失敗しました: {e}")
        elif name.lower().endswith(".xlsx"):
            docs.extend(load_excel(name, io.BytesIO(data), method, rows_per_chunk))

    return docs


# === 埋め込み生成 ===
def embed_texts(texts):
    """
    OpenAIの埋め込みAPIを利用して、テキストリストをベクトル化
    """
    try:
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        embeddings = [d.embedding for d in resp.data]
        return np.array(embeddings, dtype="float32")
    except Exception as e:
        st.error(f"Embeddingの生成に失敗しました: {e}")
        return None


# === ベクトルインデックスの構築 ===
@st.cache_resource(show_spinner="ドキュメントをベクトル化しています...")
def build_index(method: str, rows_per_chunk: int, cache_key, _uploaded_files):
    """
    ドキュメントを読み込み、ベクトル化し、Faissインデックスを構築する。
    method / rows_per_chunk / cache_key が変わると自動で再構築される。
    （_uploaded_files は先頭アンダースコアでハッシュ対象から除外し、cache_key で同一性を判定）
    """
    docs = load_documents(method, rows_per_chunk, _uploaded_files)
    if not docs:
        return None, None, []

    texts = [d["text"] for d in docs]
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
    max_chars = 1000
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
        "`.xlsx` / `.txt` を追加して検索対象にできます。Excel は選択した方式でテキスト化します。"
    )

    # --- サイドバー（設定はインデックス構築より前に取得する）---
    with st.sidebar:
        st.header("設定")

        method = st.selectbox(
            "Excel の変換方式",
            CONVERT_METHODS,
            help="Markdown=表形式 / CSV・TSV=区切り / JSON=行をレコード化 / HTML=色・スタイル・結合セルを保持",
        )
        rows_per_chunk = st.slider("チャンクの粒度（Excel 何行ごと）", 5, 100, ROWS_PER_CHUNK, step=5)
        top_k = st.slider("参照するドキュメント数", 1, 10, TOP_K)

        st.markdown("### 資料のアップロード")
        uploaded_files = st.file_uploader(
            "Excel / テキストを追加",
            type=["xlsx", "txt"],
            accept_multiple_files=True,
        )

    # cache_key: 方式・粒度・アップロードファイルの同一性で再構築を判定
    cache_key = (
        method,
        rows_per_chunk,
        tuple(sorted((uf.name, uf.size) for uf in (uploaded_files or []))),
    )

    # インデックス構築
    try:
        index, embeddings, docs = build_index(method, rows_per_chunk, cache_key, uploaded_files)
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
