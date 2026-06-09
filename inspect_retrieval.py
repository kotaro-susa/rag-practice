import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).parent / ".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMB = "text-embedding-3-small"

docs = []
for p in sorted(Path("data").glob("*.txt")):
    docs.append((p.name, p.read_text(encoding="utf-8")))

texts = [t for _, t in docs]
resp = client.embeddings.create(model=EMB, input=texts)
embs = np.array([d.embedding for d in resp.data], dtype="float32")

query = "会社を辞めたいのですが、何日前までに伝える必要がありますか？"
qe = np.array(client.embeddings.create(model=EMB, input=[query]).data[0].embedding, dtype="float32")

# app uses IndexFlatL2 -> rank by L2 distance ascending
d2 = ((embs - qe) ** 2).sum(axis=1)
order = np.argsort(d2)

print("Query:", query)
print("\nRanking (L2 distance, lower = retrieved first):")
correct = "contract_termination.txt"
for rank, i in enumerate(order, 1):
    mark = "  <<< 正解(answer)" if docs[i][0] == correct else ""
    in_topk = "[top3]" if rank <= 3 else "      "
    print(f"  {rank}. {in_topk} {docs[i][0]:34s} dist={d2[i]:.4f}{mark}")

correct_rank = [r for r, i in enumerate(order, 1) if docs[i][0] == correct][0]
print(f"\n正解の順位: {correct_rank}位 ->",
      "MISS (top3外＝回答不能＝デモ成功)" if correct_rank > 3 else "HIT (top3内＝要調整)")

# --- end-to-end: top-3 で実際に gpt-5 に回答させる（app.py と同じ構成）---
TOP_K = 3
retrieved = [docs[i] for i in order[:TOP_K]]
max_chars = 1000
parts = []
for name, text in retrieved:
    t = text if len(text) <= max_chars else text[:max_chars] + "\n...(略)"
    parts.append(f"[{name}]\n{t}")
context = "\n\n---\n\n".join(parts)
system_prompt = (
    "あなたは社内ドキュメントに基づいて回答するアシスタントです。"
    "コンテキストに書かれていないことは推測せず、「分かりません」と答えてください。"
)
user_prompt = (
    f"以下は社内ドキュメントから抽出したコンテキストです。\n\n# コンテキスト\n{context}\n\n"
    f"---\n# ユーザーからの質問\n{query}\n\n"
    "---\n上記コンテキストの内容だけを根拠に、日本語で丁寧に回答してください。"
    "コンテキストに十分な情報がない場合は、その旨を正直に伝えてください。"
)
ans = client.responses.create(model="gpt-5", instructions=system_prompt, input=user_prompt)
print("\n=== top-3 で gpt-5 に聞いた結果（正解は『30日前』）===")
print("検索された3件:", [n for n, _ in retrieved])
print("回答:", ans.output_text)
