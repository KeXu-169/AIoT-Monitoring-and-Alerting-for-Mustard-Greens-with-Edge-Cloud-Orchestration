"""
RAG: FAISS flat index + multilingual-e5-small, KET HOP voi category/keyword routing.

Ly do them category routing (theo dung goi y da nhan duoc, chinh xac hon cach
"sua tung cau chu tung chunk" truoc do): voi corpus nho (~33 chunks) va model
embedding nho (e5-small), luon co 1-2 chunk "trung tinh" ve van phong tro thanh
"nam cham" hut moi truy van khong lien quan (da do duoc bang RAGAS eval: sua
chunk A thi chunk B lai noi len thay). Giai phap dung hon: LOC THEO CHU DE
(tu khoa, deterministic) TRUOC, roi moi tim vector TRONG PHAM VI da loc -
loai bo hoan toan canh tranh giua cac chu de khac nhau, thay vi co gang lam
cho toan bo embedding space "cong bang" (rat kho voi model nho).

Neu cau hoi khong khop category nao -> fallback tim toan bo corpus (FAISS).
"""
import json
import re
import unicodedata
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS_PATH = Path(__file__).parent.parent / "data" / "knowledge_corpus.json"
INDEX_PATH = Path(__file__).parent.parent / "data" / "faiss.index"
IDMAP_PATH = Path(__file__).parent.parent / "data" / "faiss_idmap.json"
MODEL_NAME = "intfloat/multilingual-e5-small"

# Tu khoa (khong dau) de xac dinh category cua cau hoi - dung logic tuong tu
# domain gate cua chatbot nhung chia nho theo tung chu de. Neu > 1 category
# khop, gop (union) cac chunk cua tat ca category khop duoc.
CATEGORY_KEYWORDS = {
    "ph": ["ph dat", "ph"],
    "ec": ["ec"],
    "npk": ["npk", "nito", "photpho", "kali", "dam", "lan bon"],
    "watering": ["tuoi nuoc", "tuoi", "do am dat", "am dat", "thieu nuoc", "ung nuoc"],
    "temperature": ["nhiet do khong khi", "nhiet do"],
    "air_humidity": ["do am khong khi"],
    "light": ["anh sang", "nang gat", "che nang"],
    "leaf_yellow": ["la vang", "vang la", "bi vang", "la non", "nhat mau"],
    "growth_stage": ["giai doan sinh truong", "giai doan", "nay mam", "cay con"],
    "fertilizing": ["bon phan", "phan bon", "bon thuc"],
    "pest_disease": ["sau an la", "sau benh", "con sau", "ray", "oc sen", "benh cay",
                      "thung la", "la thung", "lo tren la"],
    "harvest": ["thu hoach"],
    "season": ["thoi vu", "mua vu", "vu dong xuan", "vu he"],
    "soil_prep": ["lam dat", "chuan bi dat", "chuan bi", "dat trong nen", "dat trong",
                  "cay bua", "phoi ai"],
    "seeding": ["gieo hat", "ngam hat", "u hat", "nay mam hat"],
    "planting_spacing": ["khoang cach trong", "mat do trong", "khoang cach hang"],
    "crop_rotation": ["luan canh"],
    "heavy_metal": ["kim loai nang", "cadimi", "chi", "asen"],
}

# QUAN TRONG: luat EP CUNG (deterministic, khong phai goi y embedding) - cau hoi
# hoi ve TAN SUAT (khac voi THOI DIEM trong ngay) PHAI luon co watering_02 dung
# DAU DANH SACH ket qua. Da thu nhieu cach dua vao embedding (viet lai chunk,
# tang top_k...) nhung van dao dong giua cac lan chay vi ban chat xac suat cua
# embedding ranking - luat cung nay dam bao 100%, khong con may rui.
PRIORITY_RULES = [
    (["bao lau", "tan suat", "may lan", "bao nhieu lau"], "watering_02"),
]

_model = None
_index_cache = None
_id_map_cache = None
_embeddings_cache = None  # numpy array, cung thu tu voi _id_map_cache - dung de
                          # tim vector TRONG 1 tap con (category) ma khong can FAISS


def _strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _match_categories(text: str) -> list:
    """Kiem tra tung tu trong 1 cum tu khoa co xuat hien nhu 1 TU RIENG BIET
    (word boundary) o dau do trong cau hoi, khong yeu cau lien ke dung thu tu -
    cung 1 fix da ap dung cho chat.py domain gate (tranh bo lot cau tu nhien
    chen tu khac giua cac tu khoa, vd "La BI THUNG" khong khop "thung la")."""
    q = _strip_accents(text).lower()
    matched = []
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            parts = kw.strip().split()
            if all(re.search(rf"\b{re.escape(p)}\b", q) for p in parts):
                matched.append(cat)
                break
    return matched


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def build_index():
    """Tinh embedding cho toan bo corpus, luu vao FAISS (tim toan corpus khi
    khong khop category nao) VA luu mang numpy song song (tim trong 1 subset
    category cu the). Neu ghi disk that bai, chi canh bao, khong crash."""
    global _index_cache, _id_map_cache, _embeddings_cache

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    model = _get_model()
    passages = ["passage: " + c["text"] for c in corpus]
    embeddings = model.encode(passages, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    id_map = [c["id"] for c in corpus]
    _index_cache = index
    _id_map_cache = id_map
    _embeddings_cache = embeddings

    try:
        faiss.write_index(index, str(INDEX_PATH))
        with open(IDMAP_PATH, "w", encoding="utf-8") as f:
            json.dump(id_map, f, ensure_ascii=False)
        print(f"Built index: {len(corpus)} chunks, dim={dim} (da luu disk)")
    except Exception as e:
        print(f"CANH BAO: khong the luu index ra disk ({e}). Van dung index trong RAM.")
        print(f"Built index: {len(corpus)} chunks, dim={dim} (chi trong RAM)")


def _ensure_loaded():
    global _index_cache, _id_map_cache, _embeddings_cache
    if _index_cache is not None and _embeddings_cache is not None:
        return
    build_index()  # don gian hoa: luon build lai trong RAM neu chua co embeddings_cache
                    # (embeddings numpy khong the doc lai tu file faiss.index de dung cho
                    # tim kiem subset, nen can co _embeddings_cache trong RAM it nhat 1 lan
                    # moi process - chi cham hon o lan goi dau tien trong process)


def query(text: str, top_k: int = 3) -> list:
    """Tra ve top_k chunk lien quan nhat.
    Buoc 1: xac dinh category cua cau hoi bang tu khoa (deterministic).
    Buoc 2: neu khop >=1 category -> CHI tim vector trong cac chunk thuoc
            category do (loai bo hoan toan canh tranh voi chunk khac chu de).
    Buoc 3: neu khong khop category nao -> fallback tim toan bo corpus (FAISS)."""
    _ensure_loaded()

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus_list = json.load(f)
    corpus = {c["id"]: c for c in corpus_list}

    model = _get_model()
    q_emb = model.encode(["query: " + text], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype="float32")[0]

    matched_cats = _match_categories(text)

    if matched_cats:
        candidate_indices = [i for i, cid in enumerate(_id_map_cache)
                              if corpus[cid].get("category") in matched_cats]
    else:
        candidate_indices = list(range(len(_id_map_cache)))

    if not candidate_indices:
        candidate_indices = list(range(len(_id_map_cache)))

    subset_embeddings = _embeddings_cache[candidate_indices]
    scores = subset_embeddings @ q_emb  # cosine sim (da normalize) = dot product

    # EP CUNG top_k nghiem ngat (khong con ngoai le "tra het neu category nho") -
    # viec dam bao 1 chunk cu the luon co mat (vd watering_02) da chuyen sang
    # PRIORITY_RULES (chinh xac hon, khong lam so luong ket qua dao dong).
    order = np.argsort(-scores)[:top_k]

    results = []
    for local_idx in order:
        global_idx = candidate_indices[local_idx]
        chunk_id = _id_map_cache[global_idx]
        chunk = corpus[chunk_id]
        results.append({
            "id": chunk_id,
            "text": chunk["text"],
            "source": chunk.get("source", "Khong ro nguon"),
            "category": chunk.get("category", "general"),
            "score": float(scores[local_idx]),
        })

    # Ap dung luat ep cung (PRIORITY_RULES): CHI khi category "watering" cung
    # khop (tranh truong hop "bao lau" trung voi cau hoi thu hoach "Bao lau thi
    # thu hoach..." - da quan sat thuc te bi ban nham).
    q_check = f" {_strip_accents(text).lower()} "
    if "watering" in matched_cats:
        for trigger_keywords, forced_id in PRIORITY_RULES:
            if any(kw in q_check for kw in trigger_keywords) and forced_id in corpus:
                results = [r for r in results if r["id"] != forced_id]
                forced_chunk = corpus[forced_id]
                results.insert(0, {
                    "id": forced_id,
                    "text": forced_chunk["text"],
                    "source": forced_chunk.get("source", "Khong ro nguon"),
                    "category": forced_chunk.get("category", "general"),
                    "score": 1.0,
                })
                results = results[:top_k]

    return results


if __name__ == "__main__":
    build_index()
    print("\nTest: 'Khi nao nen tuoi nuoc cho cai be xanh?'")
    for r in query("Khi nao nen tuoi nuoc cho cai be xanh?"):
        print(f"[{r['score']:.3f}] ({r['category']}) {r['id']}: {r['text'][:60]}...")
    print("\nTest: 'Anh sang qua manh co anh huong gi khong?'")
    for r in query("Anh sang qua manh co anh huong gi khong?"):
        print(f"[{r['score']:.3f}] ({r['category']}) {r['id']}: {r['text'][:60]}...")
