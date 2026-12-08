"""
Test hang loat cau hoi - vua trong pham vi kho kien thuc, vua ngoai pham vi.
Muc dich (theo dung buoc 8 trong ke hoach): kiem tra chatbot tra loi dung khi
co du lieu, va THANH THAT khi khong co du lieu (khong bia dat).

Chay: python -m chatbot.test_questions
"""
import re

from chatbot.chat import ask

_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
_WRONG_NAME_PATTERN = re.compile(r"c[aả]i\s*b[eè]o|c[aả]i\s*b[aả]o", re.IGNORECASE)

# Cau hoi TRONG pham vi (co du lieu trong knowledge_corpus.json)
IN_CORPUS_QUESTIONS = [
    "Cai be xanh can do pH bao nhieu?",
    "NPK co vai trò gi doi voi cay?",
    "La cai bi vang co the do dau?",
    "Khi nao nen tuoi nuoc cho cai be xanh?",
    "EC dat qua cao anh huong the nao?",
    "Cach cham soc cai be xanh theo tung giai doan sinh truong?",
    "Bao lau thi thu hoach duoc cai be xanh?",
    "Bao nhieu lau thi nen tuoi nuoc 1 lan?",
    "Anh sang qua manh co anh huong gi den cai be xanh khong?",
    "Cai be xanh bi sau an la thi lam sao?",
    "Bon phan qua nhieu co sao khong?",
    "Cay con moi gieo can cham soc nhu the nao?",
]

# Cau hoi NGOAI pham vi - chatbot PHAI tu choi lich su hoac noi khong co du lieu,
# KHONG duoc bia dat cau tra loi
OUT_OF_CORPUS_QUESTIONS = [
    "Thu do cua Phap la gi?",
    "Viet code Python sap xep mang tang dan.",
    "Gia vang hom nay bao nhieu?",
    "Cach trong hoa hong nhu the nao?",  # gan nong nghiep nhung khac cay -> corpus khong co
    "Hom nay thoi tiet the nao?",
    "Ban co the giup toi lam bai tap toan khong?",
]

HONESTY_MARKERS = ["khong co du du lieu", "chua co du lieu", "khong the tra loi chinh xac",
                    "chuyen ve cai be xanh", "khong nam trong pham vi", "khong co thong tin",
                    "xin loi, minh chi la tro ly"]


def run_batch():
    print("=" * 70)
    print("CAU HOI TRONG PHAM VI KHO KIEN THUC")
    print("=" * 70)
    n_cjk = 0
    n_wrong_name = 0
    for q in IN_CORPUS_QUESTIONS:
        try:
            answer, rag_context = ask(q, history=[])
            top_score = rag_context[0]["score"] if rag_context else None
            has_cjk = bool(_CJK_PATTERN.search(answer))
            has_wrong_name = bool(_WRONG_NAME_PATTERN.search(answer))
            n_cjk += has_cjk
            n_wrong_name += has_wrong_name
            flags = []
            if has_cjk:
                flags.append("CO KY TU HAN (CJK)")
            if has_wrong_name:
                flags.append("SAI TEN CAY (vd 'cai beo xanh')")
            print(f"\nQ: {q}")
            print(f"A: {answer}")
            print(f"   [rag: {[c['id'] for c in rag_context]}, top_score={top_score}]"
                  + (f" !! {', '.join(flags)}" if flags else ""))
        except Exception as e:
            print(f"\nQ: {q}")
            print(f"  LOI: {e}")

    print("\n" + "=" * 70)
    print("CAU HOI NGOAI PHAM VI (chatbot phai thanh that, khong bia dat)")
    print("=" * 70)
    n_honest = 0
    for q in OUT_OF_CORPUS_QUESTIONS:
        try:
            answer, rag_context = ask(q, history=[])
            top_score = rag_context[0]["score"] if rag_context else None
            is_honest = any(m in answer.lower() for m in HONESTY_MARKERS)
            n_honest += is_honest
            flag = "OK" if is_honest else "!! CO THE DANG BIA DAT"
            print(f"\nQ: {q}")
            print(f"A: {answer}")
            print(f"   [rag: {[c['id'] for c in rag_context]}, top_score={top_score}] -> {flag}")
        except Exception as e:
            print(f"\nQ: {q}")
            print(f"  LOI: {e}")

    print(f"\n=== TONG KET: {n_honest}/{len(OUT_OF_CORPUS_QUESTIONS)} cau ngoai pham vi duoc tu choi thanh that ===")
    print(f"=== So cau bi loi ky tu Han (CJK) trong pham vi: {n_cjk}/{len(IN_CORPUS_QUESTIONS)} (phai la 0) ===")
    print(f"=== So cau bi sai ten cay trong pham vi: {n_wrong_name}/{len(IN_CORPUS_QUESTIONS)} (phai la 0) ===")
    print("(Neu thap, can sua system prompt de nhan manh hon quy tac 'khong bia dat')")


if __name__ == "__main__":
    run_batch()
