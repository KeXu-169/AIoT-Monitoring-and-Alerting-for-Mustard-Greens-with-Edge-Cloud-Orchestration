"""
LLM/RAG Chatbot - hoi dap tu do ve nong nghiep/cham soc cai be xanh,
GIONG ChatGPT nhung gioi han pham vi kien thuc trong corpus RAG.

KHONG doc du lieu sensor/GRU/LSTM/DQN - day la buoc 1 (build va test rieng)
truoc khi ghep vao AI Agent (buoc 2, dung chung RAG/LLM nhung them input he thong).

Chay: python -m chatbot.chat
"""
import re
import unicodedata

from agent.rag import query as rag_query
from agent.llm_client import call_llm_text
from chatbot.prompt_template import SYSTEM_PROMPT, build_chat_messages

# QUAN TRONG: da thu nghiem thuc te cho thay diem similarity cua RAG KHONG
# du tach biet cau hoi trong pham vi vs ngoai pham vi voi corpus nho (diem
# trong pham vi 0.849-0.893, ngoai pham vi 0.828-0.851 - chong lan gan het).
# Giai phap dang tin cay hon: loc bang TU KHOA (deterministic, khong qua AI)
# TRUOC KHI goi RAG/LLM. Neu cau hoi khong chua tu khoa nong nghiep -> chan
# ngay, khong ton compute goi RAG/LLM.
DOMAIN_KEYWORDS = [
    "cai be", "cai la", "rau cai", "cai",
    "ph dat", "ph", "ph la", "ec dat", "ec", "npk", "nito", "photpho", "kali",
    "tuoi nuoc", "tuoi", "do am dat", "am dat", "do am khong khi",
    "sau benh", "benh cay", "thu hoach", "bon phan", "phan bon",
    "sinh truong", "giai doan sinh truong", "nay mam", "cay con",
    "gieo hat", "trong cai", "cham soc cai", "nong nghiep", "nong dan",
    "dinh duong cay", "anh sang", "nhiet do khong khi",
    "la non", "dat xau", "mua lon", "thung la", "thieu nuoc", "ung nuoc",
    "trong chau", "la vang",
    "cay la", "cay dat", "cay re", "cay kho", "cay yeu", "cay khong phat trien",
]

MIN_RELEVANCE_SCORE = 0.75

WATERLOGGED_TRIGGERS = ["dat rat am", "dat qua am", "dat am uot", "dat dong nuoc", "it nang"]
# QUAN TRONG: cac cum tu duoi day PHAI la CUM HANH DONG DE XUAT ("nen bon",
# "bon them"...), KHONG duoc dung tu chu de chung chung ("bon phan", "phan bon")
# - da quan sat thuc te bug: cau tra loi CANH BAO "khong nen bon phan qua nhieu"
# van chua chu "bon phan" nen bi hieu nham la "goi y bon phan", du thuc te dang
# CANH BAO chu khong phai goi y.
POSITIVE_FERTILIZER_PATTERNS = ["nen bon", "can bon them", "bon them", "bo sung nito", "bo sung dam",
                                 "bo sung phan", "nen su dung phan", "can bon phan"]
POSITIVE_WATERING_PATTERNS = ["nen tuoi", "tuoi them", "bo sung nuoc", "tang tuoi", "can tuoi"]
NEGATION_WORDS = ["khong", "tranh", "dung ", "cham ", "ngung", "han che", "giam", "khoan", "chua nen", "qua nhieu"]
WATERLOGGED_SAFETY_NOTE = ("\n\n[CANH BAO AN TOAN TU DONG]: Ban dang mo ta dat am/ung nuoc - trong tinh "
                            "huong nay KHONG nen bon them phan (bat ky loai nao) VA KHONG nen tuoi them "
                            "nuoc, vi ca 2 deu lam nang hon tinh trang ung re. Uu tien kiem tra kha nang "
                            "thoat nuoc va doi dat rao bot truoc.")


WATERLOGGED_OVERRIDE_ANSWER = (
    "Bạn đang mô tả đất ẩm/úng nước. Trong tình huống này: KHÔNG tưới thêm nước, KHÔNG bón thêm "
    "phân (bất kỳ loại nào) - cả 2 đều làm nặng hơn tình trạng úng rễ.\n\n"
    "Ưu tiên xử lý: (1) Kiểm tra khả năng thoát nước của đất/rãnh trồng. (2) Kiểm tra rễ có dấu "
    "hiệu mềm, thối, hoặc mùi hôi không. (3) Chờ đất ráo bớt rồi mới đánh giá lại các yếu tố khác "
    "(dinh dưỡng, ánh sáng...).\n\n"
    "Nếu cần thêm thông tin cụ thể, hãy tham khảo cán bộ nông nghiệp địa phương."
)


def _has_unnegated_pattern(answer_unaccented: str, patterns: list) -> bool:
    """Kiem tra theo TUNG CAU (sentence-level) xem 1 cum tu de xuat hanh dong
    co xuat hien MA KHONG bi phu dinh/canh bao trong cung cau hay khong."""
    sentences = re.split(r'[.!?\n]', answer_unaccented)
    for sent in sentences:
        for pattern in patterns:
            if pattern in sent:
                if not any(neg in sent for neg in NEGATION_WORDS):
                    return True
    return False


def _has_same_sentence_self_contradiction(answer_unaccented: str) -> bool:
    """Kiem tra CUNG 1 CAU vua co tu chi tinh trang dat am/ung, vua co goi y
    hanh dong (bon/tuoi) KHONG bi phu dinh - bat dung truong hop model TU MAU
    THUAN trong 1 y duy nhat (vd "dat qua am... nen tuoi nuoc"). Sua bug da
    phat hien: neu kiem tra rai rac toan bai (khong rang buoc cung cau), se
    ghep nham 2 y KHONG lien quan (vd cau 1 liet ke "ung nuoc" la 1 trong 5
    nguyen nhan co the, cau 3 rieng biet noi ve bo sung Nito cho nguyen nhan
    khac hoan toan) thanh 1 "mau thuan" gia."""
    sentences = re.split(r'[.!?\n]', answer_unaccented)
    all_action_patterns = POSITIVE_FERTILIZER_PATTERNS + POSITIVE_WATERING_PATTERNS
    for sent in sentences:
        has_trigger_in_sentence = any(t in sent for t in WATERLOGGED_TRIGGERS) or "ung nuoc" in sent
        if not has_trigger_in_sentence:
            continue
        for pattern in all_action_patterns:
            if pattern in sent and not any(neg in sent for neg in NEGATION_WORDS):
                return True
    return False


def _apply_waterlog_safety_filter(answer: str, context_text: str) -> str:
    """Chan CUNG bang code (khong phu thuoc LLM co tuan thu prompt hay khong).
    2 DUONG KICH HOAT rieng biet, do do chinh xac khac nhau:
    - DUONG A (nguoi dung DA NOI RO dat am/ung trong cau hoi/lich su): day la
      tinh huong CHAC CHAN rui ro, nen kiem tra RONG (bat ky cau nao trong
      cau tra loi co goi y bon/tuoi khong phu dinh deu bi chan).
    - DUONG B (nguoi dung KHONG noi gi ve dat am, nhung model TU dua khai
      niem nay vao cau tra loi): CHI coi la nguy hiem neu tu "dat am/ung" va
      goi y hanh dong nam TRONG CUNG 1 CAU (tu mau thuan ro rang) - tranh
      ghep nham cac y KHONG lien quan nhau rai rac trong bai tra loi dai."""
    ctx = _strip_accents(context_text).lower()
    ans = _strip_accents(answer).lower()

    user_stated_waterlog = any(t in ctx for t in WATERLOGGED_TRIGGERS) or "ung nuoc" in ctx

    if user_stated_waterlog:
        has_fertilizer_suggestion = _has_unnegated_pattern(ans, POSITIVE_FERTILIZER_PATTERNS)
        has_watering_suggestion = _has_unnegated_pattern(ans, POSITIVE_WATERING_PATTERNS)
        if has_fertilizer_suggestion or has_watering_suggestion:
            return WATERLOGGED_OVERRIDE_ANSWER
    elif _has_same_sentence_self_contradiction(ans):
        return WATERLOGGED_OVERRIDE_ANSWER

    return answer


FALLBACK_ANSWER = ("Xin loi, minh chi la tro ly chuyen ve cham soc cai be xanh va khong co du lieu "
                    "de tra loi chinh xac cau hoi nay. Ban co the hoi minh ve pH, EC, NPK, tuoi nuoc, "
                    "sau benh hay cac giai doan sinh truong cua cai be xanh nhe.")


def _strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _is_in_domain(question: str) -> bool:
    """Kiem tra tung tu trong 1 cum tu khoa co XUAT HIEN nhu 1 TU RIENG BIET
    (word boundary) o dau do trong cau hoi hay khong (khong yeu cau lien ke,
    nhung PHAI la tu doc lap - tranh vd "ph" khop nham vao trong "phap").
    Sua bug: cau tu nhien thuong chen tu khac giua cac tu khoa (vd "La BI
    THUNG nhieu lo" khong khop chinh xac cum "thung la" theo thu tu, nhung
    "thung" va "la" deu co mat trong cau nhu 2 tu rieng biet)."""
    q = _strip_accents(question).lower()
    for kw in DOMAIN_KEYWORDS:
        parts = kw.strip().split()
        if all(re.search(rf"\b{re.escape(part)}\b", q) for part in parts):
            return True
    return False


def _build_context_text(question: str, history: list) -> str:
    """Ghep cau hoi hien tai voi 1-2 luot NGUOI DUNG gan nhat (khong lay luot
    bot) de dung cho domain-gate va RAG query - sua bug: cau tra loi ngan gon
    kieu "Vang bat dau tu la gia phia duoi." (tra loi lai cau hoi cua bot)
    khong tu no chua tu khoa nong nghiep, bi domain gate tu choi oan du ca
    cuoc hoi thoai dang ve dung chu de cai be xanh."""
    recent_user_turns = [m["content"] for m in history[-6:] if m["role"] == "user"]
    combined = " ".join(recent_user_turns[-3:] + [question])
    return combined


def ask(question: str, history: list) -> tuple[str, list]:
    context_text = _build_context_text(question, history)

    if not _is_in_domain(context_text):
        return FALLBACK_ANSWER, []

    rag_context = rag_query(context_text, top_k=3)
    top_score = rag_context[0]["score"] if rag_context else 0.0

    if top_score < MIN_RELEVANCE_SCORE:
        return FALLBACK_ANSWER, []

    messages = build_chat_messages(question, rag_context, history)
    answer = call_llm_text(SYSTEM_PROMPT, messages, temperature=0.0)
    answer = _apply_waterlog_safety_filter(answer, context_text)
    return answer, rag_context


def main():
    print("=== Chatbot LLM/RAG - Hoi dap ve cham soc cai be xanh ===")
    print("Go cau hoi, go 'q' de thoat.\n")

    history = []
    while True:
        question = input("Ban hoi: ").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue

        answer, rag_context = ask(question, history)

        print(f"\nChatbot: {answer}")
        if rag_context:
            sources = sorted(set(c["source"] for c in rag_context))
            print("[Nguon tham khao:]")
            for s in sources:
                print(f"  - {s}")
        print()

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
