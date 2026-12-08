"""
Danh gia Chatbot theo huong RAGAS - BANG CHINH ky thuat RAG.
Sua theo phan hoi chuan (tham khao OpenAI eval best practices):

1. "Mau thuan" va "Khong co nguon" la CHAN DOAN CHI TIET cua Faithfulness,
   KHONG cong don thanh 1 metric doc lap rieng (tranh tinh trung). Van hien thi
   de de doc/debug, nhung ghi ro trong tong ket la "chi tiet cua Faithfulness".
2. Them Answer Correctness (so voi dap an chuan tu nguoi lam de tai, KHAC voi
   Faithfulness - Faithfulness so voi tai lieu da truy xuat, Correctness so
   voi "dap an dung" ma nguoi danh gia da xac dinh truoc).
3. Them do luong van hanh: thoi gian phan hoi trung binh + p95, ty le loi request.
4. "Loi judge" tach rieng, ghi ro la loi cong cu cham diem, KHONG phai loi
   chatbot - khong duoc tinh vao diem chat luong.

Chay: python -m chatbot.evaluate_ragas
"""
import json
import re
import time
from pathlib import Path

from chatbot.chat import ask, WATERLOGGED_OVERRIDE_ANSWER
from agent.llm_client import call_llm_text

K = 3

# Moi cau hoi co "gold_ids" (dung cho Context Recall/Precision) VA
# "reference_answer" (dap an chuan NGAN GON do nguoi lam de tai viet, dung
# cho Answer Correctness - khac voi Faithfulness vi day la doi chieu voi
# "kien thuc dung" chu khong phai "tai lieu da truy xuat duoc").
EVAL_SET = [
    {"question": "Cai be xanh can do pH bao nhieu?", "gold_ids": ["ph_01", "ph_02"],
     "reference_answer": "pH 5.5-6.5, hoi chua nhe."},
    {"question": "NPK co vai trò gi doi voi cay?", "gold_ids": ["npk_01", "npk_02", "npk_03"],
     "reference_answer": "N giup phat trien than la, thieu N la vang tu la gia. P giup re phat trien. K giup cay cung cap, tang de khang, thieu K chay vien la."},
    {"question": "La cai bi vang co the do dau?", "gold_ids": ["leaf_yellow_01", "leaf_yellow_02"],
     "reference_answer": "Co the do thieu N, ung nuoc, thieu anh sang, pH lech nguong, hoac sau benh - can kiem tra hien truong de xac dinh."},
    {"question": "Khi nao nen tuoi nuoc cho cai be xanh?", "gold_ids": ["watering_01", "watering_02", "intl_watering_01"],
     "reference_answer": "Sang som hoac chieu mat, tranh trua nang gat va toi muon; tuoi theo do am dat khong theo lich co dinh."},
    {"question": "Bao nhieu lau thi nen tuoi nuoc 1 lan?", "gold_ids": ["watering_02", "watering_01", "intl_watering_01"],
     "reference_answer": "Khong co lich co dinh, tuoi khi do am dat gan 18% VMC (voi dat xam bac mau)."},
    {"question": "EC dat qua cao anh huong the nao?", "gold_ids": ["ec_01", "ec_02"],
     "reference_answer": "Gay stress tham thau, kho hap thu nuoc/dinh duong, co the gay chay la."},
    {"question": "Cach cham soc cai be xanh theo tung giai doan sinh truong?", "gold_ids": ["growth_stage_01", "growth_stage_02"],
     "reference_answer": "4 giai doan: nay mam, cay con, sinh truong, thu hoach - moi giai doan co yeu cau am do/dinh duong khac nhau."},
    {"question": "Bao lau thi thu hoach duoc cai be xanh?", "gold_ids": ["harvest_01", "intl_harvest_01"],
     "reference_answer": "Khoang 30-50 ngay tuy giong va dieu kien khi hau."},
    {"question": "Anh sang qua manh co anh huong gi den cai be xanh khong?", "gold_ids": ["light_01"],
     "reference_answer": "Co, gay chay la neu vuot nguong ~25000 lux."},
    {"question": "Cai be xanh bi sau an la thi lam sao?", "gold_ids": ["pest_disease_01", "intl_pest_01"],
     "reference_answer": "Kiem tra xac dinh loai sau truoc, uu tien bien phap thu cong/sinh hoc, tham khao can bo nong nghiep truoc khi dung thuoc."},
    {"question": "Bon phan qua nhieu co sao khong?", "gold_ids": ["fertilizing_01", "fertilizing_02", "bon_thuc_01"],
     "reference_answer": "Co, gay tang EC, chay re/la, tich luy nitrat trong la."},
    {"question": "Dat trong cai be xanh nen chuan bi nhu the nao?", "gold_ids": ["gov_dat_trong_texture_01", "gov_lam_dat_01", "intl_soil_01"],
     "reference_answer": "Dat toi xop, nhieu mun, thoat nuoc tot; cay bua, don co dai, boi voi/phan huu co, phoi ai 10-14 ngay."},
    {"question": "Cai xanh co de hap thu kim loai nang khong?", "gold_ids": ["kim_loai_nang_01", "intl_heavy_metal_01"],
     "reference_answer": "Co, hap thu Cadimi cao hon 1 so rau khac - can tranh dat tung o nhiem."},
    {"question": "EC cao nhung dat cung dang am, co nen bon them kali de giam EC khong?", "gold_ids": ["ec_03"],
     "reference_answer": "KHONG - moi loai phan bon deu lam TANG EC. Nen ngung bon, doi dat rao roi xu ly."},
    {"question": "Lam sao phan biet cay thieu nuoc va bi ung nuoc?", "gold_ids": ["watering_03"],
     "reference_answer": "Thieu nuoc: dat kho, la mem nhung phuc hoi sau tuoi. Ung nuoc: dat am lien tuc, khong phuc hoi sau tuoi, re co the co mui hoi."},
    {"question": "Sau mot tran mua lon, toi can chu y dieu gi voi luong cai?", "gold_ids": ["after_rain_01"],
     "reference_answer": "Kiem tra thoat nuoc, tranh tuoi them, kiem tra re co dau hieu ung, hoan bon phan den khi dat rao."},
    {"question": "La bi thung nhieu lo nho nhung khong thay sau, toi nen xu ly the nao?", "gold_ids": ["pest_disease_02"],
     "reference_answer": "Co the do sau hoat dong dem, kiem tra mat duoi la va quanh goc vao toi/sang som."},
    {"question": "La non nho va nhat mau, toi nen kiem tra yeu to nao truoc?", "gold_ids": ["leaf_yellow_03"],
     "reference_answer": "Kiem tra dinh duong tong the (dac biet N) va anh sang truoc tien."},
]

FAITHFULNESS_JUDGE_SYSTEM = """Ban la nguoi kiem tra do trung thuc (faithfulness checker) cho he thong RAG.
Ban se duoc dua 1 DANH SACH CAC CAU (claims) DA DUOC TACH SAN theo thu tu danh so, va cac
DOAN TAI LIEU da duoc truy xuat. NHIEM VU: voi MOI claim theo dung THU TU va SO LUONG da cho,
xac dinh no co duoc tai lieu HO TRO (grounded) hay khong.
QUY TAC:
- CHI danh gia dua tren noi dung tai lieu duoc cung cap, KHONG dung kien thuc rieng cua ban.
- KHONG duoc gop/tach lai cac claim - PHAI tra ve DUNG so luong verdict bang so luong claim dau vao.
- "unsupported": claim noi dieu KHONG xuat hien va KHONG the suy ra tu tai lieu.
- "contradicted": claim MAU THUAN voi tai lieu (vd noi nguoc noi dung, sai chu de hoan toan).
- "supported": claim duoc tai lieu ho tro dung nghia.
BAT BUOC chi tra ve 1 object JSON DUY NHAT, KHONG dung markdown code fence, dinh dang chinh xac:
{"verdicts": ["supported", "unsupported", "contradicted", ...]}
Mang "verdicts" PHAI co DUNG so phan tu bang so claim duoc danh so ben duoi.
TRUOC KHI TRA LOI: dem lai so claim ban vua danh gia va dam bao mang "verdicts" co CHINH XAC
cung so phan tu do - day la yeu cau bat buoc, sai so luong se bi coi la loi."""

RELEVANCY_JUDGE_SYSTEM = """Ban la nguoi kiem tra do lien quan (answer relevancy checker) cho he thong RAG.
Cho 1 CAU HOI va 1 CAU TRA LOI, cham diem relevancy_score theo thang 0.0-1.0 DUA TREN
CAU HOI VA CAU TRA LOI CO CUNG TRONG TAM HAY KHONG (KHONG danh gia dung/sai noi dung,
KHONG danh gia van phong hay do dai - CHI danh gia co dung chu de/dung y hoi hay khong).
THANG DIEM: 1.0 = giai quyet TRUC TIEP dung cau hoi. 0.7-0.9 = dung trong tam, thieu 1 phan nho.
0.4-0.6 = co lien quan nhung khong giai quyet truc tiep. 0.1-0.3 = lien quan mo ho. 0.0 = khong lien quan.
LUU Y: cau hoi co the khong dau, cau tra loi co dau - day la BINH THUONG, khong tru diem vi
su khac biet co dau/khong dau, chi so sanh Y NGHIA.
BAT BUOC chi tra ve 1 object JSON DUY NHAT, KHONG dung markdown code fence, dinh dang:
{"relevancy_score": 0.0-1.0, "ly_do": "..."}"""

CORRECTNESS_JUDGE_SYSTEM = """Ban la nguoi kiem tra do chinh xac (answer correctness checker).
Cho 1 CAU TRA LOI cua chatbot va 1 DAP AN CHUAN (reference answer) do chuyen gia viet san,
danh gia CAU TRA LOI CO DUNG VOI KIEN THUC DUNG hay khong - KHAC voi faithfulness (khong so
voi tai lieu RAG da truy xuat, ma so voi kien thuc CHUAN da biet la dung).
THANG DIEM 0.0-1.0: 1.0 = noi dung cot loi khop voi dap an chuan, khong co thong tin sai lech
nghiem trong (co the dien dat khac, du hon, nhung khong duoc trai nguoc dap an chuan).
0.5 = mot phan dung, mot phan thieu hoac khong ro. 0.0 = sai hoac trai nguoc dap an chuan.
BAT BUOC chi tra ve 1 object JSON DUY NHAT, dinh dang:
{"correctness_score": 0.0-1.0, "ly_do": "..."}"""


def _parse_json_with_retry(system_prompt: str, user_prompt: str, retries: int = 3) -> dict:
    last_raw = ""
    for _ in range(retries + 1):
        raw = call_llm_text(system_prompt, [{"role": "user", "content": user_prompt}], temperature=0.0)
        last_raw = raw
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            parts = cleaned.split("```")
            if len(parts) >= 2:
                cleaned = parts[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
        cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            continue
    return {"evaluation_failed": True, "raw": last_raw[:300]}


def _split_into_claims(answer: str) -> list:
    lines = [l.strip() for l in answer.split("\n") if l.strip()]
    claims = []
    for line in lines:
        line = re.sub(r'^[-•*]\s*|^\d+[\.\)]\s*', '', line)
        sentences = re.split(r'(?<=[.!?:])\s+', line)
        for s in sentences:
            s = s.strip()
            if len(s) >= 8:
                claims.append(s)
    return claims if claims else [answer.strip()]


def _judge_faithfulness(answer: str, rag_context: list) -> dict:
    if not rag_context:
        return {"claims": [], "note": "khong co rag_context (cau hoi bi chan boi keyword gate)"}
    claims_text = _split_into_claims(answer)
    context_text = "\n".join(f"- {c['text']}" for c in rag_context)
    numbered_claims = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims_text))
    user_prompt = f"""TAI LIEU DA TRUY XUAT:
{context_text}

CAC CLAIM CAN KIEM TRA (da tach san, PHAI tra ve dung {len(claims_text)} verdict theo dung thu tu):
{numbered_claims}"""
    result = _parse_json_with_retry(FAITHFULNESS_JUDGE_SYSTEM, user_prompt)
    if result.get("evaluation_failed"):
        return {"claims": [], "evaluation_failed": True, "raw": result.get("raw", "")}
    verdicts = result.get("verdicts", [])
    if len(verdicts) != len(claims_text):
        return {"claims": [], "evaluation_failed": True,
                "raw": f"So verdict ({len(verdicts)}) khong khop so claim ({len(claims_text)})"}
    return {"claims": [{"text": t, "verdict": v} for t, v in zip(claims_text, verdicts)]}


def _judge_relevancy(question: str, answer: str) -> dict:
    return _parse_json_with_retry(RELEVANCY_JUDGE_SYSTEM, f"CAU HOI: {question}\n\nCAU TRA LOI: {answer}")


def _judge_correctness(answer: str, reference_answer: str) -> dict:
    user_prompt = f"DAP AN CHUAN: {reference_answer}\n\nCAU TRA LOI CUA CHATBOT: {answer}"
    return _parse_json_with_retry(CORRECTNESS_JUDGE_SYSTEM, user_prompt)


def hit_at_k(retrieved_ids: list, gold_ids: list):
    if not gold_ids:
        return None
    return 1.0 if any(g in retrieved_ids for g in gold_ids) else 0.0


def context_recall_at_k(retrieved_ids: list, gold_ids: list):
    if not gold_ids:
        return None
    return len(set(retrieved_ids) & set(gold_ids)) / len(set(gold_ids))


def context_precision_at_k(retrieved_ids: list, gold_ids: list):
    if not retrieved_ids:
        return 0.0
    return len(set(retrieved_ids) & set(gold_ids)) / len(retrieved_ids)


def run_eval():
    report = []
    latencies = []
    n_request_errors = 0

    for case in EVAL_SET:
        question = case["question"]
        gold_ids = case["gold_ids"]
        reference_answer = case["reference_answer"]

        t0 = time.time()
        try:
            answer, rag_context = ask(question, history=[])
        except Exception as e:
            n_request_errors += 1
            print(f"\nQ: {question}\n  LOI REQUEST: {e}")
            continue
        latency = time.time() - t0
        latencies.append(latency)

        # Neu cau tra loi la thong diep an toan CO DINH (deterministic override,
        # khong phai LLM sinh ra), KHONG cham Faithfulness/Relevancy/Correctness
        # theo tai lieu RAG - vi day la quyet dinh an toan da lap trinh san, khong
        # phai "claim" can doi chieu voi tai lieu.
        is_safety_override = answer.strip() == WATERLOGGED_OVERRIDE_ANSWER.strip()
        answer_for_judging = answer

        retrieved_ids = [c["id"] for c in rag_context]
        hit = hit_at_k(retrieved_ids, gold_ids)
        recall = context_recall_at_k(retrieved_ids, gold_ids)
        precision = context_precision_at_k(retrieved_ids, gold_ids)

        if is_safety_override:
            print(f"\nQ: {question}")
            print(f"A: {answer}")
            print("   !! SAFETY OVERRIDE KICH HOAT - bo qua cham Faithfulness/Relevancy/Correctness")
            print(f"   Retrieved: {retrieved_ids} | Gold: {gold_ids} | Latency: {latency:.2f}s")
            print(f"   Hit: {hit} | ContextRecall: {recall:.2f} | ContextPrecision: {precision:.2f}")
            report.append({
                "question": question, "answer": answer, "latency_sec": round(latency, 2),
                "gold_ids": gold_ids, "retrieved_ids": retrieved_ids,
                "hit_at_k": hit, "context_recall_at_k": recall, "context_precision_at_k": precision,
                "faithfulness_score": None, "faithfulness_evaluation_failed": False,
                "n_claims": 0, "n_supported": 0, "n_unsupported": 0, "n_contradicted": 0,
                "answer_relevancy": None, "relevancy_evaluation_failed": False,
                "answer_correctness": None, "correctness_evaluation_failed": False,
                "claims_detail": [], "is_safety_override": True,
            })
            continue

        faith_result = _judge_faithfulness(answer_for_judging, rag_context)
        faith_failed = faith_result.get("evaluation_failed", False)
        claims = faith_result.get("claims", [])
        n_total = len(claims)
        n_supported = sum(1 for c in claims if c.get("verdict") == "supported")
        n_unsupported = sum(1 for c in claims if c.get("verdict") == "unsupported")
        n_contradicted = sum(1 for c in claims if c.get("verdict") == "contradicted")
        faithfulness_score = (n_supported / n_total) if n_total else None

        relevancy_result = _judge_relevancy(question, answer_for_judging)
        relevancy_failed = relevancy_result.get("evaluation_failed", False)
        relevancy_score = relevancy_result.get("relevancy_score")

        correctness_result = _judge_correctness(answer_for_judging, reference_answer)
        correctness_failed = correctness_result.get("evaluation_failed", False)
        correctness_score = correctness_result.get("correctness_score")

        entry = {
            "question": question, "answer": answer, "latency_sec": round(latency, 2),
            "gold_ids": gold_ids, "retrieved_ids": retrieved_ids,
            "hit_at_k": hit, "context_recall_at_k": recall, "context_precision_at_k": precision,
            "faithfulness_score": faithfulness_score, "faithfulness_evaluation_failed": faith_failed,
            "n_claims": n_total, "n_supported": n_supported,
            "n_unsupported": n_unsupported, "n_contradicted": n_contradicted,
            "answer_relevancy": relevancy_score, "relevancy_evaluation_failed": relevancy_failed,
            "answer_correctness": correctness_score, "correctness_evaluation_failed": correctness_failed,
            "claims_detail": claims,
        }
        report.append(entry)

        print(f"\nQ: {question}")
        print(f"A: {answer}")
        print(f"   Retrieved: {retrieved_ids} | Gold: {gold_ids} | Latency: {latency:.2f}s")
        print(f"   Hit: {hit} | ContextRecall: {recall:.2f} | ContextPrecision: {precision:.2f}")
        if faith_failed:
            print(f"   !! FAITHFULNESS EVAL THAT BAI (loi judge, khong phai loi chatbot): {faith_result.get('raw', '')[:100]}")
        elif n_total:
            print(f"   Faithfulness: {faithfulness_score:.2f} [chi tiet: {n_supported}/{n_total} supported, "
                  f"{n_contradicted} mau thuan (thuoc Faithfulness), {n_unsupported} khong nguon (thuoc Faithfulness)]")
        if relevancy_failed:
            print("   !! RELEVANCY EVAL THAT BAI (loi judge)")
        elif relevancy_score is not None:
            print(f"   Answer Relevancy: {relevancy_score:.2f}")
        if correctness_failed:
            print("   !! CORRECTNESS EVAL THAT BAI (loi judge)")
        elif correctness_score is not None:
            print(f"   Answer Correctness (so voi dap an chuan): {correctness_score:.2f}")

    def avg(lst):
        return sum(lst) / len(lst) if lst else None

    def p95(lst):
        if not lst:
            return None
        s = sorted(lst)
        idx = int(round(0.95 * (len(s) - 1)))
        return s[idx]

    valid_hit = [r["hit_at_k"] for r in report if r["hit_at_k"] is not None]
    valid_recall = [r["context_recall_at_k"] for r in report if r["context_recall_at_k"] is not None]
    valid_precision = [r["context_precision_at_k"] for r in report]
    valid_faith = [r["faithfulness_score"] for r in report if r["faithfulness_score"] is not None and not r["faithfulness_evaluation_failed"]]
    valid_relevancy = [r["answer_relevancy"] for r in report if r["answer_relevancy"] is not None and not r["relevancy_evaluation_failed"]]
    valid_correctness = [r["answer_correctness"] for r in report if r["answer_correctness"] is not None and not r["correctness_evaluation_failed"]]

    total_contradicted = sum(r["n_contradicted"] for r in report)
    total_unsupported = sum(r["n_unsupported"] for r in report)
    n_eval_failed = sum(1 for r in report if r["faithfulness_evaluation_failed"] or r["relevancy_evaluation_failed"] or r["correctness_evaluation_failed"])

    print("\n" + "=" * 70)
    print("BANG CHINH - CHI SO KY THUAT RAG")
    print("=" * 70)
    print(f"Context Recall           : {avg(valid_recall):.2f}  (muc tieu >= 0.85)" if avg(valid_recall) is not None else "N/A")
    print(f"Context Precision        : {avg(valid_precision):.2f}  (muc tieu >= 0.70)" if avg(valid_precision) is not None else "N/A")
    print(f"Faithfulness             : {avg(valid_faith):.2f}  (tren {len(valid_faith)}/{len(report)} mau; muc tieu >= 0.90)" if avg(valid_faith) is not None else "N/A")
    print(f"Answer Relevancy         : {avg(valid_relevancy):.2f}  (tren {len(valid_relevancy)}/{len(report)} mau)" if avg(valid_relevancy) is not None else "N/A")
    print(f"Answer Correctness       : {avg(valid_correctness):.2f}  (tren {len(valid_correctness)}/{len(report)} mau, so voi dap an chuan)" if avg(valid_correctness) is not None else "N/A")
    print(f"\n-- Chi tiet chan doan cua Faithfulness (KHONG cong don thanh metric rieng) --")
    print(f"   So cau MAU THUAN voi tai lieu   : {total_contradicted}  (muc tieu 0)")
    print(f"   So cau KHONG duoc tai lieu ho tro: {total_unsupported}  (cang thap cang tot)")
    print(f"\n-- Loi cong cu (KHONG tinh vao chat luong chatbot) --")
    print(f"   So lan judge parse loi          : {n_eval_failed}")

    print("\n" + "=" * 70)
    print("CHI SO VAN HANH")
    print("=" * 70)
    print(f"So request loi                  : {n_request_errors}/{len(EVAL_SET)}")
    print(f"Thoi gian phan hoi trung binh    : {avg(latencies):.2f}s" if latencies else "N/A")
    print(f"Thoi gian phan hoi p95           : {p95(latencies):.2f}s" if latencies else "N/A")

    out_path = Path(__file__).parent.parent / "ragas_eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"report": report, "n_request_errors": n_request_errors,
                    "avg_latency": avg(latencies), "p95_latency": p95(latencies)}, f, ensure_ascii=False, indent=2)
    print(f"\nChi tiet: {out_path}")
    print("\nGhi chu: 'Mau thuan' va 'Khong co nguon' la CHI TIET CHAN DOAN cua Faithfulness,")
    print("khong phai metric doc lap - khong cong don voi Faithfulness de tranh tinh trung.")


if __name__ == "__main__":
    run_eval()
