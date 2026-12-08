# Agent + RAG (P2)

## Kien truc: 2 phan tach rieng
1. **Chatbot** (`chatbot/`) - hoi dap tu do ve nong nghiep/cai be xanh, giong ChatGPT.
   KHONG doc du lieu sensor/GRU/LSTM/DQN. Build va test truoc.
2. **Agent** (`agent/`) - phan tich du lieu he thong (sensor + GRU + LSTM + threshold + DQN),
   tai su dung CUNG RAG + LLM client voi Chatbot nhung prompt/input khac. Build sau,
   dua tren nen da test o Chatbot.

## Nguon tai lieu cho RAG (quan trong khi bao ve khoa luan)
`data/knowledge_corpus.json` co 26 doan, moi doan co field `source` ghi ro xuat xu:
- **6 doan trich tu nguon that** (co the dan link khi hoi dap voi hoi dong):
  - So NN&PTNT Ha Tinh - Trang Nong thon moi (nongthonmoi.hatinh.gov.vn) - nguon .gov.vn
  - Farmvina Nong Nghiep (nongnghiep.farmvina.com)
  - Nongphu.net
- **Con lai la tong hop kien thuc nong hoc pho thong** (ghi ro "khong trich nguon cu the")
  - vd cac quy tac pH/EC/NPK co ban - day la kien thuc pho bien trong nganh, khong gan voi
    1 nguon cu the, nhung NEN doi chieu lai voi tai lieu khoa hoc/giao trinh chinh thuc
    truoc khi bao ve (vd giao trinh Nong hoc, TCVN ve dat, hoac cac bai bao khoa hoc ve
    Brassica juncea) de tang do tin cay.
- **3 doan la thiet ke rieng cua de tai** (npk_03 - phuong phap calibration cam bien;
  neu con dqn_01/lstm_01/gru_01 trong cac ban truoc - da bo khoi corpus nay vi khong
  phu hop noi dung hoi dap nong dan, chi dung cho Agent).

Khi chat, `chatbot/chat.py` in ra nguon tham khao thuc su duoc dung cho moi cau tra loi -
dung tinh nang nay de demo truc tiep cho hoi dong neu duoc hoi "tai lieu lay tu dau".

**Khuyen nghi truoc khi bao ve:** doi chieu lai cac nguong pH/EC/NPK da dung (pH 5.8-6.3,
EC 0.5-2.0 mS/cm...) voi tai lieu khoa hoc cu the - kiem tra xem cong viec truoc do cua ban
(threshold.json knowledge base, thang 7/2026) co trich dan nguon nao chua, vi day la so lieu
quan trong nhat trong khoa luan va nen co nguon dang tin cay ro rang.


```
python -m chatbot.chat              # chat tuong tac, nhieu luot
python -m chatbot.test_questions    # test hang loat: cau hoi trong + ngoai pham vi
```
`chatbot/test_questions.py` kiem tra 2 dieu: (1) cau hoi trong pham vi co tra loi dung,
bam RAG khong; (2) cau hoi ngoai pham vi (thu do Phap, gia vang...) chatbot co THANH THAT
tu choi thay vi bia dat khong - in ra ty le "thanh that" cuoi cung.

## AI Agent (buoc 2 - lam sau, khi Chatbot da on)


```
pip install -r requirements.txt --break-system-packages
ollama pull qwen2.5:1.5b-instruct
ollama serve &              # neu Ollama chua chay san nhu service

python -m agent.rag         # build FAISS index lan dau (~120MB model download)
python main.py              # chay thu 1 case
python eval.py              # chay eval nhieu case + tu cham
```

Neu Ollama chay o may/container khac voi code Agent:
```
export OLLAMA_HOST=http://<ollama-server-ip>:11434
```

## Truoc khi dung
1. `data/threshold.json` da don gian hoa - flat, khong chia giai doan sinh truong
   (xem file mau, sua so lieu theo dat xam bac mau cua ban la du, khong can tim tai lieu
   rieng cho tung giai doan Germination/Seedling/Vegetative/Harvest).
2. Bo sung/them doan trong `data/knowledge_corpus.json` neu can (giu 100-300 tu/doan).
3. Xoa `data/faiss.index` + `data/faiss_idmap.json` moi khi sua corpus roi chay lai `build_index()`.

## Test rieng Agent (truoc khi tich hop GRU/LSTM/DQN that)
```
python interactive_test.py
```
Chon preset co san (EC vuot nguong, Healthy, Critical, pH sensor loi) hoac tu dan JSON,
xem ngay response cua LLM. Dung de kiem tra chat luong/van phong ma khong can chay
lai toan bo eval.py.

## Demo mo phong toan bo pipeline (du lieu ao, chua co GRU/LSTM/DQN that)
```
python simulate_demo.py
```
Sinh 12 chu ky du lieu gia lap (do am dat giam dan do khong tuoi, EC tang dan),
tu tinh GRU/LSTM/DQN bang rule-based don gian (KHONG phai model that - chi de
co dau vao hop ly cho Agent), chay Agent tung chu ky, in bang timeline + luu
`simulate_trace.json` (co day du explanation/suggestion tung chu ky).
Dung de xem "he thong hoat dong nhu the nao qua thoi gian" truoc khi co du lieu
that tu RPi 5 + model that.

## Category routing (quan trong - sua bug retrieval)
Sau khi phat hien qua RAGAS eval rang cach "sua tung cau chu cua chunk" (them cau hoi mau
vao dau chunk) chi lam nam cham chuyen tu chunk nay sang chunk khac, da doi sang **category
routing**: moi chunk co field `category` (18 category: ph, ec, npk, watering, light,
leaf_yellow, growth_stage, fertilizing, pest_disease, harvest, season, soil_prep, seeding,
planting_spacing, crop_rotation, heavy_metal, temperature, air_humidity). Khi co cau hoi,
`agent/rag.py` xac dinh category bang tu khoa (deterministic, khong qua embedding) TRUOC,
chi tim vector search TRONG PHAM VI cac chunk cung category - loai bo hoan toan canh tranh
giua cac chu de khac nhau. Neu khong khop category nao, fallback tim toan bo corpus (FAISS).


```
python -m chatbot.evaluate_ragas
```
Khac voi eval don gian o `test_questions.py` (chi check tu khoa/CJK/ten cay), script nay do
2 chi so chuan cua nganh RAG:
- **Recall@k**: cau tra loi co lay dung doan tai lieu ky vong khong (tu dong, khong can LLM).
- **Faithfulness**: tach cau tra loi thanh tung cau, dung LLM-as-judge kiem tra TUNG CAU co duoc
  CHINH cac doan tai lieu da truy xuat ho tro khong (khong phai "AI cham theo hieu biet chung" -
  day la diem quan trong ban de cap: so voi tai lieu cu the thuyet phuc hon).
Ket qua luu `ragas_eval_results.json`, co chi tiet tung "claim" (cau) va verdict
(supported/unsupported/contradicted).


Tu dong kiem tra 3 test case (Warning/Healthy/Critical):
- JSON output co hop le, du field khong
- `risk_level` Agent tra ve co KHOP voi severity dau vao khong (Agent khong duoc tu doi ket qua GRU)
- Suggestion co dinh tu khoa dieu khien ("mo van", "bat may bom"...) khong - PHAI la 0 vi pham
- Latency tung request
Ket qua luu `eval_results.json`. Phan van phong/chat luong giai thich thi doc output va tu cham
theo rubric in cuoi script (khong the tu dong hoa het duoc, can nguoi doc).

## File map
- `agent/threshold_lookup.py` - tool 1: tra threshold.json truc tiep (khong embedding)
- `agent/rag.py` - tool 2: FAISS + multilingual-e5-small, top-3 retrieval
- `agent/prompt_template.py` - build system+user prompt, ep JSON schema
- `agent/llm_client.py` - goi Ollama (`format: json`, temperature=0.2)
- `agent/orchestrator.py` - noi tat ca, quyet dinh khi nao goi RAG
- `main.py` - vi du input P2_DECISION

## Da chot theo thiet ke
- Agent chi tong hop, khong sua GRU/LSTM/DQN, khong mo van.
- threshold.json tra truc tiep, khong qua embedding.
- RAG chi dung cho kien thuc NPK/EC/pH dang van ban.
- LLM bi ep tra JSON (`format: json` trong Ollama) + temperature=0.2.
- Khong dung LangGraph/CrewAI.

## Chua lam (buoc sau)
- VLM zero-shot (anh cay -> mo ta bat thuong) - cat neu het thoi gian.
- Fine-tune QLoRA - cat hoan toan theo uu tien da chot.
- Tich hop vao App (hien JSON output len UI).
