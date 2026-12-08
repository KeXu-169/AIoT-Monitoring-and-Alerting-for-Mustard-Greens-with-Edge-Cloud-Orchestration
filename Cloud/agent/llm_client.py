"""Goi Qwen2.5-1.5B-Instruct qua Ollama HTTP API. Khong dung SDK/framework agent.

Chay tren server/cloud: set bien moi truong OLLAMA_HOST neu Ollama khong chay
tren cung may (vd: OLLAMA_HOST=http://ollama-server:11434). Mac dinh localhost.
"""
import json
import os
import re
import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_URL = f"{OLLAMA_HOST}/api/chat"
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")

# Qwen doi khi "troi" sang tieng Trung giua chung khi sinh cau dai (hanh vi
# da biet cua dong Qwen, train nhieu du lieu tieng Trung). Phat hien ky tu
# Han (CJK) va cat bo phan do, giu lai phan tieng Viet da sinh dung truoc do.
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def _truncate_at_cjk(text: str) -> str:
    match = _CJK_PATTERN.search(text)
    if match:
        text = text[:match.start()].rstrip()
    return text


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> dict:
    """
    Goi Ollama, tra ve dict da parse tu JSON output. Dung cho AI Agent (can
    output co cau truc JSON de App parse).
    Neu model tra ve text khong phai JSON hop le -> fallback tra ve raw text
    trong field "explanation" de khong lam sap toan bo pipeline.
    """
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",  # ep Ollama rang buoc output dung JSON
        "options": {"temperature": temperature, "num_predict": 700, "repeat_penalty": 1.1},
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=240)
    resp.raise_for_status()
    raw = resp.json()["message"]["content"]

    try:
        parsed = json.loads(raw)
        for field in ("explanation", "suggestion", "key_factor"):
            if isinstance(parsed.get(field), str):
                parsed[field] = _truncate_at_cjk(parsed[field])
        return parsed
    except json.JSONDecodeError:
        return {
            "explanation": _truncate_at_cjk(raw.strip()),
            "risk_level": None,
            "key_factor": None,
            "suggestion": None,
            "_parse_error": True,
        }


def call_llm_text(system_prompt: str, messages: list[dict], temperature: float = 0.3) -> str:
    """
    Goi Ollama, tra ve text tu do (KHONG ep JSON) - dung cho Chatbot hoi dap
    tu nhien, khac voi call_llm() dung cho Agent (can JSON co cau truc).

    messages: list cac luot hoi thoai truoc do, dang [{"role": "user"/"assistant", "content": "..."}],
    KHONG bao gom system prompt (system_prompt truyen rieng).
    """
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 450, "repeat_penalty": 1.1},
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=240)
    resp.raise_for_status()
    return _truncate_at_cjk(resp.json()["message"]["content"].strip())


if __name__ == "__main__":
    print(call_llm("Ban la tro ly.", "Tra ve JSON {\"ok\": true}"))
