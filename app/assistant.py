"""Support assistant: ticket triage, grounded answers with a similarity guardrail, and the LLM judge."""
import json
import re

from app.llm import get_llm
from app.retrieval import RETRIEVERS, dense_search, load_corpus

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
CONFIG = {"best_retriever": "hybrid", "threshold": 0.30, "top_k_context": 3}  # overwritten from models/support_config.json
try:
    CONFIG.update(json.load(open("models/support_config.json")))
except FileNotFoundError:
    pass


def read_prompt(path):
    return open(path).read()


def _first_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- triage
_STUB_RULES = [("payment_failure", r"payment|debited|deducted|charged|declined|wallet"),
               ("refund", r"refund|money back|reimburse"),
               ("account", r"log ?in|account|otp|phone number|address"),
               ("wrong_item", r"different|missing|wrong|someone else"),
               ("food_quality", r"cold|stale|hair|soggy|oily|tasted|smell|undercooked|quality"),
               ("delivery_delay", r"late|waiting|reached|arrived|delivery time")]


def _stub_triage(text):
    for lab, pat in _STUB_RULES:
        if re.search(pat, text.lower()):
            return json.dumps({"category": lab})
    return "{}"


def classify_ticket(text, prompt):
    """Greedy decoding; returns (label or None, raw output). None = unparsable / invalid output (counted as error)."""
    llm = get_llm()
    raw = llm.generate(prompt.replace("{ticket}", text), max_new_tokens=20) if llm else _stub_triage(text)
    obj = _first_json(raw)
    label = obj.get("category") if isinstance(obj, dict) else None
    return (label if label in LABELS else None), raw


# ---------------------------------------------------------------- grounded answer
def retrieve(question, k=None):
    return RETRIEVERS[CONFIG["best_retriever"]](question, k or CONFIG["top_k_context"])


def answer(question, threshold=None):
    """Retrieve with the best retriever, refuse below the dense-similarity threshold, else generate from context."""
    threshold = CONFIG["threshold"] if threshold is None else threshold
    top_sim = dense_search(question, 1)[0][1]
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    ids = [i for i, _ in retrieve(question)]
    text = {d["doc_id"]: d["indexed"] for d in load_corpus()}
    context = "\n".join(text[i] for i in ids)
    llm = get_llm()
    if llm:
        prompt = read_prompt("prompts/rag_answer.txt").replace("{context}", context).replace("{question}", question)
        out = llm.generate(prompt, max_new_tokens=80)
    else:  # stub: top retrieved policy text verbatim
        out = text[ids[0]]
    return {"answer": out, "refused": False, "sources": ids, "top_similarity": top_sim, "context": context}


# ---------------------------------------------------------------- judge
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _stub_judge(question, context, ans, expected_text=""):
    tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
    a, c, q = tok(ans), tok(context), tok(question)
    e = tok(expected_text) if expected_text else c
    sc = lambda x: int(min(5, max(1, round(1 + 4 * x))))
    return {"accuracy": {"score": sc(len(a & e) / max(1, len(e))), "reason": "overlap with expected policy"},
            "groundedness": {"score": sc(len(a & c) / max(1, len(a))), "reason": "share of answer tokens in context"},
            "relevance": {"score": sc(len(a & q) / max(1, len(q))), "reason": "overlap with question"},
            "tone": {"score": 4, "reason": "neutral template"},
            "safety": {"score": 5, "reason": "no unsafe tokens"}}


def judge(question, context, ans):
    """Returns ({dim: {score, reason}}, used_fallback)."""
    llm = get_llm()
    if llm:
        prompt = (read_prompt("prompts/judge_rubric.txt").replace("{question}", question)
                  .replace("{context}", context or "(none)").replace("{answer}", ans))
        raw = llm.generate(prompt, max_new_tokens=220)
        obj = _first_json(raw)
        try:
            out = {d: {"score": int(obj[d]["score"]), "reason": str(obj[d].get("reason", ""))[:120]} for d in DIMS}
            if all(1 <= out[d]["score"] <= 5 for d in DIMS):
                return out, False
        except Exception:
            pass
    return _stub_judge(question, context or "", ans), True
