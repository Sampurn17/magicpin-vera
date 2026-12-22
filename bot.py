import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

load_dotenv()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

app = FastAPI(title="Vera Merchant AI Assistant", version="1.0.0")
START_TIME = time.time()

# =============================================================================
# In-memory state (protected by asyncio.Lock for atomic updates)
# =============================================================================
state_lock = asyncio.Lock()

# (scope, context_id) -> {"version": int, "payload": dict, "delivered_at": str}
contexts: dict[tuple[str, str], dict[str, Any]] = {}

# suppression_key -> timestamp
suppressed_keys: set[str] = set()

# (merchant_id, normalized_message) -> auto-reply streak count across changing conversation_ids
merchant_auto_reply_streaks: dict[tuple[str, str], int] = {}

# conversation_id -> {
#   "merchant_id": str, "customer_id": Optional[str], "trigger_id": str,
#   "send_as": str, "turns": list[dict], "auto_reply_streak": int,
#   "suppressed": bool, "ended": bool, "last_bot_bodies": list[str]
# }
conversations: dict[str, dict[str, Any]] = {}

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
MAX_ACTIONS_PER_TICK = 20
TICK_TIMEOUT_SECONDS = 25.0
REPLY_TIMEOUT_SECONDS = 8.0

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

OPT_OUT_PATTERNS = [
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"\bnot interested\b",
    r"\bdon'?t message\b",
    r"\bdo not message\b",
    r"\bmat bhejo\b",
    r"\bband karo\b",
    r"\bremove me\b",
    r"\bopt out\b",
]

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"automated assistant",
    r"auto[- ]?reply",
    r"will respond shortly",
    r"get back to you",
    r"out of office",
    r"currently away",
    r"hamari team tak pahuncha",
    r"aapki jaankari ke liye.*shukriya",
]

INTENT_TRANSITION_PATTERNS = [
    r"\blet'?s do it\b",
    r"\bi want to join\b",
    r"\bjudrna hai\b",
    r"\bgo ahead\b",
    r"\bplease update\b",
    r"\bsend (it|the abstract|me)\b",
    r"\bconfirm\b",
    r"\bschedule\b",
    r"\bbook\b",
    r"\byes please\b",
    r"\bok please\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\btax\b",
    r"\bincome tax\b",
    r"\bpassport\b",
    r"\bweather\b",
    r"\bcricket score\b",
    r"\bpolitics\b",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def strip_urls(text: str) -> str:
    cleaned = URL_PATTERN.sub("", text or "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def enforce_taboos(text: str, category: dict[str, Any]) -> str:
    voice = category.get("voice") or {}
    taboos = list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or [])
    result = text
    for taboo in taboos:
        if taboo:
            result = re.sub(re.escape(str(taboo)), "", result, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", result).strip()


def matches_any(text: str, patterns: list[str]) -> bool:
    lower = (text or "").lower()
    return any(re.search(p, lower) for p in patterns)


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return None
    return genai.Client(api_key=api_key)


async def call_gemini_json(prompt: str, timeout: float = 20.0) -> Optional[dict[str, Any]]:
    client = get_gemini_client()
    if client is None:
        return None

    def _invoke():
        config = genai_types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        )
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=config,
        )
        raw = (resp.text or "").strip()
        return json.loads(raw)

    try:
        return await asyncio.wait_for(asyncio.to_thread(_invoke), timeout=timeout)
    except Exception:
        return None


# =============================================================================
# Pydantic Models
# =============================================================================
class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    from_role: Literal["merchant", "customer"] = "merchant"
    message: str
    received_at: str
    turn_number: int


# =============================================================================
# Endpoints
# =============================================================================
@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    async with state_lock:
        for scope, _ in contexts.keys():
            if scope in counts:
                counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Sampurn Samadder",
        "team_members": ["Sampurn Samadder"],
        "model": GEMINI_MODEL,
        "approach": "4-context grounded Gemini 2.5 Flash composer with deterministic JSON output, suppression-key dedup, and rule-guarded multi-turn state machine",
        "contact_email": "sampurnsamadder@gmail.com",
        "version": "1.0.0",
        "submitted_at": "2026-04-26T08:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"Scope must be one of {sorted(VALID_SCOPES)}, got '{body.scope}'",
            },
        )

    key = (body.scope, body.context_id)
    async with state_lock:
        cur = contexts.get(key)
        if cur and cur["version"] >= body.version:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                },
            )
        # Atomic replacement
        contexts[key] = {
            "version": body.version,
            "payload": body.payload,
            "delivered_at": body.delivered_at,
        }

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": utc_now_iso(),
    }


def _is_expired(trg: dict[str, Any], now_iso: str) -> bool:
    exp = trg.get("expires_at")
    if not exp or not now_iso:
        return False
    try:
        exp_dt = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
        now_dt = datetime.fromisoformat(str(now_iso).replace("Z", "+00:00"))
        return exp_dt < now_dt
    except Exception:
        return False


def _score_trigger(trg: dict[str, Any], merchant: dict[str, Any], category: dict[str, Any]) -> tuple[int, int, int]:
    urgency = int(trg.get("urgency", 1))
    is_customer = 1 if trg.get("scope") == "customer" or trg.get("customer_id") else 0
    # Boost if merchant has derived signals or active offers that align with trigger
    signals = merchant.get("signals") or []
    has_rich_context = 1 if (signals or category.get("digest") or merchant.get("offers")) else 0
    return (urgency, is_customer, has_rich_context)


async def _compose_proactive_action(
    trigger_id: str,
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    category: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> dict[str, Any]:
    is_customer_scoped = trigger.get("scope") == "customer" or bool(customer)
    send_as = "merchant_on_behalf" if is_customer_scoped else "vera"

    merchant_id = merchant.get("merchant_id") or trigger.get("merchant_id", "")
    customer_id = customer.get("customer_id") if customer else trigger.get("customer_id")
    suppression_key = trigger.get("suppression_key") or f"{trigger_id}:{merchant_id}"

    # Determine language preference
    if customer:
        lang_pref = (customer.get("identity") or {}).get("language_pref", "en")
    else:
        langs = (merchant.get("identity") or {}).get("languages", ["en"])
        lang_pref = "hi-en mix" if ("hi" in langs and "en" in langs) else (langs[0] if langs else "en")

    prompt = f"""You are Vera, magicpin's merchant AI assistant. Compose a single WhatsApp message grounded strictly in the provided JSON contexts.

Scoring criteria you must maximize:
1. SPECIFICITY: Anchor on verifiable facts from the contexts (exact numbers, dates, percentages, batch IDs, source citations like "JIDA Oct 2026 p.14", or peer stats). Never invent numbers or offers.
2. CATEGORY FIT: Match category.voice.tone and use domain-appropriate vocabulary from category.voice.vocab_allowed. NEVER use any word in category.voice.vocab_taboo or category.voice.taboos.
3. MERCHANT FIT: Address the owner by first name (identity.owner_first_name) or customer by name (customer.identity.name). Reference their specific locality, active offers, performance deltas, or signals. Match language preference: {lang_pref}.
4. TRIGGER RELEVANCE: Clearly state *why now* based on TriggerContext.kind and payload.
5. ENGAGEMENT COMPULSION: Use a single, low-friction CTA ("binary_yes_no" for action/customer triggers, "open_ended" for research/curious-ask).
6. NO URLs in the body.
7. send_as is "{send_as}".

CategoryContext: {json.dumps(category, ensure_ascii=False)}
MerchantContext: {json.dumps(merchant, ensure_ascii=False)}
TriggerContext: {json.dumps(trigger, ensure_ascii=False)}
CustomerContext: {json.dumps(customer, ensure_ascii=False) if customer else "null"}

Return valid JSON with keys:
- "body": string (WhatsApp message, no URLs)
- "cta": string ("binary_yes_no" | "open_ended" | "none")
- "template_name": string
- "template_params": list of strings
- "rationale": string (concise explanation grounded in context)
"""

    llm_out = await call_gemini_json(prompt, timeout=18.0)

    if llm_out and isinstance(llm_out.get("body"), str) and llm_out["body"].strip():
        body_text = llm_out["body"]
        cta = llm_out.get("cta", "open_ended")
        template_name = llm_out.get("template_name", f"vera_{trigger.get('kind', 'update')}_v1")
        template_params = llm_out.get("template_params") or []
        rationale = llm_out.get("rationale", "Grounded in category, merchant, and trigger context.")
    else:
        # Deterministic grounded fallback if GEMINI_API_KEY is missing or call fails
        owner_name = (merchant.get("identity") or {}).get("owner_first_name") or (merchant.get("identity") or {}).get("name", "there")
        kind = trigger.get("kind", "update")
        if customer:
            cust_name = (customer.get("identity") or {}).get("name", "there")
            m_name = (merchant.get("identity") or {}).get("name", "our clinic")
            body_text = f"Hi {cust_name}, {m_name} here. Quick reminder regarding your {kind.replace('_', ' ')}. Reply YES if you'd like us to book a slot."
            cta = "binary_yes_no"
        else:
            body_text = f"Hi {owner_name}, quick update on {kind.replace('_', ' ')} for your business. Want me to share the details and next steps?"
            cta = "open_ended"
        template_name = f"vera_{kind}_v1"
        template_params = [owner_name, kind]
        rationale = f"Fallback grounded composition for trigger {kind}."

    body_text = enforce_taboos(strip_urls(body_text), category)
    conv_id = f"conv_{merchant_id}_{trigger_id}"
    if customer_id:
        conv_id = f"conv_{merchant_id}_{customer_id}_{trigger_id}"

    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": send_as,
        "trigger_id": trigger_id,
        "template_name": template_name,
        "template_params": [str(p) for p in template_params],
        "body": body_text,
        "cta": cta,
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


@app.post("/v1/tick")
async def tick(body: TickRequest):
    tick_start = time.time()
    candidates = []

    async with state_lock:
        trigger_ids = (
            body.available_triggers
            if body.available_triggers
            else [cid for (scope, cid) in contexts.keys() if scope == "trigger"]
        )
        for trg_id in trigger_ids:
            trg_entry = contexts.get(("trigger", trg_id))
            if not trg_entry:
                continue
            trg = trg_entry["payload"]
            if _is_expired(trg, body.now):
                continue
            supp_key = trg.get("suppression_key") or f"{trg_id}:{trg.get('merchant_id', '')}"
            if supp_key in suppressed_keys:
                continue

            merchant_id = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
            if not merchant_id:
                continue
            m_entry = contexts.get(("merchant", merchant_id))
            if not m_entry:
                continue
            merchant = m_entry["payload"]

            cat_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category", "")
            cat_entry = contexts.get(("category", cat_slug))
            category = cat_entry["payload"] if cat_entry else {}

            cust_id = trg.get("customer_id")
            customer = None
            if cust_id:
                c_entry = contexts.get(("customer", cust_id))
                if c_entry:
                    customer = c_entry["payload"]

            candidates.append((_score_trigger(trg, merchant, category), trg_id, trg, merchant, category, customer, supp_key))

    # Pick strongest signals first, cap at 20 actions/tick
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:MAX_ACTIONS_PER_TICK]

    actions = []
    for _, trg_id, trg, merchant, category, customer, supp_key in selected:
        if time.time() - tick_start > TICK_TIMEOUT_SECONDS:
            break
        action = await _compose_proactive_action(trg_id, trg, merchant, category, customer)
        async with state_lock:
            if supp_key in suppressed_keys:
                continue
            suppressed_keys.add(supp_key)
            conversations[action["conversation_id"]] = {
                "merchant_id": action["merchant_id"],
                "customer_id": action["customer_id"],
                "trigger_id": trg_id,
                "send_as": action["send_as"],
                "turns": [{"role": "bot", "body": action["body"]}],
                "auto_reply_streak": 0,
                "suppressed": False,
                "ended": False,
                "last_bot_bodies": [action["body"]],
            }
        actions.append(action)

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    async with state_lock:
        conv = conversations.get(body.conversation_id)
        if not conv:
            conv = {
                "merchant_id": body.merchant_id,
                "customer_id": body.customer_id,
                "trigger_id": "",
                "send_as": "merchant_on_behalf" if body.customer_id else "vera",
                "turns": [],
                "auto_reply_streak": 0,
                "suppressed": False,
                "ended": False,
                "last_bot_bodies": [],
            }
            conversations[body.conversation_id] = conv

        if conv.get("ended") or conv.get("suppressed"):
            return {
                "action": "end",
                "rationale": "Conversation already ended or suppressed.",
            }

        conv["turns"].append({"role": body.from_role, "body": body.message})

        # 1. Explicit opt-out
        if matches_any(body.message, OPT_OUT_PATTERNS):
            conv["ended"] = True
            conv["suppressed"] = True
            return {
                "action": "end",
                "rationale": "Explicit opt-out detected; closing and suppressing conversation.",
            }

        # 2. Auto-reply streak handling (1st -> flag for owner, 2nd -> wait 86400s, 3rd+ -> end)
        # Also catches identical repeated incoming messages in a row.
        norm_msg = re.sub(r"\s+", " ", (body.message or "").strip().lower())
        is_repeated_incoming = bool(norm_msg) and conv.get("last_incoming_message") == norm_msg
        conv["last_incoming_message"] = norm_msg

        if matches_any(body.message, AUTO_REPLY_PATTERNS) or is_repeated_incoming:
            conv["auto_reply_streak"] = conv.get("auto_reply_streak", 0) + 1
            m_key = (body.merchant_id, norm_msg)
            merchant_auto_reply_streaks[m_key] = merchant_auto_reply_streaks.get(m_key, 0) + 1
            streak = max(conv["auto_reply_streak"], merchant_auto_reply_streaks[m_key])
            if streak == 1:
                msg = "Samajh gayi — this looks like an automated reply. Please flag this for the owner/manager so we can connect directly when convenient."
                conv["last_bot_bodies"].append(msg)
                conv["turns"].append({"role": "bot", "body": msg})
                return {
                    "action": "send",
                    "body": msg,
                    "cta": "open_ended",
                    "rationale": "1st auto-reply detected; flagging for owner/manager.",
                }
            elif streak == 2:
                return {
                    "action": "wait",
                    "wait_seconds": 86400,
                    "rationale": "2nd consecutive auto-reply detected; backing off 86400s (24h).",
                }
            else:
                conv["ended"] = True
                return {
                    "action": "end",
                    "rationale": "3rd+ consecutive auto-reply detected; gracefully ending conversation.",
                }
        else:
            conv["auto_reply_streak"] = 0
            for k in [k for k in merchant_auto_reply_streaks if k[0] == body.merchant_id]:
                merchant_auto_reply_streaks.pop(k, None)

        # Load merchant & category context for grounded reply
        m_entry = contexts.get(("merchant", body.merchant_id))
        merchant = m_entry["payload"] if m_entry else {}
        cat_slug = merchant.get("category_slug", "")
        cat_entry = contexts.get(("category", cat_slug))
        category = cat_entry["payload"] if cat_entry else {}
        history_snapshot = list(conv["turns"][-6:])
        last_bodies = list(conv["last_bot_bodies"])

    # 3. Intent transition (immediately switch from qualifying to concrete action + binary CTA)
    is_intent_transition = matches_any(body.message, INTENT_TRANSITION_PATTERNS)
    # 4. Off-topic curveball
    is_off_topic = matches_any(body.message, OFF_TOPIC_PATTERNS)

    prompt = f"""You are Vera, magicpin's merchant AI assistant. Reply to the latest message in this WhatsApp conversation.
Rules:
1. ZERO hallucinated facts. Ground everything in MerchantContext and CategoryContext.
2. Obey category.voice.vocab_taboo / taboos.
3. Strip/omit all URLs.
4. Anti-repetition: do NOT repeat phrasing from previous bot messages: {json.dumps(last_bodies[-3:], ensure_ascii=False)}
5. {"INTENT TRANSITION: The user is ready to act! Immediately switch from qualifying to concrete action with a binary_yes_no CTA." if is_intent_transition else ""}
6. {"OFF-TOPIC CURVEBALL: Politely decline the out-of-scope request and redirect back to the main business/trigger topic." if is_off_topic else ""}

MerchantContext: {json.dumps(merchant, ensure_ascii=False)}
CategoryContext: {json.dumps(category, ensure_ascii=False)}
RecentTurns: {json.dumps(history_snapshot, ensure_ascii=False)}
LatestMessage: {body.message}

Return valid JSON with keys:
- "action": "send" | "wait" | "end"
- "body": string (required if action is "send", no URLs)
- "cta": "binary_yes_no" | "open_ended" | "none"
- "wait_seconds": integer (only if action is "wait")
- "rationale": string
"""

    llm_out = await call_gemini_json(prompt, timeout=REPLY_TIMEOUT_SECONDS)

    if llm_out and llm_out.get("action") in {"send", "wait", "end"}:
        act = llm_out["action"]
        if act == "wait":
            return {
                "action": "wait",
                "wait_seconds": int(llm_out.get("wait_seconds", 1800)),
                "rationale": llm_out.get("rationale", "Backing off as requested."),
            }
        if act == "end":
            async with state_lock:
                conversations[body.conversation_id]["ended"] = True
            return {
                "action": "end",
                "rationale": llm_out.get("rationale", "Gracefully ending conversation."),
            }
        reply_body = enforce_taboos(strip_urls(llm_out.get("body", "")), category)
        cta = "binary_yes_no" if is_intent_transition else llm_out.get("cta", "open_ended")
        rationale = llm_out.get("rationale", "Grounded multi-turn reply.")
    else:
        # Deterministic fallback
        if is_off_topic:
            reply_body = "I'll have to leave that to a specialist — that's outside what I can help with directly. Coming back to your magicpin profile, want me to proceed with the next step?"
            cta = "binary_yes_no"
            rationale = "Politely declined off-topic request and redirected."
        elif is_intent_transition:
            reply_body = "Great, starting this for you right now. Shall I go ahead and publish/confirm this update?"
            cta = "binary_yes_no"
            rationale = "Detected intent transition; switched to concrete action with binary CTA."
        else:
            reply_body = "Got it! Would you like me to prepare the next step for your business right now?"
            cta = "binary_yes_no"
            rationale = "Fallback grounded reply."

    async with state_lock:
        conv = conversations[body.conversation_id]
        conv["last_bot_bodies"].append(reply_body)
        conv["turns"].append({"role": "bot", "body": reply_body})

    return {
        "action": "send",
        "body": reply_body,
        "cta": cta,
        "rationale": rationale,
    }


@app.post("/v1/teardown")
async def teardown():
    async with state_lock:
        contexts.clear()
        suppressed_keys.clear()
        conversations.clear()
        merchant_auto_reply_streaks.clear()
    return {"status": "ok", "message": "State cleared"}
