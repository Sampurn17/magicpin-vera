# Vera — magicpin Merchant AI Assistant (`bot.py`)

## Approach
- **Grounded 4-Context Composition (`POST /v1/tick`)**:
  - Ingests `category`, `merchant`, `customer`, and `trigger` contexts via `POST /v1/context` with idempotent `(scope, context_id, version)` semantics (`409` on stale/duplicate versions, `400` on invalid scopes, atomic replacement on higher versions).
  - Ranks active triggers by urgency, customer-scope priority, and context richness, deduplicates via `suppression_key`, filters expired triggers, and caps output at 20 actions/tick within a 25s safety budget.
  - Grounds every message in verifiable numbers, dates, offers, and citations from the pushed contexts, matches language preference (`en` / `hi-en mix`), enforces `vocab_taboo`/`taboos`, strips URLs, and sets `send_as="merchant_on_behalf"` for customer-scoped triggers else `"vera"`.
- **Multi-Turn Guardrails (`POST /v1/reply`)**:
  - **Auto-reply escalation**: Tracks repeated auto-replies and identical consecutive incoming messages per `conversation_id` and `(merchant_id, normalized_message)` — 1st → `send` (one-line prompt for owner), 2nd → `wait` (`86400s`), 3rd+ → `end`. Resets streak to `0` on any real non-auto-reply.
  - **Hostile / opt-out handling**: Detects explicit opt-outs and immediately returns `end` while suppressing the conversation.
  - **Intent transitions & curveballs**: Switches immediately to concrete action + `binary_yes_no` CTA on action intent, and politely declines/redirects off-topic requests.

## Model Choice
- **`gemini-3-flash-preview`** via the Gemini API (`google-genai`, `temperature=0.0`, `response_mime_type="application/json"`), chosen for speed, reliability, and low latency well under the 30s per-call timeout.

## Tradeoffs
- **In-memory versioned context store** (`asyncio.Lock`-guarded dictionaries) enables zero-dependency, sub-millisecond reads/writes for single-instance deployment (e.g., Render), at the cost of not persisting across process restarts or horizontal scaling (where Redis or Postgres would be used).
- **Deterministic rule-based guardrails** wrap LLM generation for opt-outs, auto-reply streaks, taboo filtering, and URL stripping, ensuring predictable behavior even under strict latency budgets.
