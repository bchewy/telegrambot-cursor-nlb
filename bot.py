"""
Minimal Telegram companion: GPT-5.4-mini + Exa web search (function tool).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import time
from collections import defaultdict
from html.parser import HTMLParser
from typing import Any

from dotenv import load_dotenv
from exa_py import Exa
from openai import AsyncOpenAI
from openai.lib.streaming.responses import (
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseTextDeltaEvent,
)
from telegram import LinkPreviewOptions, Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

MODEL = "gpt-5.4-mini"
AVAILABLE_MODELS: frozenset[str] = frozenset({"gpt-5.4", "gpt-5.4-mini"})
HISTORY_MAX_MESSAGES = 20
MAX_TOOL_ROUNDS = 5

TYPING_REFRESH_SEC = 4.0
THINKING_FRAMES = ("Thinking", "Thinking.", "Thinking..", "Thinking...")
THINKING_FRAME_SEC = 0.85
STREAM_EDIT_MIN_SEC = 0.75
STREAM_PLACEHOLDER_MAX = 4096
MAX_SOUL_CHARS = 32000
SOUL_PREVIEW_CHARS = 1200

SYSTEM_PROMPT = """You are a helpful Telegram companion. Be concise and friendly.
When the user asks for current events, facts you're unsure about, or anything that needs up-to-date web information, call web_search first, then answer from the results. For casual chat or things you already know well, reply directly without searching.

Output format for the user message (Telegram HTML only):
- Do NOT use Markdown: no **bold**, no [links](url), no backticks for code unless you use Telegram HTML tags below.
- Use only these tags when you need formatting: <b>, <i>, <u>, <s>, <code>, <pre>, and links <a href="URL">label</a>.
- Use actual newline characters for line breaks. Never emit <br>, <br/>, <p>, <div>, <ul>, <ol>, or <li>.
- Escape literal <, >, & in normal text (use &lt; &gt; &amp;) or avoid those characters.
- For sources after web_search, add a short "Sources" section: one line per source with <a href="URL">title or domain</a> and optional date in plain text — avoid dumping raw bare URLs on their own line when you can use <a href>.
- Do not invent URLs; only use URLs from web_search results."""

NO_LINK_PREVIEW = LinkPreviewOptions(is_disabled=True)


class _TelegramHTMLSanitizer(HTMLParser):
    """Normalize LLM HTML into Telegram's small supported tag subset."""

    _ALIASES = {
        "strong": "b",
        "em": "i",
        "ins": "u",
        "strike": "s",
        "del": "s",
    }
    _INLINE_TAGS = {"b", "i", "u", "s", "code", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.open_tags: list[str] = []

    def _ensure_newline(self, *, double: bool = False) -> None:
        wanted = "\n\n" if double else "\n"
        current = "".join(self.parts[-2:])
        if current.endswith(wanted):
            return
        if double and current.endswith("\n"):
            self.parts.append("\n")
            return
        if current and not current.endswith("\n"):
            self.parts.append(wanted)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = self._ALIASES.get(tag.lower(), tag.lower())
        if tag == "br":
            self.parts.append("\n")
            return
        if tag in {"p", "div"}:
            self._ensure_newline(double=True)
            return
        if tag in {"ul", "ol"}:
            self._ensure_newline()
            return
        if tag == "li":
            self._ensure_newline()
            self.parts.append("• ")
            return
        if tag == "a":
            href = next((value for key, value in attrs if key.lower() == "href" and value), None)
            if href:
                self.parts.append(f'<a href="{html.escape(href, quote=True)}">')
                self.open_tags.append("a")
            return
        if tag in self._INLINE_TAGS:
            self.parts.append(f"<{tag}>")
            self.open_tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = self._ALIASES.get(tag.lower(), tag.lower())
        if tag in {"p", "div", "li"}:
            self._ensure_newline()
            return
        if tag in {"ul", "ol"}:
            self._ensure_newline()
            return
        if self.open_tags and self.open_tags[-1] == tag:
            self.open_tags.pop()
            self.parts.append(f"</{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_data(self, data: str) -> None:
        self.parts.append(html.escape(data))


def _normalize_telegram_html(text: str) -> str:
    parser = _TelegramHTMLSanitizer()
    parser.feed(text)
    parser.close()
    cleaned = "".join(parser.parts)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


async def _edit_html_or_plain(message: Message, text: str) -> None:
    """Edit message with Telegram HTML; fall back to escaped plain text if parse fails."""
    chunk = _normalize_telegram_html(text)[:4096]
    try:
        await message.edit_text(
            chunk,
            parse_mode=ParseMode.HTML,
            link_preview_options=NO_LINK_PREVIEW,
        )
    except BadRequest as e:
        logger.debug("HTML edit failed, falling back to plain: %s", e)
        plain = html.escape(chunk)
        try:
            await message.edit_text(plain, link_preview_options=NO_LINK_PREVIEW)
        except BadRequest:
            await message.edit_text(plain)


async def _reply_html_or_plain(from_message: Message, text: str) -> None:
    """Reply with Telegram HTML; fall back to escaped plain text if parse fails."""
    chunk = _normalize_telegram_html(text)[:4096]
    try:
        await from_message.reply_text(
            chunk,
            parse_mode=ParseMode.HTML,
            link_preview_options=NO_LINK_PREVIEW,
        )
    except BadRequest as e:
        logger.debug("HTML reply failed, falling back to plain: %s", e)
        plain = html.escape(chunk)
        await from_message.reply_text(plain, link_preview_options=NO_LINK_PREVIEW)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "web_search",
        "description": "Search the web for current information on any topic. Use for news, recent facts, or when verification is needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query describing what to find.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

histories: dict[int, list[dict[str, str]]] = defaultdict(list)
# Per-chat OpenAI model override (in-memory only; cleared on process restart).
chat_models: dict[int, str] = {}
# Per-chat soul.md (persona / instructions); required before normal chat.
chat_souls: dict[int, str] = {}


def _effective_model(chat_id: int) -> str:
    return chat_models.get(chat_id, MODEL)


def _has_soul(chat_id: int) -> bool:
    return chat_id in chat_souls and bool(chat_souls[chat_id].strip())


def _instructions_for_chat(chat_id: int) -> str:
    """Base system prompt plus optional soul.md (must exist before LLM calls)."""
    soul = chat_souls[chat_id].strip()
    return f"{SYSTEM_PROMPT}\n\n---\n## soul.md (user)\n{soul}"


async def _keep_typing(bot: Any, chat_id: int, stop: asyncio.Event) -> None:
    """Refresh Telegram typing indicator until `stop` is set (~4s TTL per action)."""
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception as e:  # noqa: BLE001
            logger.debug("send_chat_action failed: %s", e)
        try:
            await asyncio.wait_for(stop.wait(), timeout=TYPING_REFRESH_SEC)
            return
        except asyncio.TimeoutError:
            continue


async def _animate_thinking(message: Message, stop: asyncio.Event) -> None:
    """Cycle Thinking / Thinking. / .. / ... until `stop` is set."""
    i = 1
    while not stop.is_set():
        try:
            await message.edit_text(THINKING_FRAMES[i % len(THINKING_FRAMES)])
        except BadRequest as e:
            if "not modified" in str(e).lower():
                pass
            else:
                logger.debug("edit thinking frame failed: %s", e)
        except Exception as e:  # noqa: BLE001
            logger.debug("edit thinking frame failed: %s", e)
        try:
            await asyncio.wait_for(stop.wait(), timeout=THINKING_FRAME_SEC)
            return
        except asyncio.TimeoutError:
            pass
        i += 1


def _format_exa_results(search_response: Any) -> str:
    results = getattr(search_response, "results", None) or []
    if not results:
        return "No results found."
    chunks: list[str] = []
    for i, r in enumerate(results, 1):
        title = getattr(r, "title", None) or "Untitled"
        url = getattr(r, "url", "") or ""
        highlights = getattr(r, "highlights", None)
        text = getattr(r, "text", None)
        if highlights:
            body = "\n".join(highlights[:5])
        elif text:
            body = text[:1500]
        else:
            body = ""
        chunks.append(f"{i}. {title}\n{url}\n{body}\n")
    return "\n".join(chunks)


def _strip_parser_only_fields(value: Any) -> Any:
    """Drop SDK-only parsed fields before reusing response output as next-turn input."""
    if isinstance(value, dict):
        return {
            key: _strip_parser_only_fields(inner)
            for key, inner in value.items()
            if key not in {"parsed", "parsed_arguments"}
        }
    if isinstance(value, list):
        return [_strip_parser_only_fields(item) for item in value]
    return value


def _output_item_to_input(item: Any) -> dict[str, Any]:
    """Convert a streamed response output item back into an API-shaped input item."""
    if isinstance(item, dict):
        data = item
    elif hasattr(item, "to_dict"):
        data = item.to_dict(mode="json")
    else:
        raise TypeError(f"Unsupported response output item: {type(item)!r}")

    cleaned = _strip_parser_only_fields(data)
    if not isinstance(cleaned, dict):
        raise TypeError(f"Expected output item dict, got {type(cleaned)!r}")
    return cleaned


class ThrottledPlaceholder:
    """Live Telegram placeholder: plain escaped text, throttled edits, stop thinking on first progress."""

    def __init__(self, message: Message, stop: asyncio.Event) -> None:
        self.message = message
        self.stop = stop
        self._last_edit = 0.0
        self._last_text = ""
        self._first_progress = False
        self._rendered_text = message.text or ""

    def _mark_progress(self) -> None:
        if not self._first_progress:
            self._first_progress = True
            self.stop.set()

    async def _do_edit(self, text: str) -> None:
        chunk = html.escape(text[:STREAM_PLACEHOLDER_MAX])
        if chunk == self._rendered_text:
            return
        try:
            await self.message.edit_text(chunk, link_preview_options=NO_LINK_PREVIEW)
            self._rendered_text = chunk
        except BadRequest as e:
            if "not modified" in str(e).lower():
                self._rendered_text = chunk
            else:
                logger.debug("stream placeholder edit failed: %s", e)
        except Exception as e:  # noqa: BLE001
            logger.debug("stream placeholder edit failed: %s", e)

    async def on_text_snapshot(self, snapshot: str) -> None:
        if not snapshot.strip():
            return
        self._mark_progress()
        self._last_text = snapshot
        now = time.monotonic()
        if now - self._last_edit >= STREAM_EDIT_MIN_SEC:
            await self._do_edit(snapshot)
            self._last_edit = now

    async def on_function_args_delta(self) -> None:
        """
        Stop thinking when the model starts a tool call without prior assistant text
        (e.g. immediate web_search).
        """
        self._mark_progress()

    async def flush(self) -> None:
        """Flush last streamed text after a turn or throttling window."""
        if self._last_text.strip():
            await self._do_edit(self._last_text)
            self._last_edit = time.monotonic()


async def _run_llm_with_tools_streaming(
    input_list: list[dict[str, Any]],
    model: str,
    *,
    instructions: str,
    placeholder: ThrottledPlaceholder | None = None,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = AsyncOpenAI(api_key=api_key)
    exa_key = os.environ.get("EXA_API_KEY")
    if not exa_key:
        raise RuntimeError("EXA_API_KEY is not set")
    exa = Exa(api_key=exa_key)

    current = list(input_list)

    for _ in range(MAX_TOOL_ROUNDS):
        async with client.responses.stream(
            model=model,
            instructions=instructions,
            tools=TOOLS,
            input=current,
        ) as stream:
            async for event in stream:
                if placeholder is None:
                    continue
                if isinstance(event, ResponseTextDeltaEvent):
                    await placeholder.on_text_snapshot(event.snapshot)
                elif (
                    isinstance(event, ResponseFunctionCallArgumentsDeltaEvent)
                    and event.delta
                ):
                    await placeholder.on_function_args_delta()

            parsed = await stream.get_final_response()

        if placeholder is not None:
            await placeholder.flush()

        current.extend(_output_item_to_input(item) for item in parsed.output)

        calls = [item for item in parsed.output if getattr(item, "type", None) == "function_call"]
        if not calls:
            return (parsed.output_text or "").strip() or "(No reply.)"

        for item in calls:
            if getattr(item, "name", None) != "web_search":
                out = f"Unknown tool: {getattr(item, 'name', None)}"
                current.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": out,
                    }
                )
                continue

            args = json.loads(item.arguments or "{}")
            query = (args.get("query") or "").strip() or "empty query"
            try:
                raw = await asyncio.to_thread(
                    exa.search,
                    query,
                    num_results=5,
                    type="auto",
                    contents={"highlights": {"max_characters": 1500}},
                )
                out = _format_exa_results(raw)
            except Exception as e:  # noqa: BLE001
                logger.exception("Exa search failed")
                out = f"Search error: {e!s}"

            current.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": out,
                }
            )

    return "Too many tool rounds; try a simpler question."


def _build_input(chat_id: int, user_text: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for m in histories[chat_id][-HISTORY_MAX_MESSAGES:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": user_text})
    return msgs


async def _document_as_utf8(message: Message, context: ContextTypes.DEFAULT_TYPE) -> str:
    doc = message.document
    if not doc:
        return ""
    f = await context.bot.get_file(doc.file_id)
    data = await f.download_as_bytearray()
    return data.decode("utf-8", errors="replace")


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat:
        await update.message.reply_text(
            "Hi — before we chat, send your **soul.md**: who I should be for you "
            "(paste markdown, or upload a `.md` file). It’s layered on top of the base instructions.\n\n"
            "Commands:\n"
            "/clear — reset this chat’s history (soul unchanged)\n"
            "/soul — preview your soul\n"
            "/resetsoul — clear soul and send a new one\n"
            "/status — session info for this chat\n"
            "/model — show or set model (gpt-5.4, gpt-5.4-mini)"
        )


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat or not update.message:
        return
    cid = update.effective_chat.id
    eff = _effective_model(cid)
    override = cid in chat_models
    n = len(histories[cid])
    soul_ok = _has_soul(cid)
    soul_note = f"{len(chat_souls[cid])} chars" if soul_ok else "not set — send soul.md first"
    await update.message.reply_text(
        f"Chat model: {eff}\n"
        f"Default model: {MODEL}\n"
        f"Per-chat override: {'yes' if override else 'no'}\n"
        f"Soul: {soul_note}\n"
        f"History messages (stored): {n}\n"
        f"Max history window: {HISTORY_MAX_MESSAGES}"
    )


async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat or not update.message:
        return
    cid = update.effective_chat.id
    args = context.args or []
    if not args:
        eff = _effective_model(cid)
        await update.message.reply_text(
            f"Current model for this chat: {eff}\n"
            f"Default: {MODEL}\n"
            f"Allowed: {', '.join(sorted(AVAILABLE_MODELS))}\n"
            "Set: /model gpt-5.4  or  /model gpt-5.4-mini"
        )
        return
    name = args[0].strip()
    if name not in AVAILABLE_MODELS:
        await update.message.reply_text(
            f"Unknown model: {name}\n"
            f"Allowed: {', '.join(sorted(AVAILABLE_MODELS))}"
        )
        return
    chat_models[cid] = name
    await update.message.reply_text(f"Model for this chat set to <b>{html.escape(name)}</b>.", parse_mode=ParseMode.HTML)


async def soul_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat or not update.message:
        return
    cid = update.effective_chat.id
    if not _has_soul(cid):
        await update.message.reply_text(
            "No soul yet — paste or upload your **soul.md** (see /start)."
        )
        return
    body = chat_souls[cid].strip()
    preview = body[:SOUL_PREVIEW_CHARS] + ("…" if len(body) > SOUL_PREVIEW_CHARS else "")
    await update.message.reply_text(
        f"<b>Your soul</b> ({len(body)} chars)\n<pre>{html.escape(preview)}</pre>",
        parse_mode=ParseMode.HTML,
        link_preview_options=NO_LINK_PREVIEW,
    )


async def resetsoul_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat or not update.message:
        return
    cid = update.effective_chat.id
    chat_souls.pop(cid, None)
    await update.message.reply_text(
        "Soul cleared. Send a new **soul.md** — paste markdown or upload a `.md` file."
    )


async def clear_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cid = update.effective_chat.id if update.effective_chat else None
    if cid is not None:
        histories[cid].clear()
    await update.message.reply_text("History cleared.")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id

    if not _has_soul(chat_id):
        raw: str | None = None
        if update.message.document:
            try:
                raw = (await _document_as_utf8(update.message, context)).strip()
            except Exception as e:  # noqa: BLE001
                logger.exception("soul document download failed")
                await update.message.reply_text(f"Could not read that file: {e!s}")
                return
        else:
            raw = (update.message.text or "").strip()
        if not raw:
            await update.message.reply_text(
                "Send your **soul.md** — paste markdown here, or upload a `.md` (or plain text) file."
            )
            return
        if len(raw) > MAX_SOUL_CHARS:
            await update.message.reply_text(
                f"That soul is too long (max {MAX_SOUL_CHARS} characters). Trim and try again."
            )
            return
        chat_souls[chat_id] = raw
        await update.message.reply_text(
            "Soul saved. Ask me anything — I’ll follow your soul plus the base rules."
        )
        return

    if update.message.document:
        await update.message.reply_text(
            "Send text messages to chat. Use /resetsoul if you want to replace your soul.md."
        )
        return

    text = (update.message.text or "").strip()
    if not text:
        return

    input_list = _build_input(chat_id, text)
    model = _effective_model(chat_id)
    instructions = _instructions_for_chat(chat_id)

    placeholder = await update.message.reply_text(THINKING_FRAMES[0])
    stop = asyncio.Event()
    throttled = ThrottledPlaceholder(placeholder, stop)

    app = context.application
    typing_task = app.create_task(_keep_typing(context.bot, chat_id, stop), update=update)
    animate_task = app.create_task(_animate_thinking(placeholder, stop), update=update)

    reply: str | None = None
    err: BaseException | None = None
    try:
        reply = await _run_llm_with_tools_streaming(
            input_list,
            model,
            instructions=instructions,
            placeholder=throttled,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("LLM pipeline failed")
        err = e
    finally:
        stop.set()
        for t in (typing_task, animate_task):
            t.cancel()
        for t in (typing_task, animate_task):
            try:
                await t
            except asyncio.CancelledError:
                pass

    if err is not None:
        err_html = f"<b>Something went wrong</b>\n<code>{html.escape(str(err))}</code>"
        try:
            await _edit_html_or_plain(placeholder, err_html)
        except Exception as edit_err:  # noqa: BLE001
            logger.debug("edit placeholder with error failed: %s", edit_err)
            await _reply_html_or_plain(update.message, err_html)
        return

    assert reply is not None

    histories[chat_id].append({"role": "user", "content": text})
    histories[chat_id].append({"role": "assistant", "content": reply})

    first = reply[:4096]
    rest = reply[4096:]
    try:
        await _edit_html_or_plain(placeholder, first)
    except Exception as e:  # noqa: BLE001
        logger.debug("edit placeholder with reply failed: %s", e)
        await _reply_html_or_plain(update.message, first)

    for i in range(0, len(rest), 4096):
        await _reply_html_or_plain(update.message, rest[i : i + 4096])


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("clear", clear_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(CommandHandler("model", model_cmd))
    app.add_handler(CommandHandler("soul", soul_cmd))
    app.add_handler(CommandHandler("resetsoul", resetsoul_cmd))
    app.add_handler(
        MessageHandler(
            (filters.TEXT & ~filters.COMMAND) | filters.Document.ALL,
            on_message,
        )
    )

    logger.info("Starting bot…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
