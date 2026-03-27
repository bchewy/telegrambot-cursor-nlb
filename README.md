# Telegram search companion

Small Telegram bot: **GPT-5.4-mini** (OpenAI Responses API) with an **Exa** `web_search` tool, optional chat history (`/clear`), typing + “Thinking…” while it works, and **Telegram HTML** replies (no link previews on answers).

## Setup

1. Python 3.10+ recommended.
2. Copy env and fill keys:

   ```bash
   cp .env.example .env
   ```

   - `TELEGRAM_BOT_TOKEN` — from [@BotFather](https://t.me/BotFather)
   - `OPENAI_API_KEY` — [OpenAI](https://platform.openai.com/api-keys)
   - `EXA_API_KEY` — [Exa](https://dashboard.exa.ai)

3. Install and run:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   python bot.py
   ```

## Commands

- `/start` — intro  
- `/clear` — reset this chat’s history  
- `/status` — this chat’s model + history stats  
- `/model` — show or set model (`gpt-5.4`, `gpt-5.4-mini`; per chat, in-memory)

Everything else is handled as a normal message.
