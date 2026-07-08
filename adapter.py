"""
Bale Messenger platform adapter.

Connects to the Bale Bot API (https://tapi.bale.ai) using long-polling
and relays messages between Bale chats/groups and the Hermes agent.

Bale's Bot API mirrors Telegram's closely — same JSON shapes, same
endpoint structure, same update format. The key differences:
  - Base URL: https://tapi.bale.ai (not api.telegram.org)
  - Markdown-only rendering (no parse_mode parameter)
  - File storage capped at 50 MB
  - Payment API uses Iranian Rials (IRR)
  - File IDs are portable across bot tokens

Env vars:
  BALE_BOT_TOKEN        — required, from @botfather
  BALE_ALLOWED_USERS    — comma-separated user IDs
  BALE_ALLOW_ALL_USERS  — "true" to skip user filtering
  BALE_HOME_CHANNEL     — default chat ID for cron delivery
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path as _Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)

logger = logging.getLogger(__name__)

BALE_API_BASE = "https://tapi.bale.ai"
MAX_BALE_MESSAGE_LENGTH = 4096
POLL_TIMEOUT = 30  # long-poll timeout in seconds
_POLL_RETRY_DELAY = 5  # seconds to wait after a poll failure


def check_bale_requirements() -> bool:
    """Check if Bale adapter dependencies are available."""
    try:
        import aiohttp  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("BALE_BOT_TOKEN"))


class BaleAdapter(BasePlatformAdapter):
    """
    Bale Messenger <-> Hermes gateway adapter.

    Uses the Bale Bot API (tapi.bale.ai) via long-polling to receive
    updates and the sendMessage/editMessageText endpoints to send replies.
    """

    MAX_MESSAGE_LENGTH = MAX_BALE_MESSAGE_LENGTH
    supports_code_blocks = True  # Bale renders Markdown fenced code blocks
    splits_long_messages = True

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform("bale"))
        self._token: str = os.environ["BALE_BOT_TOKEN"]
        self._api_base: str = f"{BALE_API_BASE}/bot{self._token}"
        self._offset: int = 0
        self._running: bool = False
        self._poll_task: Optional[asyncio.Task] = None
        self._http_session: Optional["aiohttp.ClientSession"] = None
        self._bot_id: Optional[int] = None
        self._approval_state: dict = {}  # approval_id -> session_key
        import itertools
        self._approval_counter = itertools.count(1)

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _api_request(self, method: str, data: dict = None, timeout: int = 30) -> dict:
        """Make a POST request to the Bale Bot API."""
        import aiohttp

        url = f"{self._api_base}/{method}"
        session = self._http_session
        close_session = False
        if session is None:
            session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout),
                trust_env=True,
            )
            close_session = True
        try:
            async with session.post(url, data=data, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                payload = await resp.json()
                if not payload.get("ok"):
                    error_desc = payload.get("description", f"{method} failed")
                    logger.error("[bale] API error on %s: %s", method, error_desc)
                    return {"ok": False, "error": error_desc}
                return payload
        except Exception as e:
            logger.error("[bale] Request failed for %s: %s", method, e)
            return {"ok": False, "error": str(e)}
        finally:
            if close_session and session:
                await session.close()

    # ------------------------------------------------------------------
    # Required abstract methods
    # ------------------------------------------------------------------

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        import aiohttp

        self._http_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=POLL_TIMEOUT + 30),
            trust_env=True,
        )

        # Verify the token by calling getMe
        resp = await self._api_request("getMe")
        if not resp.get("ok"):
            msg = f"[bale] Token validation failed: {resp.get('error', 'unknown')}"
            logger.error(msg)
            self._set_fatal_error("bale_invalid_token", msg, retryable=False)
            return False

        me = resp.get("result", {})
        self._bot_id = me.get("id")
        bot_username = me.get("username", "unknown")
        logger.info("[bale] Connected as @%s (id=%s)", bot_username, self._bot_id)

        if not is_reconnect:
            self._offset = 0

        self._running = True
        self._poll_task = asyncio.create_task(self._poll_loop())
        return True

    async def disconnect(self) -> None:
        self._running = False
        if self._poll_task and not self._poll_task.done():
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._poll_task = None
        if self._http_session:
            await self._http_session.close()
            self._http_session = None
        logger.info("[bale] Disconnected")

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        formatted = self.format_message(content)
        chunks = self.truncate_message(formatted)
        last_result = SendResult(success=True)

        for chunk in chunks:
            data: dict[str, Any] = {
                "chat_id": str(chat_id),
                "text": chunk,
            }
            if reply_to:
                data["reply_to_message_id"] = str(reply_to)

            resp = await self._api_request("sendMessage", data=data)
            if not resp.get("ok"):
                return SendResult(
                    success=False,
                    error=resp.get("error", "sendMessage failed"),
                )
            msg = resp.get("result", {})
            last_result = SendResult(
                success=True,
                message_id=str(msg.get("message_id", "")),
            )

        return last_result

    async def send_image_file(
        self,
        chat_id: str,
        image_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> SendResult:
        """Send a local image file via Bale's sendPhoto API."""
        if not os.path.exists(image_path):
            logger.warning("[bale] send_image_file: missing file %s", image_path)
            text = "Could not deliver image: file not found."
            if caption:
                text = f"{caption}\n{text}"
            return await self.send(chat_id=chat_id, content=text, reply_to=reply_to, metadata=metadata)

        try:
            import aiohttp

            data = aiohttp.FormData()
            data.add_field("chat_id", str(chat_id))
            if caption:
                data.add_field("caption", caption[:1024])
            if reply_to:
                data.add_field("reply_to_message_id", str(reply_to))

            file_data = open(image_path, "rb").read()
            data.add_field("photo", file_data, filename=os.path.basename(image_path), content_type="image/png")

            url = f"{self._api_base}/sendPhoto"
            session = self._http_session
            close_session = False
            if session is None:
                session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
                close_session = True
            try:
                async with session.post(url, data=data) as resp:
                    payload = await resp.json()
                    if not payload.get("ok"):
                        error_desc = payload.get("description", "sendPhoto failed")
                        logger.error("[bale] sendPhoto error: %s", error_desc)
                        return SendResult(success=False, error=error_desc)
                    msg = payload.get("result", {})
                    return SendResult(success=True, message_id=str(msg.get("message_id", "")))
            finally:
                if close_session:
                    await session.close()
        except Exception as e:
            logger.error("[bale] send_image_file failed: %s", e, exc_info=True)
            return await super().send_image_file(chat_id, image_path, caption, reply_to, metadata=metadata)

    async def send_voice(
        self,
        chat_id: str,
        audio_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> SendResult:
        """Send an audio file via Bale's sendVoice API."""
        if not os.path.exists(audio_path):
            logger.warning("[bale] send_voice: missing file %s", audio_path)
            text = "Could not deliver audio: file not found."
            if caption:
                text = f"{caption}\n{text}"
            return await self.send(chat_id=chat_id, content=text, reply_to=reply_to, metadata=metadata)

        try:
            import aiohttp

            ext = os.path.splitext(audio_path)[1].lower()
            endpoint = "sendVoice" if ext in {".ogg", ".opus", ".oga"} else "sendAudio"

            data = aiohttp.FormData()
            data.add_field("chat_id", str(chat_id))
            if caption:
                data.add_field("caption", caption[:1024])
            if reply_to:
                data.add_field("reply_to_message_id", str(reply_to))

            file_data = open(audio_path, "rb").read()
            data.add_field(
                endpoint.replace("send", "").lower(),
                file_data,
                filename=os.path.basename(audio_path),
                content_type="audio/ogg" if ext in {".ogg", ".opus", ".oga"} else "audio/mpeg",
            )

            url = f"{self._api_base}/{endpoint}"
            session = self._http_session
            close_session = False
            if session is None:
                session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
                close_session = True
            try:
                async with session.post(url, data=data) as resp:
                    payload = await resp.json()
                    if not payload.get("ok"):
                        error_desc = payload.get("description", f"{endpoint} failed")
                        logger.error("[bale] %s error: %s", endpoint, error_desc)
                        return SendResult(success=False, error=error_desc)
                    msg = payload.get("result", {})
                    return SendResult(success=True, message_id=str(msg.get("message_id", "")))
            finally:
                if close_session:
                    await session.close()
        except Exception as e:
            logger.error("[bale] send_voice failed: %s", e, exc_info=True)
            return await super().send_voice(chat_id, audio_path, caption, reply_to, metadata=metadata)

    async def send_video(
        self,
        chat_id: str,
        video_path: str,
        caption: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> SendResult:
        """Send a video file via Bale's sendVideo API."""
        if not os.path.exists(video_path):
            logger.warning("[bale] send_video: missing file %s", video_path)
            text = "Could not deliver video: file not found."
            if caption:
                text = f"{caption}\n{text}"
            return await self.send(chat_id=chat_id, content=text, reply_to=reply_to, metadata=metadata)

        try:
            import aiohttp

            data = aiohttp.FormData()
            data.add_field("chat_id", str(chat_id))
            if caption:
                data.add_field("caption", caption[:1024])
            if reply_to:
                data.add_field("reply_to_message_id", str(reply_to))

            file_data = open(video_path, "rb").read()
            data.add_field("video", file_data, filename=os.path.basename(video_path), content_type="video/mp4")

            url = f"{self._api_base}/sendVideo"
            session = self._http_session
            close_session = False
            if session is None:
                session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
                close_session = True
            try:
                async with session.post(url, data=data) as resp:
                    payload = await resp.json()
                    if not payload.get("ok"):
                        error_desc = payload.get("description", "sendVideo failed")
                        logger.error("[bale] sendVideo error: %s", error_desc)
                        return SendResult(success=False, error=error_desc)
                    msg = payload.get("result", {})
                    return SendResult(success=True, message_id=str(msg.get("message_id", "")))
            finally:
                if close_session:
                    await session.close()
        except Exception as e:
            logger.error("[bale] send_video failed: %s", e, exc_info=True)
            return await super().send_video(chat_id, video_path, caption, reply_to, metadata=metadata)

    async def send_document(
        self,
        chat_id: str,
        file_path: str,
        caption: Optional[str] = None,
        file_name: Optional[str] = None,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> SendResult:
        """Send a document/file via Bale's sendDocument API."""
        if not os.path.exists(file_path):
            logger.warning("[bale] send_document: missing file %s", file_path)
            display_name = f" ({file_name})" if file_name else ""
            text = f"Could not deliver file{display_name}: file not found."
            if caption:
                text = f"{caption}\n{text}"
            return await self.send(chat_id=chat_id, content=text, reply_to=reply_to, metadata=metadata)

        try:
            import aiohttp

            data = aiohttp.FormData()
            data.add_field("chat_id", str(chat_id))
            if caption:
                data.add_field("caption", caption[:1024])
            if reply_to:
                data.add_field("reply_to_message_id", str(reply_to))

            send_name = file_name or os.path.basename(file_path)
            file_data = open(file_path, "rb").read()
            data.add_field("document", file_data, filename=send_name, content_type="application/octet-stream")

            url = f"{self._api_base}/sendDocument"
            session = self._http_session
            close_session = False
            if session is None:
                session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
                close_session = True
            try:
                async with session.post(url, data=data) as resp:
                    payload = await resp.json()
                    if not payload.get("ok"):
                        error_desc = payload.get("description", "sendDocument failed")
                        logger.error("[bale] sendDocument error: %s", error_desc)
                        return SendResult(success=False, error=error_desc)
                    msg = payload.get("result", {})
                    return SendResult(success=True, message_id=str(msg.get("message_id", "")))
            finally:
                if close_session:
                    await session.close()
        except Exception as e:
            logger.error("[bale] send_document failed: %s", e, exc_info=True)
            return await super().send_document(chat_id, file_path, caption, file_name, reply_to, metadata=metadata)

    async def send_media_group(
        self,
        chat_id: str,
        media: list,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[SendResult]:
        """Send multiple photos/videos as an album via sendMediaGroup.

        media: list of dicts with keys like {"type": "photo", "media": <file_path_or_url>}
        """
        if not media:
            return None

        try:
            import aiohttp

            data = aiohttp.FormData()
            data.add_field("chat_id", str(chat_id))
            if reply_to:
                data.add_field("reply_to_message_id", str(reply_to))

            media_list = []
            for i, item in enumerate(media):
                media_type = item.get("type", "photo")
                media_path = item.get("media", "")
                caption = item.get("caption", "")

                if media_path.startswith("file://"):
                    local_path = media_path[7:]
                    if not os.path.exists(local_path):
                        continue
                    field_name = f"file{i}"
                    file_data = open(local_path, "rb").read()
                    content_type = "video/mp4" if media_type == "video" else "image/png"
                    data.add_field(field_name, file_data, filename=os.path.basename(local_path), content_type=content_type)
                    media_item = {"type": media_type, "media": f"attach://{field_name}"}
                else:
                    media_item = {"type": media_type, "media": media_path}

                if caption:
                    media_item["caption"] = caption[:1024]
                media_list.append(media_item)

            if not media_list:
                return None

            data.add_field("media", json.dumps(media_list))

            url = f"{self._api_base}/sendMediaGroup"
            session = self._http_session
            close_session = False
            if session is None:
                session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
                close_session = True
            try:
                async with session.post(url, data=data) as resp:
                    payload = await resp.json()
                    if not payload.get("ok"):
                        error_desc = payload.get("description", "sendMediaGroup failed")
                        logger.error("[bale] sendMediaGroup error: %s", error_desc)
                        return SendResult(success=False, error=error_desc)
                    msg = payload.get("result", {})
                    if isinstance(msg, list) and msg:
                        return SendResult(success=True, message_id=str(msg[0].get("message_id", "")))
                    return SendResult(success=True)
            finally:
                if close_session:
                    await session.close()
        except Exception as e:
            logger.error("[bale] send_media_group failed: %s", e, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Exec approval (inline keyboard buttons)
    # ------------------------------------------------------------------

    async def send_exec_approval(
        self,
        chat_id: str,
        command: str,
        session_key: str,
        description: str = "dangerous command",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        """Send an inline-keyboard approval prompt with interactive buttons.

        The buttons call ``resolve_gateway_approval()`` to unblock the
        waiting agent thread — same mechanism as the text ``/approve`` flow.
        """
        cmd_preview = command[:3800] + "..." if len(command) > 3800 else command
        text = (
            f"**Command Approval Required**\n\n"
            f"`{cmd_preview}`\n\n"
            f"Reason: {description}"
        )

        approval_id = next(self._approval_counter)

        keyboard = [
            [
                {"text": "Allow Once", "callback_data": f"ea:once:{approval_id}"},
                {"text": "Session", "callback_data": f"ea:session:{approval_id}"},
            ],
            [
                {"text": "Always", "callback_data": f"ea:always:{approval_id}"},
                {"text": "Deny", "callback_data": f"ea:deny:{approval_id}"},
            ],
        ]

        import json as _json
        data: dict[str, Any] = {
            "chat_id": str(chat_id),
            "text": text,
            "reply_markup": _json.dumps({"inline_keyboard": keyboard}),
        }

        resp = await self._api_request("sendMessage", data=data)
        if not resp.get("ok"):
            return SendResult(
                success=False,
                error=resp.get("error", "sendMessage with keyboard failed"),
            )
        msg = resp.get("result", {})
        msg_id = str(msg.get("message_id", ""))

        # Store session_key for callback resolution
        self._approval_state[approval_id] = session_key

        return SendResult(success=True, message_id=msg_id)

    async def send_slash_confirm(
        self,
        chat_id: str,
        title: str,
        message: str,
        session_key: str,
        confirm_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        """Render a three-button slash-command confirmation prompt."""
        preview = message if len(message) <= 3800 else message[:3800] + "..."

        keyboard = [
            [
                {"text": "Approve Once", "callback_data": f"sc:once:{confirm_id}"},
                {"text": "Always Approve", "callback_data": f"sc:always:{confirm_id}"},
            ],
            [
                {"text": "Cancel", "callback_data": f"sc:cancel:{confirm_id}"},
            ],
        ]

        import json as _json
        data: dict[str, Any] = {
            "chat_id": str(chat_id),
            "text": preview,
            "reply_markup": _json.dumps({"inline_keyboard": keyboard}),
        }

        resp = await self._api_request("sendMessage", data=data)
        if not resp.get("ok"):
            return SendResult(
                success=False,
                error=resp.get("error", "sendMessage with keyboard failed"),
            )
        msg = resp.get("result", {})
        return SendResult(success=True, message_id=str(msg.get("message_id", "")))

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        resp = await self._api_request("getChat", data={"chat_id": str(chat_id)})
        if resp.get("ok"):
            result = resp.get("result", {})
            chat_type = result.get("type", "private")
            type_map = {"private": "dm", "group": "group", "supergroup": "group", "channel": "channel"}
            return {
                "name": result.get("title") or result.get("first_name") or chat_id,
                "type": type_map.get(chat_type, "dm"),
            }
        return {"name": chat_id, "type": "dm"}

    async def send_typing(self, chat_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Send typing indicator to Bale chat."""
        try:
            await self._api_request("sendChatAction", data={
                "chat_id": str(chat_id),
                "action": "typing",
            })
        except Exception as e:
            # Typing failures are non-critical; don't propagate
            logger.debug("[bale] send_typing failed: %s", e)

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def format_message(self, content: str) -> str:
        """Convert Markdown tables to Unicode box drawing for Bale rendering."""
        import re

        # Pattern to match Markdown tables
        table_pattern = re.compile(
            r'((?:^\|.+\|$\n?)+)', re.MULTILINE
        )

        def convert_table(match):
            table_text = match.group(1).strip()
            lines = table_text.split('\n')

            # Check if it's a valid table (has separator line with ---)
            if not re.search(r'^\|[\s\-:|]+\|$', table_text, re.MULTILINE):
                return table_text

            # Parse table rows
            rows = []
            separator_idx = -1
            for i, line in enumerate(lines):
                line = line.strip()
                if re.match(r'^\|[\s\-:|]+\|$', line):
                    separator_idx = i
                    continue
                if line.startswith('|') and line.endswith('|'):
                    cells = [c.strip() for c in line.split('|')[1:-1]]
                    rows.append(cells)

            if not rows:
                return table_text

            # Calculate column widths
            num_cols = max(len(r) for r in rows)
            col_widths = [0] * num_cols
            for row in rows:
                for i, cell in enumerate(row):
                    if i < num_cols:
                        # Account for Arabic/Persian text (wider characters)
                        col_widths[i] = max(col_widths[i], len(cell) + 2)

            # Build Unicode box table
            def build_line(cells, left, mid, right, fill='─'):
                parts = []
                for i, cell in enumerate(cells):
                    width = col_widths[i] if i < len(col_widths) else 10
                    # Pad cell to width (simple padding for mixed text)
                    padding = width - len(cell)
                    left_pad = padding // 2
                    right_pad = padding - left_pad
                    parts.append(' ' * left_pad + cell + ' ' * right_pad)
                return left + mid.join(parts) + right

            result = []
            # Top border
            result.append(build_line([''] * num_cols, '┌', '┬', '┐', '─'))
            # Header row
            if rows:
                result.append(build_line(rows[0], '│', '│', '│'))
                # Header separator
                result.append(build_line([''] * num_cols, '├', '┼', '┤', '─'))
            # Data rows
            for row in rows[1:]:
                result.append(build_line(row, '│', '│', '│'))
            # Bottom border
            result.append(build_line([''] * num_cols, '└', '┴', '┘', '─'))

            return '\n'.join(result)

        return table_pattern.sub(convert_table, content)

    # ------------------------------------------------------------------
    # Long-polling loop
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        """Continuously poll for new updates via getUpdates."""
        while self._running:
            try:
                data = {
                    "offset": str(self._offset),
                    "timeout": str(POLL_TIMEOUT),
                }
                resp = await self._api_request(
                    "getUpdates",
                    data=data,
                    timeout=POLL_TIMEOUT + 30,
                )
                if not resp.get("ok"):
                    logger.warning("[bale] Poll error: %s", resp.get("error"))
                    await asyncio.sleep(_POLL_RETRY_DELAY)
                    continue

                updates = resp.get("result", [])
                for update in updates:
                    update_id = update.get("update_id", 0)
                    if update_id >= self._offset:
                        self._offset = update_id + 1
                    await self._process_update(update)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("[bale] Poll loop error: %s", e)
                await asyncio.sleep(_POLL_RETRY_DELAY)

    # ------------------------------------------------------------------
    # Update processing
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Inline keyboard support
    # ------------------------------------------------------------------

    async def answer_callback_query(
        self, callback_query_id: str, text: str = "", show_alert: bool = False
    ) -> bool:
        """Answer a callback query from an inline keyboard button press."""
        data = {"callback_query_id": callback_query_id}
        if text:
            data["text"] = text
        if show_alert:
            data["show_alert"] = "true"
        resp = await self._api_request("answerCallbackQuery", data=data)
        return resp.get("ok", False)

    async def send_with_inline_keyboard(
        self,
        chat_id: str,
        text: str,
        inline_keyboard: list[list[dict]],
        reply_to: Optional[str] = None,
    ) -> SendResult:
        """Send a message with inline keyboard buttons.

        inline_keyboard: 2D array of button rows, e.g.:
        [
            [{"text": "Yes", "callback_data": "yes"}, {"text": "No", "callback_data": "no"}],
            [{"text": "Cancel", "callback_data": "cancel"}]
        ]
        """
        import json as _json

        data: dict[str, Any] = {
            "chat_id": str(chat_id),
            "text": text,
            "reply_markup": _json.dumps({"inline_keyboard": inline_keyboard}),
        }
        if reply_to:
            data["reply_to_message_id"] = str(reply_to)

        resp = await self._api_request("sendMessage", data=data)
        if not resp.get("ok"):
            return SendResult(
                success=False,
                error=resp.get("error", "sendMessage with keyboard failed"),
            )
        msg = resp.get("result", {})
        return SendResult(
            success=True,
            message_id=str(msg.get("message_id", "")),
        )

    async def edit_message_reply_markup(
        self,
        chat_id: str,
        message_id: str,
        inline_keyboard: Optional[list[list[dict]]] = None,
    ) -> bool:
        """Edit the inline keyboard of an existing message."""
        import json as _json

        data: dict[str, Any] = {
            "chat_id": str(chat_id),
            "message_id": str(message_id),
        }
        if inline_keyboard is not None:
            data["reply_markup"] = _json.dumps({"inline_keyboard": inline_keyboard})
        else:
            data["reply_markup"] = _json.dumps({"inline_keyboard": []})

        resp = await self._api_request("editMessageReplyMarkup", data=data)
        return resp.get("ok", False)

    async def _process_update(self, update: dict) -> None:
        """Convert a Bale update into a MessageEvent and dispatch it."""
        # ── Handle callback_query (inline button press) ──
        callback_query = update.get("callback_query")
        if callback_query is not None:
            await self._handle_callback_query(callback_query)
            return

        message = update.get("message") or update.get("edited_message")
        if message is None:
            return

        # Extract text
        text = message.get("text", "")
        caption = message.get("caption", "")

        # Determine message type
        message_type = MessageType.TEXT
        media_urls: list[str] = []
        media_types: list[str] = []

        if message.get("photo"):
            message_type = MessageType.PHOTO
            # Use the largest photo
            photos = message["photo"]
            if photos:
                largest = photos[-1]
                file_id = largest.get("file_id", "")
                media_urls.append(file_id)
                media_types.append("image")
        elif message.get("document"):
            message_type = MessageType.DOCUMENT
            doc = message["document"]
            file_id = doc.get("file_id", "")
            media_urls.append(file_id)
            media_types.append("document")
        elif message.get("voice"):
            message_type = MessageType.VOICE
            voice = message["voice"]
            file_id = voice.get("file_id", "")
            media_urls.append(file_id)
            media_types.append("audio")
        elif message.get("audio"):
            message_type = MessageType.AUDIO
            audio = message["audio"]
            file_id = audio.get("file_id", "")
            media_urls.append(file_id)
            media_types.append("audio")
        elif message.get("video"):
            message_type = MessageType.VIDEO
            video = message["video"]
            file_id = video.get("file_id", "")
            media_urls.append(file_id)
            media_types.append("video")
        elif message.get("sticker"):
            message_type = MessageType.STICKER
        elif message.get("location"):
            message_type = MessageType.LOCATION

        # Use caption as text if main text is empty
        if not text and caption:
            text = caption

        if not text and message_type == MessageType.TEXT:
            # No text content at all (e.g. sticker-only)
            text = "[media]"

        # Build source
        chat = message.get("chat", {})
        chat_id = str(chat.get("id", ""))
        chat_type_raw = chat.get("type", "private")
        type_map = {"private": "dm", "group": "group", "supergroup": "group", "channel": "channel"}
        chat_type = type_map.get(chat_type_raw, "dm")
        chat_name = chat.get("title") or chat.get("first_name") or chat_id

        user = message.get("from", {})
        user_id = str(user.get("id", ""))
        user_name_parts = []
        if user.get("first_name"):
            user_name_parts.append(user["first_name"])
        if user.get("last_name"):
            user_name_parts.append(user["last_name"])
        user_name = " ".join(user_name_parts) or user.get("username") or user_id

        # Thread support for forum topics
        thread_id = None
        if message.get("message_thread_id"):
            thread_id = str(message["message_thread_id"])

        source = self.build_source(
            chat_id=chat_id,
            chat_name=chat_name,
            chat_type=chat_type,
            user_id=user_id,
            user_name=user_name,
            thread_id=thread_id,
            message_id=str(message.get("message_id", "")),
        )

        # Reply info
        reply_to_message_id = None
        reply_to_text = None
        reply_to_author_id = None
        reply_to_author_name = None
        reply_to_is_own = False

        reply_to_msg = message.get("reply_to_message")
        if reply_to_msg:
            reply_to_message_id = str(reply_to_msg.get("message_id", ""))
            reply_to_text = reply_to_msg.get("text", "")
            reply_user = reply_to_msg.get("from", {})
            reply_to_author_id = str(reply_user.get("id", ""))
            reply_to_author_name = reply_user.get("first_name", "")
            if reply_user.get("is_bot"):
                reply_to_is_own = True

        # Timestamp
        msg_date = message.get("date", int(time.time()))
        timestamp = datetime.fromtimestamp(msg_date, tz=timezone.utc)

        event = MessageEvent(
            text=text,
            message_type=message_type,
            source=source,
            raw_message=message,
            message_id=str(message.get("message_id", "")),
            media_urls=media_urls,
            media_types=media_types,
            reply_to_message_id=reply_to_message_id,
            reply_to_text=reply_to_text,
            reply_to_author_id=reply_to_author_id,
            reply_to_author_name=reply_to_author_name,
            reply_to_is_own_message=reply_to_is_own,
            timestamp=timestamp,
        )

        # Dispatch to the agent
        task = asyncio.create_task(self.handle_message(event))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _handle_callback_query(self, callback_query: dict) -> None:
        """Handle an inline keyboard button press (callback_query)."""
        cb_id = callback_query.get("id", "")
        data = callback_query.get("data", "")
        message = callback_query.get("message") or callback_query.get("inline_message")
        from_user = callback_query.get("from", {})

        if not data:
            # No callback_data — just answer to dismiss spinner
            await self.answer_callback_query(cb_id)
            return

        # ── Handle exec-approval callbacks (ea:choice:approval_id) ──
        if data.startswith("ea:"):
            parts = data.split(":", 2)
            if len(parts) == 3:
                choice = parts[1]  # once, session, always, deny
                try:
                    approval_id = int(parts[2])
                except ValueError:
                    await self.answer_callback_query(cb_id)
                    return

                session_key = self._approval_state.pop(approval_id, None)
                if not session_key:
                    await self.answer_callback_query(cb_id, text="This approval has already been resolved.")
                    return

                label_map = {
                    "once": "Approved once",
                    "session": "Approved for session",
                    "always": "Approved permanently",
                    "deny": "Denied",
                }
                user_display = from_user.get("first_name", "User")
                label = label_map.get(choice, "Resolved")

                await self.answer_callback_query(cb_id, text=label)

                # Edit message to show decision, remove buttons
                if message:
                    msg_id = str(message.get("message_id", ""))
                    chat_id = str(message.get("chat", {}).get("id", ""))
                    import json as _json
                    edit_data = {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": f"{label} by {user_display}",
                        "reply_markup": _json.dumps({"inline_keyboard": []}),
                    }
                    await self._api_request("editMessageText", data=edit_data)

                # Resolve the approval — unblocks the agent thread
                try:
                    from tools.approval import resolve_gateway_approval
                    count = resolve_gateway_approval(session_key, choice)
                    logger.info(
                        "[bale] Button resolved %d approval(s) for session %s (choice=%s, user=%s)",
                        count, session_key, choice, user_display,
                    )
                except Exception as exc:
                    logger.error("Failed to resolve gateway approval from Bale button: %s", exc)
            return

        # ── Handle slash-confirm callbacks (sc:choice:confirm_id) ──
        if data.startswith("sc:"):
            parts = data.split(":", 2)
            if len(parts) == 3:
                choice = parts[1]  # once, always, cancel
                confirm_id = parts[2]

                # Auto-answer the callback query
                await self.answer_callback_query(cb_id)

                # Build source from the callback's chat/user info
                if message:
                    chat = message.get("chat", {})
                    chat_id_str = str(chat.get("id", ""))
                    chat_type_raw = chat.get("type", "private")
                    type_map = {"private": "dm", "group": "group", "supergroup": "group", "channel": "channel"}
                    chat_type_str = type_map.get(chat_type_raw, "dm")
                    chat_name_str = chat.get("title") or chat.get("first_name") or chat_id_str
                    msg_id_str = str(message.get("message_id", ""))
                else:
                    chat_id_str = str(from_user.get("id", ""))
                    chat_type_str = "dm"
                    chat_name_str = from_user.get("first_name", chat_id_str)
                    msg_id_str = callback_query.get("inline_message_id", "")

                user_id_str = str(from_user.get("id", ""))
                user_name_parts2 = []
                if from_user.get("first_name"):
                    user_name_parts2.append(from_user["first_name"])
                if from_user.get("last_name"):
                    user_name_parts2.append(from_user["last_name"])
                user_name_str = " ".join(user_name_parts2) or from_user.get("username") or user_id_str

                source2 = self.build_source(
                    chat_id=chat_id_str,
                    chat_name=chat_name_str,
                    chat_type=chat_type_str,
                    user_id=user_id_str,
                    user_name=user_name_str,
                    message_id=msg_id_str,
                )

                event2 = MessageEvent(
                    text=f"[callback:sc:{choice}:{confirm_id}]",
                    message_type=MessageType.TEXT,
                    source=source2,
                    raw_message=callback_query,
                    message_id=msg_id_str,
                    metadata={
                        "callback_query_id": cb_id,
                        "callback_data": data,
                        "is_callback": True,
                    },
                    timestamp=datetime.now(timezone.utc),
                )
                task2 = asyncio.create_task(self.handle_message(event2))
                self._background_tasks.add(task2)
                task2.add_done_callback(self._background_tasks.discard)
            return

        # ── Build source from the callback's chat/user info ──
        if message:
            chat = message.get("chat", {})
            chat_id = str(chat.get("id", ""))
            chat_type_raw = chat.get("type", "private")
            type_map = {"private": "dm", "group": "group", "supergroup": "group", "channel": "channel"}
            chat_type = type_map.get(chat_type_raw, "dm")
            chat_name = chat.get("title") or chat.get("first_name") or chat_id
            msg_id = str(message.get("message_id", ""))
        else:
            # inline_message_id — no chat context
            chat_id = str(from_user.get("id", ""))
            chat_type = "dm"
            chat_name = from_user.get("first_name", chat_id)
            msg_id = callback_query.get("inline_message_id", "")

        user_id = str(from_user.get("id", ""))
        user_name_parts = []
        if from_user.get("first_name"):
            user_name_parts.append(from_user["first_name"])
        if from_user.get("last_name"):
            user_name_parts.append(from_user["last_name"])
        user_name = " ".join(user_name_parts) or from_user.get("username") or user_id

        source = self.build_source(
            chat_id=chat_id,
            chat_name=chat_name,
            chat_type=chat_type,
            user_id=user_id,
            user_name=user_name,
            message_id=msg_id,
        )

        # Create a text event with the callback data prefixed
        event = MessageEvent(
            text=f"[callback:{data}]",
            message_type=MessageType.TEXT,
            source=source,
            raw_message=callback_query,
            message_id=msg_id,
            metadata={
                "callback_query_id": cb_id,
                "callback_data": data,
                "is_callback": True,
            },
            timestamp=datetime.now(timezone.utc),
        )

        # Auto-answer the callback query to dismiss the loading spinner
        asyncio.create_task(self.answer_callback_query(cb_id))

        # Dispatch to the agent
        task = asyncio.create_task(self.handle_message(event))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)


# ──────────────────────────────────────────────────────────────────────
# Plugin registration
# ──────────────────────────────────────────────────────────────────────


def _is_connected(config) -> bool:
    """Bale is connected when BALE_BOT_TOKEN is present."""
    return bool((os.getenv("BALE_BOT_TOKEN") or "").strip())


def _build_adapter(config):
    """Factory wrapper that constructs BaleAdapter from a PlatformConfig."""
    return BaleAdapter(config)


async def _standalone_send(pconfig, chat_id, message, *, thread_id=None, media_files=None, force_document=False):
    """Out-of-process Bale delivery for cron jobs."""
    import aiohttp

    token = getattr(pconfig, "api_key", None) or os.getenv("BALE_BOT_TOKEN", "")
    if not token:
        return {"error": "BALE_BOT_TOKEN not set"}

    api_base = f"{BALE_API_BASE}/bot{token}"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            # Send media files first if present
            if media_files:
                for media_path, is_voice in media_files:
                    if not os.path.exists(str(media_path)):
                        continue
                    ext = os.path.splitext(str(media_path))[1].lower()
                    if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
                        data = aiohttp.FormData()
                        data.add_field("chat_id", str(chat_id))
                        if thread_id:
                            data.add_field("message_thread_id", str(thread_id))
                        if message:
                            data.add_field("caption", message[:1024])
                        file_data = open(str(media_path), "rb").read()
                        data.add_field("photo", file_data, filename=os.path.basename(str(media_path)), content_type="image/png")
                        async with session.post(f"{api_base}/sendPhoto", data=data) as resp:
                            body = await resp.json()
                            if body.get("ok"):
                                return {
                                    "success": True,
                                    "platform": "bale",
                                    "chat_id": chat_id,
                                    "message_id": body.get("result", {}).get("message_id", ""),
                                }
                    elif ext in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
                        data = aiohttp.FormData()
                        data.add_field("chat_id", str(chat_id))
                        if thread_id:
                            data.add_field("message_thread_id", str(thread_id))
                        if message:
                            data.add_field("caption", message[:1024])
                        file_data = open(str(media_path), "rb").read()
                        data.add_field("video", file_data, filename=os.path.basename(str(media_path)), content_type="video/mp4")
                        async with session.post(f"{api_base}/sendVideo", data=data) as resp:
                            body = await resp.json()
                            if body.get("ok"):
                                return {
                                    "success": True,
                                    "platform": "bale",
                                    "chat_id": chat_id,
                                    "message_id": body.get("result", {}).get("message_id", ""),
                                }
                    elif ext in {".ogg", ".opus", ".oga", ".mp3", ".m4a", ".wav", ".flac"}:
                        endpoint = "sendVoice" if ext in {".ogg", ".opus", ".oga"} else "sendAudio"
                        data = aiohttp.FormData()
                        data.add_field("chat_id", str(chat_id))
                        if thread_id:
                            data.add_field("message_thread_id", str(thread_id))
                        if message:
                            data.add_field("caption", message[:1024])
                        field_name = endpoint.replace("send", "").lower()
                        file_data = open(str(media_path), "rb").read()
                        data.add_field(field_name, file_data, filename=os.path.basename(str(media_path)), content_type="audio/ogg" if ext in {".ogg", ".opus", ".oga"} else "audio/mpeg")
                        async with session.post(f"{api_base}/{endpoint}", data=data) as resp:
                            body = await resp.json()
                            if body.get("ok"):
                                return {
                                    "success": True,
                                    "platform": "bale",
                                    "chat_id": chat_id,
                                    "message_id": body.get("result", {}).get("message_id", ""),
                                }
                    else:
                        data = aiohttp.FormData()
                        data.add_field("chat_id", str(chat_id))
                        if thread_id:
                            data.add_field("message_thread_id", str(thread_id))
                        if message:
                            data.add_field("caption", message[:1024])
                        file_data = open(str(media_path), "rb").read()
                        data.add_field("document", file_data, filename=os.path.basename(str(media_path)), content_type="application/octet-stream")
                        async with session.post(f"{api_base}/sendDocument", data=data) as resp:
                            body = await resp.json()
                            if body.get("ok"):
                                return {
                                    "success": True,
                                    "platform": "bale",
                                    "chat_id": chat_id,
                                    "message_id": body.get("result", {}).get("message_id", ""),
                                }

            # Send text message
            data = {"chat_id": str(chat_id), "text": message}
            if thread_id:
                data["message_thread_id"] = str(thread_id)
            async with session.post(f"{api_base}/sendMessage", data=data) as resp:
                body = await resp.json()
                if not body.get("ok"):
                    return {"error": body.get("description", "sendMessage failed")}
                return {
                    "success": True,
                    "platform": "bale",
                    "chat_id": chat_id,
                    "message_id": body.get("result", {}).get("message_id", ""),
                }
    except Exception as e:
        return {"error": f"Bale send failed: {e}"}


def register(ctx) -> None:
    """Plugin entry point — called by the Hermes plugin system."""
    ctx.register_platform(
        name="bale",
        label="Bale",
        adapter_factory=_build_adapter,
        check_fn=check_bale_requirements,
        is_connected=_is_connected,
        required_env=["BALE_BOT_TOKEN"],
        install_hint="pip install aiohttp",
        allowed_users_env="BALE_ALLOWED_USERS",
        allow_all_env="BALE_ALLOW_ALL_USERS",
        cron_deliver_env_var="BALE_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send,
        max_message_length=MAX_BALE_MESSAGE_LENGTH,
        emoji="💚",
        allow_update_command=True,
    )
