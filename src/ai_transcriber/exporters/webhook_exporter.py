import json
import base64
import os
import re
from pathlib import Path
from typing import Callable

import requests

# Webhook по умолчанию берётся из окружения.
# Хардкодить продовый токен в коде нельзя — иначе любой вызов
# без явного URL будет слать данные в прод.
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "") or os.getenv("WEBHOOK_IT_TASK", "")

# Portal-specific schema is private configuration, never source code.
ENTITY_TYPE_ID = int(os.getenv("BITRIX_ENTITY_TYPE_ID", "0"))
CATEGORY_ID = int(os.getenv("BITRIX_CATEGORY_ID", "0"))
STAGE_ID = os.getenv("BITRIX_STAGE_ID", "")



def validate_webhook_url(url: str) -> str:
    from urllib.parse import urlsplit
    try:
        parsed = urlsplit(url)
        parsed.port
    except ValueError:
        raise ValueError("Invalid webhook URL") from None
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Webhook URL must be http(s), without credentials, query or fragment")
    return url.rstrip("/") + "/"


def markdown_to_plain_text(markdown_text: str) -> str:
    text = markdown_text

    # Заголовки
    text = re.sub(
        r"^#{1,6}\s*(.+)$",
        r"\n\1\n",
        text,
        flags=re.MULTILINE,
    )

    # Жирный текст
    text = re.sub(
        r"\*\*(.+?)\*\*",
        r"\1",
        text,
    )

    # Курсив
    text = re.sub(
        r"\*(.+?)\*",
        r"\1",
        text,
    )

    # Ненумерованные списки
    text = re.sub(
        r"^\s*[-*]\s+",
        "• ",
        text,
        flags=re.MULTILINE,
    )

    # Нумерованные списки оставляем как есть

    # Убираем лишние пустые строки
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


class BitrixRejected(RuntimeError):
    """Bitrix explicitly rejected the operation."""


def _bitrix_post(url: str, payload: dict, timeout: int) -> dict:
    response = requests.post(url, json=payload, timeout=timeout, allow_redirects=False)
    if 200 <= response.status_code < 300:
        result = response.json()
        if "error" in result:
            raise BitrixRejected(f"Bitrix rejected the request: {result['error']}")
        return result

    if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            error = None
        if error:
            raise BitrixRejected(f"Bitrix rejected the request: {error}")
    response.raise_for_status()
    raise RuntimeError("Unexpected Bitrix response")


def create_smart_process_item(
    webhook_url: str | None = None,
    title: str = "",
    summary_file: str = "",
    file: str = "",
    ids: list[int] | None = None,
    executor: int = 1,
    *,
    item_id: int | None = None,
    before_request: Callable[[str, int], None] | None = None,
    after_request: Callable[[str, int | None], None] | None = None,
):
    webhook_url = webhook_url or os.getenv("WEBHOOK_URL") or os.getenv("WEBHOOK_IT_TASK") or WEBHOOK_URL
    if not webhook_url:
        raise ValueError("Set the Bitrix webhook URL before sending")
    webhook_url = validate_webhook_url(webhook_url)
    entity_type_id = int(os.getenv("BITRIX_ENTITY_TYPE_ID", str(ENTITY_TYPE_ID)))
    if not entity_type_id:
        raise ValueError("Set BITRIX_ENTITY_TYPE_ID and portal field mapping in .env")

    attachment = Path(file)
    if not attachment.is_file():
        raise FileNotFoundError("Transcript file not found")
    if attachment.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Transcript file exceeds 50 MB")
    if item_id is None:
        summary = markdown_to_plain_text(Path(summary_file).read_text(encoding="utf-8"))
        if ids is None:
            ids = json.loads(os.getenv("BITRIX_ASSIGNEE_IDS", "[]"))
        values = {"summary": summary, "assignees": ids, "executor": executor}
        stage_id = os.getenv("BITRIX_STAGE_ID", STAGE_ID)
        fields = {
            "title": title,
            "categoryId": int(os.getenv("BITRIX_CATEGORY_ID", str(CATEGORY_ID))),
            **({"stageId": stage_id} if stage_id else {}),
            **{
                key: (values.get(value, value) if isinstance(value, str) else value)
                for key, value in json.loads(os.getenv("BITRIX_FIELDS_JSON", "{}")).items()
            },
        }
        if before_request:
            before_request("create", entity_type_id)
        try:
            result = _bitrix_post(f"{webhook_url}crm.item.add.json", {
                "entityTypeId": entity_type_id, "useOriginalUfNames": "Y", "fields": fields,
            }, 30)
        except BitrixRejected:
            if after_request:
                after_request("rejected", None)
            raise
        item_id = int(result["result"]["item"]["id"])
        if item_id <= 0:
            raise RuntimeError("Bitrix returned an invalid item ID")
        if after_request:
            after_request("created", item_id)

    encoded = base64.b64encode(attachment.read_bytes()).decode("ascii")
    if before_request:
        before_request("attach", entity_type_id)
    try:
        comment = _bitrix_post(f"{webhook_url}crm.timeline.comment.add.json", {
            "fields": {
                "ENTITY_ID": item_id,
                "ENTITY_TYPE_ID": entity_type_id,
                "COMMENT": "Прикрепленный файл расшифровки",
                "FILES": [[attachment.name, encoded]],
            },
        }, 60)
    except BitrixRejected:
        if after_request:
            after_request("created", item_id)
        raise
    if "result" not in comment or not comment["result"]:
        raise RuntimeError("Bitrix did not confirm the attachment")
    if after_request:
        after_request("sent", item_id)
    return {"item_id": item_id, "comment": comment}


if __name__ == "__main__":
    import os as _os

    _example_webhook = _os.getenv("WEBHOOK_URL", "")
    if not _example_webhook:
        print("Set WEBHOOK_URL env var to run the example.")
    else:
        result = create_smart_process_item(
            webhook_url=_example_webhook,
            title="Example summary",
            summary_file="SUMMARY_EXAMPLE.md",
            file="transcript.txt",
            ids=None
        )

        print(result)
