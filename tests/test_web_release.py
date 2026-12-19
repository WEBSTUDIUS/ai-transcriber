import time
from types import SimpleNamespace

import pytest
import requests


def submit(client, **options):
    response = client.post("/api/jobs", files={"file": ("note.txt", b"private transcript")},
                           data={key: str(value) for key, value in options.items()})
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


def wait_for(client, job_id, status):
    deadline = time.monotonic() + 5
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("failed", "completed", "interrupted"):
            assert job["status"] == status, job
            return job
        assert time.monotonic() < deadline, job
        time.sleep(.01)


def test_summary_retry_uses_saved_transcript_after_restart(web, monkeypatch):
    module, client = web
    from ai_transcriber.web import processor

    def unavailable(*args):
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(processor, "_summarize_with_llm", unavailable)
    job_id = submit(client)
    assert wait_for(client, job_id, "failed")["stage"] == "summary"
    assert client.get(f"/api/jobs/{job_id}/preview").json() == {
        "text": "private transcript", "truncated": False,
    }
    for source in module.UPLOAD_DIR.iterdir():
        source.unlink()
    module.jobs.stop()
    module.jobs.start(module._restore_job)

    monkeypatch.setattr(processor, "_summarize_with_llm", lambda *args: "Recovered summary")
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 200
    wait_for(client, job_id, "completed")
    assert "Recovered summary" in client.get(f"/api/jobs/{job_id}/file?kind=summary").text


@pytest.mark.parametrize("failure", ["attachment_rejected", "create_timeout", "attachment_timeout"])
def test_bitrix_retry_does_not_duplicate_requests(web, monkeypatch, failure):
    module, client = web
    from ai_transcriber.web import processor

    monkeypatch.setenv("BITRIX_ENTITY_TYPE_ID", "42")
    monkeypatch.setenv("WEBHOOK_IT_TASK", "https://portal.example/rest/test/")
    monkeypatch.setattr(processor, "_summarize_with_llm", lambda *args: "Summary")
    calls = []

    def post(url, **kwargs):
        operation = url.rsplit("/", 1)[-1]
        calls.append(operation)
        if operation == "crm.item.add.json":
            if failure == "create_timeout":
                raise requests.Timeout
            payload = {"result": {"item": {"id": 123}}}
        else:
            assert kwargs["json"]["fields"]["ENTITY_ID"] == 123
            if len(calls) == 2 and failure == "attachment_timeout":
                raise requests.Timeout
            payload = ({"error": "ACCESS_DENIED"} if len(calls) == 2
                       else {"result": 456})
        return SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr(requests, "post", post)
    job_id = submit(client, send="true", send_endpoint="it_task")
    job = wait_for(client, job_id, "failed")
    assert job["summary_file"]
    assert module.jobs.payload(job_id)["options"]["send_endpoint"] is None
    module.jobs.stop()
    module.jobs.start(module._restore_job)

    retry = client.post(f"/api/jobs/{job_id}/retry")
    if failure == "attachment_rejected":
        assert job["bitrix_item_id"] == 123
        assert retry.status_code == 200
        assert wait_for(client, job_id, "completed")["bitrix_state"] == "sent"
        assert calls == ["crm.item.add.json", "crm.timeline.comment.add.json",
                         "crm.timeline.comment.add.json"]
    else:
        assert retry.status_code == 409
        assert calls.count("crm.item.add.json") == 1
        assert calls.count("crm.timeline.comment.add.json") == (failure == "attachment_timeout")


def test_retention_and_upload_boundaries(web, monkeypatch):
    module, client = web
    monkeypatch.setattr(module, "MAX_TEXT_BYTES", len(b"private transcript"))
    oversize = client.post("/api/jobs", files={"file": ("note.txt", b"private transcript!")})
    assert oversize.status_code == 413
    assert list(module.UPLOAD_DIR.iterdir()) == []
    from ai_transcriber.web import processor

    monkeypatch.setattr(processor, "_summarize_with_llm", lambda *args: "Summary")
    old = submit(client)
    wait_for(client, old, "completed")
    monkeypatch.setattr(module, "PREVIEW_BYTES", 7)
    assert client.get(f"/api/jobs/{old}/preview").json() == {"text": "private", "truncated": True}
    module.jobs.update(old, finished_at=time.time() - 31 * 86400)
    active = module.jobs.create("active.txt")
    active_file = module.UPLOAD_DIR / f"{active.id}.txt"
    active_file.write_text("active")
    module._expire_jobs()
    assert active_file.exists()
    assert client.get(f"/api/jobs/{old}").status_code == 404
    assert not list(module.UPLOAD_DIR.glob(f"{old}.*"))
    assert not (module.OUTPUT_DIR / old).exists()


def test_media_upload_accepts_exact_limit_and_rejects_larger_body(web, monkeypatch):
    module, client = web
    monkeypatch.setattr(module, "MAX_UPLOAD_BYTES", 4)
    monkeypatch.setattr(module, "process_job", lambda *args: None)
    response = client.post("/api/jobs", files={"file": ("sample.wav", b"four")},
                           data={"summary": "false"})
    assert response.status_code == 200
    wait_for(client, response.json()["job_id"], "completed")
    response = client.post("/api/jobs", files={"file": ("sample.wav", b"fives")},
                           data={"summary": "false"})
    assert response.status_code == 413
    assert len(list(module.UPLOAD_DIR.iterdir())) == 1


def test_launcher_recovers_from_incomplete_health_response(tmp_path, monkeypatch):
    import io
    import json
    import os
    from hashlib import sha256
    from http.client import IncompleteRead
    from unittest.mock import Mock

    from ai_transcriber.web import launcher

    state = {"service": "ai-transcriber", "ready": True,
             "instance": sha256(os.fsencode(tmp_path.resolve())).hexdigest()}
    client = Mock()
    client.open.side_effect = [IncompleteRead(b"{"), io.BytesIO(json.dumps(state).encode())]
    monkeypatch.setattr(launcher, "build_opener", lambda *args: client)
    monkeypatch.setattr(launcher.subprocess, "Popen", Mock())
    browser = Mock()
    monkeypatch.setattr(launcher.webbrowser, "open", browser)
    url = launcher.open_web(tmp_path, 8000)
    browser.assert_called_once_with("http://127.0.0.1:8000")
    assert url == "http://127.0.0.1:8000"
