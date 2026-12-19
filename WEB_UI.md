# AI Transcriber Web UI

## Install and start

From the checkout, run `uv sync --locked`. From a release wheel, use Python 3.12
or 3.13 and install the wheel with pip. For Windows CPU or CUDA setup, follow the
platform instructions in [README.md](README.md).

```bash
ai-transcriber launch
ai-transcriber shortcut
```

`launch` starts the local server, waits until the queue is ready, and opens
`http://127.0.0.1:8000`. It reuses the running instance for the same data
directory. `shortcut` creates a desktop launcher. Use `--directory` if your
desktop is in a different location. On Linux, your desktop may ask you to mark
the launcher trusted. On macOS, the `.command` shortcut runs via Terminal.
The shortcut uses the Python interpreter that created it. Recreate the shortcut
if you move or remove that environment.

`ai-transcriber web` runs the server in the foreground. Use Ctrl+C to stop it.
The launcher's background server continues processing when the browser closes.
If launch fails, see `web-server.log` in the data directory. Both commands
accept `--port`, and `launch` and `shortcut` also accept `--data-dir`.
The release targets local, single-user use.

## Add a job

- Audio and video up to 2 GiB always go through speech recognition. WhisperX
  can align words and optionally distinguish speakers. The faster-whisper
  backend skips diarization.
- Existing text files up to 16 MiB can go directly to summarization.
- Enable summarization or Bitrix24 sending as needed. Bitrix24 needs a summary.
  Model, device, language, and LLM settings are under the processing settings.

The queue accepts up to 20 jobs including the running job. Waiting jobs run in
upload acceptance order and can be cancelled. Reload the page to return to the
queue and history. Each completed stage unlocks preview, copy, and download
for its output. Previews display up to 256 KiB. Downloads include the full file.

## Restart and recovery

Waiting jobs resume after restart. A job that was running when the process
stopped unexpectedly is marked interrupted. Retry reuses saved transcription
and summary files when available. Jobs from older in-memory sessions do not
appear in the queue. Completed jobs from early SQLite builds may have their
downloads but lack the stored settings needed for retries.

For Bitrix24, use a configured preset or enter a webhook URL for the current
attempt. Presets resolve against the environment when processing resumes.
Manual URLs are kept in process memory. If the server restarts before sending,
the transcript and summary can still be saved, and retry prompts for the URL.

After Bitrix24 confirms creation, the queue saves the item ID. An explicit
attachment rejection can be retried against the same item. If the request times
out or the reply cannot confirm the outcome, check the portal before further
action. The interface blocks retry for an uncertain creation or attachment.

## Data directory and retention

Set `AI_TRANSCRIBER_DATA_DIR` to override the default. Existing checkout data
containing a queue or Web UI preferences is reused. New installations use the
user data directory for their platform: Application Support on macOS, Local
AppData on Windows, or XDG data on Linux. An optional `.env` in the data
directory supplies web settings such as Bitrix24 presets.

Queue metadata, uploads, results, and preferences are stored together. One
server can use each directory. Finished, cancelled, failed, and interrupted
jobs and their files expire after 30 days by default. Change
`AI_TRANSCRIBER_RETENTION_DAYS`, or use `0` to keep them indefinitely. Active
jobs are retained. The expiration policy applies to files indexed by the queue.
