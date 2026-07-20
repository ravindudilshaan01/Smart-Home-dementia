"""Execute a read-only Python expression through a shared Kaggle kernel."""

from __future__ import annotations

import json
import os
import sys
import time
import uuid

import requests
import websocket


def main() -> None:
    base = os.environ["KAGGLE_PROXY_URL"].rstrip("/")
    code = sys.stdin.read()
    response = requests.post(f"{base}/api/kernels", json={"name": "python3"}, timeout=30)
    response.raise_for_status()
    kernel_id = response.json()["id"]
    ws_base = base.replace("https://", "wss://").replace("http://", "ws://")
    socket = websocket.create_connection(
        f"{ws_base}/api/kernels/{kernel_id}/channels", timeout=30
    )
    message_id = uuid.uuid4().hex
    message = {
        "header": {
            "msg_id": message_id,
            "username": "digital_guardian",
            "session": uuid.uuid4().hex,
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "channel": "shell",
        "buffers": [],
    }
    socket.send(json.dumps(message))
    try:
        while True:
            payload = json.loads(socket.recv())
            if payload.get("parent_header", {}).get("msg_id") != message_id:
                continue
            msg_type = payload.get("msg_type")
            content = payload.get("content", {})
            if msg_type == "stream":
                print(content.get("text", ""), end="")
            elif msg_type in {"execute_result", "display_data"}:
                print(content.get("data", {}).get("text/plain", ""))
            elif msg_type == "error":
                print("\n".join(content.get("traceback", [])), file=sys.stderr)
                raise SystemExit(1)
            elif msg_type == "execute_reply":
                break
    finally:
        socket.close()
        requests.delete(f"{base}/api/kernels/{kernel_id}", timeout=30)


if __name__ == "__main__":
    main()
