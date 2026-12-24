"""Optional drain of the preceding P1 release, restricted to existing workspaces."""
import json
import re
from http.client import HTTPConnection, HTTPException

from ingest import InputError


def relay(path, token, data):
    if path not in ("/session", "/poll", "/stop", "/export", "/preview", "/trial", "/prepare", "/start"):
        raise InputError("旧版操作不可用 / Previous workspace only")
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        raise PermissionError
    if path in ("/preview", "/trial", "/prepare", "/start"):
        route = data.get("route")
        if not isinstance(route, dict) or any(isinstance(v, str) and v.startswith("owned:")
                                             for v in route.values()):
            raise InputError("旧会话不再占用托管容器，请打开新版 / Open a new workspace")
    conn = HTTPConnection("127.0.0.1", 48839, timeout=180)
    try:
        def request(endpoint, body):
            conn.request("POST", endpoint, json.dumps(body).encode(),
                         {"Content-Type": "application/json", "X-Workspace": token})
            response = conn.getresponse()
            return response.status, response.read()

        if path == "/session":
            # Old /session creates new workspaces. Only reconnect an existing one.
            status, _ = request("/poll", {"id": ""})
            if status != 404:
                raise PermissionError
        return request(path, data)
    except (OSError, HTTPException) as exc:
        if isinstance(exc, PermissionError):
            raise
        raise InputError("旧会话服务不可用 / Previous release unavailable") from exc
    finally:
        conn.close()
