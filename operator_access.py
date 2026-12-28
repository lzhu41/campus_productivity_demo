"""An SSH-forwardable Unix listener with no TCP management port."""
import base64
import binascii
import hmac
import os
import re
import socket
import socketserver
import stat
import struct
import threading
from contextlib import contextmanager


def allowed(path, headers):
    """True when there is no access token, or the request carries it as a Basic password."""
    try:
        token = path.read_text("utf-8").strip()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    scheme, _, value = headers.get("Authorization", "").partition(" ")
    try:
        given = base64.b64decode(value, validate=True).decode("utf-8").partition(":")[2]
    except (binascii.Error, UnicodeDecodeError):
        return False
    return not token or scheme == "Basic" and hmac.compare_digest(given.encode(), token.encode())


def local_request(headers, post):
    host = headers.get("Host", "")
    if not re.fullmatch(r"127\.0\.0\.1:[0-9]{1,5}", host) or len(headers.get_all("Host", [])) != 1:
        return False
    if headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
        return False
    return not post or (headers.get("Origin") == "http://" + host
                        and headers.get("X-Campus-UI") == "1")


def drop_stale(path):
    """Remove our own socket file when nothing listens on it, as after a hard reboot.

    Anything else at that path (a live socket, a file, a link) is left for the caller to refuse.
    """
    try:
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            return
        with socket.socket(socket.AF_UNIX) as probe:
            probe.settimeout(2)
            probe.connect(str(path))
    except ConnectionRefusedError:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@contextmanager
def operator_socket(path, server, handler):
    if not path:
        yield
        return
    parent = path.parent.stat()
    drop_stale(path)
    if (not path.is_absolute() or path.resolve() != path or parent.st_uid != os.getuid()
            or parent.st_mode & 0o077 or path.exists()):
        raise ValueError("Operator socket requires an unused path in a private owner-only directory")

    class PrivateHTTP(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

        def verify_request(self, request, client_address):
            credentials = request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            return struct.unpack("3i", credentials)[1] == os.getuid()

        def finish_request(self, request, client_address):
            class OperatorHandler(handler):
                operator = True
            OperatorHandler(request, ("127.0.0.1", 0), server)

    with PrivateHTTP(str(path), handler) as listener:
        path.chmod(0o600)
        thread = threading.Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            listener.shutdown()
            path.unlink(missing_ok=True)
