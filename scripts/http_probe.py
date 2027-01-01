"""Direct HTTP for the engine's loopback probes. Never retry a POST."""
from http.client import HTTPConnection
import threading
import time
from urllib.parse import urlsplit
from urllib.request import (HTTPDefaultErrorHandler, HTTPErrorProcessor, HTTPHandler,
                            OpenerDirector, ProxyHandler, UnknownHandler, build_opener)

_lock = threading.Lock()
_reconnects = _stall_ns = 0


def connect_stats():
    with _lock:
        return _reconnects, _stall_ns


class LoopbackConnection(HTTPConnection):
    # Some simultaneous local TCP handshakes time out even on an idle
    # echo server. Only the handshake may be attempted a second time.
    first_timeout = 1.0

    def connect(self):
        global _reconnects, _stall_ns
        timeout = self.timeout
        if (self.host != "127.0.0.1" or self._tunnel_host or not self.first_timeout or
                not isinstance(timeout, (float, int)) or timeout < 2*self.first_timeout):
            return super().connect()
        try:
            self.timeout = self.first_timeout
            start = time.perf_counter_ns()
            try:
                super().connect()
            except TimeoutError:
                if self.sock is not None:
                    raise
                # No connected socket yet, so no HTTP bytes were sent.
                # Leave connect refusals, read/write timeouts and HTTP errors alone.
                with _lock:
                    _reconnects += 1
                    _stall_ns += time.perf_counter_ns() - start
                self.timeout = timeout - self.first_timeout
                super().connect()
            self.sock.settimeout(timeout)
        finally:
            self.timeout = timeout


class LocalHandler(HTTPHandler):
    def http_open(self, req):
        return self.do_open(LoopbackConnection, req)


def local_opener():
    # A default HTTPS handler loads the trust store even for loopback
    # HTTP. Use the standard error processor without proxies or redirects.
    client = OpenerDirector()
    for handler in (UnknownHandler(), LocalHandler(), HTTPDefaultErrorHandler(), HTTPErrorProcessor()):
        client.add_handler(handler)
    return client


def client_for(base):
    url = urlsplit(base)
    if url.scheme == "http" and url.hostname == "127.0.0.1":
        return local_opener()
    return build_opener(ProxyHandler({}))
