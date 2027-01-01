"""Exercise the timed local HTTP transport entirely in memory."""
from http.client import HTTPResponse
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from scripts import http_probe as local, probe_slots as api


def response(code):
    body = json.dumps({"result": "一"}, ensure_ascii=False).encode()
    raw = (f"HTTP/1.1 {code} Reply\r\nContent-Type: application/json\r\n"
           "Location: http://127.0.0.1:8081/other\r\n"
           f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
    sock = Mock()
    sock.makefile.return_value = BytesIO(raw)
    reply = HTTPResponse(sock)
    reply.begin()
    return reply


class TimedClient(unittest.TestCase):
    def test_utf8_body_and_deadline(self):
        data = {"id_slot": 1, "prompt": "测试"}
        with patch.object(local, "build_opener", side_effect=AssertionError), \
                patch.object(local, "LoopbackConnection") as make:
            conn = make.return_value
            conn.getresponse.return_value = response(200)
            result = api.post("http://127.0.0.1:8093", "/completion", data)
            self.assertEqual(result, {"result": "一"})
            make.assert_called_once_with("127.0.0.1:8093", timeout=300)
            call = conn.request.call_args
            self.assertEqual(call.args[:2], ("POST", "/completion"))
            self.assertEqual(call.args[2], json.dumps(data, ensure_ascii=False).encode())
            headers = {k.lower(): v for k, v in call.args[3].items()}
            self.assertEqual(headers["content-type"], "application/json")
            self.assertEqual(headers["connection"].lower(), "close")

    def test_http_errors_and_no_reposts(self):
        for code in (301, 307, 400, 409, 503):
            with self.subTest(status=code), patch.object(local, "LoopbackConnection") as make:
                conn = make.return_value
                conn.getresponse.return_value = response(code)
                with self.assertRaises(HTTPError) as caught:
                    api.post("http://127.0.0.1:8093", "/completion", {})
                self.assertEqual(caught.exception.code, code)
                caught.exception.close()
                conn.request.assert_called_once()

    def test_local_handler_cannot_open_a_different_protocol(self):
        with self.assertRaises(URLError):
            api.local_opener().open(Request("https://127.0.0.1:8093/"))

    def test_connect_retry_happens_before_one_post(self):
        sock = Mock()
        before, delay = local.connect_stats()
        with patch("socket.create_connection", side_effect=[TimeoutError(), sock]) as create:
            conn = local.LoopbackConnection("127.0.0.1", 8093, timeout=300)
            conn.request("POST", "/completion", body=b"body")
            self.assertEqual(conn.timeout, 300)
            self.assertEqual([c.args[1] for c in create.call_args_list], [1, 299])
            sock.settimeout.assert_called_once_with(300)
            parts = [call.args[0] for call in sock.sendall.call_args_list]
            self.assertEqual(b"".join(parts).count(b"POST /completion "), 1)
            self.assertEqual(parts[-1], b"body")
            conn.close()
        after, stalled = local.connect_stats()
        self.assertEqual(after, before+1)
        self.assertGreaterEqual(stalled, delay)

    def test_only_one_new_attempt_and_no_retry_after_connection(self):
        with patch("socket.create_connection", side_effect=TimeoutError()) as create:
            conn = local.LoopbackConnection("127.0.0.1", 8093, timeout=10)
            with self.assertRaises(TimeoutError):
                conn.request("POST", "/completion", body=b"body")
            self.assertEqual(create.call_count, 2)
            self.assertEqual(conn.timeout, 10)
        sock = Mock()
        sock.sendall.side_effect = [None, TimeoutError()]
        with patch("socket.create_connection", return_value=sock) as create:
            conn = local.LoopbackConnection("127.0.0.1", 8093, timeout=10)
            with self.assertRaises(TimeoutError):
                conn.request("POST", "/completion", body=b"body")
            create.assert_called_once()
            conn.close()

    def test_no_retry_on_refusal_short_timeout_or_other_host(self):
        for target, timeout, error in (("127.0.0.1", 30, ConnectionRefusedError),
                                       ("127.0.0.1", 1, TimeoutError),
                                       ("127.0.0.1.invalid", 30, TimeoutError)):
            with self.subTest(target=target, timeout=timeout), \
                    patch("socket.create_connection", side_effect=error()) as create:
                conn = local.LoopbackConnection(target, 8093, timeout=timeout)
                with self.assertRaises(error):
                    conn.request("POST", "/completion", body=b"body")
                create.assert_called_once()
                self.assertEqual(conn.timeout, timeout)
                first = 1 if error is ConnectionRefusedError else timeout
                self.assertEqual(create.call_args.args[1], first)

    def test_concurrent_clients_are_independent(self):
        from scripts import concurrency, staggered
        base = "http://127.0.0.1:8093"
        with patch.object(local, "build_opener", side_effect=AssertionError):
            a, b = concurrency.client_for(base), staggered.client_for(base)
            self.assertIsNot(a, b)
            self.assertEqual([type(h) for h in a.handlers], [type(h) for h in b.handlers])
            self.assertTrue(all(x is not y for x, y in zip(a.handlers, b.handlers, strict=True)))

    def test_preserve_other_clients(self):
        for base in ("https://127.0.0.1:8093", "http://127.0.0.1.invalid:8093"):
            with self.subTest(base=base), patch.object(local, "build_opener") as make:
                make.return_value.open.return_value = response(200)
                self.assertEqual(api.post(base, "/completion", {}), {"result": "一"})
                make.assert_called_once()
