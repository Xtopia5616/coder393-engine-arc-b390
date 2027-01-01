"""Exercise the timed local HTTP transport entirely in memory."""
from http.client import HTTPResponse
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from scripts import probe_slots as api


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
        with patch.object(api, "build_opener", side_effect=AssertionError), \
                patch("http.client.HTTPConnection") as make:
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
            with self.subTest(status=code), patch("http.client.HTTPConnection") as make:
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

    def test_preserve_other_clients(self):
        for base in ("https://127.0.0.1:8093", "http://127.0.0.1.invalid:8093"):
            with self.subTest(base=base), patch.object(api, "build_opener") as make:
                make.return_value.open.return_value = response(200)
                self.assertEqual(api.post(base, "/completion", {}), {"result": "一"})
                make.assert_called_once()
