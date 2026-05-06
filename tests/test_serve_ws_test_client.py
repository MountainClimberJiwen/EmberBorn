import http.client
import threading
import unittest
from http.server import ThreadingHTTPServer

from scripts.serve_ws_test_client import TestPageHandler


class TestServeWsTestClient(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), TestPageHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _get(self, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="ignore")
        conn.close()
        return resp.status, body, dict(resp.getheaders())

    def test_serves_client_page_on_root_and_client_test(self):
        for path in ["/", "/client/test"]:
            status, body, headers = self._get(path)
            self.assertEqual(status, 200)
            self.assertIn("OpenVoice WS Test", body)
            self.assertEqual(headers.get("Content-Type"), "text/html; charset=utf-8")

    def test_returns_404_for_unknown_path(self):
        status, body, _ = self._get("/missing")
        self.assertEqual(status, 404)
        self.assertIn("Not Found", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
