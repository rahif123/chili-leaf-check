"""Menjalankan demo di laptop ini saja: http://127.0.0.1:4400"""
import http.server, os, webbrowser
os.chdir(os.path.dirname(os.path.abspath(__file__)))
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):  # mengizinkan hitungan memakai beberapa inti prosesor
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()
H.extensions_map = {**H.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm"}
s = http.server.ThreadingHTTPServer(("127.0.0.1", 4400), H)
print("Demo jalan di http://127.0.0.1:4400  (tutup jendela ini untuk berhenti)")
if not os.environ.get("TANPA_BUKA"):
    webbrowser.open("http://127.0.0.1:4400")
s.serve_forever()
