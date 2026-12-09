"""Preview the Netlify build on a phone, or at phone widths, before deploying it.

    python -m fpl_model.site_export.build_public_site     # first: rebuild data/site_public/ from site/
    python -u -X utf8 -m tools.preview_public_site         # this computer only
    python -u -X utf8 -m tools.preview_public_site --lan   # also your phone, on the same Wi-Fi

Serves data/site_public/ (exactly what Netlify gets: no Solver) at http://127.0.0.1:8767/ and, with --lan, at this
computer's address on the home network, which it prints for the phone. Windows asks once whether Python may accept
connections on private networks; allow it for the phone to connect. Nothing is published, and the server stops with
Ctrl+C.

/devices shows the site side by side at three phone widths (360, 390 and 430 px), each in its own frame, so the
phone layout can be checked on the computer too. That page is served from here only; it is never in the build.
"""
import contextlib
import socket
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from fpl_model import paths

PORT = 8767  # the local site is 8766, the optimizer page 8765
FOLDER = paths.DATA / "site_public"
WIDTHS = (360, 390, 430)
DEVICES = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Phone widths</title><style>
body {{ margin: 12px; font: 13px system-ui, sans-serif; background: #ddd; }}
.row {{ display: flex; gap: 16px; align-items: flex-start; }}
iframe {{ height: 780px; border: 1px solid #888; border-radius: 12px; background: #fff; }}
</style></head><body><p>Netlify build at phone widths (reload to see a new build). Page: {links}</p>
<div class="row">{frames}</div>
<script>
for (const a of document.querySelectorAll("a[data-hash]")) a.addEventListener("click", (e) => {{
  e.preventDefault();
  for (const f of document.querySelectorAll("iframe")) f.contentWindow.location.hash = a.dataset.hash;
}});
</script></body></html>"""
PAGES = (("projections", "Points"), ("ratings", "Players"), ("teams", "Teams"), ("fixtures", "Fixtures"))


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # a rebuild shows on the next reload
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] != "/devices":
            return super().do_GET()
        links = " · ".join(f'<a href="#" data-hash="{h}">{label}</a>' for h, label in PAGES)
        frames = "".join(f'<div><b>{w} px</b><br><iframe src="/" style="width:{w}px" title="{w} px wide"></iframe></div>'
                         for w in WIDTHS)
        data = DEVICES.format(links=links, frames=frames).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


def lan_address():
    """This computer's address on the home network (no packet is sent: connecting a UDP socket only picks a route)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not (FOLDER / "index.html").exists():
        print(f"{FOLDER} has no build: run python -m fpl_model.site_export.build_public_site first")
        return 1
    lan = "--lan" in argv
    server = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", PORT), partial(Handler, directory=str(FOLDER)))
    print(f"Netlify build: http://127.0.0.1:{PORT}/   phone widths: http://127.0.0.1:{PORT}/devices", flush=True)
    if lan:
        print(f"On your phone (same Wi-Fi): http://{lan_address()}:{PORT}/", flush=True)
    print("Ctrl+C to stop.", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
