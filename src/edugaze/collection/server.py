"""Serve only collector assets on loopback; no upload or collection endpoint."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse

ROOT=Path(__file__).parent/'web'
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(ROOT),**kwargs)
    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        self.send_header('Permissions-Policy','camera=(self), microphone=()')
        self.send_header('X-Content-Type-Options','nosniff')
        super().end_headers()
    def list_directory(self,path): self.send_error(403)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8520)
    args=parser.parse_args()
    print(f'Experimental collector: http://localhost:{args.port} (Ctrl+C stops server)',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
if __name__=='__main__': main()
