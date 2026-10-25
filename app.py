"""Local text attribution app; reload completed model artifacts automatically."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='outputs/baseline.joblib')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    model_path = Path(args.model)
    cache = {'stamp': None, 'model': None}
    lock = threading.Lock()

    def get_model():
        with lock:
            if model_path.exists():
                stamp = model_path.stat().st_mtime_ns
                if stamp != cache['stamp']:
                    cache['model'] = joblib.load(model_path)
                    cache['stamp'] = stamp
            return cache['model']

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, body, status=200):
            payload = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/status':
                model = get_model()
                metrics_path = model_path.parent / 'metrics.json'
                metrics = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.exists() else {}
                self.send_json({'ready': model is not None, 'metrics': metrics,
                                'classes': list(map(str, model.classes_)) if model is not None else []})
                return
            if self.path not in ['/', '/index.html']:
                self.send_json({'error': 'Not found'}, 404)
                return
            payload = (Path(__file__).parent / 'web/index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path != '/predict':
                self.send_json({'error': 'Not found'}, 404)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if size > 200000 or size <= 0:
                    raise ValueError('请输入不超过 50,000 字符的文本')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('请求格式无效')
                text = body.get('text', '')
                if not isinstance(text, str) or not text.strip():
                    raise ValueError('请先输入一段回答文本')
                if len(text) > 50000:
                    raise ValueError('文本超过 50,000 字符，请缩短后重试')
                model = get_model()
                if model is None:
                    self.send_json({'error': '模型尚未训练完成，请稍后重试'}, 503)
                    return
                scores = model.predict_proba([text])[0]
                indices = scores.argsort()[::-1][:5]
                warnings = []
                if len(text.split()) < 40:
                    warnings.append('文本较短，结果可能不稳定。建议输入 40–250 个英文单词。')
                ascii_letters = sum('a' <= c.lower() <= 'z' for c in text)
                if ascii_letters / max(len(text), 1) < 0.3:
                    warnings.append('模型用英文回答训练，其他语言和纯代码的识别效果未经验证。')
                self.send_json({'predictions': [{'model': str(model.classes_[i]), 'score': float(scores[i])} for i in indices], 'warnings': warnings})
            except (ValueError, TypeError) as exc:
                self.send_json({'error': str(exc)}, 400)

    print(f'Open http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
