"""Lightweight web app for UFC AI Predictor (zero external web dependencies).

Run:
    python app/app.py
Then open:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.predict import UFCPredictor

PREDICTOR = UFCPredictor()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>UFC AI Predictor</title>
  <style>
    :root {
      --bg: #0b0d12;
      --card: #141822;
      --border: #252b3b;
      --red: #e63946;
      --blue: #3b82f6;
      --text: #f1f5f9;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #1b1116 0%, var(--bg) 50%);
      color: var(--text);
      min-height: 100vh;
    }
    .container { max-width: 960px; margin: 0 auto; padding: 32px 16px 64px; }
    header { text-align: center; margin-bottom: 28px; }
    header h1 {
      margin: 0;
      font-size: 2.2rem;
      letter-spacing: 1px;
      text-transform: uppercase;
    }
    header h1 span { color: var(--red); }
    header p { color: var(--muted); margin: 8px 0 0; font-size: 0.95rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 20px;
    }
    .picker {
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      gap: 14px;
      align-items: end;
    }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
    input[type="text"] {
      width: 100%;
      padding: 12px 14px;
      background: #0d1118;
      border: 1px solid var(--border);
      border-radius: 10px;
      color: var(--text);
      font-size: 1rem;
    }
    input[type="text"]:focus { outline: none; border-color: var(--red); }
    .vs { font-weight: 800; color: var(--muted); padding-bottom: 12px; }
    button {
      display: block;
      width: 100%;
      margin-top: 16px;
      padding: 13px;
      border: none;
      border-radius: 10px;
      background: linear-gradient(90deg, var(--red), #c1121f);
      color: white;
      font-size: 1rem;
      font-weight: 700;
      letter-spacing: 0.5px;
      cursor: pointer;
    }
    button:hover { opacity: 0.92; }
    .error { color: #fca5a5; margin-top: 12px; text-align: center; }
    .prob-bar {
      display: flex;
      height: 36px;
      border-radius: 10px;
      overflow: hidden;
      margin: 16px 0 8px;
      font-weight: 700;
      font-size: 0.95rem;
    }
    .prob-a {
      background: var(--red);
      display: flex;
      align-items: center;
      justify-content: flex-start;
      padding-left: 12px;
      transition: width 0.35s ease;
    }
    .prob-b {
      background: var(--blue);
      display: flex;
      align-items: center;
      justify-content: flex-end;
      padding-right: 12px;
      transition: width 0.35s ease;
    }
    .winner-banner {
      text-align: center;
      font-size: 1.3rem;
      font-weight: 800;
      margin-bottom: 6px;
    }
    .sub-banner { text-align: center; color: var(--muted); font-size: 0.9rem; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td {
      padding: 10px 8px;
      border-bottom: 1px solid var(--border);
      text-align: center;
      font-size: 0.93rem;
    }
    th { color: var(--muted); font-weight: 600; }
    td.label { color: var(--muted); font-size: 0.85rem; }
    td.red { color: #ff6b76; font-weight: 700; }
    td.blue { color: #60a5fa; font-weight: 700; }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      background: #1e293b;
      color: var(--muted);
      font-size: 0.8rem;
      margin: 0 4px;
    }
    @media (max-width: 640px) {
      .picker { grid-template-columns: 1fr; }
      .vs { text-align: center; padding: 0; }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>UFC <span>AI</span> Predictor</h1>
      <p id="model-info">Đang tải thông tin mô hình...</p>
    </header>

    <div class="card">
      <div class="picker">
        <div>
          <label for="fa">Võ sĩ A (Góc Đỏ)</label>
          <input id="fa" type="text" list="fighters" placeholder="VD: Islam Makhachev" value="Islam Makhachev" />
        </div>
        <div class="vs">VS</div>
        <div>
          <label for="fb">Võ sĩ B (Góc Xanh)</label>
          <input id="fb" type="text" list="fighters" placeholder="VD: Ilia Topuria" value="Ilia Topuria" />
        </div>
      </div>
      <datalist id="fighters"></datalist>
      <button id="predict-btn">DỰ ĐOÁN KẾT QUẢ</button>
      <div id="err" class="error"></div>
    </div>

    <div id="result" class="card" style="display:none;">
      <div class="winner-banner" id="winner-text"></div>
      <div class="sub-banner" id="sub-text"></div>
      <div class="prob-bar">
        <div class="prob-a" id="bar-a"></div>
        <div class="prob-b" id="bar-b"></div>
      </div>
      <table>
        <thead>
          <tr>
            <th id="th-a" style="color:#ff6b76;"></th>
            <th>Chỉ số</th>
            <th id="th-b" style="color:#60a5fa;"></th>
          </tr>
        </thead>
        <tbody id="stats-body"></tbody>
      </table>
    </div>
  </div>

  <script>
    const fmt = (v, suffix = '', digits = 2) => {
      if (v === null || v === undefined || Number.isNaN(v)) return '—';
      return Number(v).toFixed(digits) + suffix;
    };
    const fmtPct = (v) => (v === null || v === undefined ? '—' : (Number(v) * 100).toFixed(1) + '%');

    async function init() {
      const [fRes, mRes] = await Promise.all([fetch('/api/fighters'), fetch('/api/metrics')]);
      const fighters = await fRes.json();
      const dl = document.getElementById('fighters');
      fighters.forEach(name => {
        const opt = document.createElement('option');
        opt.value = name;
        dl.appendChild(opt);
      });
      const m = await mRes.json();
      if (m.best_model && m.models && m.models[m.best_model]) {
        const bm = m.models[m.best_model];
        document.getElementById('model-info').innerHTML =
          `Model: <span class="badge">${m.best_model}</span> ` +
          `Accuracy: <span class="badge">${(bm.fight_accuracy * 100).toFixed(1)}%</span> ` +
          `ROC-AUC: <span class="badge">${bm.fight_roc_auc.toFixed(3)}</span> ` +
          `Test: <span class="badge">${m.test_fights} trận (≥ ${m.test_cutoff_date})</span>`;
      }
    }

    async function runPredict() {
      const a = document.getElementById('fa').value.trim();
      const b = document.getElementById('fb').value.trim();
      const err = document.getElementById('err');
      err.textContent = '';
      if (!a || !b) { err.textContent = 'Vui lòng nhập tên 2 võ sĩ.'; return; }
      const res = await fetch(`/api/predict?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
      const data = await res.json();
      if (!res.ok) { err.textContent = data.error || 'Lỗi dự đoán.'; return; }

      const fa = data.fighter_a, fb = data.fighter_b;
      const pa = (data.prob_a * 100).toFixed(1);
      const pb = (data.prob_b * 100).toFixed(1);

      document.getElementById('result').style.display = 'block';
      document.getElementById('winner-text').textContent = `Dự đoán thắng: ${data.predicted_winner}`;
      document.getElementById('sub-text').textContent =
        `Độ tin cậy: ${(data.confidence * 100).toFixed(1)}% · Dữ liệu lịch sử trước trận (đến ${fa.last_fight_date > fb.last_fight_date ? fa.last_fight_date : fb.last_fight_date})`;
      document.getElementById('bar-a').style.width = `${pa}%`;
      document.getElementById('bar-a').textContent = `${pa}%`;
      document.getElementById('bar-b').style.width = `${pb}%`;
      document.getElementById('bar-b').textContent = `${pb}%`;
      document.getElementById('th-a').textContent = fa.fighter;
      document.getElementById('th-b').textContent = fb.fighter;

      const rows = [
        ['Thành tích UFC (W-L)', `${Math.round(fa.wins || 0)}-${Math.round(fa.losses || 0)}`, `${Math.round(fb.wins || 0)}-${Math.round(fb.losses || 0)}`],
        ['Tỷ lệ thắng', fmtPct(fa.win_rate), fmtPct(fb.win_rate)],
        ['Chuỗi thắng hiện tại', Math.round(fa.win_streak || 0), Math.round(fb.win_streak || 0)],
        ['Tỷ lệ thắng 3 trận gần nhất', fmtPct(fa.recent_win_rate), fmtPct(fb.recent_win_rate)],
        ['Tuổi', fmt(fa.age, '', 1), fmt(fb.age, '', 1)],
        ['Chiều cao (in)', fmt(fa.height_in, '"', 1), fmt(fb.height_in, '"', 1)],
        ['Sải tay (in)', fmt(fa.reach_in, '"', 1), fmt(fb.reach_in, '"', 1)],
        ['Thế đứng', fa.stance || '—', fb.stance || '—'],
        ['Sig. Strikes / phút', fmt(fa.sig_str_pm), fmt(fb.sig_str_pm)],
        ['Sig. Strikes bị trúng / phút', fmt(fa.sig_str_abs_pm), fmt(fb.sig_str_abs_pm)],
        ['Độ chính xác đòn đánh', fmtPct(fa.sig_str_acc), fmtPct(fb.sig_str_acc)],
        ['Takedowns / trận', fmt(fa.td_pf), fmt(fb.td_pf)],
        ['Takedown Defense', fmtPct(fa.td_def), fmtPct(fb.td_def)],
        ['Control time (giây/phút)', fmt(fa.ctrl_sec_pm, 's', 1), fmt(fb.ctrl_sec_pm, 's', 1)],
        ['Tỷ lệ kết thúc (KO/Sub)', fmtPct(fa.finish_rate), fmtPct(fb.finish_rate)],
        ['Trận gần nhất', fa.last_fight_date || '—', fb.last_fight_date || '—'],
      ];

      document.getElementById('stats-body').innerHTML = rows
        .map(([lbl, va, vb]) => `<tr><td class="red">${va}</td><td class="label">${lbl}</td><td class="blue">${vb}</td></tr>`)
        .join('');
    }

    document.getElementById('predict-btn').addEventListener('click', runPredict);
    init().then(runPredict);
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: object, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/fighters":
            self._send_json(PREDICTOR.fighter_names)
        elif parsed.path == "/api/metrics":
            self._send_json(PREDICTOR.metrics)
        elif parsed.path == "/api/predict":
            qs = parse_qs(parsed.query)
            a = (qs.get("a") or [""])[0]
            b = (qs.get("b") or [""])[0]
            try:
                res = PREDICTOR.predict(a, b)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
        else:
            self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def main() -> None:
    port = 8000
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"UFC AI Predictor đang chạy tại: http://127.0.0.1:{port}")
    print("Nhấn Ctrl+C để dừng.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")


if __name__ == "__main__":
    main()
