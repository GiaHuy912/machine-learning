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

from models.predict import ALL_DIVISIONS, UFCPredictor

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
      background: #080a0f;
      color: var(--text);
      min-height: 100vh;
      position: relative;
      overflow-x: hidden;
    }
    /* 3-panel fixed background: Left image | Center UFC 6 | Right image */
    .bg-triptych {
      position: fixed;
      inset: 0;
      z-index: -2;
      display: flex;
      width: 100vw;
      height: 100vh;
      overflow: hidden;
    }
    .bg-panel {
      height: 100%;
      background-repeat: no-repeat;
      background-position: center center;
      background-size: cover;
    }
    .bg-left {
      flex: 1;
      background-image: url('/bg-left.avif');
      background-position: center top;
    }
    .bg-center {
      width: min(100vh, 48vw);
      flex-shrink: 0;
      background-image: url('/background.jpg');
      background-size: cover;
      box-shadow: 0 0 40px rgba(0, 0, 0, 0.85);
      z-index: 1;
    }
    .bg-right {
      flex: 1;
      background-image: url('/bg-right.jpg');
      background-position: center center;
    }
    /* Subtle dark overlay so foreground cards remain crisp and readable */
    .bg-overlay {
      position: fixed;
      inset: 0;
      z-index: -1;
      background: linear-gradient(180deg, rgba(8, 10, 15, 0.35) 0%, rgba(8, 10, 15, 0.58) 100%);
      pointer-events: none;
    }
    @media (max-width: 900px) {
      .bg-left, .bg-right { display: none; }
      .bg-center { width: 100vw; }
    }
    .container { max-width: 780px; margin: 0 auto; padding: 28px 16px 56px; }
    header { text-align: center; margin-bottom: 22px; }
    header h1 {
      margin: 0;
      font-size: 2.1rem;
      letter-spacing: 1px;
      text-transform: uppercase;
      text-shadow: 0 3px 14px rgba(0, 0, 0, 0.9);
    }
    header h1 span { color: var(--red); }
    header p { color: #e2e8f0; margin: 8px 0 0; font-size: 0.92rem; text-shadow: 0 1px 6px rgba(0, 0, 0, 0.95); }
    .card {
      background: rgba(13, 17, 26, 0.76);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.14);
      border-radius: 14px;
      padding: 20px;
      margin-bottom: 18px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    }
    select {
      width: 100%;
      padding: 11px 14px;
      background: #0d1118;
      border: 1px solid var(--border);
      border-radius: 10px;
      color: var(--text);
      font-size: 0.95rem;
    }
    select:focus { outline: none; border-color: var(--red); }
    .division-row { margin-bottom: 14px; }
    .picker {
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      gap: 14px;
      align-items: end;
    }
    .input-wrap {
      position: relative;
      display: flex;
      align-items: center;
    }
    .input-wrap input[type="text"] {
      padding-right: 42px;
    }
    .arrow-btn {
      position: absolute;
      right: 6px;
      top: 50%;
      transform: translateY(-50%);
      width: 30px;
      height: 30px;
      margin: 0;
      padding: 0;
      border-radius: 7px;
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: var(--text);
      font-size: 0.95rem;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
    }
    .arrow-btn:hover { background: rgba(230, 57, 70, 0.45); }
    .drawer-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 40;
      background: rgba(0, 0, 0, 0.45);
    }
    .drawer-backdrop.open { display: block; }
    .drawer {
      position: fixed;
      top: 0;
      bottom: 0;
      width: min(340px, 88vw);
      z-index: 50;
      background: rgba(13, 17, 26, 0.96);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid rgba(255, 255, 255, 0.14);
      display: flex;
      flex-direction: column;
      box-shadow: 0 0 36px rgba(0, 0, 0, 0.75);
      transition: transform 0.22s ease;
    }
    .drawer.left { left: 0; transform: translateX(-105%); }
    .drawer.right { right: 0; transform: translateX(105%); }
    .drawer.open { transform: translateX(0); }
    .drawer-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
    }
    .drawer-title { font-weight: 800; font-size: 1rem; }
    .drawer-close {
      width: 30px;
      height: 30px;
      margin: 0;
      padding: 0;
      border-radius: 7px;
      background: rgba(255, 255, 255, 0.08);
      color: var(--text);
      font-size: 1rem;
      cursor: pointer;
    }
    .drawer-search {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
    }
    .drawer-search input {
      width: 100%;
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0b0f17;
      color: var(--text);
      font-size: 0.92rem;
    }
    .drawer-list {
      flex: 1;
      overflow-y: auto;
      padding: 6px 8px 16px;
    }
    .roster-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 9px 10px;
      border-radius: 8px;
      cursor: pointer;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .roster-item:hover { background: rgba(230, 57, 70, 0.22); }
    .roster-name {
      display: flex;
      align-items: center;
      gap: 7px;
      font-weight: 600;
      font-size: 0.92rem;
    }
    .champ-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 24px;
      height: 20px;
      padding: 0 5px;
      border-radius: 5px;
      background: linear-gradient(135deg, #facc15, #ca8a04);
      color: #111827;
      font-size: 0.72rem;
      font-weight: 900;
      box-shadow: 0 0 8px rgba(250, 204, 21, 0.45);
    }
    .rank-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 26px;
      height: 20px;
      padding: 0 4px;
      border-radius: 5px;
      background: rgba(148, 163, 184, 0.18);
      border: 1px solid rgba(148, 163, 184, 0.35);
      color: #e2e8f0;
      font-size: 0.72rem;
      font-weight: 700;
    }
    .roster-meta {
      text-align: right;
      font-size: 0.78rem;
      color: var(--muted);
      white-space: nowrap;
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
    .weight-warn {
      margin: 10px auto 4px;
      padding: 8px 14px;
      border-radius: 10px;
      background: rgba(245, 158, 11, 0.16);
      border: 1px solid rgba(245, 158, 11, 0.45);
      color: #fde68a;
      font-size: 0.85rem;
      text-align: center;
      max-width: 640px;
    }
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
      select {
      width: 100%;
      padding: 11px 14px;
      background: #0d1118;
      border: 1px solid var(--border);
      border-radius: 10px;
      color: var(--text);
      font-size: 0.95rem;
    }
    select:focus { outline: none; border-color: var(--red); }
    .division-row { margin-bottom: 14px; }
    .picker { grid-template-columns: 1fr; }
      .vs { text-align: center; padding: 0; }
    }
  </style>
</head>
<body>
  <div class="bg-triptych" aria-hidden="true">
    <div class="bg-panel bg-left"></div>
    <div class="bg-panel bg-center"></div>
    <div class="bg-panel bg-right"></div>
  </div>
  <div class="bg-overlay" aria-hidden="true"></div>
  <div class="container">
    <header>
      <h1>UFC <span>AI</span> Predictor</h1>
      <p id="model-info">Đang tải thông tin mô hình...</p>
    </header>

    <div class="card">
      <div class="division-row">
        <label for="division">Hạng cân thi đấu</label>
        <select id="division">
          <option value="Auto">Tự động (theo hạng cân hiện tại của mỗi võ sĩ)</option>
        </select>
      </div>
      <div class="picker">
        <div>
          <label for="fa">Võ sĩ A (Góc Đỏ)</label>
          <div class="input-wrap">
            <input id="fa" type="text" placeholder="VD: Islam Makhachev" value="Islam Makhachev" />
            <button type="button" class="arrow-btn" id="open-a" title="Mở danh sách võ sĩ Góc Đỏ">▾</button>
          </div>
        </div>
        <div class="vs">VS</div>
        <div>
          <label for="fb">Võ sĩ B (Góc Xanh)</label>
          <div class="input-wrap">
            <input id="fb" type="text" placeholder="VD: Ilia Topuria" value="Ilia Topuria" />
            <button type="button" class="arrow-btn" id="open-b" title="Mở danh sách võ sĩ Góc Xanh">▾</button>
          </div>
        </div>
      </div>
      <button id="predict-btn">DỰ ĐOÁN KẾT QUẢ</button>
      <div id="err" class="error"></div>
    </div>

    <div id="result" class="card" style="display:none;">
      <div class="winner-banner" id="winner-text"></div>
      <div class="sub-banner" id="sub-text"></div>
      <div class="weight-warn" id="weight-warn" style="display:none;"></div>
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

  <div class="drawer-backdrop" id="drawer-backdrop"></div>
  <aside class="drawer left" id="roster-drawer" aria-hidden="true">
    <div class="drawer-header">
      <div class="drawer-title" id="drawer-title">Danh sách võ sĩ</div>
      <button type="button" class="drawer-close" id="drawer-close">✕</button>
    </div>
    <div class="drawer-search">
      <input type="text" id="drawer-search-input" placeholder="Tìm tên võ sĩ..." />
    </div>
    <div class="drawer-list" id="drawer-list"></div>
  </aside>

  <script>
    const fmt = (v, suffix = '', digits = 2) => {
      if (v === null || v === undefined || Number.isNaN(v)) return '—';
      return Number(v).toFixed(digits) + suffix;
    };
    const fmtPct = (v) => (v === null || v === undefined ? '—' : (Number(v) * 100).toFixed(1) + '%');

    let currentRoster = [];
    let activeCorner = 'fa';

    function renderRoster(filterText = '') {
      const listEl = document.getElementById('drawer-list');
      const q = filterText.trim().toLowerCase();
      const filtered = q
        ? currentRoster.filter(f => f.name.toLowerCase().includes(q))
        : currentRoster;
      if (!filtered.length) {
        listEl.innerHTML = '<div style="padding:14px;color:#94a3b8;text-align:center;">Không tìm thấy võ sĩ phù hợp.</div>';
        return;
      }
      listEl.innerHTML = filtered.slice(0, 300).map(f => {
        let badge = '';
        if (f.is_champion) {
          badge = `<span class="champ-badge" title="Champion - ${f.champion_division}">C</span>`;
        } else if (f.rank !== null && f.rank !== undefined) {
          badge = `<span class="rank-badge" title="Top 15 theo điểm phong độ & thành tích">#${f.rank}</span>`;
        }
        return `<div class="roster-item" data-name="${f.name.replace(/"/g, '&quot;')}">
          <div class="roster-name">${badge}<span>${f.name}</span></div>
          <div class="roster-meta">${f.wins}-${f.losses} · ${f.division}</div>
        </div>`;
      }).join('');
      listEl.querySelectorAll('.roster-item').forEach(el => {
        el.addEventListener('click', () => {
          document.getElementById(activeCorner).value = el.dataset.name;
          closeDrawer();
          runPredict();
        });
      });
    }

    function openDrawer(corner) {
      activeCorner = corner;
      const drawer = document.getElementById('roster-drawer');
      const backdrop = document.getElementById('drawer-backdrop');
      const divLabel = document.getElementById('division').value;
      const cornerLabel = corner === 'fa' ? 'Góc Đỏ' : 'Góc Xanh';
      drawer.classList.remove('left', 'right');
      drawer.classList.add(corner === 'fa' ? 'left' : 'right');
      document.getElementById('drawer-title').textContent = `${cornerLabel} · ${divLabel}`;
      document.getElementById('drawer-search-input').value = '';
      renderRoster('');
      drawer.classList.add('open');
      backdrop.classList.add('open');
      document.getElementById('drawer-search-input').focus();
    }

    function closeDrawer() {
      document.getElementById('roster-drawer').classList.remove('open');
      document.getElementById('drawer-backdrop').classList.remove('open');
    }

    async function loadFightersForDivision(div) {
      const fRes = await fetch(`/api/roster?division=${encodeURIComponent(div)}`);
      currentRoster = await fRes.json();
      if (document.getElementById('roster-drawer').classList.contains('open')) {
        renderRoster(document.getElementById('drawer-search-input').value);
      }
    }

    async function init() {
      const [dRes, mRes] = await Promise.all([fetch('/api/divisions'), fetch('/api/metrics')]);
      const divisions = await dRes.json();
      const sel = document.getElementById('division');
      divisions.forEach(d => {
        const opt = document.createElement('option');
        opt.value = d;
        opt.textContent = d;
        sel.appendChild(opt);
      });
      sel.addEventListener('change', () => {
        loadFightersForDivision(sel.value);
      });
      await loadFightersForDivision('Auto');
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
      const mode = document.getElementById('division').value;
      const err = document.getElementById('err');
      err.textContent = '';
      if (!a || !b) { err.textContent = 'Vui lòng nhập tên 2 võ sĩ.'; return; }
      const res = await fetch(`/api/predict?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&mode=${encodeURIComponent(mode)}`);
      const data = await res.json();
      if (!res.ok) { err.textContent = data.error || 'Lỗi dự đoán.'; return; }

      const fa = data.fighter_a, fb = data.fighter_b;
      const pa = (data.prob_a * 100).toFixed(1);
      const pb = (data.prob_b * 100).toFixed(1);

      document.getElementById('result').style.display = 'block';
      document.getElementById('winner-text').textContent = `Dự đoán thắng: ${data.predicted_winner}`;
      document.getElementById('sub-text').textContent =
        `Độ tin cậy: ${(data.confidence * 100).toFixed(1)}% · Dữ liệu lịch sử trước trận (đến ${fa.last_fight_date > fb.last_fight_date ? fa.last_fight_date : fb.last_fight_date})`;
      const warnEl = document.getElementById('weight-warn');
      if (data.warning_reason) {
        warnEl.style.display = 'block';
        warnEl.textContent = `⚠️ ${data.warning_reason}`;
      } else {
        warnEl.style.display = 'none';
      }
      document.getElementById('bar-a').style.width = `${pa}%`;
      document.getElementById('bar-a').textContent = `${pa}%`;
      document.getElementById('bar-b').style.width = `${pb}%`;
      document.getElementById('bar-b').textContent = `${pb}%`;
      document.getElementById('th-a').textContent = fa.fighter;
      document.getElementById('th-b').textContent = fb.fighter;

      const fmtDivs = (arr) => (arr && arr.length ? arr.join(', ') : '—');
      const rawWinRate = (f) => {
        const w = Number(f.wins || 0), l = Number(f.losses || 0);
        return (w + l) > 0 ? ((w / (w + l)) * 100).toFixed(1) + '%' : '—';
      };
      const rows = [
        ['Hạng cân hiện tại', fa.current_division || '—', fb.current_division || '—'],
        ['Các hạng cân đã đấu', fmtDivs(fa.divisions_history), fmtDivs(fb.divisions_history)],
        ['Điểm Elo', fmt(fa.elo, '', 0), fmt(fb.elo, '', 0)],
        ['Elo đối thủ TB (SOS)', fmt(fa.avg_opp_elo, '', 0), fmt(fb.avg_opp_elo, '', 0)],
        ['Thành tích UFC (W-L)', `${Math.round(fa.wins || 0)}-${Math.round(fa.losses || 0)}`, `${Math.round(fb.wins || 0)}-${Math.round(fb.losses || 0)}`],
        ['Tỷ lệ thắng', rawWinRate(fa), rawWinRate(fb)],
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
    document.getElementById('open-a').addEventListener('click', () => openDrawer('fa'));
    document.getElementById('open-b').addEventListener('click', () => openDrawer('fb'));
    document.getElementById('drawer-close').addEventListener('click', closeDrawer);
    document.getElementById('drawer-backdrop').addEventListener('click', closeDrawer);
    document.getElementById('drawer-search-input').addEventListener('input', (e) => renderRoster(e.target.value));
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
        elif parsed.path in {"/background.jpg", "/bg-left.avif", "/bg-right.jpg"}:
            filename = parsed.path.lstrip("/")
            content_type = "image/avif" if filename.endswith(".avif") else "image/jpeg"
            img_path = Path(__file__).resolve().parent / filename
            if img_path.exists():
                raw = img_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"error": "Background image not found"}, status=404)
        elif parsed.path == "/api/divisions":
            self._send_json(ALL_DIVISIONS)
        elif parsed.path == "/api/fighters":
            qs = parse_qs(parsed.query)
            div = (qs.get("division") or ["Auto"])[0]
            self._send_json(PREDICTOR.get_fighters_by_division(div))
        elif parsed.path == "/api/roster":
            qs = parse_qs(parsed.query)
            div = (qs.get("division") or ["Auto"])[0]
            self._send_json(PREDICTOR.get_roster(div))
        elif parsed.path == "/api/metrics":
            self._send_json(PREDICTOR.metrics)
        elif parsed.path == "/api/predict":
            qs = parse_qs(parsed.query)
            a = (qs.get("a") or [""])[0]
            b = (qs.get("b") or [""])[0]
            mode = (qs.get("mode") or ["Auto"])[0]
            try:
                res = PREDICTOR.predict(a, b, fight_mode=mode)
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
