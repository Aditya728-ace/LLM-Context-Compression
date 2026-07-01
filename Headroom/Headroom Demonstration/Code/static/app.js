// ---------------------------------------------------------------- helpers

function $(sel) { return document.querySelector(sel); }
function $all(sel) { return Array.from(document.querySelectorAll(sel)); }

function showToast(message, isError = true) {
  const t = $('#toast');
  t.textContent = message;
  t.style.borderColor = isError ? 'var(--danger)' : 'var(--accent)';
  t.hidden = false;
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { t.hidden = true; }, 3200);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function escapeHtml(str) {
  return (str || '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

// ---------------------------------------------------------------- tabs

$all('.nav-item').forEach(btn => {
  btn.addEventListener('click', () => {
    $all('.nav-item').forEach(b => b.classList.remove('active'));
    $all('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    $('#tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'performance') refreshPerformance();
    if (btn.dataset.tab === 'rag') refreshFiles();
  });
});

// ---------------------------------------------------------------- compare (parallel normal + headroom)

function scoreLabel(score) {
  return (score === null || score === undefined) ? '—' : `${score} / 10`;
}

function renderCompare(prefix, result) {
  $(`#${prefix}Compare`).hidden = false;

  const normal = result.normal || {};
  const compressed = result.compressed || {};
  const judge = result.judge || {};
  const stats = compressed.compression_stats || {};

  $(`#${prefix}AnswerNormal`).textContent = normal.answer || '';
  $(`#${prefix}AnswerCompressed`).textContent = compressed.answer || '';

  $(`#${prefix}InNormal`).textContent = normal.prompt_tokens ?? '—';
  $(`#${prefix}InCompressed`).textContent = compressed.prompt_tokens ?? '—';

  $(`#${prefix}OutNormal`).textContent = normal.completion_tokens ?? '—';
  $(`#${prefix}OutCompressed`).textContent = compressed.completion_tokens ?? '—';

  $(`#${prefix}ScoreNormal`).textContent = scoreLabel(judge.score_normal);
  $(`#${prefix}ScoreCompressed`).textContent = scoreLabel(judge.score_compressed);

  $(`#${prefix}Reduction`).textContent = (stats.reduction !== undefined && stats.reduction !== null)
    ? `${stats.reduction}% (${stats.original_tokens} → ${stats.compressed_tokens} tokens)`
    : '—';

  $(`#${prefix}Verdict`).textContent = judge.verdict || '';
}

// ---------------------------------------------------------------- settings

async function loadStatus() {
  try {
    const data = await api('/api/status');
    $('#apiKeyInput').value = '';
    $('#apiKeyInput').placeholder = data.api_key_set ? `saved (${data.api_key_preview})` : 'gsk_…';
    $('#modelInput').value = data.model || '';
    $('#topKInput').value = data.top_k || 5;

    const conn = $('#connStatus');
    conn.classList.toggle('ok', data.api_key_set);
    $('#connLabel').textContent = data.api_key_set ? 'API key connected' : 'No API key set';
    $('#modelPill').textContent = 'model: ' + (data.model || '—');
  } catch (e) {
    showToast(e.message);
  }
}

$('#saveSettings').addEventListener('click', async () => {
  const body = {
    model: $('#modelInput').value.trim(),
    top_k: parseInt($('#topKInput').value || '5', 10)
  };
  const key = $('#apiKeyInput').value.trim();
  if (key) body.api_key = key;

  try {
    await api('/api/settings', { method: 'POST', body: JSON.stringify(body) });
    $('#saveHint').textContent = 'Saved.';
    setTimeout(() => $('#saveHint').textContent = '', 2000);
    loadStatus();
  } catch (e) {
    showToast(e.message);
  }
});

$('#testSend').addEventListener('click', async () => {
  const prompt = $('#testPrompt').value.trim();
  if (!prompt) { showToast('Enter a prompt to test.'); return; }
  const btn = $('#testSend');
  btn.disabled = true; btn.textContent = 'Running…';
  try {
    const data = await api('/api/test', { method: 'POST', body: JSON.stringify({ prompt }) });
    renderResult('#testResult', { answer: data.answer, prompt_tokens: data.prompt_tokens, completion_tokens: data.completion_tokens, total_tokens: data.total_tokens });
  } catch (e) {
    showToast(e.message);
  } finally {
    btn.disabled = false; btn.textContent = 'Send test prompt →';
  }
});

// ---------------------------------------------------------------- result rendering

function renderResult(targetSel, result) {
  const box = $(targetSel);
  box.hidden = false;

  let meterHtml = '';
  if (result.compression_stats) {
    const s = result.compression_stats;
    const pct = Math.max(0, Math.min(100, s.reduction));
    meterHtml = `
      <div class="headroom-meter">
        <div class="headroom-meter-label">
          <span>${s.original_tokens} → ${s.compressed_tokens} tokens</span>
          <span>${s.reduction}% smaller</span>
        </div>
        <div class="headroom-meter-track">
          <div class="headroom-meter-fill" style="width:${100 - pct}%"></div>
        </div>
      </div>`;
  }

  box.innerHTML = `
    <div class="result-answer">${escapeHtml(result.answer || '')}</div>
    <div class="token-row">
      <span>prompt: <b>${result.prompt_tokens ?? '—'}</b></span>
      <span>completion: <b>${result.completion_tokens ?? '—'}</b></span>
      <span>total: <b>${result.total_tokens ?? '—'}</b></span>
    </div>
    ${meterHtml}
  `;
}

// ---------------------------------------------------------------- general tab

$('#generalSend').addEventListener('click', async () => {
  const question = $('#generalPrompt').value.trim();
  if (!question) { showToast('Enter a prompt first.'); return; }

  const btn = $('#generalSend');
  btn.disabled = true; btn.textContent = 'Running both…';
  try {
    const data = await api('/api/compare', {
      method: 'POST',
      body: JSON.stringify({ mode: 'general', question })
    });
    renderCompare('general', data.result);
  } catch (e) {
    showToast(e.message);
  } finally {
    btn.disabled = false; btn.textContent = 'Run both →';
  }
});

// ---------------------------------------------------------------- RAG tab / files

async function refreshFiles() {
  try {
    const data = await api('/api/files');
    const select = $('#ragSubject');
    const current = select.value;
    select.innerHTML = '<option value="">Select a file…</option>' +
      data.files.map(f => `<option value="${escapeHtml(f.subject)}">${escapeHtml(f.subject)} (${f.chunk_count} chunks)</option>`).join('');
    if (data.files.some(f => f.subject === current)) select.value = current;

    const list = $('#fileList');
    if (!data.files.length) {
      list.innerHTML = '<li class="file-empty">No files uploaded yet.</li>';
    } else {
      list.innerHTML = data.files.map(f => `
        <li class="file-item" data-subject="${escapeHtml(f.subject)}">
          <div>
            <div class="file-item-name">${escapeHtml(f.subject)}</div>
            <div class="file-item-chunks">${f.chunk_count} chunks</div>
          </div>
          <button class="file-delete" title="Delete file">✕</button>
        </li>
      `).join('');
    }
  } catch (e) {
    showToast(e.message);
  }
}

$('#fileInput').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res = await fetch('/api/files', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || 'Upload failed.');
    showToast(`Uploaded "${data.subject}".`, false);
    refreshFiles();
  } catch (err) {
    showToast(err.message);
  } finally {
    e.target.value = '';
  }
});

$('#fileList').addEventListener('click', async (e) => {
  const btn = e.target.closest('.file-delete');
  if (!btn) return;
  const li = btn.closest('.file-item');
  const subject = li.dataset.subject;
  try {
    await api(`/api/files/${encodeURIComponent(subject)}`, { method: 'DELETE' });
    showToast(`Deleted "${subject}".`, false);
    refreshFiles();
  } catch (err) {
    showToast(err.message);
  }
});

$('#ragSend').addEventListener('click', async () => {
  const question = $('#ragPrompt').value.trim();
  const subject = $('#ragSubject').value;

  if (!subject) { showToast('Please select a file.'); return; }
  if (!question) { showToast('Enter a prompt first.'); return; }

  const btn = $('#ragSend');
  btn.disabled = true; btn.textContent = 'Running both…';
  try {
    const data = await api('/api/compare', {
      method: 'POST',
      body: JSON.stringify({ mode: 'rag', question, subject })
    });
    renderCompare('rag', data.result);
  } catch (e) {
    showToast(e.message);
  } finally {
    btn.disabled = false; btn.textContent = 'Run both →';
  }
});

// ---------------------------------------------------------------- performance tab

let tokenChart = null;

async function refreshPerformance() {
  try {
    const [statsData, historyData] = await Promise.all([
      api('/api/stats'),
      api('/api/history')
    ]);
    renderStats(statsData.stats);
    renderHistory(historyData.history);
  } catch (e) {
    showToast(e.message);
  }
}

function renderStats(stats) {
  $('#statNormalAvg').textContent = stats.normal.count ? stats.normal.avg_prompt_tokens : '—';
  $('#statNormalCount').textContent = `${stats.normal.count} runs`;
  $('#statCompressedAvg').textContent = stats.compressed.count ? stats.compressed.avg_prompt_tokens : '—';
  $('#statCompressedCount').textContent = `${stats.compressed.count} runs`;
  $('#statReduction').textContent = (stats.reduction_pct !== null && stats.reduction_pct !== undefined) ? stats.reduction_pct + '%' : '—';

  const timeline = stats.timeline || [];
  const labels = timeline.map(t => fmtTime(t.timestamp));
  const normalSeries = timeline.map(t => t.method === 'normal' ? t.prompt_tokens : null);
  const compressedSeries = timeline.map(t => t.method === 'compressed' ? t.prompt_tokens : null);

  const ctx = $('#tokenChart').getContext('2d');
  if (tokenChart) tokenChart.destroy();
  tokenChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Normal',
          data: normalSeries,
          borderColor: '#F2A93B',
          backgroundColor: '#F2A93B',
          spanGaps: true,
          tension: 0.25,
          pointRadius: 3
        },
        {
          label: 'Compressed',
          data: compressedSeries,
          borderColor: '#33D6A6',
          backgroundColor: '#33D6A6',
          spanGaps: true,
          tension: 0.25,
          pointRadius: 3
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: '#E8ECF1' } }
      },
      scales: {
        x: { ticks: { color: '#7C8798' }, grid: { color: '#232938' } },
        y: { ticks: { color: '#7C8798' }, grid: { color: '#232938' }, title: { display: true, text: 'prompt tokens', color: '#7C8798' } }
      }
    }
  });
}

function renderHistory(history) {
  const body = $('#historyBody');
  $('#historyEmpty').hidden = history.length > 0;
  body.innerHTML = history.map(h => `
    <tr data-id="${h.id}">
      <td>${fmtTime(h.timestamp)}</td>
      <td>${h.mode}</td>
      <td><span class="tag ${h.method}">${h.method}</span></td>
      <td>${h.subject ? escapeHtml(h.subject) : '—'}</td>
      <td class="prompt-cell" title="${escapeHtml(h.question)}">${escapeHtml(h.question)}</td>
      <td>${h.prompt_tokens} / ${h.total_tokens}</td>
      <td><button class="row-delete" title="Delete">✕</button></td>
    </tr>
  `).join('');
}

$('#historyBody').addEventListener('click', async (e) => {
  const btn = e.target.closest('.row-delete');
  if (!btn) return;
  const tr = btn.closest('tr');
  const id = tr.dataset.id;
  try {
    await api(`/api/history/${id}`, { method: 'DELETE' });
    refreshPerformance();
  } catch (err) {
    showToast(err.message);
  }
});

$('#clearHistory').addEventListener('click', async () => {
  if (!confirm('Delete all history? This cannot be undone.')) return;
  try {
    await api('/api/history', { method: 'DELETE' });
    refreshPerformance();
  } catch (err) {
    showToast(err.message);
  }
});

// ---------------------------------------------------------------- init

loadStatus();
refreshFiles();
