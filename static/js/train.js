// ─── Train ──────────────────────────────────────────────────────────────
document.getElementById('btn-train').addEventListener('click', async () => {
  const btn = document.getElementById('btn-train');
  const log = document.getElementById('train-log');
  const results = document.getElementById('train-results');
  btn.disabled = true; btn.textContent = 'Training…';
  log.textContent = 'Extracting embeddings and fitting KNN — this can take a moment.';
  log.className = 'log';

  try {
    const res = await fetch('/api/train', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Training failed');

    log.textContent = `Done. Trained on ${data.n_train} samples, tested on ${data.n_test}.`;
    log.className = 'log ok';

    const rows = data.categories.map(c => {
      const r = data.classification_report[c] || {};
      return `<tr><td>${c}</td>
        <td class="num">${((r.precision||0)*100).toFixed(0)}%</td>
        <td class="num">${((r.recall||0)*100).toFixed(0)}%</td>
        <td class="num">${((r['f1-score']||0)*100).toFixed(0)}%</td></tr>`;
    }).join('');

    results.innerHTML = `
      <div class="readout" style="text-align:left; margin-top:18px;">
        <div class="gauge-caption" style="margin-bottom:8px;"><span>TEST ACCURACY</span><span>${(data.accuracy*100).toFixed(1)}%</span></div>
        <div class="gauge-track"><div class="gauge-fill" style="width:${(data.accuracy*100).toFixed(1)}%;"></div></div>
      </div>
      <table style="margin-top:16px;">
        <thead><tr><th>Category</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    refreshStatus();
  } catch (e) {
    log.textContent = e.message; log.className = 'log err';
  } finally {
    btn.disabled = false; btn.textContent = 'Train Model';
  }
});
