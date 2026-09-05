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

    const mode = data.k_cap === 3 ? 'few-shot mode (k=3)' : 'standard mode (k=5)';
    const augInfo = data.augmentation_per_image > 0
      ? ` · ${data.total_embeddings} embeddings (${data.augmentation_per_image + 1}× augmented)`
      : '';
    log.textContent = `Done. Trained on ${data.n_train} samples, tested on ${data.n_test}${augInfo}. Using ${mode}.`;
    log.className = 'log ok';

    const rows = data.categories.map(c => {
      const r = data.classification_report[c] || {};
      return `<tr><td>${c}</td>
        <td class="num">${((r.precision||0)*100).toFixed(0)}%</td>
        <td class="num">${((r.recall||0)*100).toFixed(0)}%</td>
        <td class="num">${((r['f1-score']||0)*100).toFixed(0)}%</td></tr>`;
    }).join('');

    // Warnings block — rendered only when backend sends non-empty warnings
    const warningsHtml = (data.warnings && data.warnings.length > 0)
      ? `<div style="margin-top:16px; padding:10px 14px; background:rgba(255,200,0,0.12);
                     border-left:3px solid #ffcc00; border-radius:2px;">
           <strong style="color:#ffcc00; letter-spacing:.05em;">WARNINGS</strong>
           <ul style="margin:6px 0 0 0; padding-left:18px; opacity:0.85;">
             ${data.warnings.map(w => `<li>${w}</li>`).join('')}
           </ul>
         </div>`
      : '';

    results.innerHTML = `
      ${warningsHtml}
      <div class="readout" style="text-align:left; margin-top:18px;">
        <div class="gauge-caption" style="margin-bottom:8px;"><span>CV ACCURACY (${data.cv_n_splits}-fold)</span><span>${(data.accuracy*100).toFixed(1)}%</span></div>
        <div class="gauge-track"><div class="gauge-fill" style="width:${(data.accuracy*100).toFixed(1)}%;"></div></div>
        <div class="gauge-caption" style="margin-top:8px; opacity:0.6;">
          <span>k = ${data.k} &nbsp;·&nbsp; ${data.cv_n_splits}-fold CV &nbsp;·&nbsp; min samples/class = ${data.min_class_count} &nbsp;·&nbsp; ${data.k_cap === 3 ? '&#9889; few-shot mode' : '&#10003; standard mode'}</span>
        </div>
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
