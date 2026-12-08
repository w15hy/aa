let REPORT = null;
let SELECTED_FILE = null;
const CHARTS = {};

const CHART_COLORS = {
  green: '#1b5e43',
  greenFill: 'rgba(27, 94, 67, 0.10)',
  slate: '#475569',
  blue: '#2563eb',
  amber: '#d97706',
  red: '#b91c1c',
  grid: '#edf0f4',
  tick: '#64748b',
};

function showTab(id, btn) {
  document.querySelectorAll('.panel-section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

function tierTag(tier) {
  const cls = tier === 'CRÍTICO' ? 'tag-crit'
    : tier === 'ALTO' ? 'tag-alto'
    : tier === 'MEDIO' ? 'tag-med'
    : 'tag-bajo';
  return `<span class="tag ${cls}">${tier}</span>`;
}

function driftTag(st) {
  const cls = st === 'SIMILAR' ? 'tag-bajo'
    : st === 'MODERADO' ? 'tag-alto'
    : 'tag-crit';
  return `<span class="tag ${cls}">${st}</span>`;
}

function verdictTag(v) {
  if (!v) return '-';
  const cls = v.startsWith('Acierto') ? 'tag-bajo'
    : v.includes('Falso negativo') ? 'tag-crit'
    : 'tag-alto';
  return `<span class="tag ${cls}">${v}</span>`;
}

function probCell(p) {
  const col = p >= 0.70 ? '#b91c1c' : p >= 0.40 ? '#d97706' : '#1b5e43';
  return `<span class="prob-bar"><span class="prob-fill" style="width:${(p * 100).toFixed(0)}%;background:${col}"></span></span>${(p * 100).toFixed(1)} %`;
}

function renderConfusionTable(cm) {
  const tot = (cm.vp + cm.fn + cm.fp + cm.vn) || 1;
  return `
    <thead>
      <tr>
        <th>Real \\ Predicho</th>
        <th class="num">Continúa</th>
        <th class="num">Alerta de riesgo</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Realmente continúa</td>
        <td class="num text-good">${cm.vn.toLocaleString()} (${(cm.vn / tot * 100).toFixed(1)} % VN)</td>
        <td class="num text-warn">${cm.fp.toLocaleString()} (${(cm.fp / tot * 100).toFixed(1)} % FP)</td>
      </tr>
      <tr>
        <td>Realmente deserta</td>
        <td class="num text-bad">${cm.fn.toLocaleString()} (${(cm.fn / tot * 100).toFixed(1)} % FN)</td>
        <td class="num text-good">${cm.vp.toLocaleString()} (${(cm.vp / tot * 100).toFixed(1)} % VP)</td>
      </tr>
    </tbody>`;
}

function renderTierLadderTable(ladder, hasGt) {
  const totEst = ladder.reduce((s, r) => s + (r.count || 0), 0) || 1;
  const totPred = ladder.reduce((s, r) => s + (r.predicted_dropouts || 0), 0);
  const totReal = hasGt ? ladder.reduce((s, r) => s + (r.actual_dropouts || 0), 0) : 0;
  const totDet = hasGt ? ladder.reduce((s, r) => s + (r.detected_dropouts || 0), 0) : 0;

  const extraHead = hasGt
    ? '<th class="num">Predichos</th><th class="num">Reales</th><th class="num">Detectados (VP)</th><th class="num">% detectados</th><th class="num">Tasa real</th>'
    : '<th class="num">Predichos deserta</th><th class="num">% predichos</th>';

  const rows = ladder.map(r => {
    const predCnt = r.predicted_dropouts || 0;
    const predPct = r.predicted_pct != null ? r.predicted_pct : (predCnt / totEst);
    if (hasGt) {
      const realCnt = r.actual_dropouts || 0;
      const detCnt = r.detected_dropouts || 0;
      const detPct = r.detected_pct_of_all != null ? r.detected_pct_of_all : (totReal ? detCnt / totReal : 0);
      return `<tr>
        <td>${tierTag(r.tier)}</td>
        <td class="num">${r.count.toLocaleString()}</td>
        <td class="num">${(r.pct * 100).toFixed(1)} %</td>
        <td class="num">${(r.mean_prob * 100).toFixed(1)} %</td>
        <td class="num">${predCnt.toLocaleString()}</td>
        <td class="num">${realCnt.toLocaleString()}</td>
        <td class="num text-good">${detCnt.toLocaleString()}</td>
        <td class="num text-good">${(detPct * 100).toFixed(1)} %</td>
        <td class="num"><strong>${(r.real_dropout_rate * 100).toFixed(1)} %</strong></td>
      </tr>`;
    }
    return `<tr>
      <td>${tierTag(r.tier)}</td>
      <td class="num">${r.count.toLocaleString()}</td>
      <td class="num">${(r.pct * 100).toFixed(1)} %</td>
      <td class="num">${(r.mean_prob * 100).toFixed(1)} %</td>
      <td class="num"><strong>${predCnt.toLocaleString()}</strong></td>
      <td class="num">${(predPct * 100).toFixed(1)} %</td>
    </tr>`;
  }).join('');

  const footer = hasGt
    ? `<tr class="total-row">
        <td>TOTAL</td>
        <td class="num">${totEst.toLocaleString()}</td>
        <td class="num">100.0 %</td>
        <td class="num">-</td>
        <td class="num">${totPred.toLocaleString()} (${(totPred / totEst * 100).toFixed(1)} %)</td>
        <td class="num">${totReal.toLocaleString()} (${(totReal / totEst * 100).toFixed(1)} %)</td>
        <td class="num text-good">${totDet.toLocaleString()}</td>
        <td class="num text-good">${totReal ? (totDet / totReal * 100).toFixed(1) : '0.0'} %</td>
        <td class="num">${(totReal / totEst * 100).toFixed(1)} %</td>
      </tr>`
    : `<tr class="total-row">
        <td>TOTAL</td>
        <td class="num">${totEst.toLocaleString()}</td>
        <td class="num">100.0 %</td>
        <td class="num">-</td>
        <td class="num">${totPred.toLocaleString()}</td>
        <td class="num">${(totPred / totEst * 100).toFixed(1)} %</td>
      </tr>`;

  return `<thead><tr><th>Nivel</th><th class="num">Estudiantes</th><th class="num">% campus</th><th class="num">Prob. media</th>${extraHead}</tr></thead><tbody>${rows}${footer}</tbody>`;
}

function makeRocChart(canvasId, rocData, aucVal, key) {
  if (CHARTS[key]) CHARTS[key].destroy();
  CHARTS[key] = new Chart(document.getElementById(canvasId), {
    type: 'line',
    data: {
      datasets: [
        {
          label: `STAY (AUC = ${aucVal.toFixed(3)})`,
          data: rocData,
          borderColor: CHART_COLORS.green,
          backgroundColor: CHART_COLORS.greenFill,
          borderWidth: 2,
          pointRadius: 2,
          fill: true,
          tension: 0.15,
        },
        {
          label: 'Referencia azar (0.50)',
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          borderColor: '#94a3b8',
          borderWidth: 1.5,
          borderDash: [5, 5],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: 'linear', min: 0, max: 1, grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick }, title: { display: true, text: 'Tasa de falsas alarmas (FPR)', color: CHART_COLORS.tick } },
        y: { min: 0, max: 1, grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick }, title: { display: true, text: 'Desertores detectados (TPR)', color: CHART_COLORS.tick } },
      },
      plugins: { legend: { labels: { color: '#334155', boxWidth: 14 } } },
    },
  });
}

function renderEvaluationPanel(containerId, ev, prefix) {
  const box = document.getElementById(containerId);
  if (!ev) {
    box.innerHTML = '<p class="muted">Sin datos disponibles.</p>';
    return;
  }

  let html = '';
  if (ev.collapse_info) {
    html += `<div class="notice">Tabla consolidada automáticamente de <strong>${ev.collapse_info.raw_rows.toLocaleString()}</strong> filas por asignatura a <strong>${ev.collapse_info.unique_students.toLocaleString()} estudiantes únicos</strong> (~${ev.collapse_info.avg_rows_per_student} filas/estudiante). Columnas excluidas: <code>${ev.collapse_info.excluded_leakage_cols.join(', ') || 'ninguna'}</code>.</div>`;
  }

  if (ev.has_ground_truth && ev.metrics) {
    const m = ev.metrics;
    html += `<div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">ROC-AUC</div><div class="kpi-value">${(m.roc_auc * 100).toFixed(1)} %</div><div class="kpi-sub">PR-AUC ${(m.pr_auc * 100).toFixed(1)} % · Brier ${m.brier.toFixed(3)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Recall (desertores)</div><div class="kpi-value">${(m.recall * 100).toFixed(1)} %</div><div class="kpi-sub">Umbral ${m.threshold.toFixed(3)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Precisión</div><div class="kpi-value">${(m.precision * 100).toFixed(1)} %</div><div class="kpi-sub">F1 ${m.f1.toFixed(3)} · Lift ${m.lift_overall.toFixed(2)}x</div></div>
      <div class="kpi-card"><div class="kpi-label">Precisión en top 10 %</div><div class="kpi-value">${(m.precision_at_10 * 100).toFixed(1)} %</div><div class="kpi-sub">Lift ${m.lift_at_10.toFixed(2)}x vs base ${(m.base_rate * 100).toFixed(1)} %</div></div>
      <div class="kpi-card"><div class="kpi-label">Precisión en top 20 %</div><div class="kpi-value">${(m.precision_at_20 * 100).toFixed(1)} %</div><div class="kpi-sub">Sobre el 20 % más crítico</div></div>
      <div class="kpi-card"><div class="kpi-label">Exactitud</div><div class="kpi-value">${(m.accuracy * 100).toFixed(1)} %</div><div class="kpi-sub">Base mayoritaria ${(m.naive_accuracy * 100).toFixed(1)} %</div></div>
    </div>`;
  } else {
    html += `<div class="notice"><strong>${ev.source}</strong> (${ev.rows.toLocaleString()} estudiantes): no se detectó columna de deserción real. Se muestran las alertas estimadas, revisión de distribución y acciones sugeridas.</div>`;
  }

  html += `<div class="two-col sub-block">
    <div class="sub-card">
      <h4>Distribución por nivel de riesgo</h4>
      <div class="table-wrap"><table>${renderTierLadderTable(ev.tier_ladder, ev.has_ground_truth)}</table></div>
    </div>`;

  if (ev.has_ground_truth && ev.confusion_matrix) {
    html += `<div class="sub-card">
      <h4>Matriz de confusión y curva ROC</h4>
      <div class="table-wrap"><table>${renderConfusionTable(ev.confusion_matrix)}</table></div>
      <div class="chart-wrap" style="height:210px;margin-top:12px;"><canvas id="${prefix}_roc"></canvas></div>
    </div>`;
  } else {
    html += `<div class="sub-card">
      <h4>Estudiantes por nivel de alerta</h4>
      <div class="chart-wrap" style="height:230px;"><canvas id="${prefix}_tiers"></canvas></div>
    </div>`;
  }
  html += `</div>`;

  const detected = (ev.autodetect || []).filter(x => x.detected);
  html += `<div class="two-col sub-block">
    <div class="sub-card">
      <h4>Columnas reconocidas (${detected.length}/12)</h4>
      <div class="table-wrap"><table>
        <thead><tr><th>Variable</th><th>Columna original</th><th class="num">Conf.</th><th>Detalle</th></tr></thead>
        <tbody>${detected.length
          ? detected.map(a => `<tr><td><strong>${a.label || a.field}</strong></td><td><code>${a.mapped_cols.join(', ')}</code></td><td class="num">${(a.confidence * 100).toFixed(0)} %</td><td>${a.detail}</td></tr>`).join('')
          : '<tr><td colspan="4">Sin registro de mapeo</td></tr>'}</tbody>
      </table></div>
    </div>
    <div class="sub-card">
      <h4>Revisión de distribución (drift): ${ev.drift.verdict}</h4>
      <div class="table-wrap"><table>
        <thead><tr><th>Variable</th><th>Estado</th><th>Detalle</th></tr></thead>
        <tbody>${ev.drift.items.map(it => `<tr><td>${it.field}</td><td>${driftTag(it.status)}</td><td>${it.detail}</td></tr>`).join('')}</tbody>
      </table></div>
    </div>
  </div>`;

  const gtCols = ev.has_ground_truth ? '<th>Real</th><th>Resultado</th>' : '';
  html += `<div class="sub-card sub-block">
    <h4>Muestra de estudiantes priorizados (${ev.students_sample.length} de ${ev.rows.toLocaleString()})</h4>
    <div class="table-wrap"><table>
      <thead><tr><th>ID</th><th>Probabilidad</th><th>Nivel</th><th>Predicho</th>${gtCols}<th>Factor principal</th><th>Acción sugerida</th></tr></thead>
      <tbody>${ev.students_sample.slice(0, 70).map(s => {
        const gt = ev.has_ground_truth ? `<td>${s.actual}</td><td>${verdictTag(s.verdict)}</td>` : '';
        return `<tr><td>${s.id}</td><td>${probCell(s.prob)}</td><td>${tierTag(s.risk)}</td><td>${s.predicted}</td>${gt}<td>${s.reasons[0]?.label || s.reasons[0]?.field || '-'}</td><td>${s.primary_action}</td></tr>`;
      }).join('')}</tbody>
    </table></div>
  </div>`;

  box.innerHTML = html;

  if (ev.has_ground_truth && ev.roc_curve && ev.roc_curve.length) {
    makeRocChart(`${prefix}_roc`, ev.roc_curve, ev.metrics.roc_auc, prefix);
  } else if (document.getElementById(`${prefix}_tiers`)) {
    if (CHARTS[prefix]) CHARTS[prefix].destroy();
    CHARTS[prefix] = new Chart(document.getElementById(`${prefix}_tiers`), {
      type: 'bar',
      data: {
        labels: ev.tier_ladder.map(t => t.tier),
        datasets: [{
          label: 'Estudiantes',
          data: ev.tier_ladder.map(t => t.count),
          backgroundColor: ['#b91c1c', '#d97706', '#2563eb', '#1b5e43'],
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { color: CHART_COLORS.tick } },
          y: { grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick } },
        },
      },
    });
  }
}

function renderSelectedLouo() {
  if (!REPORT || !REPORT.louo_detailed || !REPORT.louo_detailed.length) return;
  const idx = parseInt(document.getElementById('louoSelect').value, 10) || 0;
  renderEvaluationPanel('louoDetailContainer', REPORT.louo_detailed[idx], 'louo_detail');
}

function renderXaiTable() {
  if (!REPORT) return;
  const q = document.getElementById('xaiSearch').value.trim().toLowerCase();
  const tier = document.getElementById('xaiTier').value;
  const rows = REPORT.students_xai.filter(s => {
    const okTier = tier === 'ALL' || s.risk === tier;
    const okQ = !q || s.id.toLowerCase().includes(q) || s.university.toLowerCase().includes(q);
    return okTier && okQ;
  }).slice(0, 75);

  document.getElementById('xaiTable').innerHTML = `
    <thead>
      <tr>
        <th>ID</th><th>Archivo</th><th>Probabilidad</th><th>Nivel</th><th>Real</th>
        <th>Resultado</th><th class="num">GPA (pct)</th><th>Factor principal</th><th>Acción sugerida</th>
      </tr>
    </thead>
    <tbody>${rows.map(s => `<tr>
      <td>${s.id}</td>
      <td>${s.university}</td>
      <td>${probCell(s.prob)}</td>
      <td>${tierTag(s.risk)}</td>
      <td>${s.actual || '-'}</td>
      <td>${verdictTag(s.verdict)}</td>
      <td class="num">${s.gpa_norm}</td>
      <td>${s.reasons[0]?.label || s.reasons[0]?.field || '-'}</td>
      <td>${s.primary_action}</td>
    </tr>`).join('')}</tbody>`;
}

async function init() {
  const res = await fetch('/api/report');
  const d = await res.json();
  if (d.error) {
    document.getElementById('reportMeta').textContent = d.error;
    return;
  }
  REPORT = d;
  const k = d.kpis;

  document.getElementById('reportMeta').textContent =
    `${d.total_students.toLocaleString()} estudiantes de ${d.universities_count} instituciones · Prueba 20 %: ${d.test_students.toLocaleString()} · Generado el ${d.generated_at}`;

  document.getElementById('kpiCards').innerHTML = `
    <div class="kpi-card"><div class="kpi-label">ROC-AUC (prueba)</div><div class="kpi-value">${(k.roc_auc * 100).toFixed(1)} %</div><div class="kpi-sub">PR-AUC ${(k.pr_auc * 100).toFixed(1)} % · Brier ${k.brier.toFixed(3)}</div></div>
    <div class="kpi-card"><div class="kpi-label">LOUO promedio</div><div class="kpi-value">${k.louo_avg_auc ? (k.louo_avg_auc * 100).toFixed(1) + ' %' : 'N/A'}</div><div class="kpi-sub">Sobre universidades no vistas</div></div>
    <div class="kpi-card"><div class="kpi-label">Recall desertores</div><div class="kpi-value">${(k.recall * 100).toFixed(1)} %</div><div class="kpi-sub">Precisión ${(k.precision * 100).toFixed(1)} % · Umbral ${k.threshold.toFixed(3)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Precisión top 10 %</div><div class="kpi-value">${(k.precision_at_10 * 100).toFixed(1)} %</div><div class="kpi-sub">Lift ${k.lift_at_10.toFixed(2)}x vs base ${(k.base_rate * 100).toFixed(1)} %</div></div>
    <div class="kpi-card"><div class="kpi-label">Solo con promedio</div><div class="kpi-value">${(k.auc_only_gpa * 100).toFixed(1)} %</div><div class="kpi-sub">Sin variables opcionales</div></div>
    <div class="kpi-card"><div class="kpi-label">Retención estimada</div><div class="kpi-value">${k.retained_students_est.toLocaleString()}</div><div class="kpi-sub">Estudiantes (~$${(k.roi_usd_est / 1e6).toFixed(2)}M USD)</div></div>
  `;

  makeRocChart('rocChart', d.roc_curve, k.roc_auc, 'main_roc');

  const topImp = d.feature_importance.slice(0, 8);
  CHARTS.imp = new Chart(document.getElementById('impChart'), {
    type: 'bar',
    data: {
      labels: topImp.map(x => x.label),
      datasets: [{ label: 'Peso (%)', data: topImp.map(x => x.pct), backgroundColor: CHART_COLORS.slate, borderRadius: 4 }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick } },
        y: { grid: { display: false }, ticks: { color: '#334155' } },
      },
    },
  });

  document.getElementById('cmTable').innerHTML = renderConfusionTable(d.confusion_matrix);
  document.getElementById('ladderTable').innerHTML = renderTierLadderTable(d.tier_ladder, true);

  if (d.baselines && d.baselines.length) {
    document.getElementById('baselineTable').innerHTML = `
      <thead><tr><th>Alternativa</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">Recall</th><th class="num">Precisión</th><th class="num">F1</th><th class="num">Exactitud</th><th>Observación</th></tr></thead>
      <tbody>${d.baselines.map(b => `<tr class="${b.name.startsWith('STAY') ? 'total-row' : ''}"><td>${b.name}</td><td class="num">${b.roc_auc.toFixed(3)}</td><td class="num">${b.pr_auc.toFixed(3)}</td><td class="num">${(b.recall * 100).toFixed(1)} %</td><td class="num">${(b.precision * 100).toFixed(1)} %</td><td class="num">${b.f1.toFixed(3)}</td><td class="num">${(b.accuracy * 100).toFixed(1)} %</td><td>${b.note}</td></tr>`).join('')}</tbody>`;
  }

  document.getElementById('dsTable').innerHTML = `
    <thead><tr><th>Archivo</th><th class="num">Estudiantes</th><th class="num">Deserción</th><th class="num">AUC interno</th><th class="num">Campos</th><th>Variables detectadas</th></tr></thead>
    <tbody>${d.datasets.map(x => {
      const rTxt = x.rows.toLocaleString() + (x.collapsed_from ? ` (de ${x.collapsed_from.toLocaleString()})` : '');
      return `<tr><td><strong>${x.name}</strong></td><td class="num">${rTxt}</td><td class="num">${(x.dropout_rate * 100).toFixed(1)} %</td><td class="num">${x.internal_cv_auc.toFixed(3)}</td><td class="num">${x.fields_detected}/12</td><td>${x.fields_list.join(', ')}</td></tr>`;
    }).join('')}</tbody>`;

  if (d.quarantined_datasets && d.quarantined_datasets.length) {
    document.getElementById('quarantineBox').innerHTML = d.quarantined_datasets.map(q =>
      `<div class="notice notice-warn"><strong>Descartado por baja señal:</strong> <code>${q.name}</code> (${q.rows.toLocaleString()} filas) — ${q.reason}</div>`
    ).join('');
  }

  document.getElementById('lbTable').innerHTML = `
    <thead><tr><th>Modelo</th><th class="num">CV AUC (5-fold)</th><th class="num">Test ROC-AUC</th><th class="num">PR-AUC</th><th class="num">F1 (0.50)</th><th class="num">Brier</th><th class="num">Tiempo</th></tr></thead>
    <tbody>${d.leaderboard.map(r => `<tr class="${r.model.includes('Ensamble') ? 'total-row' : ''}"><td>${r.model}</td><td class="num">${r.cv_auc_mean.toFixed(4)} ± ${r.cv_auc_std.toFixed(4)}</td><td class="num">${r.test_auc.toFixed(4)}</td><td class="num">${r.pr_auc.toFixed(4)}</td><td class="num">${r.f1_at_50.toFixed(4)}</td><td class="num">${r.brier.toFixed(4)}</td><td class="num">${r.train_sec} s</td></tr>`).join('')}</tbody>`;

  if (d.louo && d.louo.length) {
    CHARTS.louo = new Chart(document.getElementById('louoChart'), {
      type: 'bar',
      data: {
        labels: d.louo.map(x => x.university),
        datasets: [
          { label: 'ROC-AUC', data: d.louo.map(x => x.auc_unseen), backgroundColor: CHART_COLORS.green, borderRadius: 4 },
          { label: 'PR-AUC', data: d.louo.map(x => x.pr_auc_unseen), backgroundColor: CHART_COLORS.slate, borderRadius: 4 },
          { label: 'Precisión top 10 %', data: d.louo.map(x => x.precision_at_10), backgroundColor: CHART_COLORS.blue, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { min: 0, max: 1, grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick } },
          x: { grid: { display: false }, ticks: { color: '#334155' } },
        },
        plugins: { legend: { labels: { color: '#334155', boxWidth: 14 } } },
      },
    });
  }

  const sel = document.getElementById('louoSelect');
  if (d.louo_detailed && d.louo_detailed.length) {
    sel.innerHTML = d.louo_detailed.map((u, idx) =>
      `<option value="${idx}">${u.source} (${u.rows.toLocaleString()} est. · AUC ${u.metrics.roc_auc.toFixed(3)})</option>`
    ).join('');
    renderSelectedLouo();
  } else {
    sel.style.display = 'none';
    document.getElementById('louoDetailContainer').innerHTML =
      '<p class="muted">Ejecuta <code>python train_stay.py --all --loo</code> para ver el detalle por universidad.</p>';
  }

  renderXaiTable();
  runSim();
}

const dz = document.getElementById('dropzone');
const inp = document.getElementById('csvInput');
inp.addEventListener('change', () => {
  if (inp.files.length) {
    SELECTED_FILE = inp.files[0];
    document.getElementById('fileLabel').textContent = `${SELECTED_FILE.name} (${(SELECTED_FILE.size / 1024 / 1024).toFixed(2)} MB)`;
  }
});
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('dragover');
  if (e.dataTransfer.files.length) {
    SELECTED_FILE = e.dataTransfer.files[0];
    document.getElementById('fileLabel').textContent = `${SELECTED_FILE.name} (${(SELECTED_FILE.size / 1024 / 1024).toFixed(2)} MB)`;
  }
});

async function uploadAndPredict() {
  const status = document.getElementById('uploadStatus');
  if (!SELECTED_FILE) {
    status.textContent = 'Selecciona un archivo primero.';
    return;
  }
  status.textContent = 'Procesando archivo...';
  document.getElementById('btnDownloadCsv').style.display = 'none';
  try {
    const buf = await SELECTED_FILE.arrayBuffer();
    const res = await fetch('/api/predict_csv', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(SELECTED_FILE.name),
      },
      body: buf,
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      status.textContent = 'Error: ' + (data.error || res.statusText);
      return;
    }
    status.textContent = `${data.rows.toLocaleString()} estudiantes evaluados.`;
    document.getElementById('btnDownloadCsv').style.display = 'inline-block';
    renderEvaluationPanel('csvResultContainer', data, 'csv_live');
  } catch (err) {
    status.textContent = 'Error de conexión: ' + err.message;
  }
}

function applyPreset(kind) {
  const vals = kind === 'riesgo'
    ? { gpa: 0.15, app: 0.20, att: 0.25, eng: 0.20, str: 0.90, war: 0.85, deb: '1', fee: '0', sch: '0' }
    : { gpa: 0.72, app: 0.82, att: 0.88, eng: 0.78, str: 0.25, war: 0.10, deb: '0', fee: '1', sch: '1' };
  s_gpa.value = v_gpa.textContent = vals.gpa.toFixed(2);
  s_app.value = v_app.textContent = vals.app.toFixed(2);
  s_att.value = v_att.textContent = vals.att.toFixed(2);
  s_eng.value = v_eng.textContent = vals.eng.toFixed(2);
  s_str.value = v_str.textContent = vals.str.toFixed(2);
  s_war.value = v_war.textContent = vals.war.toFixed(2);
  s_deb.value = vals.deb;
  s_fee.value = vals.fee;
  s_sch.value = vals.sch;
  runSim();
}

async function runSim() {
  const payload = {
    gpa: parseFloat(s_gpa.value),
    approval_rate: parseFloat(s_app.value),
    attendance_rate: parseFloat(s_att.value),
    engagement_score: parseFloat(s_eng.value),
    stress_risk: parseFloat(s_str.value),
    warnings_failures: parseFloat(s_war.value),
    debtor: parseFloat(s_deb.value),
    fees_up_to_date: parseFloat(s_fee.value),
    scholarship: parseFloat(s_sch.value),
  };
  const res = await fetch('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const r = await res.json();
  if (r.error) {
    document.getElementById('simResult').innerHTML = `<h3>Resultado</h3><p class="text-bad">${r.error}</p>`;
    return;
  }
  document.getElementById('simResult').innerHTML = `
    <h3>Resultado estimado</h3>
    <div class="sim-score">${(r.prob * 100).toFixed(1)} % ${tierTag(r.risk)}</div>
    <p class="muted">Probabilidad calculada por el ensamble entrenado.</p>
    <div class="action-box"><strong>Acción sugerida:</strong> ${r.reasons[0]?.action || 'Seguimiento con Bienestar.'}</div>
    <ul class="factor-list">
      ${r.reasons.map(x => `<li><span>${x.label || x.field}</span><strong>${x.impact} %</strong></li>`).join('')}
    </ul>`;
}

init();
