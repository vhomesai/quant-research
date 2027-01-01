import {
  collection,
  query,
  where,
  addDoc,
  updateDoc,
  deleteDoc,
  doc,
  onSnapshot,
} from 'firebase/firestore';
import {
  auth,
  db,
  onAuthStateChanged,
  signInWithGoogle,
  signOutUser,
  handleFirestoreError,
  OperationType,
  getStandaloneUrl,
  isEmbeddedPreview,
} from './firebase.js';

const FEE_TIERS = [
  { id: 'VIP0_TAKER', label: 'VIP0 Taker', feeBp: 10.0 },
  { id: 'VIP0_MAKER', label: 'VIP0 Maker', feeBp: 8.0 },
  { id: 'VIP2_MAKER', label: 'VIP2 Maker', feeBp: 6.0 },
  { id: 'VIP5_MAKER', label: 'VIP5 Maker', feeBp: 1.5 },
  { id: 'MM1_MAKER', label: 'MM1 Rebate', feeBp: -0.5 },
  { id: 'MM3_MAKER', label: 'MM3 Rebate', feeBp: -1.5 },
];

const state = {
  user: null,
  activeTab: 'microstructure',
  selectedSymbol: 'BTC-USDT',
  stream: null,
  str001: null,
  screener: null,
  screenerTierBp: 8.0,
  screenerSearch: '',
  portfolios: [],
  snapshots: [],
  alertRules: [],
  triggeredAlerts: new Set(),
  unsubs: [],
};

// DOM utilities
const $ = (id) => document.getElementById(id);

function fmtPrice(p) {
  if (!p || !Number.isFinite(p)) return '—';
  if (p >= 1000) return p.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (p >= 1) return p.toLocaleString('en-US', { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  if (p >= 0.01) return p.toFixed(5);
  return p.toFixed(7);
}

function fmtUsd(v) {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
  if (Math.abs(v) >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  if (Math.abs(v) >= 1e3) return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  return `$${v.toFixed(2)}`;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function showBanner(msg, type = 'info', showOpenInBrowser = false) {
  const el = $('statusBanner');
  if (!el) return;
  el.className = `status-banner status-${type}`;
  if (showOpenInBrowser) {
    el.innerHTML = `<span>${escapeHtml(msg)}</span> <a class="banner-link" href="${escapeHtml(getStandaloneUrl())}" target="_blank" rel="noopener noreferrer">Open in Browser to Sign In</a>`;
  } else {
    el.textContent = msg;
  }
  el.hidden = false;
  if (type === 'success' || type === 'info') {
    setTimeout(() => {
      if (el.textContent === msg) el.hidden = true;
    }, 5500);
  }
}

async function ensureSignedIn() {
  if (auth.currentUser) return auth.currentUser;
  if (isEmbeddedPreview()) {
    showBanner(
      'Sign-in popups are restricted in embedded views.',
      'warn',
      true
    );
    return null;
  }
  try {
    const u = await signInWithGoogle();
    if (u) showBanner(`Signed in as ${u.email || u.displayName}`, 'success');
    return u;
  } catch (err) {
    const code = err?.code || '';
    if (
      code === 'auth/popup-blocked' ||
      code === 'auth/popup-closed-by-user' ||
      code === 'auth/cancelled-popup-request' ||
      code === 'auth/unauthorized-domain'
    ) {
      showBanner(
        'Sign-in popup could not complete in this window.',
        'warn',
        true
      );
    } else {
      showBanner(`Sign-in error: ${err?.message || String(err)}`, 'error');
    }
    return null;
  }
}

// Cleanup and attach authenticated real-time Firestore listeners
function detachListeners() {
  for (const fn of state.unsubs) {
    try { fn(); } catch {}
  }
  state.unsubs = [];
}

function attachUserListeners(user) {
  detachListeners();
  if (!user) {
    state.portfolios = [];
    state.snapshots = [];
    state.alertRules = [];
    renderPortfolios();
    renderSnapshots();
    renderAlertRules();
    return;
  }

  const qPortfolios = query(
    collection(db, 'paperPortfolios'),
    where('ownerId', '==', user.uid)
  );
  state.unsubs.push(
    onSnapshot(
      qPortfolios,
      (snap) => {
        state.portfolios = snap.docs
          .map((d) => ({ id: d.id, ...d.data() }))
          .sort((a, b) => (b.updatedAt || '').localeCompare(a.updatedAt || ''));
        renderPortfolios();
      },
      (err) => {
        showBanner('Unable to sync paper portfolios right now.', 'error');
        handleFirestoreError(err, OperationType.LIST, 'paperPortfolios');
      }
    )
  );

  const qSnapshots = query(
    collection(db, 'signalSnapshots'),
    where('ownerId', '==', user.uid)
  );
  state.unsubs.push(
    onSnapshot(
      qSnapshots,
      (snap) => {
        state.snapshots = snap.docs
          .map((d) => ({ id: d.id, ...d.data() }))
          .sort((a, b) => (b.createdAt || '').localeCompare(a.createdAt || ''));
        renderSnapshots();
      },
      (err) => {
        showBanner('Unable to sync saved signal snapshots.', 'error');
        handleFirestoreError(err, OperationType.LIST, 'signalSnapshots');
      }
    )
  );

  const qAlerts = query(
    collection(db, 'alertRules'),
    where('ownerId', '==', user.uid)
  );
  state.unsubs.push(
    onSnapshot(
      qAlerts,
      (snap) => {
        state.alertRules = snap.docs
          .map((d) => ({ id: d.id, ...d.data() }))
          .sort((a, b) => (b.createdAt || '').localeCompare(a.createdAt || ''));
        evaluateAlerts();
        renderAlertRules();
      },
      (err) => {
        showBanner('Unable to sync alert rules.', 'error');
        handleFirestoreError(err, OperationType.LIST, 'alertRules');
      }
    )
  );
}

// Lookup live price across WS stream & STR-001 scanner
function getLivePrice(instId) {
  const wsSym = state.stream?.symbols?.[instId];
  if (wsSym?.mid > 0) return wsSym.mid;
  const row = state.str001?.leaderboard?.find((r) => r.instId === instId);
  if (row?.price > 0) return row.price;
  const scRow = state.screener?.pairs?.find((r) => r.instId === instId);
  if (scRow?.mid > 0) return scRow.mid;
  return 0;
}

// Evaluate user alert rules on every live tick
function evaluateAlerts() {
  state.triggeredAlerts.clear();
  if (!state.stream?.symbols) return;
  for (const rule of state.alertRules) {
    if (!rule.enabled) continue;
    const sym = state.stream.symbols[rule.symbol];
    if (!sym || !sym.mid) continue;
    let val = null;
    if (rule.metric === 'thin_queue_pct') val = sym.queueRatio * 100;
    else if (rule.metric === 'lead_lag_bp') val = sym.leadLagBp !== null ? Math.abs(sym.leadLagBp) : null;
    else if (rule.metric === 'spread_bp') val = sym.spreadBp;
    else if (rule.metric === 'obi_abs') val = Math.abs(sym.obi);
    if (val === null) continue;
    const hit = rule.comparator === 'lt' ? val < rule.threshold : val > rule.threshold;
    if (hit) state.triggeredAlerts.add(rule.id);
  }
  const badge = $('alertsCountBadge');
  if (badge) {
    const n = state.triggeredAlerts.size;
    badge.textContent = String(n);
    badge.hidden = n === 0;
  }
}

// Render top-bar auth UI
function renderAuthBar() {
  const box = $('authArea');
  if (!box) return;
  if (state.user) {
    const label = state.user.displayName || state.user.email || 'Account';
    box.innerHTML = `
      <span class="user-pill" title="${escapeHtml(state.user.email || '')}">${escapeHtml(label)}</span>
      <button id="btnSignOut" class="btn btn-ghost btn-sm" type="button">Sign out</button>
    `;
    $('btnSignOut')?.addEventListener('click', async () => {
      await signOutUser();
      showBanner('Signed out.', 'info');
    });
  } else {
    box.innerHTML = `
      <button id="btnSignIn" class="btn btn-primary btn-sm" type="button">Sign in with Google</button>
    `;
    $('btnSignIn')?.addEventListener('click', () => {
      ensureSignedIn();
    });
  }
}

// Render live microstructure panel (STR-006 / STR-007 / Cross-Venue Lead-Lag)
function renderMicrostructure() {
  const payload = state.stream;
  if (!payload) return;

  // Update feed pills
  const okxPill = $('okxFeedPill');
  const bnPill = $('bnFeedPill');
  if (okxPill) {
    const live = payload.health.okxWs === 'live';
    okxPill.textContent = live ? `OKX Live (${payload.health.okxMessages})` : `OKX ${payload.health.okxWs}`;
    okxPill.className = `feed-pill ${live ? 'feed-live' : 'feed-warn'}`;
  }
  if (bnPill) {
    const live = payload.health.binanceWs === 'live';
    bnPill.textContent = live ? `Binance Lead (${payload.health.binanceMessages})` : `Binance ${payload.health.binanceWs}`;
    bnPill.className = `feed-pill ${live ? 'feed-live' : 'feed-warn'}`;
  }

  // Update ticker strip
  const strip = $('tickerStrip');
  if (strip) {
    strip.innerHTML = Object.values(payload.symbols)
      .map((s) => {
        const active = s.symbol === state.selectedSymbol ? 'ticker-chip active' : 'ticker-chip';
        const thinDot = s.thinQueue ? '<span class="dot-amber" title="Thin-Queue Regime (<20%)"></span>' : '';
        return `
          <button class="${active}" data-sym="${escapeHtml(s.symbol)}" type="button">
            <span class="chip-sym">${escapeHtml(s.symbol.replace('-USDT', ''))}${thinDot}</span>
            <span class="chip-px mono">${fmtPrice(s.mid)}</span>
            <span class="chip-sp mono">${s.spreadBp.toFixed(2)}bp</span>
          </button>
        `;
      })
      .join('');
    strip.querySelectorAll('.ticker-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.selectedSymbol = btn.dataset.sym;
        renderMicrostructure();
      });
    });
  }

  const sym = payload.symbols[state.selectedSymbol];
  if (!sym) return;

  $('activeSymTitle').textContent = sym.symbol;
  $('kpiMid').textContent = fmtPrice(sym.mid);
  $('kpiSpread').textContent = `${sym.spreadBp.toFixed(2)} bp`;
  $('kpiObi').textContent = `${sym.obi >= 0 ? '+' : ''}${(sym.obi * 100).toFixed(1)}%`;
  $('kpiObi').className = `kpi-val mono ${sym.obi > 0.15 ? 'text-green' : sym.obi < -0.15 ? 'text-red' : ''}`;

  const qPct = Math.min(200, sym.queueRatio * 100);
  $('kpiQueueRatio').textContent = `${qPct.toFixed(0)}%`;
  $('kpiQueueRatio').className = `kpi-val mono ${sym.thinQueue ? 'text-amber' : 'text-green'}`;
  $('thinQueueBadge').textContent = sym.thinQueue ? 'THIN-QUEUE ALERT (<20%)' : 'NORMAL DEPTH';
  $('thinQueueBadge').className = `pill ${sym.thinQueue ? 'pill-amber' : 'pill-green'}`;

  $('kpiFlow').textContent = `${sym.tradesPerMin}/min · ${(sym.buyRatio * 100).toFixed(0)}% Buy`;

  const ll = sym.leadLagBp;
  if (ll !== null) {
    $('kpiLeadLag').textContent = `${ll >= 0 ? '+' : ''}${ll.toFixed(2)} bp`;
    $('kpiLeadLag').className = `kpi-val mono ${Math.abs(ll) >= 2 ? (ll > 0 ? 'text-green' : 'text-red') : ''}`;
  } else {
    $('kpiLeadLag').textContent = 'OKX-Only Pair';
    $('kpiLeadLag').className = 'kpi-val mono text-muted';
  }

  // Order book L5 depth ladder
  const maxSz = Math.max(
    ...sym.bids.map((r) => r[1]),
    ...sym.asks.map((r) => r[1]),
    1e-9
  );
  const asksHtml = sym.asks
    .slice()
    .reverse()
    .map(([px, sz]) => {
      const pct = Math.min(100, (sz / maxSz) * 100);
      return `<div class="ob-row ob-ask"><div class="ob-bar ob-bar-ask" style="width:${pct.toFixed(1)}%"></div><span class="mono text-red">${fmtPrice(px)}</span><span class="mono">${sz.toFixed(4)}</span></div>`;
    })
    .join('');
  const bidsHtml = sym.bids
    .map(([px, sz]) => {
      const pct = Math.min(100, (sz / maxSz) * 100);
      return `<div class="ob-row ob-bid"><div class="ob-bar ob-bar-bid" style="width:${pct.toFixed(1)}%"></div><span class="mono text-green">${fmtPrice(px)}</span><span class="mono">${sz.toFixed(4)}</span></div>`;
    })
    .join('');
  $('orderBookLadder').innerHTML = `
    <div class="ob-head"><span>Price (USDT)</span><span>Size</span></div>
    ${asksHtml || '<div class="empty-inline">Waiting for live OKX depth...</div>'}
    <div class="ob-mid mono">Spread: ${sym.spreadBp.toFixed(2)} bp · Half-Spread: ${(sym.spreadBp / 2).toFixed(2)} bp</div>
    ${bidsHtml}
  `;

  // STR-007 Thin-Queue Toxicity + Fee Break-Even Card
  const halfSp = sym.spreadBp / 2;
  const shiftTxt =
    sym.thinQueueShiftRate !== null
      ? `${sym.thinQueueShiftRate}% (${sym.thinQueueShiftTotal} events)`
      : 'Sampling live ticks...';
  $('str007Card').innerHTML = `
    <div class="metric-row"><span>BBO Min / EMA Depth</span><span class="mono">${qPct.toFixed(1)}% ${sym.thinQueue ? '⚠️ Pull Quotes' : '✓ Safe'}</span></div>
    <div class="metric-row"><span>Live Thin-Queue Triggers</span><span class="mono">${sym.thinQueueCount}</span></div>
    <div class="metric-row"><span>Observed 250ms Outward Shift</span><span class="mono">${shiftTxt}</span></div>
    <div class="metric-row"><span>OKX VIP0 Maker EV (+8 bp fee)</span><span class="mono ${halfSp - 8 >= 0 ? 'text-green' : 'text-red'}">${(halfSp - 8).toFixed(2)} bp</span></div>
    <div class="metric-row"><span>OKX VIP5 Maker EV (+1.5 bp fee)</span><span class="mono ${halfSp - 1.5 >= 0 ? 'text-green' : 'text-red'}">${(halfSp - 1.5).toFixed(2)} bp</span></div>
    <div class="metric-row"><span>OKX MM3 Maker EV (-1.5 bp rebate)</span><span class="mono ${halfSp + 1.5 >= 0 ? 'text-green' : 'text-red'}">${(halfSp + 1.5).toFixed(2)} bp</span></div>
  `;

  // Live Lead-Lag SVG Sparkline
  renderLeadLagSvg(sym);

  // Recent live trades tape
  $('tradeTape').innerHTML =
    sym.recentTrades.length > 0
      ? sym.recentTrades
          .map((t) => {
            const tm = new Date(t.ts).toISOString().slice(11, 19);
            const cls = t.side === 'buy' ? 'text-green' : 'text-red';
            return `<div class="tape-row mono"><span class="text-muted">${tm}</span><span class="${cls}">${t.side.toUpperCase()}</span><span>${fmtPrice(t.px)}</span><span>${t.sz.toFixed(4)}</span></div>`;
          })
          .join('')
      : '<div class="empty-inline">Waiting for live OKX trades...</div>';

  // Keep live mark-to-market updated on saved portfolios
  if (state.portfolios.length > 0 && state.activeTab === 'str001') {
    renderPortfolios();
  }
}

function renderLeadLagSvg(sym) {
  const box = $('leadLagChart');
  if (!box) return;
  const pts = sym.leadLagHistory || [];
  if (pts.length < 2) {
    box.innerHTML = `<div class="empty-inline">${
      sym.leadLagBp === null
        ? 'Cross-venue Binance lead-lag is tracked on BTC, ETH, SOL, and DOGE.'
        : 'Collecting live cross-venue basis ticks...'
    }</div>`;
    return;
  }
  const w = 440;
  const h = 128;
  const pad = 16;
  const vals = pts.map((p) => p.bp);
  const maxAbs = Math.max(2, ...vals.map((v) => Math.abs(v)));
  const minV = -maxAbs;
  const maxV = maxAbs;
  const coords = pts.map((p, i) => {
    const x = pad + (i / (pts.length - 1)) * (w - pad * 2);
    const y = pad + ((maxV - p.bp) / (maxV - minV)) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const zeroY = pad + (maxV / (maxV - minV)) * (h - pad * 2);
  const latest = vals[vals.length - 1];
  const stroke = latest >= 0 ? '#10b981' : '#f43f5e';
  box.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" class="spark-svg" aria-label="Live Binance minus OKX basis in basis points">
      <line x1="${pad}" y1="${zeroY.toFixed(1)}" x2="${w - pad}" y2="${zeroY.toFixed(1)}" stroke="#334155" stroke-dasharray="4 4" />
      <text x="${pad}" y="12" fill="#94a3b8" font-size="10">+${maxAbs.toFixed(1)} bp (Binance Higher)</text>
      <text x="${pad}" y="${h - 3}" fill="#94a3b8" font-size="10">-${maxAbs.toFixed(1)} bp (OKX Higher)</text>
      <polyline fill="none" stroke="${stroke}" stroke-width="2" points="${coords.join(' ')}" />
    </svg>
  `;
}

// Fetch & Render Live STR-001 30d Trend-Quality Scanner
async function loadStr001(force = false) {
  const btn = $('btnRefreshStr001');
  if (btn) btn.disabled = true;
  try {
    const resp = await fetch(`/api/str001/scan${force ? '?force=1' : ''}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.str001 = await resp.json();
    renderStr001();
    renderPortfolios();
  } catch (err) {
    showBanner(`Live STR-001 scan failed: ${err.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderStr001() {
  const d = state.str001;
  if (!d) return;

  $('str001Meta').textContent = `Scanned ${d.universeScanned} OKX spot pairs · ${d.qualifiedCount} qualified · Updated ${new Date(d.generatedAt).toLocaleTimeString()}`;

  const weights = Object.entries(d.targetWeights || {});
  $('str001TargetCards').innerHTML =
    weights.length > 0
      ? weights
          .map(([instId, w]) => {
            const row = d.leaderboard.find((r) => r.instId === instId);
            const px = getLivePrice(instId) || row?.price || 0;
            return `
              <div class="target-card">
                <div class="target-top">
                  <strong>${escapeHtml(instId)}</strong>
                  <span class="pill pill-cyan mono">${(w * 100).toFixed(1)}%</span>
                </div>
                <div class="mono target-px">${fmtPrice(px)}</div>
                <div class="target-sub mono">
                  <span>30d: <b class="text-green">+${row?.ret30dPct ?? 0}%</b></span>
                  <span>Score: <b>${row?.qualityScore ?? 0}</b></span>
                </div>
              </div>
            `;
          })
          .join('')
      : '<div class="empty-inline">Defensive Cash Regime: 0 pairs qualify above 20d SMA with positive 30d momentum.</div>';

  $('str001TableBody').innerHTML = d.leaderboard
    .slice(0, 20)
    .map((r, i) => {
      const targetW = d.targetWeights[r.instId];
      return `
        <tr class="${targetW ? 'row-highlight' : ''}">
          <td class="mono">${i + 1}</td>
          <td><strong>${escapeHtml(r.instId)}</strong>${targetW ? ` <span class="pill pill-cyan mono">TOP 4 · ${(targetW * 100).toFixed(0)}%</span>` : ''}</td>
          <td class="mono">${fmtPrice(getLivePrice(r.instId) || r.price)}</td>
          <td class="mono ${r.ret30dPct >= 0 ? 'text-green' : 'text-red'}">${r.ret30dPct >= 0 ? '+' : ''}${r.ret30dPct}%</td>
          <td class="mono ${r.ret7dPct >= 0 ? 'text-green' : 'text-red'}">${r.ret7dPct >= 0 ? '+' : ''}${r.ret7dPct}%</td>
          <td class="mono">${r.efficiency.toFixed(2)}</td>
          <td class="mono">${r.annVolPct}%</td>
          <td class="mono"><strong>${r.qualityScore.toFixed(2)}</strong></td>
          <td><span class="pill ${r.qualified ? 'pill-green' : 'pill-muted'}">${r.qualified ? 'QUALIFIED' : 'FILTERED'}</span></td>
        </tr>
      `;
    })
    .join('');
}

// Paper Portfolio Persistence (Firestore paperPortfolios)
function computePortfolioValuation(pf) {
  let holdings = {};
  let targets = {};
  try { holdings = JSON.parse(pf.holdingsJson || '{}'); } catch {}
  try { targets = JSON.parse(pf.targetWeightsJson || '{}'); } catch {}

  let holdingsVal = 0;
  let allPriced = true;
  const positions = [];
  for (const [instId, qty] of Object.entries(holdings)) {
    const px = getLivePrice(instId);
    const val = px > 0 ? qty * px : 0;
    if (px <= 0) allPriced = false;
    holdingsVal += val;
    positions.push({ instId, qty, px, val, targetW: targets[instId] || 0 });
  }
  const equity = allPriced && (holdingsVal > 0 || pf.cashUsd > 0)
    ? holdingsVal + Number(pf.cashUsd || 0)
    : Number(pf.lastEquityUsd || pf.initialCapitalUsd);
  const pnlUsd = equity - Number(pf.initialCapitalUsd || 0);
  const pnlPct = pf.initialCapitalUsd > 0 ? (pnlUsd / pf.initialCapitalUsd) * 100 : 0;
  return { equity, pnlUsd, pnlPct, positions, targets };
}

function renderPortfolios() {
  const container = $('portfolioList');
  if (!container) return;
  if (!state.user) {
    container.innerHTML = `
      <div class="empty-state">
        <p>Sign in with Google to create and track persistent STR-001 paper portfolios across sessions.</p>
      </div>
    `;
    return;
  }
  if (state.portfolios.length === 0) {
    container.innerHTML = `
      <div class="empty-state">
        <p>No saved paper portfolios yet. Click <strong>Create Live Top-4 Paper Portfolio</strong> above to allocate into today's OKX signals.</p>
      </div>
    `;
    return;
  }

  container.innerHTML = state.portfolios
    .map((pf) => {
      const val = computePortfolioValuation(pf);
      const posRows = val.positions
        .map((pos) => {
          const curW = val.equity > 0 ? (pos.val / val.equity) * 100 : 0;
          return `<div class="pos-pill mono"><span>${escapeHtml(pos.instId.replace('-USDT', ''))}</span><span>${curW.toFixed(1)}%</span><span>${fmtUsd(pos.val)}</span></div>`;
        })
        .join('');
      return `
        <div class="pf-card">
          <div class="pf-head">
            <div>
              <strong>${escapeHtml(pf.name)}</strong>
              <span class="pill pill-muted mono">${pf.feeBps} bp fee · ${pf.rebalanceCount} rebal</span>
            </div>
            <div class="pf-actions">
              <button class="btn btn-secondary btn-sm" data-rebal="${escapeHtml(pf.id)}" type="button">Rebalance to Live Top-4</button>
              <button class="btn btn-danger btn-sm" data-del-pf="${escapeHtml(pf.id)}" type="button">Delete</button>
            </div>
          </div>
          <div class="pf-metrics">
            <div><span class="label">Live Equity</span><div class="mono val">${fmtUsd(val.equity)}</div></div>
            <div><span class="label">Initial Capital</span><div class="mono val">${fmtUsd(pf.initialCapitalUsd)}</div></div>
            <div><span class="label">Unrealized PnL</span><div class="mono val ${val.pnlUsd >= 0 ? 'text-green' : 'text-red'}">${val.pnlUsd >= 0 ? '+' : ''}${fmtUsd(val.pnlUsd)} (${val.pnlPct >= 0 ? '+' : ''}${val.pnlPct.toFixed(2)}%)</div></div>
            <div><span class="label">Total Fees</span><div class="mono val">${fmtUsd(pf.totalFeesUsd)}</div></div>
          </div>
          <div class="pos-grid">${posRows || '<span class="text-muted">100% Cash</span>'}</div>
        </div>
      `;
    })
    .join('');

  container.querySelectorAll('[data-rebal]').forEach((btn) => {
    btn.addEventListener('click', () => rebalancePortfolio(btn.dataset.rebal));
  });
  container.querySelectorAll('[data-del-pf]').forEach((btn) => {
    btn.addEventListener('click', () => removePortfolio(btn.dataset.delPf));
  });
}

async function createPaperPortfolio(ev) {
  ev.preventDefault();
  const user = await ensureSignedIn();
  if (!user) return;
  if (!state.str001) {
    showBanner('Wait for the live STR-001 scan to finish first.', 'warn');
    return;
  }

  const name = ($('pfNameInput').value || 'OKX Top-4 Paper').trim().slice(0, 80);
  const capital = Math.max(100, Math.min(10000000, Number($('pfCapitalInput').value) || 1000));
  const feeBps = Math.max(-5, Math.min(50, Number($('pfFeeInput').value) || 10));

  const targetWeights = state.str001.targetWeights || {};
  const holdings = {};
  let invested = 0;
  let fees = 0;
  for (const [instId, w] of Object.entries(targetWeights)) {
    const px = getLivePrice(instId);
    if (px > 0 && w > 0) {
      const alloc = capital * w;
      const fee = alloc * (Math.max(0, feeBps) / 10000);
      holdings[instId] = Number(((alloc - fee) / px).toFixed(8));
      invested += alloc;
      fees += fee;
    }
  }
  const cashUsd = Number(Math.max(0, capital - invested).toFixed(4));
  const nowIso = new Date().toISOString();

  const payload = {
    ownerId: user.uid,
    name,
    strategy: 'STR-001-TOP4',
    initialCapitalUsd: capital,
    feeBps,
    cashUsd,
    totalFeesUsd: Number(fees.toFixed(4)),
    lastEquityUsd: Number((capital - fees).toFixed(4)),
    holdingsJson: JSON.stringify(holdings),
    targetWeightsJson: JSON.stringify(targetWeights),
    rebalanceCount: 1,
    lastRebalancedAt: nowIso,
    createdAt: nowIso,
    updatedAt: nowIso,
  };

  try {
    await addDoc(collection(db, 'paperPortfolios'), payload);
    showBanner(`Created paper portfolio "${name}" allocated to live OKX Top-4 signals.`, 'success');
  } catch (err) {
    showBanner('Failed to save paper portfolio.', 'error');
    handleFirestoreError(err, OperationType.CREATE, 'paperPortfolios');
  }
}

async function rebalancePortfolio(pfId) {
  const user = await ensureSignedIn();
  if (!user || !state.str001) return;
  const pf = state.portfolios.find((p) => p.id === pfId);
  if (!pf) return;

  const val = computePortfolioValuation(pf);
  const targetWeights = state.str001.targetWeights || {};
  let oldHoldings = {};
  try { oldHoldings = JSON.parse(pf.holdingsJson || '{}'); } catch {}

  const allSyms = new Set([...Object.keys(oldHoldings), ...Object.keys(targetWeights)]);
  let turnoverUsd = 0;
  for (const sym of allSyms) {
    const px = getLivePrice(sym);
    const curUsd = (oldHoldings[sym] || 0) * px;
    const tgtUsd = val.equity * (targetWeights[sym] || 0);
    turnoverUsd += Math.abs(tgtUsd - curUsd);
  }
  const tradeFee = turnoverUsd * (Math.max(0, pf.feeBps) / 10000);
  const netEquity = Math.max(0, val.equity - tradeFee);

  const newHoldings = {};
  let allocated = 0;
  for (const [instId, w] of Object.entries(targetWeights)) {
    const px = getLivePrice(instId);
    if (px > 0 && w > 0) {
      const alloc = netEquity * w;
      newHoldings[instId] = Number((alloc / px).toFixed(8));
      allocated += alloc;
    }
  }
  const nowIso = new Date().toISOString();
  try {
    await updateDoc(doc(db, 'paperPortfolios', pfId), {
      cashUsd: Number(Math.max(0, netEquity - allocated).toFixed(4)),
      totalFeesUsd: Number((Number(pf.totalFeesUsd || 0) + tradeFee).toFixed(4)),
      lastEquityUsd: Number(netEquity.toFixed(4)),
      holdingsJson: JSON.stringify(newHoldings),
      targetWeightsJson: JSON.stringify(targetWeights),
      rebalanceCount: Number(pf.rebalanceCount || 0) + 1,
      lastRebalancedAt: nowIso,
      updatedAt: nowIso,
    });
    showBanner(`Rebalanced "${pf.name}" (turnover ${fmtUsd(turnoverUsd)}, fee ${fmtUsd(tradeFee)}).`, 'success');
  } catch (err) {
    showBanner('Failed to rebalance paper portfolio.', 'error');
    handleFirestoreError(err, OperationType.UPDATE, `paperPortfolios/${pfId}`);
  }
}

async function removePortfolio(pfId) {
  const user = await ensureSignedIn();
  if (!user) return;
  try {
    await deleteDoc(doc(db, 'paperPortfolios', pfId));
    showBanner('Paper portfolio deleted.', 'info');
  } catch (err) {
    showBanner('Failed to delete portfolio.', 'error');
    handleFirestoreError(err, OperationType.DELETE, `paperPortfolios/${pfId}`);
  }
}

// OKX Live Spread & Fee Screener
async function loadScreener(force = false) {
  try {
    const resp = await fetch(`/api/okx/screener${force ? '?force=1' : ''}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.screener = await resp.json();
    renderScreener();
  } catch (err) {
    showBanner(`Live OKX screener failed: ${err.message}`, 'error');
  }
}

function renderScreener() {
  const d = state.screener;
  if (!d) return;
  const q = state.screenerSearch.trim().toUpperCase();
  const feeBp = state.screenerTierBp;
  const filtered = d.pairs.filter((p) => !q || p.instId.includes(q));
  $('screenerMeta').textContent = `${filtered.length} liquid OKX USDT spot pairs (>$500k 24h vol) · Maker Fee: ${feeBp >= 0 ? '+' : ''}${feeBp} bp`;

  $('screenerTableBody').innerHTML = filtered
    .map((p) => {
      const makerEv = p.halfSpreadBp - feeBp;
      const evCls = makerEv > 0 ? 'text-green' : 'text-red';
      const status =
        makerEv > 1.5 ? 'POSITIVE EDGE' : makerEv > 0 ? 'MARGINAL' : 'FEE-NEGATIVE';
      const pillCls =
        makerEv > 1.5 ? 'pill-green' : makerEv > 0 ? 'pill-amber' : 'pill-red';
      return `
        <tr>
          <td><strong>${escapeHtml(p.instId)}</strong></td>
          <td class="mono">${fmtPrice(p.mid)}</td>
          <td class="mono ${p.chg24hPct >= 0 ? 'text-green' : 'text-red'}">${p.chg24hPct >= 0 ? '+' : ''}${p.chg24hPct}%</td>
          <td class="mono">${fmtUsd(p.vol24hUsd)}</td>
          <td class="mono">${p.spreadBp.toFixed(2)} bp</td>
          <td class="mono">${p.halfSpreadBp.toFixed(2)} bp</td>
          <td class="mono ${evCls}"><strong>${makerEv >= 0 ? '+' : ''}${makerEv.toFixed(2)} bp</strong></td>
          <td><span class="pill ${pillCls}">${status}</span></td>
        </tr>
      `;
    })
    .join('');
}

// MATH-002 Kelly / Variance Drag + STR-008 Risk Calculator
function renderRiskLab() {
  const edgePct = Number($('kellyEdge').value) || 0;
  const volPct = Math.max(5, Number($('kellyVol').value) || 80);
  const capital = Math.max(100, Number($('kellyCap').value) || 10000);
  const mu = edgePct / 100;
  const sigma = volPct / 100;
  const fStar = mu / (sigma * sigma);
  const halfKelly = fStar / 2;
  const gFull = mu * fStar - 0.5 * (sigma * sigma) * (fStar * fStar);
  const gHalf = mu * halfKelly - 0.5 * (sigma * sigma) * (halfKelly * halfKelly);
  const g2x = mu * (2 * fStar) - 0.5 * (sigma * sigma) * (4 * fStar * fStar);

  $('kellyEdgeVal').textContent = `${edgePct.toFixed(1)}%`;
  $('kellyVolVal').textContent = `${volPct.toFixed(0)}%`;
  $('kellyFullOut').textContent = `${(fStar * 100).toFixed(1)}% (${fmtUsd(capital * Math.max(0, fStar))})`;
  $('kellyHalfOut').textContent = `${(halfKelly * 100).toFixed(1)}% (${fmtUsd(capital * Math.max(0, halfKelly))})`;
  $('kellyGrowthOut').textContent = `Full: ${(gFull * 100).toFixed(2)}%/yr · Half: ${(gHalf * 100).toFixed(2)}%/yr · 2× Kelly: ${(g2x * 100).toFixed(2)}%/yr`;

  // Draw Kelly growth parabola g(f) = mu*f - 0.5*sigma^2*f^2
  const w = 440;
  const h = 150;
  const pad = 22;
  const fMax = Math.max(0.5, Math.abs(fStar) * 2.4);
  const samples = [];
  for (let i = 0; i <= 40; i++) {
    const f = (i / 40) * fMax;
    const g = mu * f - 0.5 * sigma * sigma * f * f;
    samples.push({ f, g });
  }
  const minG = Math.min(-0.05, ...samples.map((s) => s.g));
  const maxG = Math.max(0.05, ...samples.map((s) => s.g));
  const pts = samples.map((s) => {
    const x = pad + (s.f / fMax) * (w - pad * 2);
    const y = pad + ((maxG - s.g) / (maxG - minG)) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const zeroY = pad + (maxG / (maxG - minG)) * (h - pad * 2);
  const fStarX = pad + (Math.min(fMax, Math.max(0, fStar)) / fMax) * (w - pad * 2);
  const halfX = pad + (Math.min(fMax, Math.max(0, halfKelly)) / fMax) * (w - pad * 2);

  $('kellySvgBox').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" class="spark-svg">
      <line x1="${pad}" y1="${zeroY.toFixed(1)}" x2="${w - pad}" y2="${zeroY.toFixed(1)}" stroke="#334155" stroke-dasharray="4 4" />
      <line x1="${halfX.toFixed(1)}" y1="${pad}" x2="${halfX.toFixed(1)}" y2="${h - pad}" stroke="#10b981" stroke-dasharray="3 3" />
      <line x1="${fStarX.toFixed(1)}" y1="${pad}" x2="${fStarX.toFixed(1)}" y2="${h - pad}" stroke="#38bdf8" stroke-dasharray="3 3" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts.join(' ')}" />
      <text x="${halfX.toFixed(1)}" y="14" fill="#10b981" font-size="10" text-anchor="middle">½ Kelly</text>
      <text x="${fStarX.toFixed(1)}" y="14" fill="#38bdf8" font-size="10" text-anchor="middle">f*</text>
    </svg>
  `;
}

// Signal Snapshots & Alert Rules (Firestore signalSnapshots & alertRules)
async function captureCurrentSnapshot(category) {
  const user = await ensureSignedIn();
  if (!user) return;

  let symbol = state.selectedSymbol;
  let summary = '';
  let metrics = {};

  if (category === 'MICROSTRUCTURE') {
    const sym = state.stream?.symbols?.[state.selectedSymbol];
    if (!sym || !sym.mid) {
      showBanner('Wait for live quote ticks before capturing a snapshot.', 'warn');
      return;
    }
    summary = `${sym.symbol} mid ${fmtPrice(sym.mid)} | spread ${sym.spreadBp.toFixed(2)}bp | queue ${(sym.queueRatio * 100).toFixed(0)}% | OBI ${(sym.obi * 100).toFixed(1)}%`;
    metrics = {
      mid: sym.mid,
      spreadBp: sym.spreadBp,
      obi: sym.obi,
      queueRatio: sym.queueRatio,
      thinQueue: sym.thinQueue,
      leadLagBp: sym.leadLagBp,
      tradesPerMin: sym.tradesPerMin,
    };
  } else if (category === 'STR-001') {
    if (!state.str001) return;
    symbol = 'STR-001-TOP4';
    const topStr = Object.entries(state.str001.targetWeights || {})
      .map(([k, v]) => `${k.replace('-USDT', '')} ${(v * 100).toFixed(0)}%`)
      .join(', ');
    summary = `STR-001 ${state.str001.regime}: ${topStr || '100% Cash'} (${state.str001.qualifiedCount} qualified)`;
    metrics = {
      regime: state.str001.regime,
      qualifiedCount: state.str001.qualifiedCount,
      targetWeights: state.str001.targetWeights,
    };
  } else {
    symbol = 'MATH-002';
    const edgePct = Number($('kellyEdge').value) || 0;
    const volPct = Number($('kellyVol').value) || 80;
    const fStar = (edgePct / 100) / ((volPct / 100) ** 2);
    summary = `Kelly scenario: μ=${edgePct}%, σ=${volPct}% → f*=${(fStar * 100).toFixed(1)}%, ½f*=${(fStar * 50).toFixed(1)}%`;
    metrics = { edgePct, volPct, fullKellyPct: Number((fStar * 100).toFixed(2)) };
  }

  try {
    await addDoc(collection(db, 'signalSnapshots'), {
      ownerId: user.uid,
      category,
      symbol,
      summary: summary.slice(0, 240),
      metricsJson: JSON.stringify(metrics),
      createdAt: new Date().toISOString(),
    });
    showBanner(`Saved ${category} snapshot to your archive.`, 'success');
  } catch (err) {
    showBanner('Failed to save signal snapshot.', 'error');
    handleFirestoreError(err, OperationType.CREATE, 'signalSnapshots');
  }
}

function renderSnapshots() {
  const list = $('snapshotsList');
  if (!list) return;
  if (!state.user) {
    list.innerHTML = '<div class="empty-inline">Sign in with Google to save and view your historical signal captures.</div>';
    return;
  }
  if (state.snapshots.length === 0) {
    list.innerHTML = '<div class="empty-inline">No saved snapshots yet. Capture any live microstructure, STR-001, or Kelly scenario.</div>';
    return;
  }
  list.innerHTML = state.snapshots
    .slice(0, 25)
    .map((s) => `
      <div class="snap-row">
        <div>
          <span class="pill pill-cyan mono">${escapeHtml(s.category)}</span>
          <strong>${escapeHtml(s.symbol)}</strong>
          <span class="text-muted mono">${new Date(s.createdAt).toLocaleString()}</span>
          <div class="snap-summary">${escapeHtml(s.summary)}</div>
        </div>
        <button class="btn btn-ghost btn-sm" data-del-snap="${escapeHtml(s.id)}" type="button">Remove</button>
      </div>
    `)
    .join('');

  list.querySelectorAll('[data-del-snap]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        await deleteDoc(doc(db, 'signalSnapshots', btn.dataset.delSnap));
      } catch (err) {
        handleFirestoreError(err, OperationType.DELETE, `signalSnapshots/${btn.dataset.delSnap}`);
      }
    });
  });
}

async function createAlertRule(ev) {
  ev.preventDefault();
  const user = await ensureSignedIn();
  if (!user) return;
  const symbol = $('alertSymSelect').value;
  const metric = $('alertMetricSelect').value;
  const comparator = $('alertCompSelect').value;
  const threshold = Number($('alertThreshInput').value);
  const note = ($('alertNoteInput').value || '').trim().slice(0, 140);
  if (!Number.isFinite(threshold)) {
    showBanner('Enter a valid numeric threshold.', 'warn');
    return;
  }

  try {
    await addDoc(collection(db, 'alertRules'), {
      ownerId: user.uid,
      symbol,
      metric,
      comparator,
      threshold,
      enabled: true,
      note,
      createdAt: new Date().toISOString(),
    });
    $('alertNoteInput').value = '';
    showBanner(`Alert rule added for ${symbol}.`, 'success');
  } catch (err) {
    showBanner('Failed to create alert rule.', 'error');
    handleFirestoreError(err, OperationType.CREATE, 'alertRules');
  }
}

function renderAlertRules() {
  const list = $('alertRulesList');
  if (!list) return;
  if (!state.user) {
    list.innerHTML = '<div class="empty-inline">Sign in with Google to save custom live microstructure alerts.</div>';
    return;
  }
  if (state.alertRules.length === 0) {
    list.innerHTML = '<div class="empty-inline">No custom alert rules configured yet.</div>';
    return;
  }
  list.innerHTML = state.alertRules
    .map((r) => {
      const triggered = state.triggeredAlerts.has(r.id);
      return `
        <div class="alert-row ${triggered ? 'alert-triggered' : ''}">
          <div>
            <strong>${escapeHtml(r.symbol)}</strong>
            <span class="mono">${escapeHtml(r.metric)} ${r.comparator === 'lt' ? '<' : '>'} ${r.threshold}</span>
            ${triggered ? '<span class="pill pill-amber">TRIGGERED LIVE</span>' : ''}
            ${r.note ? `<div class="text-muted">${escapeHtml(r.note)}</div>` : ''}
          </div>
          <div class="pf-actions">
            <button class="btn btn-ghost btn-sm" data-toggle-alert="${escapeHtml(r.id)}" type="button">${r.enabled ? 'Pause' : 'Enable'}</button>
            <button class="btn btn-danger btn-sm" data-del-alert="${escapeHtml(r.id)}" type="button">Delete</button>
          </div>
        </div>
      `;
    })
    .join('');

  list.querySelectorAll('[data-toggle-alert]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const rule = state.alertRules.find((x) => x.id === btn.dataset.toggleAlert);
      if (!rule) return;
      try {
        await updateDoc(doc(db, 'alertRules', rule.id), { enabled: !rule.enabled });
      } catch (err) {
        handleFirestoreError(err, OperationType.UPDATE, `alertRules/${rule.id}`);
      }
    });
  });

  list.querySelectorAll('[data-del-alert]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        await deleteDoc(doc(db, 'alertRules', btn.dataset.delAlert));
      } catch (err) {
        handleFirestoreError(err, OperationType.DELETE, `alertRules/${btn.dataset.delAlert}`);
      }
    });
  });
}

// SSE Live Stream Connection
function connectStream() {
  const es = new EventSource('/api/stream');
  es.onmessage = (ev) => {
    try {
      state.stream = JSON.parse(ev.data);
      evaluateAlerts();
      renderMicrostructure();
      if (state.activeTab === 'risk') {
        renderAlertRules();
      }
    } catch {
      // ignore malformed frame
    }
  };
  es.onerror = () => {
    const okxPill = $('okxFeedPill');
    if (okxPill) {
      okxPill.textContent = 'Stream reconnecting...';
      okxPill.className = 'feed-pill feed-warn';
    }
  };
}

// Tab Navigation & Event Wiring
function setTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.nav-tab').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  document.querySelectorAll('.tab-panel').forEach((p) => {
    p.hidden = p.id !== `panel-${tab}`;
  });
  if (tab === 'str001' && !state.str001) loadStr001();
  if (tab === 'screener' && !state.screener) loadScreener();
}

function init() {
  // Normalize 127.0.0.1 to localhost on load so Google Sign-In works reliably locally
  if (window.location.hostname === '127.0.0.1') {
    const u = new URL(window.location.href);
    u.hostname = 'localhost';
    window.location.replace(u.toString());
    return;
  }

  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.addEventListener('click', () => setTab(btn.dataset.tab));
  });

  $('btnRefreshStr001')?.addEventListener('click', () => loadStr001(true));
  $('btnRefreshScreener')?.addEventListener('click', () => loadScreener(true));
  $('btnCaptureMicro')?.addEventListener('click', () => captureCurrentSnapshot('MICROSTRUCTURE'));
  $('btnCaptureStr001')?.addEventListener('click', () => captureCurrentSnapshot('STR-001'));
  $('btnCaptureKelly')?.addEventListener('click', () => captureCurrentSnapshot('RISK-MATH'));

  $('portfolioForm')?.addEventListener('submit', createPaperPortfolio);
  $('alertForm')?.addEventListener('submit', createAlertRule);

  // Fee tier select
  const tierSel = $('screenerTierSelect');
  if (tierSel) {
    tierSel.innerHTML = FEE_TIERS.map(
      (t) => `<option value="${t.feeBp}" ${t.feeBp === 8.0 ? 'selected' : ''}>${t.label} (${t.feeBp >= 0 ? '+' : ''}${t.feeBp} bp)</option>`
    ).join('');
    tierSel.addEventListener('change', () => {
      state.screenerTierBp = Number(tierSel.value);
      renderScreener();
    });
  }
  $('screenerSearch')?.addEventListener('input', (e) => {
    state.screenerSearch = e.target.value;
    renderScreener();
  });

  // Kelly controls
  ['kellyEdge', 'kellyVol', 'kellyCap'].forEach((id) => {
    $(id)?.addEventListener('input', renderRiskLab);
  });
  renderRiskLab();

  // Auth listener (gates all Firestore queries cleanly)
  onAuthStateChanged(auth, (user) => {
    state.user = user;
    renderAuthBar();
    attachUserListeners(user);
  });

  // Start live streams & initial data loads immediately (no login wall)
  connectStream();
  loadStr001();
  loadScreener();
}

init();
