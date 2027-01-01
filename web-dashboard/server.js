'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { URL } = require('node:url');
const WebSocket = require('ws');

const PORT = Number(process.env.PORT || 8080);
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';
const PUBLIC_DIR = path.join(__dirname, 'public');

const TRACKED_SYMBOLS = [
  'BTC-USDT',
  'ETH-USDT',
  'SOL-USDT',
  'DOGE-USDT',
  'ZEC-USDT',
  'BANANA-USDT',
  'VVV-USDT',
  'STRK-USDT',
  'CC-USDT',
];

const BINANCE_MAP = {
  btcusdt: 'BTC-USDT',
  ethusdt: 'ETH-USDT',
  solusdt: 'SOL-USDT',
  dogeusdt: 'DOGE-USDT',
};

const STR001_UNIVERSE = [
  'BTC-USDT', 'ETH-USDT', 'SOL-USDT', 'XRP-USDT', 'DOGE-USDT',
  'ADA-USDT', 'TRX-USDT', 'LINK-USDT', 'NEAR-USDT', 'SUI-USDT',
  'ARB-USDT', 'UNI-USDT', 'LTC-USDT', 'FIL-USDT', 'BNB-USDT',
  'OKB-USDT', 'ZEC-USDT', 'PEPE-USDT', 'WLD-USDT', 'TAO-USDT',
  'HYPE-USDT', 'ENA-USDT', 'ONDO-USDT', 'BANANA-USDT', 'VVV-USDT',
  'STRK-USDT', 'CC-USDT', 'PUMP-USDT', 'PI-USDT', 'TURBO-USDT',
  'TRUMP-USDT', 'BICO-USDT',
];

// Live in-memory market state fed exclusively by OKX v5 & Binance Vision WebSockets
const marketState = {};
for (const sym of TRACKED_SYMBOLS) {
  marketState[sym] = {
    symbol: sym,
    bid: 0,
    ask: 0,
    mid: 0,
    spreadBp: 0,
    bids: [],
    asks: [],
    obi: 0,
    bboBidSize: 0,
    bboAskSize: 0,
    bboEma: 0,
    queueRatio: 1,
    thinQueue: false,
    thinQueueCount: 0,
    thinQueueShiftHits: 0,
    thinQueueShiftTotal: 0,
    pendingThinChecks: [],
    lastTradePx: 0,
    trades60s: [],
    tradesPerMin: 0,
    buyRatio: 0.5,
    recentTrades: [],
    binanceBid: 0,
    binanceAsk: 0,
    binanceMid: 0,
    leadLagBp: null,
    leadLagHistory: [],
    updatedAt: 0,
  };
}

const feedHealth = {
  okxWs: 'connecting',
  binanceWs: 'connecting',
  okxMessages: 0,
  binanceMessages: 0,
  startedAt: Date.now(),
};

const sseClients = new Set();

function updatePendingThinChecks(st, now) {
  if (!st.pendingThinChecks.length || !st.mid) return;
  const remaining = [];
  for (const chk of st.pendingThinChecks) {
    if (now - chk.ts >= 250) {
      st.thinQueueShiftTotal += 1;
      const movedOutward =
        chk.side === 'bid' ? st.mid < chk.mid : st.mid > chk.mid;
      if (movedOutward) st.thinQueueShiftHits += 1;
    } else {
      remaining.push(chk);
    }
  }
  st.pendingThinChecks = remaining.slice(-50);
}

function handleOkxBook(instId, book) {
  const st = marketState[instId];
  if (!st || !book || !Array.isArray(book.bids) || !Array.isArray(book.asks)) return;
  if (!book.bids.length || !book.asks.length) return;

  const bids = book.bids.slice(0, 5).map((r) => [Number(r[0]), Number(r[1])]);
  const asks = book.asks.slice(0, 5).map((r) => [Number(r[0]), Number(r[1])]);
  const bid = bids[0][0];
  const ask = asks[0][0];
  if (!(bid > 0 && ask > 0 && ask >= bid)) return;

  const mid = (bid + ask) / 2;
  const spreadBp = ((ask - bid) / mid) * 10000;
  const bidVol = bids.reduce((a, r) => a + r[1], 0);
  const askVol = asks.reduce((a, r) => a + r[1], 0);
  const obi = bidVol + askVol > 0 ? (bidVol - askVol) / (bidVol + askVol) : 0;

  const bboBidSize = bids[0][1];
  const bboAskSize = asks[0][1];
  const minBbo = Math.min(bboBidSize, bboAskSize);
  const avgBbo = (bboBidSize + bboAskSize) / 2;

  if (st.bboEma === 0) {
    st.bboEma = avgBbo;
  } else {
    st.bboEma = 0.96 * st.bboEma + 0.04 * avgBbo;
  }

  const queueRatio = st.bboEma > 0 ? minBbo / st.bboEma : 1;
  const isThin = queueRatio < 0.2;
  const now = Date.now();

  if (isThin && !st.thinQueue) {
    st.thinQueueCount += 1;
    st.pendingThinChecks.push({
      ts: now,
      mid,
      side: bboBidSize <= bboAskSize ? 'bid' : 'ask',
    });
  }

  st.bid = bid;
  st.ask = ask;
  st.mid = mid;
  st.spreadBp = spreadBp;
  st.bids = bids;
  st.asks = asks;
  st.obi = obi;
  st.bboBidSize = bboBidSize;
  st.bboAskSize = bboAskSize;
  st.queueRatio = queueRatio;
  st.thinQueue = isThin;
  st.updatedAt = now;

  updatePendingThinChecks(st, now);

  if (st.binanceMid > 0) {
    const llBp = ((st.binanceMid - st.mid) / st.mid) * 10000;
    st.leadLagBp = llBp;
    st.leadLagHistory.push({ t: now, bp: Number(llBp.toFixed(3)) });
    if (st.leadLagHistory.length > 60) st.leadLagHistory.shift();
  }
}

function handleOkxTrades(instId, trades) {
  const st = marketState[instId];
  if (!st || !Array.isArray(trades)) return;
  const now = Date.now();
  for (const tr of trades) {
    const px = Number(tr.px);
    const sz = Number(tr.sz);
    const side = tr.side === 'buy' ? 'buy' : 'sell';
    const ts = Number(tr.ts) || now;
    if (!(px > 0 && sz > 0)) continue;
    st.lastTradePx = px;
    st.trades60s.push({ ts: now, side, sz });
    st.recentTrades.unshift({ ts, side, px, sz });
    if (st.recentTrades.length > 14) st.recentTrades.pop();
  }
  const cutoff = now - 60000;
  st.trades60s = st.trades60s.filter((t) => t.ts >= cutoff);
  st.tradesPerMin = st.trades60s.length;
  const buys = st.trades60s.filter((t) => t.side === 'buy').length;
  st.buyRatio = st.trades60s.length > 0 ? buys / st.trades60s.length : 0.5;
}

function connectOkxWs() {
  let ws;
  let pingTimer = null;
  let reconnectDelay = 1500;

  function open() {
    feedHealth.okxWs = 'connecting';
    try {
      ws = new WebSocket('wss://ws.okx.com:8443/ws/v5/public');
    } catch (err) {
      feedHealth.okxWs = 'error';
      setTimeout(open, reconnectDelay);
      return;
    }

    ws.on('open', () => {
      feedHealth.okxWs = 'live';
      reconnectDelay = 1500;
      const args = [];
      for (const instId of TRACKED_SYMBOLS) {
        args.push({ channel: 'books5', instId });
        args.push({ channel: 'trades', instId });
      }
      ws.send(JSON.stringify({ op: 'subscribe', args }));
      pingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send('ping');
        }
      }, 20000);
    });

    ws.on('message', (raw) => {
      const text = raw.toString();
      if (text === 'pong') return;
      feedHealth.okxMessages += 1;
      try {
        const msg = JSON.parse(text);
        if (!msg.arg || !msg.data) return;
        const { channel, instId } = msg.arg;
        if (channel === 'books5' && msg.data[0]) {
          handleOkxBook(instId, msg.data[0]);
        } else if (channel === 'trades') {
          handleOkxTrades(instId, msg.data);
        }
      } catch {
        // ignore malformed frames
      }
    });

    ws.on('close', () => {
      if (pingTimer) clearInterval(pingTimer);
      feedHealth.okxWs = 'reconnecting';
      setTimeout(open, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 1.5, 15000);
    });

    ws.on('error', () => {
      feedHealth.okxWs = 'error';
      try { ws.close(); } catch {}
    });
  }

  open();
}

function connectBinanceWs() {
  let ws;
  let reconnectDelay = 2000;
  const streams = Object.keys(BINANCE_MAP).map((s) => `${s}@bookTicker`).join('/');
  const url = `wss://data-stream.binance.vision/stream?streams=${streams}`;

  function open() {
    feedHealth.binanceWs = 'connecting';
    try {
      ws = new WebSocket(url);
    } catch {
      feedHealth.binanceWs = 'error';
      setTimeout(open, reconnectDelay);
      return;
    }

    ws.on('open', () => {
      feedHealth.binanceWs = 'live';
      reconnectDelay = 2000;
    });

    ws.on('message', (raw) => {
      feedHealth.binanceMessages += 1;
      try {
        const msg = JSON.parse(raw.toString());
        const d = msg.data;
        if (!d || !d.s) return;
        const okxSym = BINANCE_MAP[d.s.toLowerCase()];
        if (!okxSym || !marketState[okxSym]) return;
        const b = Number(d.b);
        const a = Number(d.a);
        if (!(b > 0 && a > 0)) return;
        const st = marketState[okxSym];
        st.binanceBid = b;
        st.binanceAsk = a;
        st.binanceMid = (b + a) / 2;
        if (st.mid > 0) {
          const llBp = ((st.binanceMid - st.mid) / st.mid) * 10000;
          st.leadLagBp = llBp;
          const now = Date.now();
          const last = st.leadLagHistory[st.leadLagHistory.length - 1];
          if (!last || now - last.t >= 350) {
            st.leadLagHistory.push({ t: now, bp: Number(llBp.toFixed(3)) });
            if (st.leadLagHistory.length > 60) st.leadLagHistory.shift();
          }
        }
      } catch {
        // ignore malformed frames
      }
    });

    ws.on('close', () => {
      feedHealth.binanceWs = 'reconnecting';
      setTimeout(open, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 1.5, 15000);
    });

    ws.on('error', () => {
      feedHealth.binanceWs = 'error';
      try { ws.close(); } catch {}
    });
  }

  open();
}

function buildStreamPayload() {
  const now = Date.now();
  const cutoff = now - 60000;
  const symbols = {};
  for (const sym of TRACKED_SYMBOLS) {
    const st = marketState[sym];
    st.trades60s = st.trades60s.filter((t) => t.ts >= cutoff);
    st.tradesPerMin = st.trades60s.length;
    symbols[sym] = {
      symbol: st.symbol,
      bid: st.bid,
      ask: st.ask,
      mid: st.mid,
      spreadBp: Number(st.spreadBp.toFixed(3)),
      bids: st.bids,
      asks: st.asks,
      obi: Number(st.obi.toFixed(4)),
      bboBidSize: st.bboBidSize,
      bboAskSize: st.bboAskSize,
      bboEma: Number(st.bboEma.toFixed(6)),
      queueRatio: Number(st.queueRatio.toFixed(4)),
      thinQueue: st.thinQueue,
      thinQueueCount: st.thinQueueCount,
      thinQueueShiftRate:
        st.thinQueueShiftTotal > 0
          ? Number(((st.thinQueueShiftHits / st.thinQueueShiftTotal) * 100).toFixed(1))
          : null,
      thinQueueShiftTotal: st.thinQueueShiftTotal,
      lastTradePx: st.lastTradePx,
      tradesPerMin: st.tradesPerMin,
      buyRatio: Number(st.buyRatio.toFixed(3)),
      recentTrades: st.recentTrades.slice(0, 10),
      binanceMid: st.binanceMid,
      leadLagBp: st.leadLagBp !== null ? Number(st.leadLagBp.toFixed(3)) : null,
      leadLagHistory: st.leadLagHistory.slice(-45),
      updatedAt: st.updatedAt,
    };
  }
  return {
    ts: now,
    health: {
      okxWs: feedHealth.okxWs,
      binanceWs: feedHealth.binanceWs,
      okxMessages: feedHealth.okxMessages,
      binanceMessages: feedHealth.binanceMessages,
    },
    symbols,
  };
}

// Broadcast live telemetry frames over SSE every 400ms when clients are listening
setInterval(() => {
  if (sseClients.size === 0) return;
  const frame = `data: ${JSON.stringify(buildStreamPayload())}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(frame);
    } catch {
      sseClients.delete(res);
    }
  }
}, 400);

// Live OKX REST helper with short timeout
async function fetchJson(url, timeoutMs = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      headers: { 'User-Agent': 'okx-quant-live/1.0' },
      signal: controller.signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

// Cached live OKX screener (30s TTL)
let screenerCache = { ts: 0, data: null };
async function getOkxScreener(force = false) {
  if (!force && screenerCache.data && Date.now() - screenerCache.ts < 30000) {
    return screenerCache.data;
  }
  const raw = await fetchJson('https://www.okx.com/api/v5/market/tickers?instType=SPOT');
  const rows = [];
  for (const t of raw.data || []) {
    if (!t.instId || !t.instId.endsWith('-USDT')) continue;
    const bid = Number(t.bidPx);
    const ask = Number(t.askPx);
    const last = Number(t.last);
    const open24h = Number(t.open24h);
    const volUsd = Number(t.volCcy24h);
    if (!(bid > 0 && ask > 0 && ask >= bid && volUsd >= 500000)) continue;
    const mid = (bid + ask) / 2;
    const spreadBp = ((ask - bid) / mid) * 10000;
    const chg24hPct = open24h > 0 ? ((last - open24h) / open24h) * 100 : 0;
    rows.push({
      instId: t.instId,
      base: t.instId.replace('-USDT', ''),
      bid,
      ask,
      mid,
      last,
      spreadBp: Number(spreadBp.toFixed(3)),
      halfSpreadBp: Number((spreadBp / 2).toFixed(3)),
      vol24hUsd: Math.round(volUsd),
      chg24hPct: Number(chg24hPct.toFixed(2)),
    });
  }
  rows.sort((a, b) => b.vol24hUsd - a.vol24hUsd);
  const result = {
    generatedAt: new Date().toISOString(),
    count: rows.length,
    pairs: rows.slice(0, 60),
  };
  screenerCache = { ts: Date.now(), data: result };
  return result;
}

// Cached live STR-001 30d Trend-Quality Scanner (90s TTL)
let str001Cache = { ts: 0, data: null };
async function getStr001Scan(force = false) {
  if (!force && str001Cache.data && Date.now() - str001Cache.ts < 90000) {
    return str001Cache.data;
  }

  const tickerResp = await fetchJson('https://www.okx.com/api/v5/market/tickers?instType=SPOT');
  const tickerMap = new Map();
  for (const t of tickerResp.data || []) {
    tickerMap.set(t.instId, t);
  }

  const candidates = STR001_UNIVERSE.filter((s) => tickerMap.has(s));
  const leaderboard = [];

  // Fetch candles in polite batches of 6 to stay well inside OKX public rate limits
  for (let i = 0; i < candidates.length; i += 6) {
    const batch = candidates.slice(i, i + 6);
    const results = await Promise.all(
      batch.map(async (instId) => {
        try {
          const cResp = await fetchJson(
            `https://www.okx.com/api/v5/market/candles?instId=${encodeURIComponent(instId)}&bar=1D&limit=35`,
            7000
          );
          const candles = (cResp.data || []).slice().reverse(); // oldest -> newest
          if (candles.length < 22) return null;
          const closes = candles.map((c) => Number(c[4])).filter((v) => v > 0);
          if (closes.length < 22) return null;

          const latest = closes[closes.length - 1];
          const lbIdx = Math.max(0, closes.length - 31);
          const ret30d = (latest / closes[lbIdx] - 1);
          const ret7d = closes.length >= 8 ? (latest / closes[closes.length - 8] - 1) : 0;
          const sma20Slice = closes.slice(-20);
          const sma20 = sma20Slice.reduce((a, b) => a + b, 0) / sma20Slice.length;
          const smaDistPct = ((latest - sma20) / sma20) * 100;

          // Kaufman-style efficiency ratio over window
          let pathLen = 0;
          const dailyRets = [];
          for (let j = lbIdx + 1; j < closes.length; j++) {
            pathLen += Math.abs(closes[j] - closes[j - 1]);
            dailyRets.push(closes[j] / closes[j - 1] - 1);
          }
          const netMove = Math.abs(latest - closes[lbIdx]);
          const efficiency = pathLen > 0 ? netMove / pathLen : 0;

          const meanRet = dailyRets.reduce((a, b) => a + b, 0) / (dailyRets.length || 1);
          const variance =
            dailyRets.reduce((a, r) => a + (r - meanRet) ** 2, 0) /
            Math.max(1, dailyRets.length - 1);
          const dailyVol = Math.sqrt(variance);
          const annVolPct = dailyVol * Math.sqrt(365) * 100;

          const qualityScore = dailyVol > 1e-6 ? (ret30d * efficiency) / dailyVol : 0;
          const aboveSma = latest > sma20;
          const qualified = aboveSma && ret30d > 0 && qualityScore > 0;

          const tk = tickerMap.get(instId);
          const bid = Number(tk.bidPx);
          const ask = Number(tk.askPx);
          const mid = bid > 0 && ask > 0 ? (bid + ask) / 2 : latest;
          const spreadBp = bid > 0 && ask > 0 ? ((ask - bid) / mid) * 10000 : 0;

          return {
            instId,
            base: instId.replace('-USDT', ''),
            price: Number(tk.last) || latest,
            vol24hUsd: Math.round(Number(tk.volCcy24h) || 0),
            spreadBp: Number(spreadBp.toFixed(2)),
            ret30dPct: Number((ret30d * 100).toFixed(2)),
            ret7dPct: Number((ret7d * 100).toFixed(2)),
            smaDistPct: Number(smaDistPct.toFixed(2)),
            efficiency: Number(efficiency.toFixed(3)),
            annVolPct: Number(annVolPct.toFixed(1)),
            dailyVol: Number(dailyVol.toFixed(5)),
            qualityScore: Number(qualityScore.toFixed(3)),
            aboveSma,
            qualified,
          };
        } catch {
          return null;
        }
      })
    );
    for (const item of results) {
      if (item) leaderboard.push(item);
    }
  }

  leaderboard.sort((a, b) => b.qualityScore - a.qualityScore);
  const qualified = leaderboard.filter((r) => r.qualified);
  const top4 = qualified.slice(0, 4);

  const invVolSum = top4.reduce((acc, r) => acc + (r.dailyVol > 0 ? 1 / r.dailyVol : 0), 0);
  const targetWeights = {};
  for (const r of top4) {
    targetWeights[r.instId] =
      invVolSum > 0 ? Number(((1 / r.dailyVol) / invVolSum).toFixed(6)) : 0.25;
  }

  const result = {
    generatedAt: new Date().toISOString(),
    universeScanned: leaderboard.length,
    qualifiedCount: qualified.length,
    regime: qualified.length === 0 ? 'CASH_DEFENSIVE' : 'RISK_ON_TOP4',
    targetWeights,
    leaderboard,
  };
  str001Cache = { ts: Date.now(), data: result };
  return result;
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(body);
}

const server = http.createServer(async (req, res) => {
  const parsedUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  const pathname = parsedUrl.pathname;

  if (req.method === 'GET' && pathname === '/api/health') {
    return sendJson(res, 200, {
      status: 'ok',
      okxWs: feedHealth.okxWs,
      binanceWs: feedHealth.binanceWs,
      okxMessages: feedHealth.okxMessages,
      binanceMessages: feedHealth.binanceMessages,
      symbolsTracked: TRACKED_SYMBOLS.length,
      uptimeSec: Math.floor((Date.now() - feedHealth.startedAt) / 1000),
    });
  }

  if (req.method === 'GET' && pathname === '/api/stream') {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    res.write(`data: ${JSON.stringify(buildStreamPayload())}\n\n`);
    sseClients.add(res);
    const keepalive = setInterval(() => {
      try {
        res.write(': keepalive\n\n');
      } catch {
        clearInterval(keepalive);
        sseClients.delete(res);
      }
    }, 15000);
    req.on('close', () => {
      clearInterval(keepalive);
      sseClients.delete(res);
    });
    return;
  }

  if (req.method === 'GET' && pathname === '/api/str001/scan') {
    try {
      const force = parsedUrl.searchParams.get('force') === '1';
      const data = await getStr001Scan(force);
      return sendJson(res, 200, data);
    } catch (err) {
      return sendJson(res, 502, {
        error: 'Unable to fetch live OKX candles right now',
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  }

  if (req.method === 'GET' && pathname === '/api/okx/screener') {
    try {
      const force = parsedUrl.searchParams.get('force') === '1';
      const data = await getOkxScreener(force);
      return sendJson(res, 200, data);
    } catch (err) {
      return sendJson(res, 502, {
        error: 'Unable to fetch live OKX spot tickers right now',
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  }

  // Static file serving from public/
  if (req.method === 'GET' || req.method === 'HEAD') {
    let relPath = pathname === '/' ? '/index.html' : pathname;
    const safePath = path.normalize(relPath).replace(/^(\.\.[/\\])+/, '');
    const fullPath = path.join(PUBLIC_DIR, safePath);
    if (!fullPath.startsWith(PUBLIC_DIR)) {
      res.writeHead(403);
      return res.end('Forbidden');
    }
    fs.stat(fullPath, (err, stat) => {
      if (err || !stat.isFile()) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        return res.end('Not Found');
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, {
        'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=300',
      });
      if (req.method === 'HEAD') return res.end();
      fs.createReadStream(fullPath).pipe(res);
    });
    return;
  }

  res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Method Not Allowed');
});

connectOkxWs();
connectBinanceWs();

server.listen(PORT, HOST, () => {
  console.log(`OKX Quant Live dashboard listening on http://localhost:${PORT}`);
});
