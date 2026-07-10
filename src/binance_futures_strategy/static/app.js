const form = document.getElementById("controls-form");
const metricsEl = document.getElementById("metric-grid");
const symbolCardsEl = document.getElementById("symbol-cards");
const validationEl = document.getElementById("validation-output");
const optimizationEl = document.getElementById("optimization-output");
const profileComparisonEl = document.getElementById("profile-comparison-output");
const ablationEl = document.getElementById("ablation-output");
const researchSummaryEl = document.getElementById("research-summary-output");
const promotionReadinessEl = document.getElementById("promotion-readiness-output");
const dataProvenanceEl = document.getElementById("data-provenance-output");
const artifactsEl = document.getElementById("artifacts-output");
const deliveryAuditEl = document.getElementById("delivery-audit-output");
const factorMatrixEl = document.getElementById("factor-matrix-output");
const factorAttributionEl = document.getElementById("factor-attribution-output");
const tradeLogEl = document.getElementById("trade-log-output");
const ablationButton = document.getElementById("run-ablation");
const researchSummaryButton = document.getElementById("run-research-summary");
const promotionReadinessButton = document.getElementById("run-promotion-readiness");
const dataProvenanceButton = document.getElementById("run-data-provenance");
const refreshArtifactsButton = document.getElementById("refresh-artifacts");
const deliveryAuditButton = document.getElementById("run-delivery-audit");
const dataSourceEl = document.getElementById("data-source");
const latestEquityEl = document.getElementById("latest-equity");
const latestDrawdownEl = document.getElementById("latest-drawdown");
const factorOptionsEl = document.getElementById("experimental-factor-options");
const canvas = document.getElementById("equity-chart");
const ctx = canvas?.getContext("2d");
const drawdownCanvas = document.getElementById("drawdown-chart");
const drawdownCtx = drawdownCanvas?.getContext("2d");
const jobPollers = new Map();

const FACTOR_LABELS = {
  taker_flow_imbalance: "Taker Flow Imbalance",
  crowd_sentiment_long_short: "Crowd Sentiment",
  premium_index_reversion: "Premium Index Reversion",
  top_trader_account_ratio: "Top Trader Account Ratio",
  open_interest_divergence: "Open Interest Divergence",
  basis_carry_momentum: "Basis Carry Momentum",
  basis_carry_defensive: "Basis Carry Defensive",
};

function formPayload() {
  const data = new FormData(form);
  const selectedExperimentalFactors = Array.from(form.querySelectorAll('input[name="experimental_factors"]:checked')).map((input) => input.value);
  return {
    symbol: data.get("symbol"),
    symbols: String(data.get("symbols") || "")
      .split(",")
      .map((v) => v.trim())
      .filter(Boolean),
    interval: data.get("interval"),
    lookback_days: Number(data.get("lookback_days")),
    initial_capital: Number(data.get("initial_capital")),
    fee_bps: Number(data.get("fee_bps")),
    maker_fee_bps: Number(data.get("maker_fee_bps")),
    taker_fee_bps: Number(data.get("taker_fee_bps")),
    slippage_bps: Number(data.get("slippage_bps")),
    max_leverage: Number(data.get("max_leverage")),
    target_annual_volatility: Number(data.get("target_annual_volatility")),
    max_gross_exposure: Number(data.get("max_gross_exposure")),
    max_drawdown_limit: Number(data.get("max_drawdown_limit")),
    cooldown_after_drawdown_bars: Number(data.get("cooldown_after_drawdown_bars")),
    rebalance_smoothing: Number(data.get("rebalance_smoothing")),
    min_trade_threshold: Number(data.get("min_trade_threshold")),
    trend_filter_span: Number(data.get("trend_filter_span")),
    high_volatility_cutoff: Number(data.get("high_volatility_cutoff")),
    atr_stop_window: Number(data.get("atr_stop_window")),
    atr_stop_multiplier: Number(data.get("atr_stop_multiplier")),
    multifactor_supertrend_weight: Number(data.get("multifactor_supertrend_weight")),
    multifactor_rsi_weight: Number(data.get("multifactor_rsi_weight")),
    multifactor_macd_weight: Number(data.get("multifactor_macd_weight")),
    multifactor_bollinger_weight: Number(data.get("multifactor_bollinger_weight")),
    multifactor_threshold: Number(data.get("multifactor_threshold")),
    regime_signal_threshold: Number(data.get("regime_signal_threshold")),
    low_confidence_threshold: Number(data.get("low_confidence_threshold")),
    low_confidence_scale: Number(data.get("low_confidence_scale")),
    min_holding_bars: Number(data.get("min_holding_bars")),
    max_turnover_per_bar: Number(data.get("max_turnover_per_bar")),
    expected_edge_cost_multiplier: Number(data.get("expected_edge_cost_multiplier")),
    turnover_penalty: Number(data.get("turnover_penalty")),
    loss_streak_limit: Number(data.get("loss_streak_limit")),
    loss_streak_cooldown_bars: Number(data.get("loss_streak_cooldown_bars")),
    strategy_profile: data.get("strategy_profile"),
    experimental_factors: selectedExperimentalFactors,
    refresh_data: data.get("refresh_data") === "on",
  };
}

function metricCard(label, value) {
  return `<article class="metric-card"><span>${label}</span><strong>${value}</strong></article>`;
}

function formatPct(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "--";
  return `${(v * 100).toFixed(2)}%`;
}

function formatMaybeNumber(value, key = "") {
  if (value === null || value === undefined) {
    return "--";
  }
  if (typeof value !== "number") {
    return String(value);
  }
  if (!Number.isFinite(value)) {
    return "--";
  }
  if (key.includes("return") || key.includes("drawdown") || key.includes("volatility") || key.includes("rate")) {
    return formatPct(value);
  }
  if (key.includes("equity")) {
    return value.toFixed(0);
  }
  if (key.includes("size") || key.includes("count") || key.includes("bars")) {
    return value.toFixed(0);
  }
  if (key.includes("sharpe") || key.includes("factor")) {
    return value.toFixed(2);
  }
  if (Math.abs(value) >= 1000) {
    return value.toFixed(0);
  }
  return value.toFixed(4);
}

function toneClass(value, mode) {
  if (mode === "higher_better") return value >= 0 ? "positive" : "negative";
  if (mode === "lower_better") return value <= 0 ? "positive" : "negative";
  return "neutral";
}

function renderMetrics(metrics) {
  metricsEl.innerHTML = [
    metricCard("Annual Return", formatPct(metrics.annual_return)),
    metricCard("Sharpe", formatMaybeNumber(metrics.sharpe, "sharpe")),
    metricCard("Max Drawdown", formatPct(metrics.max_drawdown)),
    metricCard("Annual Vol", formatPct(metrics.annual_volatility)),
    metricCard("Win Rate", formatPct(metrics.win_rate)),
    metricCard("Profit Factor", formatMaybeNumber(metrics.profit_factor, "profit_factor")),
    metricCard("Ending Equity", formatMaybeNumber(metrics.ending_equity, "ending_equity")),
  ].join("");
}

function renderSymbols(symbols) {
  symbolCardsEl.innerHTML = symbols.map((item) => `
    <article class="symbol-card">
      <h3>${item.symbol}</h3>
      <div class="counts">
        <span>Long bars: ${item.long_count}</span>
        <span>Short bars: ${item.short_count}</span>
      </div>
      <div class="latest">
        <span>Signal: ${item.latest_signal.toFixed(3)}</span>
        <span>Position: ${item.latest_position.toFixed(3)}</span>
      </div>
    </article>
  `).join("");
}

function drawEquity(timestamps, equity) {
  if (!ctx || !canvas) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!equity.length) return;

  const padding = 22;
  const min = Math.min(...equity);
  const max = Math.max(...equity);
  const span = Math.max(max - min, 1);

  ctx.strokeStyle = "#1f7a5a";
  ctx.lineWidth = 3;
  ctx.beginPath();
  equity.forEach((value, index) => {
    const x = padding + (index / Math.max(equity.length - 1, 1)) * (canvas.width - padding * 2);
    const y = canvas.height - padding - ((value - min) / span) * (canvas.height - padding * 2);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#5f6c7b";
  ctx.font = "12px IBM Plex Sans";
  ctx.fillText(`Start: ${timestamps[0]}`, padding, canvas.height - 6);
  ctx.fillText(`End: ${timestamps[timestamps.length - 1]}`, canvas.width - 160, canvas.height - 6);
}

function drawDrawdown(timestamps, drawdown) {
  if (!drawdownCtx || !drawdownCanvas) return;
  drawdownCtx.clearRect(0, 0, drawdownCanvas.width, drawdownCanvas.height);
  if (!drawdown.length) return;

  const padding = 22;
  const min = Math.min(...drawdown);
  const span = Math.max(0 - min, 0.001);

  drawdownCtx.strokeStyle = "#b23b3b";
  drawdownCtx.fillStyle = "rgba(178, 59, 59, 0.12)";
  drawdownCtx.lineWidth = 2;
  drawdownCtx.beginPath();
  drawdown.forEach((value, index) => {
    const x = padding + (index / Math.max(drawdown.length - 1, 1)) * (drawdownCanvas.width - padding * 2);
    const y = padding + ((0 - value) / span) * (drawdownCanvas.height - padding * 2);
    if (index === 0) drawdownCtx.moveTo(x, y);
    else drawdownCtx.lineTo(x, y);
  });
  drawdownCtx.stroke();

  drawdownCtx.lineTo(drawdownCanvas.width - padding, padding);
  drawdownCtx.lineTo(padding, padding);
  drawdownCtx.closePath();
  drawdownCtx.fill();

  drawdownCtx.fillStyle = "#5f6c7b";
  drawdownCtx.font = "12px IBM Plex Sans";
  drawdownCtx.fillText(`Start: ${timestamps[0]}`, padding, drawdownCanvas.height - 6);
  drawdownCtx.fillText(`End: ${timestamps[timestamps.length - 1]}`, drawdownCanvas.width - 160, drawdownCanvas.height - 6);
}

function renderTable(title, rows) {
  if (!rows.length) {
    return `<p class="muted">${title}: no rows</p>`;
  }
  const cols = Object.keys(rows[0]);
  const head = cols.map((c) => `<th>${c}</th>`).join("");
  const body = rows
    .map((row) => `<tr>${cols.map((c) => `<td>${Array.isArray(row[c]) ? row[c].join(", ") : formatMaybeNumber(row[c], c)}</td>`).join("")}</tr>`)
    .join("");
  return `<h3>${title}</h3><div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function renderFactorMatrix(rows) {
  if (!rows.length) {
    factorMatrixEl.innerHTML = `<p class="muted">No factor rows</p>`;
    return;
  }
  const factors = [
    "trend_alignment_score",
    "volatility_regime_score",
    "funding_zscore_score",
    "premium_zscore_score",
    "open_interest_divergence_score",
    "taker_flow_exhaustion_score",
    "combined_confidence",
  ];
  const cells = rows.slice(-48).map((row) => `
    <div class="heatmap-row">
      <span>${row.symbol}</span>
      ${factors.map((factor) => {
        const value = Number(row[factor] || 0);
        const intensity = Math.min(Math.abs(value), 1);
        const color = value >= 0 ? `rgba(31, 122, 90, ${0.18 + intensity * 0.62})` : `rgba(178, 59, 59, ${0.18 + intensity * 0.62})`;
        return `<div class="heat-cell" style="background:${color}" title="${factor}: ${value.toFixed(3)}">${value.toFixed(2)}</div>`;
      }).join("")}
    </div>
  `).join("");
  factorMatrixEl.innerHTML = `
    <div class="heatmap">
      <div class="heatmap-head"><span>Symbol</span>${factors.map((factor) => `<span>${factor.replace("_score", "").replace("combined_", "")}</span>`).join("")}</div>
      ${cells}
    </div>
  `;
}

function renderFactorAttribution(rows) {
  if (!factorAttributionEl) return;
  factorAttributionEl.innerHTML = renderTable("Factor attribution", rows || []);
}

function renderTradeLog(rows) {
  if (!rows.length) {
    tradeLogEl.innerHTML = `<p class="muted">No completed trades in this sample</p>`;
    return;
  }
  tradeLogEl.innerHTML = renderTable("Recent completed trades", rows.slice(-60).reverse());
}

function compactMetric(label, value, key = "") {
  return `<div class="compact-metric"><span>${label}</span><strong>${formatMaybeNumber(value, key)}</strong></div>`;
}

function formatFailReasons(value) {
  if (!value || value === "none") return "none";
  if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
  return String(value).replaceAll(",", ", ");
}

function renderJobCard(title, description, status, jobId = "") {
  return `
    <article class="spotlight-card job-card">
      <div class="comparison-topline">
        <h3>${title}</h3>
        <span class="pill ${status === "failed" ? "pill-negative" : "pill-accent"}">${status}</span>
      </div>
      <p class="comparison-factors">${description}</p>
      ${jobId ? `<p class="job-meta">Job ${jobId}</p>` : ""}
    </article>
  `;
}

function renderCompletedJobCard(title, description, jobId = "", artifactPath = "") {
  return `
    <article class="spotlight-card job-card">
      <div class="comparison-topline">
        <h3>${title}</h3>
        <span class="pill pill-positive">completed</span>
      </div>
      <p class="comparison-factors">${description}</p>
      ${jobId ? `<p class="job-meta">Job ${jobId}</p>` : ""}
      ${artifactPath ? `<p class="job-meta">Saved ${artifactPath}</p>` : ""}
    </article>
  `;
}

function renderValidationSummary(result) {
  const walkForward = result.walk_forward || [];
  const stress = result.stress || [];
  const bestStress = (result.best_stress || [])[0];
  if (!walkForward.length && !stress.length) {
    return `<p class="muted">No validation rows</p>`;
  }

  const bestWalk = [...walkForward].sort((a, b) => (b.sharpe ?? -Infinity) - (a.sharpe ?? -Infinity))[0];
  const worstDrawdown = [...walkForward, ...stress]
    .map((row) => row.max_drawdown)
    .filter((value) => typeof value === "number" && !Number.isNaN(value))
    .reduce((max, value) => Math.max(max, value), 0);

  return `
    <div class="validation-stack">
      <div class="validation-grid">
        <article class="spotlight-card">
          <div class="comparison-topline">
            <h3>Walk-forward leader</h3>
            <span class="pill pill-neutral">${bestWalk?.window_days || "--"}d</span>
          </div>
          <div class="compact-metrics">
            ${bestWalk ? [
              compactMetric("Annual Return", bestWalk.annual_return, "annual_return"),
              compactMetric("Sharpe", bestWalk.sharpe, "sharpe"),
              compactMetric("Max Drawdown", bestWalk.max_drawdown, "max_drawdown"),
            ].join("") : `<p class="muted">No walk-forward rows</p>`}
          </div>
        </article>
        <article class="spotlight-card">
          <div class="comparison-topline">
            <h3>Best stress setup</h3>
            <span class="pill pill-accent">stress</span>
          </div>
          <div class="compact-metrics">
            ${bestStress ? [
              compactMetric("Annual Return", bestStress.annual_return, "annual_return"),
              compactMetric("Sharpe", bestStress.sharpe, "sharpe"),
              compactMetric("Max Drawdown", bestStress.max_drawdown, "max_drawdown"),
              compactMetric("Fee", bestStress.fee_bps, "fee_bps"),
              compactMetric("Slippage", bestStress.slippage_bps, "slippage_bps"),
              compactMetric("Target Vol", bestStress.target_annual_volatility, "target_annual_volatility"),
            ].join("") : `<p class="muted">No stress rows</p>`}
          </div>
        </article>
      </div>
      <div class="summary-inline-grid">
        ${compactMetric("Walk-forward windows", walkForward.length, "count")}
        ${compactMetric("Stress combinations", stress.length, "count")}
        ${compactMetric("Worst drawdown seen", worstDrawdown, "max_drawdown")}
      </div>
      <div class="validation-lists">
        <div>
          <h3>Walk-forward windows</h3>
          <div class="mini-card-grid">${walkForward.map((row) => `
            <article class="mini-data-card">
              <div class="comparison-topline">
                <strong>${row.window_days}d</strong>
                <span class="pill pill-neutral">${row.sharpe?.toFixed(2) ?? "--"} Sharpe</span>
              </div>
              <div class="compact-metrics">
                ${compactMetric("Return", row.annual_return, "annual_return")}
                ${compactMetric("Drawdown", row.max_drawdown, "max_drawdown")}
              </div>
            </article>
          `).join("")}</div>
        </div>
        <div>
          <h3>Stress sample</h3>
          <div class="mini-card-grid">${stress.slice(0, 6).map((row) => `
            <article class="mini-data-card">
              <div class="comparison-topline">
                <strong>Fee ${formatMaybeNumber(row.fee_bps, "fee_bps")} / Slip ${formatMaybeNumber(row.slippage_bps, "slippage_bps")}</strong>
                <span class="pill pill-neutral">${row.sharpe?.toFixed(2) ?? "--"} Sharpe</span>
              </div>
              <div class="compact-metrics">
                ${compactMetric("Return", row.annual_return, "annual_return")}
                ${compactMetric("Drawdown", row.max_drawdown, "max_drawdown")}
                ${compactMetric("Target Vol", row.target_annual_volatility, "target_annual_volatility")}
              </div>
            </article>
          `).join("")}</div>
        </div>
      </div>
    </div>
  `;
}

function renderOptimizationSummary(rows, meta = {}) {
  if (!rows.length) return `<p class="muted">No optimization rows</p>`;
  const leader = rows[0];
  const sharpeValues = rows.map((row) => row.test_sharpe).filter((value) => typeof value === "number" && !Number.isNaN(value));
  const returnValues = rows.map((row) => row.test_annual_return).filter((value) => typeof value === "number" && !Number.isNaN(value));
  const avgSharpe = sharpeValues.reduce((sum, value) => sum + value, 0) / Math.max(sharpeValues.length, 1);
  const avgReturn = returnValues.reduce((sum, value) => sum + value, 0) / Math.max(returnValues.length, 1);
  const protocol = meta.protocol ? `${meta.protocol.train_days}d / ${meta.protocol.test_days}d` : "rolling";
  const artifact = meta.artifact_paths?.markdown || "";
  return `
    <div class="optimization-stack">
      <div class="optimization-grid">
        <article class="spotlight-card">
          <div class="comparison-topline">
            <h3>Best OOS Window</h3>
            <span class="pill ${String(leader.pass_fail || "").startsWith("pass") ? "pill-positive" : "pill-negative"}">${leader.pass_fail || "unchecked"}</span>
          </div>
          <div class="compact-metrics">
            ${compactMetric("OOS Return", leader.test_annual_return, "annual_return")}
            ${compactMetric("OOS Sharpe", leader.test_sharpe, "sharpe")}
            ${compactMetric("OOS Drawdown", leader.test_max_drawdown, "max_drawdown")}
            ${compactMetric("OOS Turnover", leader.test_turnover, "turnover")}
            ${compactMetric("Target Vol", leader.target_annual_volatility, "target_annual_volatility")}
            ${compactMetric("Gross Exposure", leader.max_gross_exposure, "max_gross_exposure")}
            ${compactMetric("Smoothing", leader.rebalance_smoothing, "rebalance_smoothing")}
          </div>
          <p class="comparison-factors">Fail reasons: ${formatFailReasons(leader.fail_reasons)}</p>
        </article>
        <article class="spotlight-card">
          <div class="comparison-topline">
            <h3>WFO Snapshot</h3>
            <span class="pill pill-neutral">${protocol}</span>
          </div>
          <div class="compact-metrics">
            ${compactMetric("Average OOS Return", avgReturn, "annual_return")}
            ${compactMetric("Average OOS Sharpe", avgSharpe, "sharpe")}
            ${compactMetric("Best Fee", leader.fee_bps, "fee_bps")}
            ${compactMetric("Best Slippage", leader.slippage_bps, "slippage_bps")}
            ${compactMetric("Vol Cutoff", leader.high_volatility_cutoff, "high_volatility_cutoff")}
          </div>
          ${artifact ? `<p class="job-meta">${artifact}</p>` : ""}
        </article>
      </div>
      <div class="mini-card-grid">${rows.slice(0, 6).map((row, index) => `
        <article class="mini-data-card">
          <div class="comparison-topline">
            <strong>Window ${row.window_index ?? index + 1}</strong>
            <span class="pill ${String(row.pass_fail || "").startsWith("pass") ? "pill-positive" : "pill-neutral"}">${row.test_sharpe?.toFixed(2) ?? "--"} OOS Sharpe</span>
          </div>
          <p class="comparison-factors">${row.train_start || ""} to ${row.test_end || ""}</p>
          <p class="comparison-factors">Fail reasons: ${formatFailReasons(row.fail_reasons)}</p>
          <div class="compact-metrics">
            ${compactMetric("Return", row.test_annual_return, "annual_return")}
            ${compactMetric("Drawdown", row.test_max_drawdown, "max_drawdown")}
            ${compactMetric("Target Vol", row.target_annual_volatility, "target_annual_volatility")}
            ${compactMetric("Gross", row.max_gross_exposure, "max_gross_exposure")}
            ${compactMetric("Smooth", row.rebalance_smoothing, "rebalance_smoothing")}
            ${compactMetric("Cutoff", row.high_volatility_cutoff, "high_volatility_cutoff")}
          </div>
        </article>
      `).join("")}</div>
      ${renderTable("Top Parameter Sets", rows)}
    </div>
  `;
}

function renderComparisonCards(rows) {
  if (!rows.length) return `<p class="muted">No comparison rows</p>`;
  const maxReturn = Math.max(...rows.map((row) => row.annual_return), 0.0001);
  const maxSharpe = Math.max(...rows.map((row) => row.sharpe), 0.0001);
  const maxDrawdown = Math.max(...rows.map((row) => row.max_drawdown), 0.0001);
  return `<div class="comparison-grid">${rows.map((row) => `
    <article class="comparison-card">
      <div class="comparison-topline">
        <h3>${row.strategy_profile === "default" ? "Default Baseline" : "Experimental Profile"}</h3>
        <span class="pill ${row.strategy_profile === "default" ? "pill-neutral" : "pill-accent"}">${row.strategy_profile}</span>
      </div>
      <p class="comparison-factors">${(row.experimental_factors || []).join(", ") || "No experimental factors"}</p>
      <div class="metric-bars">
        <div class="metric-bar-row">
          <span>Return</span>
          <div class="metric-bar-track"><div class="metric-bar-fill positive" style="width:${(row.annual_return / maxReturn) * 100}%"></div></div>
          <strong>${formatPct(row.annual_return)}</strong>
        </div>
        <div class="metric-bar-row">
          <span>Sharpe</span>
          <div class="metric-bar-track"><div class="metric-bar-fill positive" style="width:${(row.sharpe / maxSharpe) * 100}%"></div></div>
          <strong>${row.sharpe.toFixed(2)}</strong>
        </div>
        <div class="metric-bar-row">
          <span>Drawdown</span>
          <div class="metric-bar-track"><div class="metric-bar-fill neutral" style="width:${(row.max_drawdown / maxDrawdown) * 100}%"></div></div>
          <strong>${formatPct(row.max_drawdown)}</strong>
        </div>
      </div>
      <div class="comparison-metrics">
        <div><span>Annual Return</span><strong>${formatPct(row.annual_return)}</strong></div>
        <div><span>Sharpe</span><strong>${row.sharpe.toFixed(2)}</strong></div>
        <div><span>Max Drawdown</span><strong>${formatPct(row.max_drawdown)}</strong></div>
        <div><span>Ending Equity</span><strong>${row.ending_equity.toFixed(0)}</strong></div>
      </div>
    </article>
  `).join("")}</div>`;
}

function renderAblationCards(rows) {
  if (!rows.length) return `<p class="muted">No ablation rows</p>`;
  const baseline = rows.find((row) => row.label === "default_only") || rows[0];
  return `<div class="ablation-grid">${rows.map((row) => {
    const returnDelta = row.annual_return - baseline.annual_return;
    const sharpeDelta = row.sharpe - baseline.sharpe;
    const drawdownDelta = row.max_drawdown - baseline.max_drawdown;
    return `
      <article class="ablation-card">
        <div class="comparison-topline">
          <h3>${row.label}</h3>
          <span class="pill ${row.label === "default_only" ? "pill-neutral" : "pill-accent"}">${row.strategy_profile}</span>
        </div>
        <p class="comparison-factors">${(row.experimental_factors || []).join(", ") || "Baseline only"}</p>
        <p class="baseline-note">Compared with baseline ${formatPct(baseline.annual_return)} return / ${baseline.sharpe.toFixed(2)} Sharpe</p>
        <div class="mini-bars">
          <div class="mini-bar-row">
            <span>Return</span>
            <div class="mini-bar-track"><div class="mini-bar-fill ${toneClass(returnDelta, "higher_better")}" style="width:${Math.min(Math.abs(returnDelta) * 1400, 100)}%"></div></div>
            <strong>${returnDelta >= 0 ? "+" : ""}${formatPct(returnDelta)}</strong>
          </div>
          <div class="mini-bar-row">
            <span>Sharpe</span>
            <div class="mini-bar-track"><div class="mini-bar-fill ${toneClass(sharpeDelta, "higher_better")}" style="width:${Math.min(Math.abs(sharpeDelta) * 120, 100)}%"></div></div>
            <strong>${sharpeDelta >= 0 ? "+" : ""}${sharpeDelta.toFixed(2)}</strong>
          </div>
          <div class="mini-bar-row">
            <span>Drawdown</span>
            <div class="mini-bar-track"><div class="mini-bar-fill ${toneClass(drawdownDelta, "lower_better")}" style="width:${Math.min(Math.abs(drawdownDelta) * 1400, 100)}%"></div></div>
            <strong>${drawdownDelta >= 0 ? "+" : ""}${formatPct(drawdownDelta)}</strong>
          </div>
        </div>
      </article>
    `;
  }).join("")}</div>`;
}

function renderArtifactCards(rows) {
  if (!rows.length) return `<p class="muted">No saved artifacts yet.</p>`;
  return `<div class="artifact-grid">${rows.map((row) => {
    const kind = String(row.name).split(".").pop()?.toUpperCase() || "FILE";
    const sizeKb = Math.max(1, Math.round((row.size_bytes || 0) / 1024));
    return `
      <article class="artifact-card">
        <div class="comparison-topline">
          <h3>${row.name}</h3>
          <span class="pill pill-neutral">${kind}</span>
        </div>
        <p class="comparison-factors">${row.path}</p>
        <div class="comparison-metrics">
          <div><span>Size</span><strong>${sizeKb} KB</strong></div>
          <div><span>Directory</span><strong>results</strong></div>
        </div>
      </article>
    `;
  }).join("")}</div>`;
}

function renderAuditCards(rows) {
  if (!rows.length) return `<p class="muted">No audit rows.</p>`;
  return `<div class="audit-grid">${rows.map((row) => `
    <article class="audit-card ${row.status === "met" ? "audit-met" : "audit-not-met"}">
      <div class="comparison-topline">
        <h3>${row.requirement}</h3>
        <span class="pill ${row.status === "met" ? "pill-positive" : "pill-negative"}">${row.status}</span>
      </div>
      <p class="comparison-factors">${row.evidence}</p>
    </article>
  `).join("")}</div>`;
}

function readinessPillClass(row) {
  if (row.status === "met") return "pill-positive";
  if (row.status === "advisory") return "pill-accent";
  if (row.blocks_promotion) return "pill-negative";
  return "pill-neutral";
}

function renderReadinessCards(rows) {
  if (!rows.length) return `<p class="muted">No promotion readiness rows.</p>`;
  const decision = rows[0].decision || "unknown";
  const blockers = rows[0].promotion_blockers || "unknown";
  return `
    <div class="summary-stack">
      <div class="summary-hero">
        <div>
          <span class="eyebrow">Promotion decision</span>
          <h3>${decision === "promote" ? "Profile is ready for promotion" : "Profile is not ready for promotion"}</h3>
        </div>
        <span class="pill ${decision === "promote" ? "pill-positive" : "pill-negative"}">${decision}</span>
      </div>
      <p><strong>Blockers:</strong> ${blockers}</p>
      <div class="audit-grid">${rows.map((row) => `
        <article class="audit-card ${row.blocks_promotion ? "audit-not-met" : "audit-met"}">
          <div class="comparison-topline">
            <h3>${row.gate_name}</h3>
            <span class="pill ${readinessPillClass(row)}">${row.status}</span>
          </div>
          <p class="comparison-factors">${row.evidence}</p>
        </article>
      `).join("")}</div>
    </div>
  `;
}

function renderDataProvenanceCards(rows) {
  if (!rows.length) return `<p class="muted">No data provenance rows.</p>`;
  const blocking = rows.filter((row) => row.blocks_promotion).length;
  const met = rows.length - blocking;
  return `
    <div class="summary-stack">
      <div class="summary-hero">
        <div>
          <span class="eyebrow">Data provenance</span>
          <h3>${blocking === 0 ? "All cache evidence is promotion-eligible" : "Some cache evidence needs provenance refresh"}</h3>
        </div>
        <span class="pill ${blocking === 0 ? "pill-positive" : "pill-negative"}">${blocking} blocking</span>
      </div>
      <div class="summary-inline-grid">
        ${compactMetric("Eligible rows", met, "count")}
        ${compactMetric("Blocking rows", blocking, "count")}
        ${compactMetric("Total rows", rows.length, "count")}
      </div>
      <div class="audit-grid">${rows.map((row) => `
        <article class="audit-card ${row.blocks_promotion ? "audit-not-met" : "audit-met"}">
          <div class="comparison-topline">
            <h3>${row.symbol} ${row.feature}</h3>
            <span class="pill ${row.status === "met" ? "pill-positive" : "pill-negative"}">${row.status}</span>
          </div>
          <p class="comparison-factors"><strong>Source:</strong> ${row.source}</p>
          <p class="comparison-factors">${row.evidence}</p>
          <p class="comparison-factors">${row.recommended_action}</p>
        </article>
      `).join("")}</div>
    </div>
  `;
}

function renderTargetGapRows(rows) {
  if (!rows.length) return `<p class="muted">No target gap rows.</p>`;
  return `
    <div class="summary-metrics">
      ${rows.map((row) => {
        const valueKey = row.value_type === "percent" ? "rate" : row.metric || "";
        const gapLabel = row.status === "met" ? "Buffer" : "Gap";
        const displayGap = row.status === "met" && typeof row.gap === "number" ? Math.abs(row.gap) : row.gap;
        return `
          <div>
            <span>${row.label || row.metric}</span>
            <strong>${formatMaybeNumber(row.current, valueKey)}</strong>
            <small>Target ${formatMaybeNumber(row.target, valueKey)} / ${gapLabel} ${formatMaybeNumber(displayGap, valueKey)}</small>
          </div>
        `;
      }).join("")}
    </div>
  `;
}

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed: ${res.status}`);
  }
  return res.json();
}

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed: ${res.status}`);
  }
  return res.json();
}

function stopJobPoller(key) {
  const current = jobPollers.get(key);
  if (current) {
    clearInterval(current);
    jobPollers.delete(key);
  }
}

async function startAsyncJob({ key, startUrl, statusUrlBase, payload, element, title, onCompleted, runningMessage, button }) {
  stopJobPoller(key);
  if (button) button.disabled = true;
  element.innerHTML = renderJobCard(title, runningMessage, "queued");
  try {
    const queued = await postJson(startUrl, payload);
    const jobId = queued.job_id;
    element.innerHTML = renderJobCard(title, runningMessage, queued.status || "running", jobId);

    const poll = async () => {
      try {
        const status = await getJson(`${statusUrlBase}/${jobId}`);
        if (status.status === "completed") {
          stopJobPoller(key);
          if (button) button.disabled = false;
          element.innerHTML = renderCompletedJobCard(title, `${runningMessage} Finished successfully.`, jobId, status.artifact_path || "");
          onCompleted(status.result || {});
          loadArtifacts();
          return;
        }
        if (status.status === "failed" || status.status === "cancelled" || status.status === "missing") {
          stopJobPoller(key);
          if (button) button.disabled = false;
          element.innerHTML = renderJobCard(title, status.error || "Job did not complete.", status.status, jobId);
          return;
        }
        element.innerHTML = renderJobCard(title, runningMessage, status.status || "running", jobId);
      } catch (error) {
        stopJobPoller(key);
        if (button) button.disabled = false;
        element.innerHTML = renderJobCard(title, error.message, "failed", jobId);
      }
    };

    const intervalId = window.setInterval(poll, 2000);
    jobPollers.set(key, intervalId);
    await poll();
  } catch (error) {
    if (button) button.disabled = false;
    element.innerHTML = renderJobCard(title, error.message, "failed");
  }
}

async function loadDefaults() {
  const res = await fetch("/api/defaults");
  if (!res.ok) {
    throw new Error(`Defaults request failed: ${res.status}`);
  }
  const defaults = await res.json();
  if (factorOptionsEl && Array.isArray(defaults.experimental_factor_options)) {
    factorOptionsEl.innerHTML = defaults.experimental_factor_options.map((value) => `
      <label class="checkbox-row">
        <input type="checkbox" name="experimental_factors" value="${value}">
        ${FACTOR_LABELS[value] || value}
      </label>
    `).join("");
  }
  for (const [key, value] of Object.entries(defaults)) {
    if (key === "symbols" && form.elements.namedItem("symbols")) {
      form.elements.namedItem("symbols").value = value.join(",");
      continue;
    }
    if (key === "experimental_factors") {
      const selected = new Set(value);
      for (const checkbox of form.querySelectorAll('input[name="experimental_factors"]')) {
        checkbox.checked = selected.has(checkbox.value);
      }
      continue;
    }
    const field = form.elements.namedItem(key);
    if (field && typeof value !== "object") {
      field.value = String(value);
    }
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  dataSourceEl.textContent = "Running backtest...";
  try {
    const payload = formPayload();
    const result = await postJson("/api/backtest", payload);
    renderMetrics(result.metrics);
    renderSymbols(result.symbols);
    drawEquity(result.portfolio.timestamps, result.portfolio.equity);
    drawDrawdown(result.portfolio.timestamps, result.portfolio.drawdown || []);
    renderFactorMatrix(result.factor_matrix || []);
    renderFactorAttribution(result.factor_attribution || []);
    renderTradeLog(result.trades || []);
    latestEquityEl.textContent = `Latest ${formatMaybeNumber(result.metrics.ending_equity, "ending_equity")}`;
    latestDrawdownEl.textContent = `Max ${formatPct(result.metrics.max_drawdown)}`;
    dataSourceEl.textContent = result.data_source;
  } catch (error) {
    dataSourceEl.textContent = `Backtest failed: ${error.message}`;
  }
});

const validationButton = document.getElementById("run-validation");
if (validationButton) {
  validationButton.addEventListener("click", async () => {
    const payload = formPayload();
    await startAsyncJob({
      key: "validation",
      startUrl: "/api/validation",
      statusUrlBase: "/api/validation",
      payload,
      element: validationEl,
      title: "Validation Task",
      runningMessage: "Walk-forward and stress validation are running in the background.",
      button: validationButton,
      onCompleted: (result) => {
        validationEl.innerHTML = renderValidationSummary(result);
      },
    });
  });
}

const optimizationButton = document.getElementById("run-optimization");
if (optimizationButton) {
  optimizationButton.addEventListener("click", async () => {
    const payload = formPayload();
    await startAsyncJob({
      key: "optimization",
      startUrl: "/api/optimize",
      statusUrlBase: "/api/optimize",
      payload,
      element: optimizationEl,
      title: "Optimization Task",
      runningMessage: "Parameter search is running in the background.",
      button: optimizationButton,
      onCompleted: (result) => {
        optimizationEl.innerHTML = renderOptimizationSummary(result.wfo_results || [], result);
      },
    });
  });
}

const compareProfilesButton = document.getElementById("compare-profiles");
async function loadProfileComparison() {
  profileComparisonEl.innerHTML = `<p class="muted">Comparing profiles...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/compare-profiles", payload);
    profileComparisonEl.innerHTML = renderComparisonCards(result.profiles || []);
  } catch (error) {
    profileComparisonEl.innerHTML = `<p class="muted">Profile comparison failed: ${error.message}</p>`;
  }
}

if (compareProfilesButton) {
  compareProfilesButton.addEventListener("click", async () => {
    await loadProfileComparison();
  });
}

async function loadAblation() {
  if (!ablationEl) return;
  ablationEl.innerHTML = `<p class="muted">Running factor ablation...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/ablation", payload);
    ablationEl.innerHTML = renderAblationCards(result.rows || []);
  } catch (error) {
    ablationEl.innerHTML = `<p class="muted">Ablation failed: ${error.message}</p>`;
  }
}

if (ablationButton) {
  ablationButton.addEventListener("click", async () => {
    await loadAblation();
  });
}

async function loadResearchSummary() {
  researchSummaryEl.innerHTML = `<p class="muted">Building research summary...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/research-summary", payload);
    const reasons = (result.failure_reasons || []).map((item) => `<li>${item}</li>`).join("");
    const nextSteps = (result.next_steps || []).map((item) => `<li>${item}</li>`).join("");
    const coverageNotes = (result.coverage_notes || []).map((item) => `<li>${item}</li>`).join("");
    const factors = (result.experimental_factors || []).join(", ") || "none";
    const targetGapRows = result.target_gap_rows || [];
    researchSummaryEl.innerHTML = `
      <div class="summary-stack">
        <div class="summary-hero">
          <div>
            <span class="eyebrow">Research verdict</span>
            <h3>${result.target_met ? "Current profile meets the target" : "Current profile still misses the target"}</h3>
          </div>
          <span class="pill ${result.target_met ? "pill-positive" : "pill-negative"}">${result.strategy_profile}</span>
        </div>
        <div class="summary-metrics">
          <div><span>Annual Return</span><strong>${formatPct(result.annual_return)}</strong><small>Target ${formatPct(result.target_annual_return)}</small></div>
          <div><span>Sharpe</span><strong>${formatMaybeNumber(result.sharpe, "sharpe")}</strong><small>Target ${formatMaybeNumber(result.target_sharpe, "sharpe")}</small></div>
          <div><span>Max Drawdown</span><strong>${formatPct(result.max_drawdown)}</strong><small>Target ${formatPct(result.target_max_drawdown)}</small></div>
          <div><span>Win Rate</span><strong>${formatPct(result.win_rate)}</strong><small>Target ${formatPct(result.target_win_rate)}</small></div>
        </div>
        <p><strong>Target Gap</strong></p>
        ${renderTargetGapRows(targetGapRows)}
        <p><strong>Experimental Factors:</strong> ${factors}</p>
        <p><strong>Coverage Notes</strong></p>
        <ul>${coverageNotes || "<li>None</li>"}</ul>
        <p><strong>Data source:</strong> ${result.data_source}</p>
        <p><strong>Failure Reasons</strong></p>
        <ul>${reasons || "<li>None</li>"}</ul>
        <p><strong>Next Steps</strong></p>
        <ul>${nextSteps}</ul>
      </div>
    `;
  } catch (error) {
    researchSummaryEl.innerHTML = `<p class="muted">Research summary failed: ${error.message}</p>`;
  }
}

if (researchSummaryButton) {
  researchSummaryButton.addEventListener("click", async () => {
    await loadResearchSummary();
  });
}

async function loadPromotionReadiness() {
  if (!promotionReadinessEl) return;
  promotionReadinessEl.innerHTML = `<p class="muted">Checking promotion readiness...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/promotion-readiness", payload);
    promotionReadinessEl.innerHTML = renderReadinessCards(result.readiness || []);
  } catch (error) {
    promotionReadinessEl.innerHTML = `<p class="muted">Promotion readiness failed: ${error.message}</p>`;
  }
}

if (promotionReadinessButton) {
  promotionReadinessButton.addEventListener("click", async () => {
    await loadPromotionReadiness();
  });
}

async function loadDataProvenance() {
  if (!dataProvenanceEl) return;
  dataProvenanceEl.innerHTML = `<p class="muted">Scanning data provenance...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/data-provenance", payload);
    dataProvenanceEl.innerHTML = renderDataProvenanceCards(result.provenance || []);
  } catch (error) {
    dataProvenanceEl.innerHTML = `<p class="muted">Data provenance failed: ${error.message}</p>`;
  }
}

if (dataProvenanceButton) {
  dataProvenanceButton.addEventListener("click", async () => {
    await loadDataProvenance();
  });
}

async function loadArtifacts() {
  artifactsEl.innerHTML = `<p class="muted">Loading artifacts...</p>`;
  try {
    const result = await getJson("/api/artifacts");
    artifactsEl.innerHTML = renderArtifactCards(result.artifacts || []);
  } catch (error) {
    artifactsEl.innerHTML = `<p class="muted">Artifacts failed: ${error.message}</p>`;
  }
}

if (refreshArtifactsButton) {
  refreshArtifactsButton.addEventListener("click", async () => {
    await loadArtifacts();
  });
}

async function loadLatestAsyncResults() {
  try {
    const latestValidation = await postJson("/api/validation-latest-match", formPayload());
    if (latestValidation.status === "completed" && latestValidation.result) {
      validationEl.innerHTML = renderValidationSummary(latestValidation.result);
    }
  } catch (error) {
    validationEl.innerHTML = `<p class="muted">Latest validation failed: ${error.message}</p>`;
  }

  try {
    const latestOptimization = await postJson("/api/optimize-latest-match", formPayload());
    if (latestOptimization.status === "completed" && latestOptimization.result) {
      optimizationEl.innerHTML = renderOptimizationSummary(latestOptimization.result.wfo_results || [], latestOptimization.result);
    }
  } catch (error) {
    optimizationEl.innerHTML = `<p class="muted">Latest optimization failed: ${error.message}</p>`;
  }
}

async function loadDeliveryAudit() {
  deliveryAuditEl.innerHTML = `<p class="muted">Building delivery audit...</p>`;
  try {
    const payload = formPayload();
    const result = await postJson("/api/delivery-audit", payload);
    deliveryAuditEl.innerHTML = renderAuditCards(result.audit || []);
  } catch (error) {
    deliveryAuditEl.innerHTML = `<p class="muted">Delivery audit failed: ${error.message}</p>`;
  }
}

if (deliveryAuditButton) {
  deliveryAuditButton.addEventListener("click", async () => {
    await loadDeliveryAudit();
  });
}

const profileSelect = form?.querySelector('select[name="strategy_profile"]');
if (profileSelect) {
  profileSelect.addEventListener("change", () => {
    const disabled = profileSelect.value !== "experimental";
    for (const checkbox of form.querySelectorAll('input[name="experimental_factors"]')) {
      checkbox.disabled = disabled;
    }
  });
  profileSelect.dispatchEvent(new Event("change"));
}

window.addEventListener("load", () => {
  if (form) {
    loadDefaults()
      .catch((error) => {
        dataSourceEl.textContent = `Defaults failed: ${error.message}`;
      })
      .finally(() => {
        if (profileSelect) {
          profileSelect.dispatchEvent(new Event("change"));
        }
        loadArtifacts();
        loadLatestAsyncResults();
      });
  }
});
