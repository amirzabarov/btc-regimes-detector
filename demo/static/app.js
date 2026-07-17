const fmtPct = value => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const fmtNum = value => value == null ? "—" : Number(value).toFixed(3);
const MAP_IDS = ["baseline_h008", "state_scorecard_h002", "causal_hmm_confirmation_h001", "kmeans_h002"];
const MAP_BARS = 176;

let data;
let mapCursor = 520;
let lastMapFrame = 0;

function card(method) {
  const key = method.status.replaceAll(" ", "-");
  return `<article class="method"><span class="pill ${key}">${method.status}</span><h3>${method.title}</h3><p><b>How:</b> ${method.principle}</p><p><b>Input:</b> ${method.features}</p><p><b>Plus:</b> ${method.strength}</p><p><b>Limit:</b> ${method.issue}</p></article>`;
}

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = devicePixelRatio || 1;
  const pixelWidth = Math.round(rect.width * dpr);
  const pixelHeight = Math.round(rect.height * dpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, rect.width, rect.height];
}

function mapDescription(methodId) {
  const descriptions = {
    baseline_h008: "Rule-based control: trend direction, sideways periods and high volatility.",
    state_scorecard_h002: "Interpretable direction × turbulence scorecard with confirmation.",
    causal_hmm_confirmation_h001: "Hidden-state filter with confirmation. Labels are latent, not directional claims.",
    kmeans_h002: "Local-feature clusters. Dominant occupancy makes the segmentation hard to interpret.",
  };
  return descriptions[methodId];
}

function buildMapGrid() {
  const container = document.querySelector("#map-grid");
  container.innerHTML = MAP_IDS.map(id => {
    const method = data.methods[id];
    const legend = Object.entries(method.labels)
      .map(([key, label]) => `<span style="--c:${method.colors[key] || "#a78bfa"}">${label}</span>`)
      .join("");
    return `<article class="map-card"><h3>${method.title}</h3><p>${mapDescription(id)}</p><canvas class="map-canvas" data-map-id="${id}" aria-label="Animated ${method.title} regime map"></canvas><div class="legend">${legend}</div><div class="tooltip" hidden></div></article>`;
  }).join("");

  document.querySelectorAll(".map-canvas").forEach(canvas => {
    canvas.addEventListener("mousemove", event => showMapTooltip(canvas, event));
    canvas.addEventListener("mouseleave", () => canvas.parentElement.querySelector(".tooltip").hidden = true);
  });
}

function visiblePoints(points) {
  const start = Math.floor(mapCursor);
  return Array.from({ length: MAP_BARS }, (_, offset) => points[(start + offset) % points.length]);
}

function drawMap(canvas) {
  const method = data.methods[canvas.dataset.mapId];
  const points = visiblePoints(method.windows["Full validation (2024)"]);
  const [ctx, width, height] = resizeCanvas(canvas);
  const pad = { left: 48, right: 12, top: 16, bottom: 28 };
  const innerWidth = width - pad.left - pad.right;
  const innerHeight = height - pad.top - pad.bottom;
  const low = Math.min(...points.map(point => point.l));
  const high = Math.max(...points.map(point => point.h));
  const range = Math.max(high - low, 1);
  const priceY = value => pad.top + (high - value) / range * innerHeight;
  const fractional = mapCursor - Math.floor(mapCursor);
  const x = index => pad.left + (index - fractional) / (MAP_BARS - 1) * innerWidth;
  const bandWidth = innerWidth / (MAP_BARS - 1) + 1;

  ctx.fillStyle = "#111723";
  ctx.fillRect(0, 0, width, height);
  points.forEach((point, index) => {
    ctx.fillStyle = `${method.colors[point.r] || "#a78bfa"}36`;
    ctx.fillRect(x(index) - bandWidth / 2, pad.top, bandWidth, innerHeight);
  });

  ctx.strokeStyle = "#344052";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = "#9aa5b5";
  for (let tick = 0; tick < 4; tick += 1) {
    const value = low + range * tick / 3;
    const y = priceY(value);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(`${(value / 1000).toFixed(0)}k`, 4, y + 4);
  }

  const body = Math.max(1.5, innerWidth / MAP_BARS * 0.72);
  points.forEach((point, index) => {
    const position = x(index);
    const rising = point.c >= point.o;
    ctx.strokeStyle = rising ? "#d3f0e8" : "#f5c4cf";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.moveTo(position, priceY(point.h));
    ctx.lineTo(position, priceY(point.l));
    ctx.stroke();
    const top = priceY(Math.max(point.o, point.c));
    const bottom = priceY(Math.min(point.o, point.c));
    ctx.fillRect(position - body / 2, top, body, Math.max(1, bottom - top));
  });

  ctx.fillStyle = "#9aa5b5";
  ctx.fillText(new Date(points[0].t).toLocaleDateString(), pad.left, height - 8);
  ctx.fillText(new Date(points.at(-1).t).toLocaleDateString(), width - 88, height - 8);
  canvas._mapPoints = points;
  canvas._mapGeometry = { pad, innerWidth, width };
}

function showMapTooltip(canvas, event) {
  const { pad, innerWidth } = canvas._mapGeometry || {};
  if (!pad) return;
  const rect = canvas.getBoundingClientRect();
  const ratio = (event.clientX - rect.left - pad.left) / innerWidth;
  const index = Math.max(0, Math.min(MAP_BARS - 1, Math.round(ratio * (MAP_BARS - 1))));
  const point = canvas._mapPoints[index];
  const method = data.methods[canvas.dataset.mapId];
  const tooltip = canvas.parentElement.querySelector(".tooltip");
  tooltip.hidden = false;
  tooltip.style.left = `${Math.min(rect.width - 175, Math.max(8, event.clientX - rect.left + 10))}px`;
  tooltip.style.top = `${Math.max(60, event.clientY - rect.top - 8)}px`;
  tooltip.innerHTML = `${new Date(point.t).toLocaleString()}<br>Close <b>${point.c.toLocaleString()}</b><br>${method.labels[point.r]}`;
}

function animateMaps(timestamp) {
  const elapsed = lastMapFrame ? timestamp - lastMapFrame : 0;
  lastMapFrame = timestamp;
  const pointCount = data.methods[MAP_IDS[0]].windows["Full validation (2024)"].length;
  mapCursor = (mapCursor + elapsed * 0.005) % (pointCount - MAP_BARS);
  document.querySelectorAll(".map-canvas").forEach(drawMap);
  requestAnimationFrame(animateMaps);
}

function categoricalColor(label) {
  const palette = ["#5b8ff9", "#57c5b6", "#f2b84b", "#e77891", "#a78bfa", "#46b4d0", "#d98f5f", "#c9c960"];
  if (label === "-1") return "#7f8ea3";
  return palette[Math.abs(Number(label)) % palette.length];
}

function selectedUmap() {
  return data.umap.feature_sets.find(item => item.id === document.querySelector("#umap-select").value);
}

function buildUmapGrid() {
  const grid = document.querySelector("#umap-grid");
  const methods = [
    ["kmeans_h002", "KMeans · geometric clusters", "Centroid assignments: do compact groups emerge from the selected features?"],
    ["state_scorecard_h002", "State scorecard · rules", "The same points receive transparent trend-and-volatility states."],
    ["causal_hmm_confirmation_h001", "HMM · dynamics", "Forward-filtered latent states that also account for the preceding sequence."],
  ];
  grid.innerHTML = methods.map(([id, title, note]) => `<article class="umap-card"><h3>${title}</h3><p>${note}</p><canvas class="umap-canvas" data-method-id="${id}" aria-label="UMAP embedding coloured by ${title}"></canvas></article>`).join("");
}

function drawUmap(canvas, embedding) {
  const [ctx, width, height] = resizeCanvas(canvas);
  const points = embedding.points;
  const pad = 24;
  const xs = points.map(point => point.x);
  const ys = points.map(point => point.y);
  const minX = Math.min(...xs); const maxX = Math.max(...xs);
  const minY = Math.min(...ys); const maxY = Math.max(...ys);
  const x = value => pad + (value - minX) / Math.max(maxX - minX, 1e-9) * (width - 2 * pad);
  const y = value => height - pad - (value - minY) / Math.max(maxY - minY, 1e-9) * (height - 2 * pad);
  const methodId = canvas.dataset.methodId;
  ctx.fillStyle = "#111723";
  ctx.fillRect(0, 0, width, height);
  ctx.globalAlpha = 0.48;
  points.forEach(point => {
    ctx.fillStyle = data.methods[methodId].colors[point.labels[methodId]] || categoricalColor(point.labels[methodId]);
    ctx.beginPath();
    ctx.arc(x(point.x), y(point.y), 1.8, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
  ctx.strokeStyle = "#344052";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, height - pad); ctx.lineTo(width - pad, height - pad); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(pad, pad); ctx.lineTo(pad, height - pad); ctx.stroke();
  ctx.fillStyle = "#9aa5b5";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText("UMAP 1", width - 62, height - 7);
  ctx.save(); ctx.translate(11, height / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("UMAP 2", 0, 0); ctx.restore();
}

function renderUmap() {
  const embedding = selectedUmap();
  document.querySelector("#umap-description").textContent = embedding.description;
  document.querySelectorAll(".umap-canvas").forEach(canvas => drawUmap(canvas, embedding));
}

function setupUmap() {
  const select = document.querySelector("#umap-select");
  select.innerHTML = data.umap.feature_sets.map(item => `<option value="${item.id}">${item.title}</option>`).join("");
  document.querySelector("#umap-sample-size").textContent = data.umap.sample_size.toLocaleString();
  buildUmapGrid();
  select.addEventListener("change", renderUmap);
  renderUmap();
}

function makeTables() {
  const ids = ["baseline_h008", "state_scorecard_h002", "causal_hmm_confirmation_h001", "kmeans_h002", "gmm_h001", "dbscan_h001"];
  document.querySelector("#metric-table").innerHTML = `<table><thead><tr><th>Map</th><th>Min occupancy</th><th>Entropy</th><th>Switch</th><th>Forward vol effect</th></tr></thead><tbody>${ids.map(id => {
    const method = data.methods[id]; const metrics = method.metrics;
    return `<tr><td>${method.title}</td><td>${fmtPct(metrics.min_occupancy)}</td><td>${fmtNum(metrics.entropy)}</td><td>${fmtPct(metrics.switch_rate)}</td><td>${fmtNum(metrics.forward_volatility_effect)}</td></tr>`;
  }).join("")}</tbody></table>`;
  document.querySelector("#strategy-validation-table").innerHTML = `<table><thead><tr><th>Strategy</th><th>Variant</th><th>Return</th><th>Sharpe</th><th>Max DD</th><th>Exposure</th></tr></thead><tbody>${data.strategy_validation.map(item => `<tr><td>${item.strategy.replaceAll("_", " ")}</td><td>${item.variant}</td><td>${fmtPct(item.return)}</td><td>${fmtNum(item.sharpe)}</td><td>${fmtPct(item.max_drawdown)}</td><td>${fmtPct(item.exposure)}</td></tr>`).join("")}</tbody></table>`;
}

fetch("/api/demo-data")
  .then(response => response.json())
  .then(payload => {
    data = payload;
    document.querySelector("#method-cards").innerHTML = [...Object.values(data.methods), ...data.extra_methods].map(card).join("");
    buildMapGrid();
    makeTables();
    setupUmap();
    requestAnimationFrame(animateMaps);
    addEventListener("resize", renderUmap);
  })
  .catch(() => document.querySelector("main").insertAdjacentHTML("afterbegin", "<p class='warning'>Unable to load presentation assets. Run demo/build_assets.py first.</p>"));
