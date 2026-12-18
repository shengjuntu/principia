// The power sweep links independent steady states. There is no time integrator.
const actuator = data.drift;
const driftColors = [
  [29, 68, 139],
  [29, 133, 186],
  [24, 178, 166],
  [155, 210, 144],
  [253, 205, 87],
  [242, 122, 54],
  [187, 48, 45],
  [108, 24, 54],
];
let driftPower = actuator.thermal.power_w,
  split = 1,
  autoSplit = false;

function tipAt(f, p = driftPower) {
  return actuator.tip_basis_um.map(([cold, upper, lower]) => cold + p * ((1 - f) * upper + f * lower));
}
function autoFraction() {
  const lo = tipAt(0)[1],
    hi = tipAt(1)[1];
  return Math.abs(hi - lo) < 1e-12 ? 0.5 : Math.min(1, Math.max(0, -lo / (hi - lo)));
}
function signed(v, n = 3) {
  return (Math.abs(v) < 0.5 * 10 ** -n ? "" : v < 0 ? "−" : "+") + fix(Math.abs(v), n);
}
function driftReading(f, p = driftPower) {
  const upper = p * (1 - f),
    lower = p * f;
  const [x, y] = tipAt(f, p);
  let peak = 0;
  for (const [a, b] of actuator.rise) peak = Math.max(peak, a * upper + b * lower);
  return { x, y, upper, lower, peak: actuator.thermal.sink_c + peak };
}
function heatRaster(ctx, f, p, x, y, bw) {
  const m = actuator.model,
    nx = m.nx,
    ny = m.ny;
  const off = document.createElement("canvas");
  off.width = nx;
  off.height = ny;
  const pen = off.getContext("2d"),
    buf = pen.createImageData(nx, ny);
  const a = actuator.rise;
  const v = (j) => p * ((1 - f) * a[j][0] + f * a[j][1]);
  for (let i = 0; i < nx * ny; i++) {
    const j = i + Math.floor(i / nx);
    const t = (v(j) + v(j + 1) + v(j + nx + 1) + v(j + nx + 2)) / 4;
    const k = Math.min(6.99999, Math.max(0, t / 10)),
      l = Math.floor(k);
    const dst = ((ny - 1 - Math.floor(i / nx)) * nx + (i % nx)) * 4;
    for (let b = 0; b < 3; b++)
      buf.data[dst + b] = (l + 1 - k) * driftColors[l][b] + (k - l) * driftColors[l + 1][b];
    buf.data[dst + 3] = 255;
  }
  pen.putImageData(buf, 0, 0);
  const h = (bw * ny) / nx;
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, x, y, bw, h);
  ctx.strokeStyle = "#17324699";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, bw, h);
  for (const [offset, w] of [
    [1, 1 - f],
    [-1, f],
  ]) {
    const cy = y + h * (0.5 - (offset * actuator.actuation.offset_mm) / m.height);
    const hh = (h * actuator.thermal.source_width) / m.height;
    ctx.fillStyle = w * p > 0 ? "#bb411f" : "#b9c9ce";
    ctx.fillRect(x + bw + 1, cy - hh / 2, Math.max(4, bw / 70), hh);
  }
  ctx.restore();
}
function driftRamp(ctx, x, y, w, h) {
  const g = ctx.createLinearGradient(x, 0, x + w, 0);
  driftColors.forEach((v, i) => g.addColorStop(i / (driftColors.length - 1), "rgb(" + v.join(",") + ")"));
  ctx.fillStyle = g;
  ctx.fillRect(x, y, w, h);
}
function drawDrift() {
  const m = driftReading(split),
    small = W < 500;
  const left = small ? 20 : 49;
  const bw = Math.min(W - left - (small ? 76 : 121), 2 * (H - 254)),
    bh = bw / 2;
  const x = left + (W - left - (small ? 76 : 121) - bw) / 2,
    y = (H - 254 - bh) / 2 + 42;
  const rx = x + bw,
    tx = rx + (small ? 13 : 24);
  label("25°C 固定端", x - 5, y - 21, small ? 11 : 13, ink, "left", 600);
  label("右端热源", rx + 5, y - 21, small ? 11 : 13, ink, "left", 600);
  heatRaster(c, split, driftPower, x, y, bw);
  support(x, y, bh, false);
  for (const [h, p] of [
    [1 / 12, m.upper],
    [11 / 12, m.lower],
  ])
    label(fix(p, 2) + " W", tx, y + bh * h, small ? 11 : 14, p > 0 ? "#b2411d" : mut, "left", 650);
  dot(rx, y + bh / 2, 5, "white");
  dot(rx, y + bh / 2, 3, ink);
  const len = Math.min(34, bh * 0.21);
  arrow(rx + 2, y + bh / 2 + len + 4, len);
  label("20 N ↓", tx, y + bh / 2 + 2, small ? 11 : 14, ink, "left", 650);
  const sw = Math.min(bw * 0.68, 260),
    sx = x + (bw - sw) / 2,
    ly = y + bh + 19;
  driftRamp(c, sx, ly, sw, 7);
  label("25°C", sx - 5, ly + 4, 11, mut, "right");
  label("95°C", sx + sw + 5, ly + 4, 11, mut, "left");
  const x0 = 41,
    x1 = W - 32,
    top = H - 140,
    base = H - 33;
  const X = (f) => x0 + f * (x1 - x0),
    Y = (v) => top + ((3 - v) * (base - top)) / 12;
  c.fillStyle = "white";
  c.fillRect(0, top - 40, W, 181);
  line(0, top - 40, W, top - 40, "#dae3e9");
  label("竖向位移 / μm", 16, top - 19, 13, ink, "left", 600);
  label(signed(m.y) + " μm", W - 16, top - 19, 17, m.y < -0.0005 ? "#b2411d" : te, "right", 700);
  c.fillStyle = "#ecf8f4";
  c.fillRect(x0, Y(3), x1 - x0, Y(0) - Y(3));
  for (const v of [3, 0, -3, -6, -9]) {
    line(x0, Y(v), x1, Y(v), v ? "#dce6ea" : "#486574", 1, v ? [] : [4, 3]);
    label(v === 3 ? "+3" : v, x0 - 9, Y(v), 11, mut, "right");
  }
  line(x0, Y(tipAt(0)[1]), x1, Y(tipAt(1)[1]), te, 2.7);
  const z = autoFraction();
  if (Math.abs(tipAt(z)[1]) < 1e-8) {
    dot(X(z), Y(0), 5, te);
    dot(X(z), Y(0), 3, "white");
  }
  line(X(split), Y(m.y), X(split), base, ink, 1.3, [3, 3]);
  dot(X(split), Y(m.y), 7, "white");
  dot(X(split), Y(m.y), 5, ink);
  label("0%", x0, H - 15, 11);
  label("下方功率占比", W / 2, H - 15, 12);
  label("100%", x1, H - 15, 11);
}
function updateDrift() {
  if (autoSplit) split = autoFraction();
  const r = driftReading(split),
    possible = Math.abs(tipAt(autoFraction())[1]) < 1e-8;
  $("heatPower").value = driftPower;
  $("heatPowerLabel").textContent = fix(driftPower, 1) + " W";
  $("share").value = split * 100;
  $("shareLabel").textContent = fix(split * 100, 2) + "%";
  $("driftY").textContent = signed(r.y);
  $("driftY").style.color = r.y < -0.0005 ? "#b2411d" : te;
  $("driftX").textContent = signed(r.x, 2);
  $("driftThermal").textContent = signed(r.y - actuator.tip_basis_um[1][0]) + " μm";
  $("driftPeak").textContent = fix(r.peak, 2) + " °C";
  $("balanceAct").setAttribute("aria-pressed", autoSplit);
  $("balanceAct").textContent = autoSplit ? "退出自动调节" : "自动调节至零";
  $("canZero").textContent = possible
    ? autoSplit
      ? "已抵消竖向位移，水平仍有偏移。"
      : "下方分到 " + fix(autoFraction() * 100, 2) + "% 时，竖向位移为零。"
    : (autoSplit ? "已取最接近零的分配。" : "") +
      "总功率不足，至少需要 " +
      fix(actuator.minimum_power_w, 2) +
      " W。";
  for (const b of $("splitPreset").querySelectorAll("button")) {
    const on = Math.abs(+b.dataset.key - split) < 1e-8;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", on);
  }
}
function mountDrift() {
  $("size").textContent = "96 × 48 网格";
  $("controls").innerHTML =
    '<div class="driftInput"><label for="share">下方占比</label><input id="share" type="range" min="0" max="100" step="0.01"><b id="shareLabel"></b></div>' +
    '<div class="driftInput"><label for="heatPower">总功率</label><input id="heatPower" type="range" min="0" max="18" step=".1"><b id="heatPowerLabel"></b></div>';
  $("side").innerHTML =
    "<h3>热源位置</h3>" +
    buttons(
      "splitPreset",
      [
        ["全在上方", 0],
        ["平分", 0.5],
        ["全在下方", 1],
      ],
      split,
    ) +
    '<div class="plateMetrics"><div><span class="small">竖向位移 · μm</span><strong id="driftY"></strong></div><div><span class="small">水平位移 · μm</span><strong id="driftX"></strong></div></div>' +
    '<p class="small">向上、向右为正，测量右端加载区的平均位移。</p><hr>' +
    pair("载荷引起的竖向位移", signed(actuator.tip_basis_um[1][0]) + " μm") +
    pair("热膨胀引起的竖向位移", '<span id="driftThermal"></span>') +
    pair("最高节点温度", '<span id="driftPeak"></span>') +
    '<hr><h3>能把竖向位移调回零吗？</h3><p id="canZero" aria-live="polite"></p>' +
    '<div class="driftActions"><button id="balanceAct" class="primary">自动调节至零</button><button id="sweepSplit">▶ 扫描</button><button id="resetDrift">重置</button></div>';
  $("notes").innerHTML =
    note(
      "为什么会向上移？",
      "下方加热时，板的下部比上部伸长得多，带动右端向上弯。把功率移到上方，热弯曲与向下的载荷一起让它下沉。",
    ) +
    note(
      "这张图怎样读？",
      "上图按原始轮廓显示稳态温度，下图把竖向位移单独画出。白圈标记零点。扫描比较不同的稳态工况，不模拟升温时间。",
    );
  function manual(v) {
    stop();
    autoSplit = false;
    split = v;
    update();
  }
  bind("splitPreset", (v) => manual(+v));
  $("share").oninput = (e) => manual(+e.target.value / 100);
  $("heatPower").oninput = (e) => {
    stop();
    driftPower = +e.target.value;
    update();
  };
  $("balanceAct").onclick = () => {
    stop();
    autoSplit = !autoSplit;
    update();
  };
  $("resetDrift").onclick = () => {
    driftPower = actuator.thermal.power_w;
    manual(1);
  };
  $("sweepSplit").onclick = () => {
    if (timer !== null) {
      stop();
      return;
    }
    manual(0);
    $("sweepSplit").textContent = "Ⅱ 暂停";
    let i = 0;
    timer = setInterval(() => {
      split = (1 - Math.cos((++i * Math.PI) / 160)) / 2;
      update();
      if (i === 160) stop();
    }, 40);
  };
}
function driftCSV() {
  const rows = [
    [
      "power_W",
      "lower_fraction",
      "upper_W",
      "lower_W",
      "x_um",
      "y_um",
      "peak_C",
      "selected",
      "closest_to_zero",
    ],
  ];
  for (const f of [
    ...new Set([...Array.from({ length: 101 }, (_, i) => i / 100), split, autoFraction()]),
  ].sort((a, b) => a - b)) {
    const r = driftReading(f);
    rows.push([driftPower, f, r.upper, r.lower, r.x, r.y, r.peak, +(f === split), +(f === autoFraction())]);
  }
  return rows;
}
function driftCard() {
  const card = document.createElement("canvas");
  card.width = 1080;
  card.height = 1920;
  const ctx = card.getContext("2d");
  function rect(x, y, w, h, col) {
    ctx.fillStyle = col;
    ctx.fillRect(x, y, w, h);
  }
  function txt(t, x, y, size, color = ink, weight = 500) {
    ctx.fillStyle = color;
    ctx.font = weight + " " + size + "px sans-serif";
    ctx.fillText(t, x, y);
  }
  rect(0, 0, 1080, 1920, "#f7fafb");
  rect(0, 0, 1080, 374, ink);
  txt("Principia", 58, 90, 54, "white", 700);
  txt("变分力学实验室    /    04", 608, 85, 32, "#b4d8d1");
  txt("力一直向下", 55, 209, 85, "white", 700);
  txt("加热能让板往上抬吗？", 55, 313, 78, "#82e9cf", 700);
  txt("左端固定 25°C     /     向下 20 N     /     加热 " + fix(driftPower, 1) + " W", 56, 463, 37, ink, 600);
  for (const [i, f, title] of [
    [0, 0, "上方加热"],
    [1, 1, "下方加热"],
  ]) {
    const y = 550 + 438 * i;
    txt("0" + (i + 1) + "    " + title, 62, y, 41, ink, 650);
    heatRaster(ctx, f, driftPower, 64, y + 42, 560);
    const a = tipAt(f)[1];
    txt("竖向位移", 694, y + 90, 32, mut);
    txt(signed(a) + " μm", 688, y + 167, 55, a > 0 ? te : "#b2411d", 700);
    txt(Math.abs(a) < 0.0005 ? "回到原高" : a > 0 ? "↑ 向上" : "↓ 向下", 697, y + 259, 43, ink, 600);
  }
  rect(61, 930, 948, 2, "#d1e0e5");
  driftRamp(ctx, 190, 1378, 600, 18);
  txt("25°C", 66, 1399, 32, mut);
  txt("95°C", 818, 1399, 32, mut);
  rect(0, 1460, 1080, 460, ink);
  const z = autoFraction(),
    [x, y] = tipAt(z);
  txt(
    Math.abs(y) < 1e-8 ? "竖向归零，下方分到 " + fix(z * 100, 2) + "%" : "功率不足，竖向位移无法归零",
    56,
    1571,
    57,
    "#82e9cf",
    700,
  );
  txt(
    Math.abs(y) < 1e-8 ? "水平仍向右移动 " + fix(x, 2) + " μm" : "最接近零时仍下沉 " + fix(-y, 3) + " μm",
    56,
    1664,
    50,
    "white",
    650,
  );
  txt("二维线性热弹性仿真   ·   板长 120 mm   ·   厚 4 mm", 58, 1778, 32, "#c0d7df");
  txt("温度按原轮廓显示，位移取加载区平均值。", 58, 1840, 31, "#c0d7df");
  return card;
}
