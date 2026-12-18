// The ten material layouts are fixed. The linear heat equation scales with watts.
let plateMethod = "mma",
  heatPct = 75,
  watts = 6,
  plateMode = "temperature";
const plateWeights = [0, 25, 50, 75, 100];
function plateAt(p = heatPct, method = plateMethod) {
  return data.plates[method + "-" + p];
}
function plateTemp(d, t = d.source_c) {
  return d.thermal.sink_c + ((t - d.thermal.sink_c) * watts) / d.thermal.power_w;
}
const metalColor = [6, 91, 92],
  degreesPalette = [
    [33, 70, 139],
    [28, 140, 183],
    [52, 194, 163],
    [251, 204, 82],
    [241, 110, 45],
    [208, 55, 40],
    [180, 34, 57],
    [148, 26, 71],
    [115, 21, 80],
    [81, 19, 77],
    [46, 11, 57],
  ];
function plateColor(t) {
  const k = Math.max(0, Math.min(0.999999, (t - 25) / 150)) * (degreesPalette.length - 1);
  const j = Math.floor(k);
  return degreesPalette[j].map((v, n) => v + (degreesPalette[j + 1][n] - v) * (k - j));
}
function plateBitmap(d, mode) {
  const { nx, ny } = d.model,
    im = document.createElement("canvas");
  im.width = nx;
  im.height = ny;
  const brush = im.getContext("2d"),
    buf = brush.createImageData(nx, ny);
  d.density.forEach((rho, i) => {
    const row = Math.floor(i / nx),
      col = i % nx;
    const j = row * (nx + 1) + col;
    const temp = (d.T[j] + d.T[j + 1] + d.T[j + nx + 1] + d.T[j + nx + 2]) / 4;
    const rgb = mode === "material" ? metalColor : plateColor(plateTemp(d, temp));
    const a = mode === "material" ? rho : Math.pow(rho, 0.7);
    const idx = ((ny - row - 1) * nx + col) * 4;
    for (let k = 0; k < 3; k++) buf.data[idx + k] = (1 - a) * [235, 241, 243][k] + a * rgb[k];
    buf.data[idx + 3] = 255;
  });
  brush.putImageData(buf, 0, 0);
  return im;
}
function platePicture(ctx, d, x, y, width, mode) {
  const { nx, ny } = d.model,
    unit = width / nx,
    hh = unit * ny;
  ctx.save();
  ctx.translate(x, y);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(plateBitmap(d, mode), 0, 0, width, hh);
  ctx.strokeStyle = "#8296a3";
  ctx.lineWidth = 1;
  ctx.strokeRect(0, 0, width, hh);
  ctx.fillStyle = "#235b9b";
  ctx.fillRect(-6, 0, 6, hh);
  ctx.fillStyle = "#d55027";
  ctx.fillRect(width, (hh * 5) / 12, 7, hh / 6);
  if (mode === "flux") {
    const max = Math.max(...d.flux.map(([a, b]) => Math.hypot(a, b)));
    for (let row = 1; row < ny; row += 2)
      for (let col = 1; col < nx; col += 2) {
        let idx = row * nx + col;
        const [qx, qy] = d.flux[idx],
          v = Math.hypot(qx, qy) / max;
        if (v < 0.015 || d.density[idx] < 0.12) continue;
        ctx.save();
        ctx.translate((col + 0.5) * unit, (ny - row - 0.5) * unit);
        ctx.rotate(Math.atan2(-qy, qx));
        const a = unit * (0.52 + 1.35 * Math.sqrt(v));
        ctx.beginPath();
        ctx.moveTo(-a * 0.5, 0);
        ctx.lineTo(a * 0.5, 0);
        ctx.lineTo(a * 0.12, -a * 0.29);
        ctx.moveTo(a * 0.5, 0);
        ctx.lineTo(a * 0.12, a * 0.29);
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.strokeStyle = "#102838aa";
        ctx.lineWidth = Math.max(2, unit * 0.31);
        ctx.stroke();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = Math.max(1, unit * 0.15);
        ctx.stroke();
        ctx.restore();
      }
  }
  ctx.restore();
}
function drawPlate() {
  const d = plateAt(),
    compact = W < 505,
    bw = Math.min(W - (compact ? 42 : 110), (H - 139) * 2),
    x = (W - bw) / 2,
    y = (H - bw / 2) / 2 - 12;
  label("25°C 冷端 · 固定", x - 3, y - 22, compact ? 11 : 13, "#285581", "left", 600);
  label(watts + " W 热源 · 20 N ↓", W - x + 4, y - 22, compact ? 11 : 13, "#b64c25", "right", 600);
  platePicture(c, d, x, y, bw, plateMode);
  const ly = y + bw / 2 + 33,
    sw = Math.min(0.57 * W, 300),
    left = (W - sw) / 2;
  const cols =
    plateMode === "material"
      ? ["#ebf1f3", "rgb(6,91,92)"]
      : degreesPalette.map((a) => "rgb(" + a.join(",") + ")");
  const g = c.createLinearGradient(left, 0, left + sw, 0);
  cols.forEach((col, i) => g.addColorStop(i / (cols.length - 1), col));
  c.fillStyle = g;
  c.fillRect(left, ly, sw, 8);
  label(plateMode === "material" ? "0" : "25°C", left - 8, ly + 4, 12, mut, "right");
  label(plateMode === "material" ? "1" : "175°C", left + sw + 8, ly + 4, 12, mut, "left");
  if (plateMode !== "material") label("100°C", W / 2, ly - 10, 11, mut);
  const desc =
    plateMode === "material"
      ? "相对密度 · 深色区域材料更多"
      : plateMode === "flux"
        ? "白箭头为局部热流方向 · 浅色表示低密度"
        : "温度按单元角点平均 · 浅色表示低密度";
  label(desc, W / 2, ly + 31, compact ? 11 : 13, mut);
}
function changePlateWeight(p) {
  heatPct = p;
  mount();
}
function updatePlate() {
  const d = plateAt();
  $("pWatts").textContent = watts + " W";
  $("source").textContent = fix(plateTemp(d), 2);
  $("deflect").textContent = fix(d.weighted_displacement_mm * 1000, 3);
  $("maxT").textContent = fix(plateTemp(d, d.peak_c), 2) + " °C";
  $("cold").textContent = fix((d.extracted_W * watts) / d.thermal.power_w, 2) + " W";
  $("plateRows").innerHTML = plateWeights
    .map((p) => {
      const r = plateAt(p);
      return (
        '<tr class="' +
        (p === heatPct ? "chosen" : "") +
        '"><td><button class="pickRow" data-key="' +
        p +
        '" aria-pressed="' +
        (p === heatPct) +
        '">' +
        p +
        "%</button></td><td>" +
        fix(plateTemp(r), 2) +
        "</td><td>" +
        fix(r.weighted_displacement_mm * 1000, 3) +
        "</td></tr>"
      );
    })
    .join("");
}
function mountPlate() {
  const d = plateAt();
  $("size").textContent = "48 × 24　/　材料 40%";
  $("controls").innerHTML =
    '<label for="power">发热功率</label><input id="power" type="range" min="1" max="12" step=".5" value="' +
    watts +
    '"><b id="pWatts" style="min-width:52px"></b><button id="resetPower">恢复 6 W</button>';
  $("side").innerHTML =
    "<h3>导热目标权重</h3>" +
    buttons(
      "weight",
      plateWeights.map((p) => [p + "%", p]),
      heatPct,
    ) +
    '<div class="plateMetrics"><div><span class="small">热源均温 · °C</span><strong id="source"></strong></div><div><span class="small">受力位移 · μm</span><strong id="deflect"></strong></div></div>' +
    pair("最高节点温度", '<span id="maxT"></span>') +
    pair("冷端导出功率", '<span id="cold"></span>') +
    '<hr><div class="row"><h3>优化器</h3><span class="small">' +
    d.iterations +
    " 次迭代 · " +
    (d.stop === "change" ? "达到阈值" : "达到上限") +
    "</span></div>" +
    buttons(
      "method",
      [
        ["MMA", "mma"],
        ["OC", "oc"],
      ],
      plateMethod,
    ) +
    '<table><thead><tr><th>导热权重</th><th>均温 / °C</th><th>位移 / μm</th></tr></thead><tbody id="plateRows"></tbody></table>';
  $("notes").innerHTML =
    note(
      "材料都去哪了？",
      "固定左端并维持 25°C，右端同时发热和承受向下的力。选 0% 看只追求刚度的布局，选 100% 看只追求导热的布局。各档材料总量相同。",
    ) +
    note(
      "两个目标怎样配合？",
      "各自除以全实心板的柔度，再按权重相加。调节功率时，温升按稳态导热方程线性缩放，布局保持不变。模型未计入热膨胀、空气对流和材料失效。",
    );
  $("plateModes").innerHTML = buttons(
    "field",
    [
      ["温度分布", "temperature"],
      ["热流方向", "flux"],
      ["材料分布", "material"],
    ],
    plateMode,
  );
  bind("field", (key) => {
    plateMode = key;
    mount();
  });
  bind("weight", (n) => changePlateWeight(+n));
  bind("plateRows", (n) => changePlateWeight(+n));
  bind("method", (key) => {
    plateMethod = key;
    mount();
  });
  $("power").oninput = (e) => {
    watts = +e.target.value;
    update();
  };
  $("resetPower").onclick = () => {
    watts = 6;
    $("power").value = watts;
    update();
  };
}
function plateCSV() {
  return [
    [
      "optimizer",
      "thermal_weight",
      "volume_fraction",
      "power_W",
      "source_C",
      "peak_C",
      "displacement_um",
      "resistance_K_W",
      "iterations",
      "stop",
    ],
    ...["mma", "oc"].flatMap((key) =>
      plateWeights.map((p) => {
        const d = plateAt(p, key);
        return [
          key,
          p / 100,
          d.fraction,
          watts,
          plateTemp(d),
          plateTemp(d, d.peak_c),
          d.weighted_displacement_mm * 1000,
          d.resistance_K_W,
          d.iterations,
          d.stop,
        ];
      }),
    ),
  ];
}
function plateCard() {
  const card = document.createElement("canvas");
  card.width = 1080;
  card.height = 1920;
  const ctx = card.getContext("2d");
  function rect(x, y, w, h, col) {
    ctx.fillStyle = col;
    ctx.fillRect(x, y, w, h);
  }
  function txt(t, x, y, size, color, weight = 500, font = "sans-serif") {
    ctx.fillStyle = color;
    ctx.font = weight + " " + size + "px " + font;
    ctx.fillText(t, x, y);
  }
  const p = heatPct || 100,
    ds = [plateAt(0), plateAt(p)];
  rect(0, 0, 1080, 1920, "#f7fafb");
  rect(0, 0, 1080, 373, ink);
  txt("Principia", 63, 88, 52, "white", 700, "Georgia, serif");
  txt("变分力学实验室    /    03", 607, 86, 32, "#b4d8d1");
  txt("一块板，两份工作", 60, 205, 83, "white", 700);
  txt("既要散热，又要承重", 60, 314, 79, "#82e9cf", 700);
  txt("用料 40%    /    发热 " + watts + " W    /    向下受力 20 N", 61, 464, 38, ink, 600);
  ds.forEach((d, i) => {
    const y = 550 + 438 * i;
    txt(
      i === 0 ? "01   只考虑刚度" : p === 100 ? "02   只考虑导热" : "02   导热权重 " + p + "%",
      68,
      y,
      40,
      i === 0 ? ink : te,
      700,
    );
    platePicture(ctx, d, 70, y + 45, 566, "temperature");
    txt("热源均温", 710, y + 85, 30, mut);
    txt(fix(plateTemp(d), 2) + "°C", 706, y + 151, 56, "#b74a26", 700);
    txt("受力位移", 710, y + 236, 30, mut);
    txt(fix(d.weighted_displacement_mm * 1000, 2) + " μm", 706, y + 304, 54, ink, 700);
  });
  rect(65, 931, 949, 2, "#d1e0e5");
  const end = 175;
  const ramp = ctx.createLinearGradient(177, 0, 790, 0);
  degreesPalette.forEach((v, i) =>
    ramp.addColorStop(i / (degreesPalette.length - 1), "rgb(" + v.join(",") + ")"),
  );
  rect(177, 1388, 613, 18, ramp);
  txt("25°C", 66, 1407, 31, mut);
  txt("100°C", 437, 1372, 27, mut);
  txt(end + "°C", 821, 1407, 31, mut);
  rect(0, 1470, 1080, 450, ink);
  txt("热源降温 " + fix(plateTemp(ds[0]) - plateTemp(ds[1]), 2) + "°C", 61, 1586, 70, "#82e9cf", 700);
  txt(
    "位移变为原来的 " + fix(ds[1].weighted_displacement_mm / ds[0].weighted_displacement_mm, 2) + " 倍",
    62,
    1687,
    58,
    "white",
    600,
  );
  txt(
    "25°C 恒温冷端   ·   " + plateMethod.toUpperCase() + "   ·   二维稳态导热与线弹性仿真",
    64,
    1791,
    30,
    "#c0d7df",
  );
  txt("浅色表示低密度区域，图中轮廓为受力前的形状。", 64, 1853, 30, "#c0d7df");
  return card;
}
