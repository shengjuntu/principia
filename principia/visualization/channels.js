// Dimensionless solutions scale linearly in flow rate. Power scales quadratically.
let pipeLength = "long",
  pipeNy = 48,
  pipeRate = 1,
  pipeMode = "speed",
  pipeTime = 0.28;
const lengths = [
  ["短 · 1.08", "short"],
  ["中 · 1.50", "medium"],
  ["长 · 2.00", "long"],
];
const pipeScale = {
  speed: ["#10283f", "#105e88", "#0a9f9d", "#78d3ac", "#ffdd84", "#fa914b"],
  pressure: ["#204f9d", "#4ab6ca", "#eaf1ef", "#f1ab64", "#ae3c2c"],
  rho: ["#152d43", "#3f7393", "#a0edce"],
};
const pipeCache = new WeakMap();
function channel(which, n = pipeNy, key = pipeLength) {
  return data.channels[key + "-" + n + "-" + which];
}
function pipePower(f) {
  return f.power_nw * pipeRate * pipeRate;
}
function saving(n = pipeNy) {
  return 100 * (1 - channel("joined", n).power_nw / channel("parallel", n).power_nw);
}
function pipeField(f, mode) {
  let cache = pipeCache.get(f);
  if (!cache) {
    cache = {};
    pipeCache.set(f, cache);
  }
  if (cache[mode]) return cache[mode];
  const { nx, ny } = f.model,
    im = document.createElement("canvas");
  im.width = nx;
  im.height = ny;
  const pen = im.getContext("2d"),
    buf = pen.createImageData(nx, ny);
  const palette = pipeScale[mode].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  f[mode].forEach((z, i) => {
    const v = mode === "speed" ? z / 6 : mode === "pressure" ? 0.5 + z / 210 : z;
    const k = Math.max(0, Math.min(0.999999, v)) * (palette.length - 1),
      j = Math.floor(k);
    const q = 4 * ((ny - 1 - Math.floor(i / nx)) * nx + (i % nx));
    for (let b = 0; b < 3; b++) buf.data[q + b] = palette[j][b] * (1 - k + j) + palette[j + 1][b] * (k - j);
    buf.data[q + 3] = 255;
  });
  pen.putImageData(buf, 0, 0);
  cache[mode] = im;
  return im;
}
function channelPicture(ctx, f, x, y, w, mode, t) {
  const h = (w * f.model.height_mm) / f.model.width_mm;
  ctx.save();
  ctx.translate(x, y);
  ctx.imageSmoothingEnabled = mode !== "rho";
  ctx.drawImage(pipeField(f, mode), 0, 0, w, h);
  ctx.strokeStyle = "#17344955";
  ctx.strokeRect(0, 0, w, h);
  for (const center of [0.25, 0.75]) {
    const portW = Math.max(3, w / 110);
    ctx.fillStyle = "#018078";
    ctx.fillRect(-portW, (center - 1 / 12) * h, portW, h / 6);
    ctx.fillStyle = "#ee9149";
    ctx.fillRect(w, (center - 1 / 12) * h, portW, h / 6);
  }
  if (mode !== "rho") {
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    ctx.clip();
    f.lines.forEach((path, i) => {
      const dx = w / (path.length - 1);
      ctx.beginPath();
      path.forEach(([v], j) => {
        if (j) ctx.lineTo(j * dx, (1 - v) * h);
        else ctx.moveTo(0, (1 - v) * h);
      });
      ctx.strokeStyle = mode === "speed" ? "#ffffffe0" : "#142b4977";
      ctx.lineWidth = Math.max(0.7, w / 620);
      ctx.stroke();
      const gap = 0.235;
      for (let time = (t + 0.061 * i) % gap; time < path[path.length - 1][1]; time += gap) {
        let j = 1;
        while (j < path.length - 1 && path[j][1] < time) j++;
        const [a, u] = path[j - 1],
          [b, v] = path[j],
          r = (time - u) / (v - u);
        ctx.beginPath();
        ctx.arc((j - 1 + r) * dx, (1 - a - r * (b - a)) * h, Math.max(1.6, w / 168), 0, 2 * Math.PI);
        ctx.fillStyle = mode === "speed" ? "white" : "#102838";
        ctx.fill();
        ctx.strokeStyle = "#10283899";
        ctx.lineWidth = Math.max(0.5, w / 750);
        ctx.stroke();
      }
    });
  }
  ctx.restore();
}
function channelLegend(ctx, x, y, w, h, mode) {
  const colors = pipeScale[mode],
    g = ctx.createLinearGradient(x, 0, x + w, 0);
  colors.forEach((v, i) => g.addColorStop(i / (colors.length - 1), v));
  ctx.fillStyle = g;
  ctx.fillRect(x, y, w, h);
}
function drawChannels() {
  const compact = W < 485,
    slot = (H - 63) / 2;
  const a = channel("parallel"),
    b = channel("joined");
  const bw = Math.min(W - (compact ? 40 : 96), (slot - 52) * a.model.width_mm);
  const x = (W - bw) / 2,
    bh = bw / a.model.width_mm;
  [a, b].forEach((f, i) => {
    const y = slot * i + (slot - bh) / 2 + 18;
    const lx = Math.min(x, compact ? 14 : 42);
    label(i ? "B    中间汇合" : "A    平行直通", lx, y - 22, compact ? 13 : 15, ink, "left", 650);
    label(fix(pipePower(f), 2) + " nW", W - lx, y - 22, compact ? 14 : 17, i ? te : ink, "right", 700);
    channelPicture(c, f, x, y, bw, pipeMode, pipeTime);
    if (i === 0) line(lx, slot + 2, W - lx, slot + 2, "#dbe6ed");
  });
  const sw = Math.min(W * 0.46, 268),
    l = (W - sw) / 2;
  channelLegend(c, l, H - 49, sw, 8, pipeMode);
  const hi =
    pipeMode === "speed" ? fix(6 * pipeRate, 1) : pipeMode === "pressure" ? fix(105 * pipeRate, 1) : "1";
  label(pipeMode === "pressure" ? "−" + hi : "0", l - 8, H - 45, 12, mut, "right");
  label(hi, l + sw + 8, H - 45, 12, mut, "left");
  label(
    pipeMode === "speed"
      ? "速度 · mm/s    /    白点沿流线移动"
      : pipeMode === "pressure"
        ? "相对压力 · Pa    /    全域均值为零"
        : "流体占比    /    亮色更易通流",
    W / 2,
    H - 17,
    compact ? 11 : 13,
    mut,
  );
}
function updateChannels() {
  const a = channel("parallel"),
    b = channel("joined"),
    s = saving();
  $("size").textContent = a.model.nx + " × " + pipeNy + " 网格";
  $("pipeLabel").textContent = fix(pipeRate, 2) + " μL/s";
  $("pSave").textContent = fix(Math.abs(s), 1) + "%";
  $("pChange").textContent = s >= 0 ? "汇合后泵功降低" : "汇合后泵功增加";
  $("pSave").style.color = s >= 0 ? te : "#bc4a24";
  $("pDropA").textContent = fix(a.effective_drop_pa * pipeRate, 2) + " Pa";
  $("pDropB").textContent = fix(b.effective_drop_pa * pipeRate, 2) + " Pa";
  $("pipeRows").innerHTML = [24, 36, 48]
    .map(
      (n) =>
        '<tr class="' +
        (pipeNy === n ? "chosen" : "") +
        '"><td><button class="pickRow" data-key="' +
        n +
        '" aria-pressed="' +
        (pipeNy === n) +
        '">' +
        channel("parallel", n).model.nx +
        " × " +
        n +
        "</button></td><td>" +
        fix(pipePower(channel("parallel", n)), 1) +
        "</td><td>" +
        fix(pipePower(channel("joined", n)), 1) +
        "</td><td>" +
        signed(-saving(n), 1) +
        "%</td></tr>",
    )
    .join("");
  $("pipeMessage").textContent =
    pipeLength === "short"
      ? "短通道的优劣会随网格反转。仅凭一档网格，无法判定哪种更省。"
      : "三档网格的汇合方案都更省泵功，降幅约 " +
        fix(Math.min(...[24, 36, 48].map((n) => saving(n))), 1) +
        "% 至 " +
        fix(Math.max(...[24, 36, 48].map((n) => saving(n))), 1) +
        "%。";
}
function mountChannels() {
  $("plateModes").innerHTML = buttons(
    "pipeMode",
    [
      ["速度与流线", "speed"],
      ["相对压力", "pressure"],
      ["流道布局", "rho"],
    ],
    pipeMode,
  );
  $("controls").innerHTML =
    '<label for="pipeRate">总流量</label><input id="pipeRate" type="range" min=".25" max="2" step=".05" value="' +
    pipeRate +
    '"><b id="pipeLabel"></b><button id="pipePlay">▶ 流线</button>';
  $("pipePlay").hidden = pipeMode === "rho";
  $("side").innerHTML =
    "<h3>通道长度 · mm</h3>" +
    buttons("pipeLength", lengths, pipeLength) +
    '<span class="small" id="pChange"></span><div class="metric" id="pSave"></div>' +
    pair("A　等效压降", '<span id="pDropA"></span>') +
    pair("B　等效压降", '<span id="pDropB"></span>') +
    '<hr><h3>换个网格，结论还成立吗？</h3><p class="small">点击网格切换。A、B 两列均为泵功，单位 nW。</p>' +
    '<table><thead><tr><th>网格</th><th>A</th><th>B</th><th>B 相对 A</th></tr></thead><tbody id="pipeRows"></tbody></table><p id="pipeMessage"></p>';
  $("notes").innerHTML =
    note(
      "为什么绕一点反而可能省力？",
      "两对进出口各通过一半流量。汇合要付出转弯的代价，但中段更宽，黏性损耗可能更小。通道越长，宽通道带来的好处越明显。",
    ) +
    note(
      "怎样保证比较公平？",
      "同一长度下，两种初始布局分别优化，流体面积占比都为 1/3。这里比较二维稳态低速流的液压功。深色阻力区仍可微量渗流，未计泵效率和实际管壁的三维效应。",
    );
  bind("pipeMode", (v) => {
    pipeMode = v;
    mount();
  });
  bind("pipeLength", (v) => {
    pipeLength = v;
    mount();
  });
  bind("pipeRows", (v) => {
    pipeNy = +v;
    update();
  });
  $("pipeRate").oninput = (e) => {
    pipeRate = +e.target.value;
    update();
  };
  $("pipePlay").onclick = () => {
    if (timer !== null) {
      stop();
      return;
    }
    $("pipePlay").textContent = "Ⅱ 暂停";
    let last = performance.now();
    timer = setInterval(() => {
      const next = performance.now();
      pipeTime += (next - last) * 0.00024 * pipeRate;
      last = next;
      draw();
    }, 40);
  };
}
function channelsCSV() {
  const rows = [
    [
      "length_mm",
      "nx",
      "ny",
      "start",
      "flow_ul_s",
      "fraction",
      "power_nW",
      "effective_drop_Pa",
      "viscous_nW",
      "drag_nW",
      "steps",
      "stop",
      "joined_vs_parallel_pct",
    ],
  ];
  for (const [_, key] of lengths)
    for (const n of [24, 36, 48])
      for (const mode of ["parallel", "joined"]) {
        const f = channel(mode, n, key);
        rows.push([
          f.model.width_mm,
          f.model.nx,
          n,
          mode,
          pipeRate,
          f.fraction,
          pipePower(f),
          f.effective_drop_pa * pipeRate,
          f.viscous_nw * pipeRate ** 2,
          f.porous_nw * pipeRate ** 2,
          f.iterations,
          f.stop,
          100 * (channel("joined", n, key).power_nw / channel("parallel", n, key).power_nw - 1),
        ]);
      }
  return rows;
}
function channelsCard() {
  const out = document.createElement("canvas");
  out.width = 1080;
  out.height = 1920;
  const ctx = out.getContext("2d"),
    a = channel("parallel"),
    b = channel("joined"),
    s = saving();
  function rect(x, y, w, h, col) {
    ctx.fillStyle = col;
    ctx.fillRect(x, y, w, h);
  }
  function txt(t, x, y, size, col = ink, weight = 500, align = "left") {
    ctx.fillStyle = col;
    ctx.font = weight + " " + size + "px sans-serif";
    ctx.textAlign = align;
    ctx.fillText(t, x, y);
  }
  rect(0, 0, 1080, 1920, "#f7fafb");
  rect(0, 0, 1080, 338, ink);
  txt("Principia", 61, 85, 54, "white", 700);
  txt("变分力学实验室   /   05", 1014, 80, 33, "#b4d8d1", 500, "right");
  txt("两条流道合成一条，", 53, 191, 74, "white", 700);
  txt("泵能省多少力？", 53, 286, 78, "#82e9cf", 700);
  txt(
    "长度 " + fix(a.model.width_mm, 2) + " mm    /    流体占比 1/3    /    " + fix(pipeRate, 2) + " μL/s",
    58,
    423,
    38,
    ink,
    600,
  );
  const w = 386 * a.model.width_mm;
  [a, b].forEach((f, i) => {
    const top = 506 + i * 486;
    txt(i ? "B    中间汇合" : "A    平行直通", 64, top, 40, ink, 650);
    txt(fix(pipePower(f), 2) + " nW", 1010, top, 47, i ? te : ink, 700, "right");
    channelPicture(ctx, f, (1080 - w) / 2, top + 29, w, "speed", 0.28);
  });
  channelLegend(ctx, 177, 1460, 565, 16, "speed");
  txt("0", 123, 1478, 30, mut);
  txt(fix(6 * pipeRate, 1) + " mm/s", 766, 1478, 30, mut);
  rect(0, 1529, 1080, 391, ink);
  txt("汇合后泵功" + (s >= 0 ? "降低 " : "增加 ") + fix(Math.abs(s), 1) + "%", 56, 1644, 67, "#82e9cf", 700);
  txt(
    pipeLength === "short" ? "换网格后，两个方案的排名会反转。" : "三档网格下，汇合方案的泵功都更低。",
    59,
    1732,
    42,
    "white",
    650,
  );
  txt(
    "二维稳态流动仿真    /    " + a.model.nx + " × " + pipeNy + " 网格    /    忽略惯性和泵效率",
    60,
    1841,
    31,
    "#c0d7df",
  );
  return out;
}
