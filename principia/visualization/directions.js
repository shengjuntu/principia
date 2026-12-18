// Two solved basis loads yield the exact in-plane response of a fixed linear design.
let angle = 90,
  amount = 25;
const curveColors = ["#314e85", "#007769"];
function pairCases() {
  return [data.cases["bracket-" + amount], data.joint["joint-" + amount]];
}
function microns(d, deg) {
  const a = (deg * Math.PI) / 180,
    u = Math.cos(a),
    v = Math.sin(a),
    M = d.directional.matrix_Nmm;
  return ((M[0][0] * u * u + 2 * M[0][1] * u * v + M[1][1] * v * v) * 1000) / d.model.load;
}
function comparisonText(deg) {
  const [a, b] = pairCases().map((d) => microns(d, deg)),
    change = 100 * (b / a - 1);
  return Math.abs(change) < 0.005
    ? "两方案几乎相同"
    : "双工况方案" + (change > 0 ? "多" : "少") + "变形 " + fix(Math.abs(change), 2) + "%";
}
function angleLabel(v) {
  return (
    { "-90": "水平向左", 0: "竖直向下", 90: "水平向右" }[v] ||
    (v > 0 ? "向右" : "向左") + "偏 " + Math.abs(v) + "°"
  );
}
const panelCache = new Map();
function materialBitmap(d, i) {
  const id = amount + "-" + i;
  if (panelCache.has(id)) return panelCache.get(id);
  const bitmap = document.createElement("canvas");
  const nx = d.model.nx,
    ny = d.model.ny;
  bitmap.width = nx;
  bitmap.height = ny;
  const pixels = bitmap.getContext("2d"),
    im = pixels.createImageData(nx, ny);
  const cells = i === 0 ? atob(d.frames).slice(-d.cells) : atob(d.last);
  const dark = i === 0 ? [35, 63, 112] : [0, 91, 80];
  pairCases()[0].active.forEach((j, k) => {
    const p = ((ny - 1 - Math.floor(j / nx)) * nx + (j % nx)) * 4,
      t = cells.charCodeAt(k) / 255;
    for (let n = 0; n < 3; n++) im.data[p + n] = (n === 0 ? 234 : 241) * (1 - t) + dark[n] * t;
    im.data[p + 3] = 255;
  });
  pixels.putImageData(im, 0, 0);
  panelCache.set(id, bitmap);
  return bitmap;
}
function bracket(ctx, i, x, y, L, theta) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(L / 200, L / 200);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(materialBitmap(pairCases()[i], i), 0, 0, 200, 200);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#667d91";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(80, 0);
  ctx.lineTo(80, 120);
  ctx.lineTo(200, 120);
  ctx.lineTo(200, 200);
  ctx.lineTo(0, 200);
  ctx.closePath();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = ink;
  ctx.fillRect(0, -3, 80, 3);
  for (let t = 0; t < 80; t += 7) {
    ctx.beginPath();
    ctx.moveTo(t, -3);
    ctx.lineTo(t - 5, -10);
    ctx.stroke();
  }
  ctx.translate(200, 160);
  ctx.rotate((-theta * Math.PI) / 180);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.4;
  ctx.fillStyle = "#de5226";
  ctx.beginPath();
  ctx.moveTo(-3, 0);
  ctx.lineTo(-3, 36);
  ctx.lineTo(-10, 36);
  ctx.lineTo(0, 55);
  ctx.lineTo(10, 36);
  ctx.lineTo(3, 36);
  ctx.lineTo(3, 0);
  ctx.closePath();
  ctx.stroke();
  ctx.fill();
  ctx.beginPath();
  ctx.arc(0, 0, 5, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fill();
  ctx.restore();
}
function drawComparison() {
  let compact = W < 520;
  const size = Math.min(0.342 * W, (H - (compact ? 122 : 166)) * 0.91),
    top = (H - size) / 2 - 5;
  line(W / 2, 24, W / 2, H - 26, "#dbe6e8", 1);
  pairCases().forEach((d, i) => {
    let cx = W * (0.25 + i * 0.5);
    label(
      ["只按竖直力设计", "兼顾竖直和水平力"][i],
      cx,
      compact ? 22 : 30,
      compact ? 13 : 16,
      curveColors[i],
      "center",
      650,
    );
    bracket(c, i, cx - 0.6 * size, top, size, angle);
    label(
      fix(microns(d, angle), 2) + " μm",
      cx,
      H - (compact ? 47 : 54),
      compact ? 19 : 25,
      curveColors[i],
      "center",
      700,
    );
  });
  label(
    amount + "% 用料   ·   20 N " + angleLabel(angle) + "   ·   沿受力方向的位移",
    W / 2,
    H - 18,
    compact ? 11 : 13,
    ink,
  );
  drawSweep();
}
function drawSweep() {
  init($("sweep"));
  const margin = 36,
    edge = W - 15,
    top = 10,
    bottom = H - 24;
  const xx = (t) => margin + ((t + 90) * (edge - margin)) / 180;
  const cases = pairCases();
  const max =
    Math.ceil(Math.max(...cases.map((d) => (1000 * d.directional.worst_compliance) / d.model.load)) / 10) *
    10;
  const yy = (v) => bottom - (v * (bottom - top)) / max;
  for (const v of [0, max / 2, max]) {
    line(margin, yy(v), edge, yy(v), "#dfe8eb", 1, [3, 3]);
    label(v, margin - 6, yy(v), 11, mut, "right");
  }
  for (const v of [-90, 0, 90]) label(v + "°", xx(v), H - 8, 11, mut);
  line(xx(angle), top, xx(angle), bottom, coral, 1.3);
  cases.forEach((d, i) => {
    c.beginPath();
    c.strokeStyle = curveColors[i];
    c.lineWidth = 2.6;
    if (i === 0) c.setLineDash([6, 3]);
    for (let j = -90; j <= 90; j++) c.lineTo(xx(j), yy(microns(d, j)));
    c.stroke();
    c.setLineDash([]);
    dot(xx(angle), yy(microns(d, angle)), 4, curveColors[i]);
  });
}
function setAngle(v) {
  angle = Math.min(90, Math.max(-90, Math.round(v)));
  update();
}
function updateComparison() {
  $("angle").value = angle;
  $("degrees").textContent = angle + "°";
  $("delta").textContent = comparisonText(angle);
  $("dir").textContent = angleLabel(angle);
  $("delta").style.color = microns(pairCases()[0], angle) >= microns(pairCases()[1], angle) ? te : "#a04021";
  for (const el of document.querySelectorAll("#quick button")) {
    const on = +el.dataset.key === angle;
    el.setAttribute("aria-pressed", on);
    el.classList.toggle("on", on);
  }
}
function mountComparison() {
  $("size").textContent = "60 × 60　/　4,850 自由度";
  $("controls").innerHTML =
    '<button id="swing" class="primary">▶ 扫描</button><input id="angle" aria-label="试验载荷角度" type="range" min="-90" max="90" value="' +
    angle +
    '"><b id="degrees" style="min-width:45px;text-align:right"></b>';
  $("side").innerHTML =
    "<h3>材料体积分数</h3>" +
    buttons(
      "mass",
      [
        ["25%", 25],
        ["40%", 40],
        ["55%", 55],
      ],
      amount,
    ) +
    "<h3>试验载荷 · 20 N</h3>" +
    buttons(
      "quick",
      [
        ["← 左", -90],
        ["↓ 下", 0],
        ["↘ 斜", 45],
        ["→ 右", 90],
      ],
      angle,
    ) +
    '<div class="small" id="dir"></div><div id="delta" style="font-size:21px;font-weight:650;margin:3px 0 17px"></div><hr><h3>方向与位移　<span class="small">μm</span></h3>' +
    '<canvas id="sweep" style="height:145px;cursor:crosshair" aria-label="方向与位移曲线"></canvas>' +
    '<div class="row small" style="margin-top:7px"><span style="color:#314e85">┄ 单工况</span><span style="color:#007769">━ 双工况</span></div>' +
    "<hr><h3>最容易变形的方向</h3>" +
    pairCases()
      .map((d, i) =>
        pair(
          ["单工况", "双工况"][i],
          fix(d.directional.worst_angle_deg, 1) +
            "°　" +
            fix((d.directional.worst_compliance * 1000) / d.model.load, 2) +
            " μm",
        ),
      )
      .join("");
  $("notes").innerHTML =
    note(
      "为什么有两种结构？",
      "左图只考虑向下的力。右图把向下和向右分成两次独立试验，各占一半权重。两者材料等量，顶端固定。深色区域表示材料相对集中。",
    ) +
    note(
      "转动箭头，看看哪种变形小",
      "0° 向下，正角度偏右，负角度偏左。两种结构均已定型，拖动滑块时只改变受力方向。曲线由两组基础载荷的线弹性解计算，显示加载区沿力方向的加权位移。",
    );
  bind("mass", (n) => {
    amount = +n;
    mount();
  });
  bind("quick", (n) => {
    stop();
    setAngle(+n);
  });
  $("angle").oninput = (e) => {
    stop();
    setAngle(+e.target.value);
  };
  $("sweep").onclick = (e) => {
    stop();
    setAngle((180 * (e.offsetX - 36)) / ($("sweep").clientWidth - 51) - 90);
  };
  $("swing").onclick = () => {
    if (timer !== null) {
      stop();
      return;
    }
    if (angle === 90) setAngle(-90);
    $("swing").textContent = "Ⅱ 暂停";
    timer = setInterval(() => {
      setAngle(angle + 1);
      if (angle >= 90) stop();
    }, 45);
  };
}
function directionCard() {
  const out = document.createElement("canvas");
  out.width = 1080;
  out.height = 1920;
  const ctx = out.getContext("2d");
  function box(x, y, w, h, color) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }
  function type(str, x, y, size, color, weight = 500, font = "sans-serif") {
    ctx.fillStyle = color;
    ctx.font = weight + " " + size + "px " + font;
    ctx.fillText(str, x, y);
  }
  box(0, 0, 1080, 1920, "#f8fafb");
  box(0, 0, 1080, 371, ink);
  type("Principia", 64, 87, 53, "white", 700, "Georgia, serif");
  type("变分力学实验室    /    02", 610, 84, 31, "#b7d6d3");
  type("支架没换，力转了个弯", 60, 213, 78, "white", 700);
  type("哪一个变形更小？", 60, 317, 76, "#80e5cb", 700);
  type("同样用料 " + amount + "%    /    20 N    /    " + angleLabel(angle), 64, 458, 41, ink, 600);
  pairCases().forEach((d, i) => {
    let y = 532 + 469 * i;
    bracket(ctx, i, 62, y, 355, angle);
    type(["只按竖直力设计", "兼顾竖直和水平力"][i], 555, y + 75, 42, curveColors[i], 700);
    type(fix(microns(d, angle), 2), 548, y + 216, 97, curveColors[i], 700);
    type("沿力方向的位移（微米）", 555, y + 298, 31, mut);
  });
  box(65, 942, 930, 3, "#d9e5e6");
  box(0, 1438, 1080, 482, ink);
  type("相对只按竖直力设计的支架", 65, 1534, 38, "white");
  type(comparisonText(angle), 62, 1640, 65, "#80e5cb", 700);
  type("双工况设计分别考虑竖直和水平力，各占一半权重。", 65, 1752, 32, "#dcecef");
  type("二维线弹性仿真   ·   60 × 60 网格   ·   结果限于图示模型", 65, 1825, 29, "#b9d1da");
  return out;
}
