/* CutOut Studio 前端逻辑：上传 -> 抠图 -> 背景替换 / 证件照 / 批量 */

const state = {
  meta: null,
  file: null,
  jobId: null,
  spec: "one_inch",
  color: "blue",
  bgKind: "transparent",
  bgOption: null,
  busy: false,
};

const $ = (id) => document.getElementById(id);

/* ------------------------------------------------------------ 通用工具 */
let toastTimer = null;
function toast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show" + (isError ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = "toast"), 3200);
}

function fmtMs(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : ms.toFixed(0) + " ms";
}

async function requestJson(url, options) {
  const res = await fetch(url, options);
  let data;
  try {
    data = await res.json();
  } catch (e) {
    throw new Error(`服务端返回异常 (HTTP ${res.status})`);
  }
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/* ------------------------------------------------------------ 初始化 */
async function init() {
  try {
    const meta = await requestJson("/api/meta");
    state.meta = meta;
    $("deviceText").textContent = "推理设备：" + meta.device;

    const modelSelect = $("modelSelect");
    modelSelect.innerHTML = "";
    meta.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = `${m.label} · ${m.device}`;
      modelSelect.appendChild(opt);
    });
    modelSelect.value = meta.default_model;
    updateModelHint();

    const specSelect = $("specSelect");
    specSelect.innerHTML = "";
    meta.specs.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.key;
      opt.textContent = `${s.label}  ${s.size} / ${s.px}px`;
      specSelect.appendChild(opt);
    });
    specSelect.value = meta.default_spec;

    buildSwatches($("solidSwatches"), meta.colors, (c) => {
      state.bgOption = c.key;
      state.bgKind = "solid";
    });
    buildGradientSwatches($("gradientSwatches"), meta.gradients);

    buildSwatches(
      $("idSwatches"),
      meta.colors.filter((c) => ["white", "blue", "red", "gray"].includes(c.key)),
      (c) => {
        state.color = c.key;
      }
    );

    $("headRatio").value = meta.default_head_ratio;
    $("headRatioOut").textContent = Number(meta.default_head_ratio).toFixed(2);
  } catch (err) {
    toast("初始化失败：" + err.message, true);
    $("deviceText").textContent = "环境未就绪";
  }
}

function buildSwatches(container, colors, onPick) {
  container.innerHTML = "";
  colors.forEach((c, i) => {
    const el = document.createElement("div");
    el.className = "swatch" + (i === 0 ? " active" : "");
    el.style.background = `rgb(${c.rgb.join(",")})`;
    el.title = c.desc || c.label;
    el.innerHTML = `<span>${c.label}</span>`;
    el.onclick = () => {
      [...container.children].forEach((n) => n.classList.remove("active"));
      el.classList.add("active");
      onPick(c);
      if (container.id === "idSwatches") state.color = c.key;
      else {
        state.bgOption = c.key;
        state.bgKind = "solid";
      }
    };
    container.appendChild(el);
  });
  if (colors.length) onPick(colors[0]);
}

function buildGradientSwatches(container, gradients) {
  container.innerHTML = "";
  gradients.forEach((g, i) => {
    const el = document.createElement("div");
    el.className = "swatch" + (i === 0 ? " active" : "");
    const [a, b] = g.colors;
    el.style.background = `linear-gradient(135deg, rgb(${a.join(",")}), rgb(${b.join(",")}))`;
    el.innerHTML = `<span>${g.label}</span>`;
    el.onclick = () => {
      [...container.children].forEach((n) => n.classList.remove("active"));
      el.classList.add("active");
      state.bgKind = "gradient";
      state.bgOption = g.key;
    };
    container.appendChild(el);
  });
}

function updateModelHint() {
  const found = state.meta?.models.find((m) => m.key === $("modelSelect").value);
  $("modelHint").textContent = found ? found.desc : "";
}

/* ------------------------------------------------------------ 上传交互 */
function setupDropzone() {
  const dz = $("dropzone");
  const input = $("fileInput");

  dz.onclick = () => input.click();
  input.onchange = () => {
    if (input.files[0]) takeFile(input.files[0]);
  };

  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
    })
  );
  dz.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) takeFile(file);
  });
}

function takeFile(file) {
  if (!/^image\//.test(file.type)) {
    toast("请选择图片文件", true);
    return;
  }
  state.file = file;
  $("fileName").textContent = `${file.name}  ·  ${(file.size / 1024).toFixed(0)} KB`;
  $("segmentBtn").disabled = false;
  doSegment();
}

/* ------------------------------------------------------------ 抠图 */
async function doSegment() {
  if (!state.file || state.busy) return;
  state.busy = true;
  $("segmentBtn").disabled = true;
  $("segmentBtn").textContent = "抠图中…";
  $("cutoutStage").classList.add("loading");

  const form = new FormData();
  form.append("file", state.file);
  form.append("model", $("modelSelect").value);
  form.append("edge_shift", $("edgeShift").value);
  form.append("feather", $("feather").value);
  form.append("remove_small", $("removeSmall").value);
  form.append("alpha_matting", $("alphaMatting").checked ? "1" : "0");

  try {
    const data = await requestJson("/api/segment", { method: "POST", body: form });
    state.jobId = data.job_id;
    showCompare(data.previews);
    renderStats(data.stats);
    enableFollowUps(data.previews);
    toast("抠图完成 · " + fmtMs(data.stats.elapsed_ms));
  } catch (err) {
    toast("抠图失败：" + err.message, true);
  } finally {
    state.busy = false;
    $("segmentBtn").disabled = false;
    $("segmentBtn").textContent = "开始抠图";
    $("cutoutStage").classList.remove("loading");
  }
}

function showCompare(previews) {
  const stage = $("cutoutStage");
  stage.querySelector(".placeholder")?.remove();
  $("compare").hidden = false;
  $("compareRange").hidden = false;
  $("imgBefore").src = previews.original;
  $("imgAfter").src = previews.cutout;
  $("compareRange").value = 50;
  applyCompare(50);
}

function applyCompare(pct) {
  $("imgAfter").style.clipPath = `inset(0 0 0 ${pct}%)`;
  $("compareHandle").style.left = pct + "%";
}

function renderStats(stats) {
  const [w, h] = stats.size;
  $("statLine").innerHTML =
    `设备 <b>${stats.device}</b> · 模型 <b>${stats.model}</b> · 总耗时 <b>${fmtMs(stats.elapsed_ms)}</b>` +
    `<br>其中推理 ${fmtMs(stats.stage_ms.infer)}，后处理 ${fmtMs(stats.stage_ms.refine)}` +
    `<br>原图 ${w}×${h}，前景像素占比 ${(stats.subject_ratio * 100).toFixed(1)}%`;
}

function enableFollowUps(previews) {
  const dl = $("downloadPng");
  dl.href = previews.full_cutout;
  dl.download = "cutout.png";
  dl.hidden = false;
  $("toBackground").hidden = false;
  $("toIdPhoto").hidden = false;
  $("renderBtn").disabled = false;
  $("idBtn").disabled = false;
}

/* ------------------------------------------------------------ 背景替换 */
function setupBackgroundTab() {
  document.querySelectorAll("#bgKind .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#bgKind .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.bgKind = btn.dataset.kind;
      $("solidBlock").hidden = state.bgKind !== "solid";
      $("gradientBlock").hidden = state.bgKind !== "gradient";
      $("blurBlock").hidden = state.bgKind !== "blur";
      $("customBlock").hidden = state.bgKind !== "image";
    };
  });
}

async function doRender() {
  if (!state.jobId) return toast("请先完成一次抠图", true);
  const form = new FormData();
  form.append("job_id", state.jobId);
  form.append("bg_kind", state.bgKind);
  if (state.bgOption) form.append("bg_option", state.bgOption);
  form.append("blur_strength", $("blurStrength").value);
  const bgFile = $("bgFile").files[0];
  if (state.bgKind === "image" && bgFile) form.append("bg_file", bgFile);
  if (state.bgKind === "image" && !bgFile) return toast("请先选择一张背景图", true);

  $("renderStage").classList.add("loading");
  try {
    const data = await requestJson("/api/render", { method: "POST", body: form });
    $("renderStage").innerHTML = `<img src="${data.url}" alt="背景成品">`;
    const dl = $("downloadRender");
    dl.href = data.download;
    dl.download = "render.png";
    dl.hidden = false;
    toast("背景已生成");
  } catch (err) {
    toast("生成失败：" + err.message, true);
  } finally {
    $("renderStage").classList.remove("loading");
  }
}

/* ------------------------------------------------------------ 证件照 */
async function doIdPhoto() {
  if (!state.jobId) return toast("请先完成一次抠图", true);
  $("idStage").classList.add("loading");
  try {
    const data = await requestJson("/api/idphoto", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_id: state.jobId,
        spec: $("specSelect").value,
        color: state.color,
        head_ratio: Number($("headRatio").value),
        top_margin: Number($("topMargin").value),
      }),
    });
    $("idStage").innerHTML = `<img src="${data.url}" alt="证件照">`;
    const dl = $("downloadId");
    dl.href = data.download;
    dl.download = "idphoto.jpg";
    dl.hidden = false;
    $("idInfo").innerHTML =
      `${data.spec} · <b>${data.size[0]}×${data.size[1]}px</b> @ ${data.dpi}dpi` +
      `<br>人脸检测：${data.face_detected ? "已定位（自动构图）" : "未检测到，已按主体轮廓兜底"}` +
      `<br>裁切窗口：${data.crop_box.join(", ")}`;
    toast("证件照已生成");
  } catch (err) {
    toast("生成失败：" + err.message, true);
  } finally {
    $("idStage").classList.remove("loading");
  }
}

/* ------------------------------------------------------------ 批量处理 */
async function doBatch() {
  const files = $("batchInput").files;
  if (!files.length) return toast("请先选择图片", true);

  const [kind, option] = $("batchBg").value.split(":");
  const form = new FormData();
  [...files].forEach((f) => form.append("files", f));
  form.append("model", $("modelSelect").value);
  form.append("bg_kind", kind);
  if (option) form.append("bg_option", option);

  $("batchBtn").disabled = true;
  $("batchBtn").textContent = `处理中… (${files.length} 张)`;
  $("batchGrid").innerHTML = "";

  try {
    const data = await requestJson("/api/batch", { method: "POST", body: form });
    $("batchInfo").innerHTML = `共 <b>${data.count}</b> 张，总耗时 <b>${fmtMs(data.total_ms)}</b>`;
    data.items.forEach((it) => {
      const card = document.createElement("div");
      card.className = "batch-card";
      card.innerHTML = it.error
        ? `<p style="color:#ff9b9b">${it.name}：${it.error}</p>`
        : `<img src="${it.url}" alt="${it.name}"><p title="${it.name}">${it.name}</p>`;
      $("batchGrid").appendChild(card);
    });
    const zip = $("downloadZip");
    zip.href = data.zip;
    zip.hidden = false;
    toast("批量完成，可下载 ZIP");
  } catch (err) {
    toast("批量失败：" + err.message, true);
  } finally {
    $("batchBtn").disabled = false;
    $("batchBtn").textContent = "开始批量抠图";
  }
}

/* ------------------------------------------------------------ 事件绑定 */
function bindEvents() {
  $("segmentBtn").onclick = doSegment;
  $("renderBtn").onclick = doRender;
  $("idBtn").onclick = doIdPhoto;
  $("batchBtn").onclick = doBatch;
  $("batchPick").onclick = () => $("batchInput").click();

  $("compareRange").oninput = (e) => applyCompare(e.target.value);

  $("modelSelect").onchange = updateModelHint;

  $("edgeShift").oninput = (e) => ($("edgeShiftOut").value = e.target.value);
  $("feather").oninput = (e) => ($("featherOut").value = Number(e.target.value).toFixed(1));
  $("removeSmall").oninput = (e) => ($("removeSmallOut").value = Number(e.target.value).toFixed(2));
  $("blurStrength").oninput = (e) => ($("blurOut").value = e.target.value);
  $("headRatio").oninput = (e) => ($("headRatioOut").value = Number(e.target.value).toFixed(2));
  $("topMargin").oninput = (e) => ($("topMarginOut").value = Number(e.target.value).toFixed(2));

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $("pane-" + tab.dataset.tab).classList.add("active");
      if (tab.dataset.tab === "batch") $("batchBtn").disabled = $("batchInput").files.length === 0;
    };
  });

  $("toBackground").onclick = () => document.querySelector('[data-tab="background"]').click();
  $("toIdPhoto").onclick = () => document.querySelector('[data-tab="idphoto"]').click();

  $("batchInput").onchange = () => {
    const n = $("batchInput").files.length;
    $("batchBtn").disabled = n === 0;
    $("batchInfo").textContent = n ? `已选择 ${n} 张图片` : "";
  };

  $("specSelect").onchange = (e) => (state.spec = e.target.value);
}

/* ------------------------------------------------------------ 启动 */
window.addEventListener("DOMContentLoaded", async () => {
  setupDropzone();
  setupBackgroundTab();
  bindEvents();
  await init();
});
