// V-JEPA 2.1 Interactive Feature Explorer

const DATA_DIR = "data";

let meta = null;
let transform = null;
let features = null; // Float32Array: (num_temporal, h, w, num_components) row-major
let currentFrame = 0;
let playing = false;
let playInterval = null;

// DOM elements
const app = document.getElementById("app");
const loading = document.getElementById("loading");
const frameImg = document.getElementById("frame-img");
const pcaCanvas = document.getElementById("pca-canvas");
const overlayCanvas = document.getElementById("overlay-canvas");
const timeline = document.getElementById("timeline");
const frameLabel = document.getElementById("frame-label");
const opacitySlider = document.getElementById("opacity");
const opacityLabel = document.getElementById("opacity-label");
const selR = document.getElementById("sel-r");
const selG = document.getElementById("sel-g");
const selB = document.getElementById("sel-b");
const btnPlay = document.getElementById("btn-play");
const btnPrev = document.getElementById("btn-prev");
const btnNext = document.getElementById("btn-next");
const varianceBar = document.getElementById("variance-bar");
const varianceInfo = document.getElementById("variance-info");

async function loadData() {
  try {
    const [metaResp, transformResp, featResp] = await Promise.all([
      fetch(`${DATA_DIR}/meta.json`),
      fetch(`${DATA_DIR}/pca_transform.json`),
      fetch(`${DATA_DIR}/pca_features.bin`),
    ]);

    meta = await metaResp.json();
    transform = await transformResp.json();
    const buf = await featResp.arrayBuffer();
    features = new Float32Array(buf);

    const expectedLen =
      meta.num_temporal * meta.h_patches * meta.w_patches * meta.num_components;
    if (features.length !== expectedLen) {
      throw new Error(
        `Feature size mismatch: got ${features.length}, expected ${expectedLen}`
      );
    }

    init();
  } catch (e) {
    loading.textContent = `Error loading data: ${e.message}`;
    console.error(e);
  }
}

function init() {
  // Set up timeline
  timeline.max = meta.num_temporal - 1;
  timeline.value = 0;

  // Populate component selectors
  for (const sel of [selR, selG, selB]) {
    sel.innerHTML = "";
    for (let i = 0; i < meta.num_components; i++) {
      const pct = (transform.explained_variance_ratio[i] * 100).toFixed(1);
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `PC ${i} (${pct}%)`;
      sel.appendChild(opt);
    }
  }
  selR.value = 0;
  selG.value = 1;
  selB.value = 2;

  // Build variance bar
  buildVarianceBar();

  // Event listeners
  timeline.addEventListener("input", () => {
    currentFrame = parseInt(timeline.value);
    render();
  });

  opacitySlider.addEventListener("input", () => {
    const val = opacitySlider.value;
    overlayCanvas.style.opacity = val / 100;
    opacityLabel.textContent = `${val}%`;
  });

  for (const sel of [selR, selG, selB]) {
    sel.addEventListener("change", () => {
      updateVarianceHighlight();
      render();
    });
  }

  btnPlay.addEventListener("click", togglePlay);
  btnPrev.addEventListener("click", () => step(-1));
  btnNext.addEventListener("click", () => step(1));

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === " ") {
      e.preventDefault();
      togglePlay();
    }
  });

  // Initial opacity
  overlayCanvas.style.opacity = opacitySlider.value / 100;

  // Show app
  loading.style.display = "none";
  app.classList.add("loaded");

  render();
}

function step(delta) {
  currentFrame = Math.max(
    0,
    Math.min(meta.num_temporal - 1, currentFrame + delta)
  );
  timeline.value = currentFrame;
  render();
}

function togglePlay() {
  playing = !playing;
  btnPlay.textContent = playing ? "Pause" : "Play";
  btnPlay.classList.toggle("active", playing);
  if (playing) {
    playInterval = setInterval(() => {
      currentFrame = (currentFrame + 1) % meta.num_temporal;
      timeline.value = currentFrame;
      render();
    }, 200);
  } else {
    clearInterval(playInterval);
  }
}

function getFeatureValue(t, h, w, c) {
  // Row-major: (num_temporal, h_patches, w_patches, num_components)
  const idx =
    ((t * meta.h_patches + h) * meta.w_patches + w) * meta.num_components + c;
  return features[idx];
}

function render() {
  renderFrame();
  renderPCA();
  renderOverlay();
  frameLabel.textContent = `${currentFrame} / ${meta.num_temporal - 1}`;
}

function renderFrame() {
  // Show the first original frame for this temporal position
  const frameIdx = currentFrame * meta.tubelet_size;
  frameImg.src = `${DATA_DIR}/frames/frame_${String(frameIdx).padStart(3, "0")}.jpg`;
}

function renderPCA() {
  const ctx = pcaCanvas.getContext("2d");
  const compR = parseInt(selR.value);
  const compG = parseInt(selG.value);
  const compB = parseInt(selB.value);
  const h = meta.h_patches;
  const w = meta.w_patches;

  const imgData = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      imgData.data[i] = Math.round(getFeatureValue(currentFrame, y, x, compR) * 255);
      imgData.data[i + 1] = Math.round(getFeatureValue(currentFrame, y, x, compG) * 255);
      imgData.data[i + 2] = Math.round(getFeatureValue(currentFrame, y, x, compB) * 255);
      imgData.data[i + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function renderOverlay() {
  const ctx = overlayCanvas.getContext("2d");
  const compR = parseInt(selR.value);
  const compG = parseInt(selG.value);
  const compB = parseInt(selB.value);
  const h = meta.h_patches;
  const w = meta.w_patches;
  const patchPx = meta.img_size / meta.patch_size; // 384/16 = 24 patches, but in pixels: 384/24 = 16px per patch

  ctx.clearRect(0, 0, 384, 384);
  const scaleX = 384 / w;
  const scaleY = 384 / h;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const r = Math.round(getFeatureValue(currentFrame, y, x, compR) * 255);
      const g = Math.round(getFeatureValue(currentFrame, y, x, compG) * 255);
      const b = Math.round(getFeatureValue(currentFrame, y, x, compB) * 255);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(x * scaleX, y * scaleY, scaleX, scaleY);
    }
  }
}

function buildVarianceBar() {
  varianceBar.innerHTML = "";
  const ratios = transform.explained_variance_ratio;
  // Use a color gradient
  const colors = [
    "#ff6b6b", "#ff8787", "#ffa8a8",
    "#51cf66", "#69db7c", "#8ce99a",
    "#74c0fc", "#91d5ff", "#a5d8ff",
    "#da77f2", "#e599f7", "#eebefa",
  ];

  for (let i = 0; i < meta.num_components; i++) {
    const bar = document.createElement("div");
    bar.className = "bar active";
    bar.style.flex = Math.max(ratios[i] * 100, 0.5);
    bar.style.background = colors[i % colors.length];
    bar.title = `PC ${i}: ${(ratios[i] * 100).toFixed(1)}%`;
    varianceBar.appendChild(bar);
  }
  updateVarianceHighlight();
}

function updateVarianceHighlight() {
  const active = new Set([
    parseInt(selR.value),
    parseInt(selG.value),
    parseInt(selB.value),
  ]);
  const bars = varianceBar.children;
  let totalActive = 0;
  for (let i = 0; i < bars.length; i++) {
    const isActive = active.has(i);
    bars[i].className = `bar ${isActive ? "active" : "inactive"}`;
    if (isActive) totalActive += transform.explained_variance_ratio[i];
  }
  varianceInfo.textContent = `Selected components explain ${(totalActive * 100).toFixed(1)}% of variance`;
}

// Start
loadData();
