(() => {
  "use strict";

  const form = document.getElementById("prompt-form");
  const promptInput = document.getElementById("prompt-input");
  const btnGenerate = document.getElementById("btn-generate");
  const btnStop = document.getElementById("btn-stop");
  const btnClear = document.getElementById("btn-clear");
  const statusPill = document.getElementById("model-status");
  const statusText = document.getElementById("model-status-text");
  const statCount = document.getElementById("stat-count");
  const statTotal = document.getElementById("stat-total");
  const statAvg = document.getElementById("stat-avg");
  const errorBanner = document.getElementById("error-banner");
  const emptyState = document.getElementById("empty-state");
  const gridSection = document.getElementById("grid-section");
  const activePromptText = document.getElementById("active-prompt-text");
  const imageGrid = document.getElementById("image-grid");
  const samplePrompts = document.getElementById("sample-prompts");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxPrompt = document.getElementById("lightbox-prompt");
  const lightboxStats = document.getElementById("lightbox-stats");
  const lightboxClose = document.getElementById("lightbox-close");
  const aspectPreset = document.getElementById("aspect-preset");
  const resolutionPreset = document.getElementById("resolution-preset");
  const dimWidth = document.getElementById("dim-width");
  const dimHeight = document.getElementById("dim-height");
  const btnSwapDims = document.getElementById("btn-swap-dims");
  const dimNote = document.getElementById("dim-note");
  const enhanceToggle = document.getElementById("enhance-toggle");
  const enhanceSub = document.getElementById("enhance-sub");
  const enhanceStatus = document.getElementById("enhance-status");
  const enhanceBadge = document.getElementById("enhance-badge");
  const activeDims = document.getElementById("active-dims");

  let modelReady = false;
  let weightsLabel = "MLX";
  let running = false;
  let runToken = 0;
  let activeController = null;
  let imageCount = 0;
  let totalDurationMs = 0;
  let pendingTile = null;
  let pendingTimerId = null;
  let enhancing = false;
  let enhanceAvailable = true;

  const DEFAULT_DIM_NOTE = "Native render 512\u00d7512, center-cropped then resized.";
  const MIN_DIMENSION = 64;
  const MAX_DIMENSION = 2048;
  // Aspect ratio (shape) and resolution (long edge in px) are independent
  // controls; together they derive width/height. See AX-WEB-SIZE-CONTROLS.
  const ASPECTS = {
    "21:9": [21, 9],
    "16:9": [16, 9],
    "4:3": [4, 3],
    "1:1": [1, 1],
    "3:4": [3, 4],
    "9:16": [9, 16],
  };
  const RESOLUTIONS = [512, 1024, 1536, 2048];

  function formatSeconds(ms) {
    return (ms / 1000).toFixed(2) + "s";
  }

  function setError(message) {
    if (!message) {
      errorBanner.hidden = true;
      errorBanner.textContent = "";
      return;
    }
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function updateStatusPill(state, text) {
    statusPill.dataset.state = state;
    statusText.textContent = text;
  }

  function updateStats() {
    statCount.textContent = String(imageCount);
    statTotal.textContent = formatSeconds(totalDurationMs);
    statAvg.textContent = imageCount > 0 ? formatSeconds(totalDurationMs / imageCount) : "\u2014";
  }

  function updateControls() {
    btnGenerate.disabled = !modelReady || running || enhancing;
    promptInput.disabled = running || enhancing;
    btnStop.disabled = !running;
    btnClear.disabled = imageCount === 0 && !running;
    aspectPreset.disabled = running || enhancing;
    resolutionPreset.disabled = running || enhancing;
    dimWidth.disabled = running || enhancing;
    dimHeight.disabled = running || enhancing;
    btnSwapDims.disabled = running || enhancing;
    enhanceToggle.disabled = running || enhancing || !enhanceAvailable;
  }

  function readDims() {
    const width = Number(dimWidth.value);
    const height = Number(dimHeight.value);
    const valid =
      Number.isInteger(width) &&
      Number.isInteger(height) &&
      width >= MIN_DIMENSION &&
      width <= MAX_DIMENSION &&
      height >= MIN_DIMENSION &&
      height <= MAX_DIMENSION;
    return { width, height, valid };
  }

  function isDimsUntouched() {
    return dimWidth.value === "512" && dimHeight.value === "512";
  }

  function roundDimension(value) {
    return Math.min(MAX_DIMENSION, Math.max(MIN_DIMENSION, Math.round(value / 16) * 16));
  }

  // Width/height for a w/h ratio at the given long-edge resolution.
  function dimsForRatio(ratio, longEdge) {
    if (ratio >= 1) {
      var width = longEdge;
      return { width: width, height: roundDimension(width / ratio) };
    }
    var height = longEdge;
    return { width: roundDimension(height * ratio), height: height };
  }

  function dimsForAspect(aspectKey, longEdge) {
    const parts = ASPECTS[aspectKey];
    return dimsForRatio(parts[0] / parts[1], longEdge);
  }

  // Each select mirrors its own axis of the current W/H fields: an exact
  // match when the fields fit, otherwise Custom. They never contradict W/H.
  function syncSizeSelects() {
    const width = Number(dimWidth.value);
    const height = Number(dimHeight.value);
    const longEdge = Math.max(width, height);
    resolutionPreset.value = RESOLUTIONS.includes(longEdge) ? String(longEdge) : "custom";
    let matchedAspect = "custom";
    if (Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0) {
      // Match our own derived dims first, then exact-ratio dims (e.g. an
      // enhancer's 800x600, whose short side we would round to 608).
      for (const key of Object.keys(ASPECTS)) {
        const dims = dimsForAspect(key, longEdge);
        if (dims.width === width && dims.height === height) {
          matchedAspect = key;
          break;
        }
      }
      if (matchedAspect === "custom") {
        for (const key of Object.keys(ASPECTS)) {
          const parts = ASPECTS[key];
          if (width * parts[1] === height * parts[0]) {
            matchedAspect = key;
            break;
          }
        }
      }
    }
    aspectPreset.value = matchedAspect;
  }

  function applyAspectChange() {
    const parts = ASPECTS[aspectPreset.value];
    if (!parts) {
      return;
    }
    const current = readDims();
    const longEdge =
      Number.isInteger(current.width) && Number.isInteger(current.height)
        ? Math.max(current.width, current.height)
        : 512;
    const dims = dimsForAspect(aspectPreset.value, longEdge);
    dimWidth.value = String(dims.width);
    dimHeight.value = String(dims.height);
    syncSizeSelects();
    dimNote.textContent = DEFAULT_DIM_NOTE;
  }

  function applyResolutionChange() {
    const longEdge = Number(resolutionPreset.value);
    if (!Number.isInteger(longEdge)) {
      return;
    }
    const current = readDims();
    let dims;
    if (ASPECTS[aspectPreset.value]) {
      dims = dimsForAspect(aspectPreset.value, longEdge);
    } else if (current.valid) {
      dims = dimsForRatio(current.width / current.height, longEdge);
    } else {
      dims = dimsForRatio(1, longEdge);
    }
    dimWidth.value = String(dims.width);
    dimHeight.value = String(dims.height);
    syncSizeSelects();
    dimNote.textContent = DEFAULT_DIM_NOTE;
  }

  function applyModelDims(width, height) {
    dimWidth.value = String(width);
    dimHeight.value = String(height);
    syncSizeSelects();
    dimNote.textContent = "Size suggested by the enhancer \u2014 edit to override.";
  }

  function setEnhanceStatus(message, kind) {
    if (!message) {
      enhanceStatus.hidden = true;
      enhanceStatus.textContent = "";
      enhanceStatus.dataset.kind = "";
      return;
    }
    enhanceStatus.textContent = message;
    enhanceStatus.dataset.kind = kind || "info";
    enhanceStatus.hidden = false;
  }

  async function preparePrompt(prompt, dims) {
    if (!enhanceToggle.checked) {
      return { prompt, width: dims.width, height: dims.height };
    }
    enhancing = true;
    updateControls();
    setEnhanceStatus("Enhancing prompt with Selfactor (imagePromptEnhance)\u2026", "pending");
    try {
      const response = await fetch("/api/enhance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          width: dims.width,
          height: dims.height,
          dimensions_chosen: !isDimsUntouched(),
        }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || "Prompt enhancement failed.");
      }
      if (data.enhanced) {
        let sizeNote = "";
        if (data.dimensions_source === "model") {
          applyModelDims(data.width, data.height);
          sizeNote = " \u00b7 suggested size " + data.width + "\u00d7" + data.height;
        }
        setEnhanceStatus("Enhanced by " + data.provider + "/" + data.model + sizeNote + ".", "ok");
        return {
          prompt: data.prompt,
          width: data.width,
          height: data.height,
          provider: data.provider,
          model: data.model,
        };
      }
      setEnhanceStatus(
        "Enhancement unavailable (" + (data.error || "unknown error") + "); using your prompt.",
        "warn"
      );
      return {
        prompt,
        width: Number.isInteger(data.width) ? data.width : dims.width,
        height: Number.isInteger(data.height) ? data.height : dims.height,
      };
    } finally {
      enhancing = false;
      updateControls();
    }
  }

  async function startGeneration(prompt) {
    const dims = readDims();
    if (!dims.valid) {
      setError("Dimensions must be integers between " + MIN_DIMENSION + " and " + MAX_DIMENSION + ".");
      (!Number.isInteger(dims.width) || dims.width < MIN_DIMENSION || dims.width > MAX_DIMENSION
        ? dimWidth
        : dimHeight
      ).focus();
      return;
    }
    let prepared;
    try {
      prepared = await preparePrompt(prompt, dims);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prompt enhancement failed.");
      return;
    }

    // If a previous prompt had images, start fresh for the new prompt
    if (activePromptText.textContent && activePromptText.textContent !== prepared.prompt) {
      imageCount = 0;
      totalDurationMs = 0;
      imageGrid.replaceChildren();
      updateStats();
    }

    runGenerationLoop(prepared.prompt, prepared.width, prepared.height, prepared);
  }

  function removePendingTile() {
    if (pendingTimerId !== null) {
      window.clearInterval(pendingTimerId);
      pendingTimerId = null;
    }
    if (pendingTile && pendingTile.parentNode) {
      pendingTile.parentNode.removeChild(pendingTile);
    }
    pendingTile = null;
  }

  function addPendingTile(frameNumber, width, height) {
    removePendingTile();

    const tile = document.createElement("article");
    tile.className = "tile tile-pending";
    tile.setAttribute("aria-label", "Generating image " + frameNumber);

    const body = document.createElement("div");
    body.className = "tile-pending-body";
    body.style.aspectRatio = width + " / " + height;

    const timer = document.createElement("span");
    timer.className = "tile-pending-timer";
    timer.textContent = "0.00s";

    const label = document.createElement("span");
    label.className = "tile-pending-label";
    label.textContent = "Generating frame #" + frameNumber;

    body.appendChild(timer);
    body.appendChild(label);

    const meta = document.createElement("div");
    meta.className = "tile-meta";

    const timeEl = document.createElement("span");
    timeEl.className = "tile-time";
    timeEl.textContent = "Running";

    const seedEl = document.createElement("span");
    seedEl.className = "tile-seed";
    seedEl.textContent = "random seed";

    meta.appendChild(timeEl);
    meta.appendChild(seedEl);

    tile.appendChild(body);
    tile.appendChild(meta);
    imageGrid.appendChild(tile);

    pendingTile = tile;
    const startedAt = performance.now();
    pendingTimerId = window.setInterval(() => {
      timer.textContent = formatSeconds(performance.now() - startedAt);
    }, 40);
  }

  function openLightbox(imageSrc, prompt, durationMs, seed, index, width, height) {
    lightboxImg.src = imageSrc;
    lightboxImg.alt = prompt;
    lightboxImg.style.aspectRatio = width + " / " + height;
    lightboxPrompt.textContent = prompt;
    lightboxStats.textContent =
      "Frame #" +
      index +
      "  |  " +
      formatSeconds(durationMs) +
      "  |  seed " +
      seed +
      "  |  " +
      width +
      "\u00d7" +
      height;
    lightbox.showModal();
  }

  function appendImageTile(imageSrc, prompt, durationMs, seed, index, width, height) {
    const tile = document.createElement("article");
    tile.className = "tile";

    const imgBtn = document.createElement("button");
    imgBtn.type = "button";
    imgBtn.className = "tile-button";
    imgBtn.setAttribute("aria-label", "Inspect frame #" + index);
    imgBtn.style.aspectRatio = width + " / " + height;
    imgBtn.addEventListener("click", () => {
      openLightbox(imageSrc, prompt, durationMs, seed, index, width, height);
    });

    const img = document.createElement("img");
    img.src = imageSrc;
    img.alt = prompt;
    img.width = width;
    img.height = height;
    img.decoding = "async";

    imgBtn.appendChild(img);

    const meta = document.createElement("div");
    meta.className = "tile-meta";

    const timeEl = document.createElement("span");
    timeEl.className = "tile-time";
    timeEl.textContent = formatSeconds(durationMs);

    const seedEl = document.createElement("span");
    seedEl.className = "tile-seed";
    seedEl.textContent = "seed " + seed;

    meta.appendChild(timeEl);
    meta.appendChild(seedEl);

    tile.appendChild(imgBtn);
    tile.appendChild(meta);

    if (pendingTile && pendingTile.parentNode === imageGrid) {
      imageGrid.insertBefore(tile, pendingTile);
    } else {
      imageGrid.appendChild(tile);
    }
  }

  function stopLoop() {
    if (!running) {
      return;
    }
    running = false;
    runToken += 1;
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    removePendingTile();
    if (modelReady) {
      updateStatusPill("ready", weightsLabel + " ready");
    }
    updateControls();
  }

  function clearAll() {
    stopLoop();
    imageCount = 0;
    totalDurationMs = 0;
    imageGrid.replaceChildren();
    activePromptText.textContent = "";
    activeDims.textContent = "";
    enhanceBadge.hidden = true;
    enhanceBadge.textContent = "";
    setEnhanceStatus("");
    gridSection.hidden = true;
    emptyState.hidden = false;
    setError("");
    updateStats();
    updateControls();
    promptInput.focus();
  }

  async function runGenerationLoop(prompt, width, height, enhanceInfo) {
    const currentRun = ++runToken;
    running = true;
    setError("");
    emptyState.hidden = true;
    gridSection.hidden = false;
    activePromptText.textContent = prompt;
    activeDims.textContent = width + "\u00d7" + height;
    if (enhanceInfo && enhanceInfo.provider) {
      enhanceBadge.textContent = "Enhanced by " + enhanceInfo.provider + "/" + enhanceInfo.model;
      enhanceBadge.hidden = false;
    } else {
      enhanceBadge.hidden = true;
      enhanceBadge.textContent = "";
    }
    updateStatusPill("running", "Generating");
    updateControls();

    while (running && currentRun === runToken) {
      addPendingTile(imageCount + 1, width, height);
      const controller = new AbortController();
      activeController = controller;

      try {
        const response = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, width, height }),
          signal: controller.signal,
        });

        if (!running || currentRun !== runToken) {
          break;
        }

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          if (response.status === 429) {
            await new Promise((resolve) => window.setTimeout(resolve, 150));
            continue;
          }
          throw new Error(data.error || "Image generation failed.");
        }

        imageCount += 1;
        totalDurationMs += Number(data.duration_ms) || 0;
        removePendingTile();
        appendImageTile(
          data.image,
          prompt,
          data.duration_ms,
          data.seed,
          imageCount,
          Number.isInteger(data.width) ? data.width : width,
          Number.isInteger(data.height) ? data.height : height
        );
        updateStats();
        updateControls();
      } catch (err) {
        if (err && err.name === "AbortError") {
          break;
        }
        setError(err instanceof Error ? err.message : "Image generation failed.");
        stopLoop();
        break;
      } finally {
        if (activeController === controller) {
          activeController = null;
        }
      }
    }

    removePendingTile();
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) {
        throw new Error("Server unavailable");
      }
      const data = await response.json();
      if (data.weights) {
        weightsLabel = data.weights;
      }
      if (typeof data.enhance_available === "boolean") {
        enhanceAvailable = data.enhance_available;
        enhanceSub.textContent = enhanceAvailable
          ? "workload imagePromptEnhance \u00b7 round-robin"
          : "self CLI not found on PATH";
        updateControls();
      }

      if (data.status === "ready") {
        modelReady = true;
        if (!running) {
          updateStatusPill("ready", weightsLabel + " ready");
        }
        updateControls();
        return;
      }

      if (data.status === "error") {
        modelReady = false;
        updateStatusPill("error", "Model error");
        setError(data.error || "Failed to load model weights.");
        updateControls();
        return;
      }

      updateStatusPill("loading", "Loading " + weightsLabel + "...");
      window.setTimeout(pollStatus, 600);
    } catch {
      updateStatusPill("error", "Server offline");
      window.setTimeout(pollStatus, 1500);
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!modelReady || running || enhancing) {
      return;
    }
    const prompt = promptInput.value.trim();
    if (!prompt) {
      setError("Enter a prompt to start generating.");
      promptInput.focus();
      return;
    }
    startGeneration(prompt);
  });

  btnStop.addEventListener("click", stopLoop);
  btnClear.addEventListener("click", clearAll);

  samplePrompts.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement) || !target.dataset.prompt) {
      return;
    }
    promptInput.value = target.dataset.prompt;
    promptInput.focus();
    if (modelReady && !running && !enhancing) {
      startGeneration(target.dataset.prompt);
    }
  });

  aspectPreset.addEventListener("change", applyAspectChange);
  resolutionPreset.addEventListener("change", applyResolutionChange);
  for (const input of [dimWidth, dimHeight]) {
    input.addEventListener("input", () => {
      syncSizeSelects();
      dimNote.textContent = DEFAULT_DIM_NOTE;
    });
  }
  btnSwapDims.addEventListener("click", () => {
    const width = dimWidth.value;
    dimWidth.value = dimHeight.value;
    dimHeight.value = width;
    syncSizeSelects();
    dimNote.textContent = DEFAULT_DIM_NOTE;
    dimWidth.focus();
  });

  lightboxClose.addEventListener("click", () => lightbox.close());
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) {
      lightbox.close();
    }
  });

  syncSizeSelects();
  updateStats();
  updateControls();
  pollStatus();
})();
