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

  let modelReady = false;
  let weightsLabel = "MLX";
  let running = false;
  let runToken = 0;
  let activeController = null;
  let imageCount = 0;
  let totalDurationMs = 0;
  let pendingTile = null;
  let pendingTimerId = null;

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
    btnGenerate.disabled = !modelReady || running;
    promptInput.disabled = running;
    btnStop.disabled = !running;
    btnClear.disabled = imageCount === 0 && !running;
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

  function addPendingTile(frameNumber) {
    removePendingTile();

    const tile = document.createElement("article");
    tile.className = "tile tile-pending";
    tile.setAttribute("aria-label", "Generating image " + frameNumber);

    const body = document.createElement("div");
    body.className = "tile-pending-body";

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

  function openLightbox(imageSrc, prompt, durationMs, seed, index) {
    lightboxImg.src = imageSrc;
    lightboxImg.alt = prompt;
    lightboxPrompt.textContent = prompt;
    lightboxStats.textContent =
      "Frame #" + index + "  |  " + formatSeconds(durationMs) + "  |  seed " + seed;
    lightbox.showModal();
  }

  function appendImageTile(imageSrc, prompt, durationMs, seed, index) {
    const tile = document.createElement("article");
    tile.className = "tile";

    const imgBtn = document.createElement("button");
    imgBtn.type = "button";
    imgBtn.className = "tile-button";
    imgBtn.setAttribute("aria-label", "Inspect frame #" + index);
    imgBtn.addEventListener("click", () => {
      openLightbox(imageSrc, prompt, durationMs, seed, index);
    });

    const img = document.createElement("img");
    img.src = imageSrc;
    img.alt = prompt;
    img.width = 512;
    img.height = 512;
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
    gridSection.hidden = true;
    emptyState.hidden = false;
    setError("");
    updateStats();
    updateControls();
    promptInput.focus();
  }

  async function runGenerationLoop(prompt) {
    const currentRun = ++runToken;
    running = true;
    setError("");
    emptyState.hidden = true;
    gridSection.hidden = false;
    activePromptText.textContent = prompt;
    updateStatusPill("running", "Generating");
    updateControls();

    while (running && currentRun === runToken) {
      addPendingTile(imageCount + 1);
      const controller = new AbortController();
      activeController = controller;

      try {
        const response = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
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
        appendImageTile(data.image, prompt, data.duration_ms, data.seed, imageCount);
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
    if (!modelReady || running) {
      return;
    }
    const prompt = promptInput.value.trim();
    if (!prompt) {
      setError("Enter a prompt to start generating.");
      promptInput.focus();
      return;
    }

    // If a previous prompt had images, start fresh for the new prompt
    if (activePromptText.textContent && activePromptText.textContent !== prompt) {
      imageCount = 0;
      totalDurationMs = 0;
      imageGrid.replaceChildren();
      updateStats();
    }

    runGenerationLoop(prompt);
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
    if (modelReady && !running) {
      runGenerationLoop(target.dataset.prompt);
    }
  });

  lightboxClose.addEventListener("click", () => lightbox.close());
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) {
      lightbox.close();
    }
  });

  updateStats();
  updateControls();
  pollStatus();
})();
