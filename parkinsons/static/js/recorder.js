/* VoiceScreen browser MediaRecorder + 3D audio-reactive meter + upload + sample handler */

(function () {
  const root = document.getElementById("recorder-app");
  if (!root) return;

  const testType = root.dataset.testType || "vowel";
  const maxSeconds = Number(root.dataset.maxSeconds || 10);

  const startBtn = document.getElementById("btn-start-record");
  const stopBtn = document.getElementById("btn-stop-record");
  const submitRecBtn = document.getElementById("btn-submit-recording");
  const timerEl = document.getElementById("record-timer");
  const progressEl = document.getElementById("record-progress");
  const levelEl = document.getElementById("input-level");
  const statusEl = document.getElementById("recorder-status");
  const errorBox = document.getElementById("analysis-error");
  const uploadForm = document.getElementById("upload-form");
  const promptSelect = document.getElementById("prompt-select");
  const promptDisplay = document.getElementById("prompt-display");

  let mediaRecorder = null;
  let audioChunks = [];
  let recordedBlob = null;
  let stream = null;
  let timerInterval = null;
  let rafId = null;
  let audioCtx = null;
  let startTime = 0;

  if (promptSelect && promptDisplay) {
    promptSelect.addEventListener("change", () => {
      promptDisplay.textContent = promptSelect.value;
    });
  }

  function showError(msg) {
    if (!errorBox) return;
    errorBox.textContent = msg;
    errorBox.style.display = "block";
  }

  function clearError() {
    if (!errorBox) return;
    errorBox.textContent = "";
    errorBox.style.display = "none";
  }

  function getPromptText() {
    if (promptSelect) return promptSelect.value;
    if (promptDisplay) return promptDisplay.textContent.trim();
    return "Sustained /a/ vowel (5-10 seconds)";
  }

  function stopTracks() {
    if (timerInterval) {
      clearInterval(timerInterval);
      timerInterval = null;
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (levelEl) levelEl.style.width = "0%";
    if (window.VoiceScreenAudioViz) window.VoiceScreenAudioViz.setRecording(false);
  }

  async function submitAudioBlob(blob, filename, inputSource) {
    clearError();
    if (statusEl) statusEl.textContent = "Analyzing audio (ffmpeg + 33-feature extraction)...";

    const fd = new FormData();
    fd.append("audio", blob, filename);
    fd.append("test_type", testType);
    fd.append("prompt_text", getPromptText());
    fd.append("input_source", inputSource);

    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Audio validation failed.");
        if (statusEl) statusEl.textContent = "Ready.";
        return;
      }
      window.location.href = data.redirect_url;
    } catch (err) {
      showError("Network or server error while analyzing audio.");
      if (statusEl) statusEl.textContent = "Ready.";
    }
  }

  if (startBtn) {
    startBtn.addEventListener("click", async () => {
      clearError();
      recordedBlob = null;
      if (submitRecBtn) submitRecBtn.disabled = true;

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError("Browser microphone recording requires HTTPS on mobile. Please upload an audio file instead.");
        return;
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (err) {
        showError("Microphone permission denied or unavailable. You can upload an audio file instead.");
        return;
      }

      audioChunks = [];
      const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      mediaRecorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) audioChunks.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const type = mediaRecorder.mimeType || "audio/webm";
        recordedBlob = new Blob(audioChunks, { type });
        stopTracks();
        startBtn.disabled = false;
        stopBtn.disabled = true;
        if (submitRecBtn) submitRecBtn.disabled = false;
        if (statusEl) statusEl.textContent = "Recording captured. Click 'Analyze Recording' to run screening.";
      };

      if (window.VoiceScreenAudioViz) window.VoiceScreenAudioViz.setRecording(true);

      // Live input level meter + real-time waveform canvas feed
      try {
        const AudioContextCls = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AudioContextCls();
        const src = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        const dataArr = new Uint8Array(analyser.frequencyBinCount);

        const updateLevel = () => {
          if (!audioCtx) return;
          analyser.getByteTimeDomainData(dataArr);
          let sumSq = 0;
          for (let i = 0; i < dataArr.length; i++) {
            const v = (dataArr[i] - 128) / 128;
            sumSq += v * v;
          }
          const rms = Math.sqrt(sumSq / dataArr.length);
          const norm = Math.min(1, rms * 3.5);
          if (levelEl) levelEl.style.width = Math.round(norm * 100) + "%";
          if (window.VoiceScreenAudioViz) window.VoiceScreenAudioViz.setAudioLevel(norm);
          rafId = requestAnimationFrame(updateLevel);
        };
        updateLevel();
      } catch (_) {}

      mediaRecorder.start(200);
      startTime = Date.now();
      startBtn.disabled = true;
      stopBtn.disabled = false;
      if (statusEl) statusEl.textContent = "Recording in progress...";

      timerInterval = setInterval(() => {
        const elapsed = (Date.now() - startTime) / 1000;
        const clamped = Math.min(elapsed, maxSeconds);
        if (timerEl) timerEl.textContent = `${clamped.toFixed(1)}s / ${maxSeconds.toFixed(1)}s`;
        if (progressEl) progressEl.style.width = `${Math.min(100, (clamped / maxSeconds) * 100)}%`;
        if (elapsed >= maxSeconds && mediaRecorder && mediaRecorder.state === "recording") {
          mediaRecorder.stop();
        }
      }, 100);
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener("click", () => {
      if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
      }
    });
  }

  if (submitRecBtn) {
    submitRecBtn.addEventListener("click", () => {
      if (!recordedBlob) {
        showError("Please record audio first.");
        return;
      }
      const ext = recordedBlob.type.includes("ogg") ? "ogg" : "webm";
      submitAudioBlob(recordedBlob, `recording.${ext}`, "microphone");
    });
  }

  if (uploadForm) {
    uploadForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const fileInput = document.getElementById("audio-file-input");
      if (!fileInput || !fileInput.files || !fileInput.files[0]) {
        showError("Please choose an audio file to upload.");
        return;
      }
      const file = fileInput.files[0];
      submitAudioBlob(file, file.name, "upload");
    });
  }

  document.querySelectorAll(".btn-run-sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      clearError();
      const sampleId = btn.dataset.sampleId;
      if (statusEl) statusEl.textContent = "Running built-in sample clip...";
      try {
        const resp = await fetch("/api/analyze/sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_id: sampleId }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error || "Sample analysis failed.");
          if (statusEl) statusEl.textContent = "Ready.";
          return;
        }
        window.location.href = data.redirect_url;
      } catch (err) {
        showError("Network error running sample clip.");
        if (statusEl) statusEl.textContent = "Ready.";
      }
    });
  });
})();
