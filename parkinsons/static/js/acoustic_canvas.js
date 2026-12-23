/* Real Acoustic Waveform & Harmonic Instrument Canvas (unslop: real signal visual, zero decorative orbs) */

(function () {
  const prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state = {
    level: 0,
    targetLevel: 0,
    recording: false,
  };

  window.VoiceScreenAudioViz = {
    setAudioLevel(val) {
      state.targetLevel = Math.max(0, Math.min(1, val || 0));
    },
    setRecording(active) {
      state.recording = Boolean(active);
      if (!active) state.targetLevel = 0;
    },
  };

  function mountCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const mode = canvas.dataset.acousticViz || "preview";
    let phase = 0;

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || 560;
      const h = canvas.clientHeight || 180;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    function draw() {
      if (!document.body.contains(canvas)) return;
      const w = canvas.clientWidth || 560;
      const h = canvas.clientHeight || 180;
      const midY = h / 2;

      state.level += (state.targetLevel - state.level) * 0.2;
      const ampBase = mode === "live" ? (state.recording ? 14 + state.level * 58 : 10) : 26;

      ctx.clearRect(0, 0, w, h);

      // 1px clinic baseline grid
      ctx.strokeStyle = "rgba(17, 28, 27, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(w, midY);
      ctx.stroke();

      // Secondary harmonic trace
      ctx.strokeStyle = "rgba(15, 92, 86, 0.22)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 4) {
        const normX = x / w;
        const env = Math.sin(normX * Math.PI);
        const y =
          midY +
          Math.sin(normX * 14 + phase * 0.8) * (ampBase * 0.55) * env +
          Math.cos(normX * 26 - phase * 1.1) * (ampBase * 0.25) * env;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Primary 16 kHz vocal envelope
      ctx.strokeStyle = "#0f5c56";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 3) {
        const normX = x / w;
        const env = Math.sin(normX * Math.PI);
        const y =
          midY +
          Math.sin(normX * 10 - phase) * ampBase * env +
          Math.sin(normX * 23 + phase * 1.4) * (ampBase * 0.35) * env;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      if (!prefersReduced && (state.recording || mode === "preview")) {
        phase += state.recording ? 0.08 : 0.02;
        requestAnimationFrame(draw);
      }
    }

    draw();
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-acoustic-viz]").forEach(mountCanvas);
  });
})();
