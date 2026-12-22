/* Interactive ECG paper calculator for the VentriQ docs.
 *
 * Any element with class "vq-calc" gets wired up. Uses the same conventions as the
 * VentriQ renderer: 25 mm/s paper speed, 10 mm/mV gain, 1 mm minor / 5 mm major grid,
 * and an adjustable mm-per-z-score-unit amplitude scale for EchoNext waveforms.
 * Re-initializes on every page view because the site uses Material's instant loading.
 */
(function () {
  "use strict";

  function gaussian(x, mu, sigma, amp) {
    return amp * Math.exp(-0.5 * Math.pow((x - mu) / sigma, 2));
  }

  // Synthetic PQRST complex in z-score-like units; t is seconds since beat onset.
  function beat(t) {
    return (
      gaussian(t, 0.12, 0.025, 0.25) + // P
      gaussian(t, 0.24, 0.008, -0.35) + // Q
      gaussian(t, 0.26, 0.011, 2.4) + // R
      gaussian(t, 0.285, 0.01, -0.6) + // S
      gaussian(t, 0.5, 0.05, 0.55) // T
    );
  }

  function cssVar(el, name, fallback) {
    var v = getComputedStyle(el).getPropertyValue(name).trim();
    return v || fallback;
  }

  function draw(root, state) {
    var canvas = root.querySelector("canvas");
    if (!canvas) return;
    var dpr = window.devicePixelRatio || 1;
    var cssW = canvas.clientWidth || 600;
    var cssH = canvas.clientHeight || 150;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var dark = document.body.getAttribute("data-md-color-scheme") === "slate";
    var paper = dark ? "#1f1a1c" : "#ffffff";
    var minor = dark ? "rgba(248,113,113,0.18)" : "#fecaca";
    var major = dark ? "rgba(248,113,113,0.45)" : "#f87171";
    var trace = cssVar(root, "--md-default-fg-color", dark ? "#e5e7eb" : "#111827");

    var pxPerMm = 4; // preview zoom: 1 mm of paper = 4 CSS px
    ctx.fillStyle = paper;
    ctx.fillRect(0, 0, cssW, cssH);

    for (var mm = 0; mm * pxPerMm <= cssW; mm++) {
      ctx.strokeStyle = mm % 5 === 0 ? major : minor;
      ctx.lineWidth = mm % 5 === 0 ? 1 : 0.5;
      ctx.beginPath();
      ctx.moveTo(mm * pxPerMm + 0.5, 0);
      ctx.lineTo(mm * pxPerMm + 0.5, cssH);
      ctx.stroke();
    }
    for (var mmY = 0; mmY * pxPerMm <= cssH; mmY++) {
      ctx.strokeStyle = mmY % 5 === 0 ? major : minor;
      ctx.lineWidth = mmY % 5 === 0 ? 1 : 0.5;
      ctx.beginPath();
      ctx.moveTo(0, mmY * pxPerMm + 0.5);
      ctx.lineTo(cssW, mmY * pxPerMm + 0.5);
      ctx.stroke();
    }

    var rr = 60 / state.hr; // seconds between beats
    var baselineMm = (cssH / pxPerMm) * 0.68;
    ctx.strokeStyle = trace;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    var totalSec = cssW / pxPerMm / state.speed;
    for (var i = 0; i <= cssW; i++) {
      var tSec = (i / cssW) * totalSec;
      var z = beat(tSec % rr);
      var yMm = baselineMm - z * state.scale;
      var y = Math.max(1, Math.min(cssH - 1, yMm * pxPerMm));
      if (i === 0) ctx.moveTo(i, y);
      else ctx.lineTo(i, y);
    }
    ctx.stroke();
  }

  function init(root) {
    if (root.dataset.vqReady === "1") return;
    root.dataset.vqReady = "1";

    var q = function (name) {
      return root.querySelector('[data-vq="' + name + '"]');
    };
    var fmt = function (v, digits) {
      return isFinite(v) ? Number(v).toFixed(digits) : "-";
    };

    function update() {
      var speed = parseFloat(q("speed").value) || 25;
      var gain = parseFloat(q("gain").value) || 10;
      var hMm = parseFloat(q("hmm").value);
      var vMm = parseFloat(q("vmm").value);
      var rrMm = parseFloat(q("rrmm").value);
      var scale = parseFloat(q("scale").value) || 6;

      q("seconds").textContent = fmt(hMm / speed, 3) + " s (" + fmt((1000 * hMm) / speed, 0) + " ms)";
      q("millivolts").textContent = fmt(vMm / gain, 2) + " mV";
      q("zscore").textContent = fmt(vMm / scale, 2) + " SD";
      var hr = rrMm > 0 ? (60 * speed) / rrMm : NaN;
      q("hr").textContent = fmt(hr, 0) + " bpm";
      q("scale-label").textContent = fmt(scale, 1);

      draw(root, { speed: speed, scale: scale, hr: isFinite(hr) && hr > 20 && hr < 250 ? hr : 75 });
    }

    root.querySelectorAll("input, select").forEach(function (el) {
      el.addEventListener("input", update);
    });
    window.addEventListener("resize", update);
    new MutationObserver(update).observe(document.body, {
      attributes: true,
      attributeFilter: ["data-md-color-scheme"],
    });
    update();
  }

  function initAll() {
    document.querySelectorAll(".vq-calc").forEach(init);
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(initAll);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
