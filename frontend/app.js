// RAANVA frontend controller
(() => {
  const state = {
    lang: "en",
    selectedFile: null,
    latitude: null,
    longitude: null,
    locationName: "",
    lastResult: null,
  };

  const $ = (id) => document.getElementById(id);
  const t = (key) => (window.RAANVA_I18N[state.lang] && window.RAANVA_I18N[state.lang][key]) || window.RAANVA_I18N.en[key] || key;

  function applyTranslations() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      el.textContent = t(k);
    });
    $("manualLocationInput").placeholder = t("manualPlaceholder");
    $("irrigationInput").placeholder = t("irrigationPlaceholder");
    $("langEnBtn").classList.toggle("active", state.lang === "en");
    $("langMrBtn").classList.toggle("active", state.lang === "mr");
    refreshHealth();
    if (state.lastResult) {
      renderResults(state.lastResult);
    }
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const mp = $("modelStatusPill");
      if (data.auto_train && data.auto_train.is_training) {
        mp.textContent = state.lang === "mr" ? "मॉडेल रि-ट्रेन होत आहे..." : "Retraining Model...";
        mp.className = "pill-status warn";
      } else {
        mp.textContent = data.model_ready ? t("modelReady") : t("modelPending");
        mp.className = "pill-status " + (data.model_ready ? "ok" : "warn");
      }

      const gp = $("geminiStatusPill");
      gp.textContent = data.gemini_api_configured ? t("geminiReady") : t("geminiFallback");
      gp.className = "pill-status " + (data.gemini_api_configured ? "ok" : "warn");

      // Dynamically populate crop selector with all trained crops
      if (Array.isArray(data.crops) && data.crops.length > 0) {
        const sel = $("cropSelect");
        const prev = sel.value;
        sel.innerHTML = data.crops
          .map((c) => `<option value="${c}">${c} (${data.num_classes} ${state.lang === "mr" ? "वर्ग सक्रिय" : "classes trained"})</option>`)
          .join("");
        if (data.crops.includes(prev)) sel.value = prev;
      }
    } catch {
      $("modelStatusPill").textContent = "API Offline";
      $("modelStatusPill").className = "pill-status warn";
    }
  }

  function setSelectedFile(file) {
    if (!file) return;
    state.selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      $("previewImg").src = e.target.result;
      $("previewImg").classList.remove("hidden");
      $("uploadPlaceholder").classList.add("hidden");
      $("uploadBtn").textContent = t("changePhoto");
    };
    reader.readAsDataURL(file);
    hideError();
  }

  function showError(msg) {
    const box = $("errorBox");
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function hideError() {
    $("errorBox").classList.add("hidden");
  }

  function showLocationStatus(msg, mode = "ok") {
    const el = $("locationStatus");
    el.className = "location-status" + (mode === "error" ? " error" : mode === "loading" ? " loading" : "");
    if (mode === "loading") {
      el.innerHTML = `<span class="spinner-inline" aria-hidden="true"></span><span></span>`;
      el.querySelector("span:last-child").textContent = msg;
    } else {
      el.textContent = msg;
    }
    el.classList.remove("hidden");
  }

  function setLocationBusy(busy) {
    $("gpsBtn").disabled = busy;
    $("lookupLocationBtn").disabled = busy;
    $("manualLocationInput").disabled = busy;
  }

  function requestGpsLocation() {
    if (!navigator.geolocation) {
      showLocationStatus(t("gpsUnavailable"), "error");
      return;
    }
    setLocationBusy(true);
    showLocationStatus(t("gpsDetecting"), "loading");
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        state.latitude = pos.coords.latitude;
        state.longitude = pos.coords.longitude;
        state.locationName = "";
        showLocationStatus(
          `${t("gpsDetecting")} (${state.latitude.toFixed(4)}, ${state.longitude.toFixed(4)})`,
          "loading"
        );
        try {
          const r = await fetch(`/api/weather?lat=${state.latitude}&lon=${state.longitude}`);
          if (r.ok) {
            const w = await r.json();
            if (w.location && w.location.name) {
              state.locationName = w.location.name;
              showLocationStatus(
                `📍 ${t("gpsReady")}: ${w.location.name} (${state.latitude.toFixed(3)}, ${state.longitude.toFixed(3)})`,
                "ok"
              );
              return;
            }
          }
          showLocationStatus(
            `📍 ${t("gpsReady")}: ${state.latitude.toFixed(4)}, ${state.longitude.toFixed(4)}`,
            "ok"
          );
        } catch {
          showLocationStatus(
            `📍 ${t("gpsReady")}: ${state.latitude.toFixed(4)}, ${state.longitude.toFixed(4)}`,
            "ok"
          );
        } finally {
          setLocationBusy(false);
        }
      },
      (err) => {
        setLocationBusy(false);
        if (err.code === err.PERMISSION_DENIED) {
          showLocationStatus(t("gpsDenied"), "error");
        } else {
          showLocationStatus(t("gpsUnavailable"), "error");
        }
      },
      { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 }
    );
  }

  async function lookupManualLocation() {
    const q = $("manualLocationInput").value.trim();
    if (!q) return;
    setLocationBusy(true);
    showLocationStatus(`${t("manualSearching")} (${q})`, "loading");
    try {
      const res = await fetch(`/api/geocode?q=${encodeURIComponent(q)}`);
      const data = await res.json();
      if (!res.ok) {
        showLocationStatus(data.detail || "Location not found.", "error");
        return;
      }
      state.latitude = data.latitude;
      state.longitude = data.longitude;
      state.locationName = data.display_name;
      showLocationStatus(
        `📍 ${data.display_name} (${t("coordsLabel")}: ${data.latitude.toFixed(3)}, ${data.longitude.toFixed(3)})`,
        "ok"
      );
    } catch {
      showLocationStatus("Unable to reach geocoding service. Check internet connection.", "error");
    } finally {
      setLocationBusy(false);
    }
  }

  function levelBadgeClass(level) {
    const l = (level || "").toLowerCase();
    if (l === "high") return "badge badge-high";
    if (l === "low") return "badge badge-low";
    return "badge badge-moderate";
  }

  function soilBadgeClass(cls) {
    const c = (cls || "").toLowerCase();
    if (c.includes("excess")) return "badge badge-soil-excess";
    if (c.includes("wet")) return "badge badge-soil-wet";
    if (c.includes("dry")) return "badge badge-soil-dry";
    return "badge badge-soil-moist";
  }

  function renderHourlyRainChart(hourly) {
    const wrap = $("hourlyRainChart");
    if (!hourly || !hourly.length) {
      wrap.innerHTML = `<div class="hint">${t("noRainData")}</div>`;
      return;
    }
    const maxVal = Math.max(1, ...hourly.map((h) => Number(h.precipitation_mm || 0)));
    const w = 680;
    const h = 120;
    const padB = 22;
    const padT = 14;
    const barW = Math.floor((w - 20) / hourly.length) - 3;

    const bars = hourly
      .map((item, idx) => {
        const val = Number(item.precipitation_mm || 0);
        const bh = Math.max(2, Math.round((val / maxVal) * (h - padB - padT)));
        const x = 10 + idx * (barW + 3);
        const y = h - padB - bh;
        const hr = (item.time || "").slice(11, 13);
        const label = idx % 3 === 0 ? `<text x="${x + barW / 2}" y="${h - 6}" text-anchor="middle" font-size="9" fill="#526356">${hr}h</text>` : "";
        const title = `${item.time}: ${val} mm (${item.probability_pct ?? "--"}%)`;
        return `<g><title>${title}</title><rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${val > 0 ? "#1d4ed8" : "#cbd5e1"}" />${label}</g>`;
      })
      .join("");

    wrap.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:135px" role="img" aria-label="24h rainfall forecast">${bars}</svg>`;
  }

  function renderResults(data) {
    state.lastResult = data;
    $("resultsSection").classList.remove("hidden");

    // 1. Prediction
    const pred = data.prediction;
    const isHealthy = Boolean(pred.is_healthy);
    const db = $("diseaseBadge");
    db.textContent = isHealthy ? t("healthyBadge") : t("diseasedBadge");
    db.className = "badge " + (isHealthy ? "badge-healthy" : "badge-disease");

    $("diseaseNameText").textContent = pred.display_name;
    $("confidencePctText").textContent = `${pred.confidence_pct.toFixed(2)}%`;
    $("confidenceBar").style.width = `${Math.min(100, Math.max(2, pred.confidence_pct))}%`;
    $("confidenceNoteText").textContent =
      (data.risk_analysis && data.risk_analysis.confirmed_image_detection && data.risk_analysis.confirmed_image_detection.confidence_note) || "";

    const altEl = $("alternativesList");
    altEl.innerHTML = (pred.alternative_predictions || [])
      .map(
        (a) =>
          `<div class="alt-item"><span>${a.display_name}</span><strong>${Number(a.confidence_pct).toFixed(2)}%</strong></div>`
      )
      .join("");

    // 2. Soil Estimation
    const soil = data.soil_estimation || {};
    $("soilDisclaimerText").textContent = state.lang === "mr" ? (soil.disclaimer_mr || soil.disclaimer || "") : (soil.disclaimer || "");
    const sb = $("soilBadge");
    sb.textContent = state.lang === "mr" ? (soil.classification_mr || soil.classification || "Unavailable") : (soil.classification || "Unavailable");
    sb.className = soilBadgeClass(soil.classification);
    $("soilGuidanceText").textContent = soil.practical_guidance || "";
    $("soilUpcomingText").textContent = soil.upcoming_rainfall_impact ? `${t("soilImpactLabel")}: ${soil.upcoming_rainfall_impact}` : "";
    $("soilDriversList").innerHTML = (soil.driving_factors || []).map((d) => `<li>${d}</li>`).join("");

    // 3. Weather & Rainfall
    const we = $("weatherErrorBox");
    if (data.weather_error || !data.weather) {
      we.textContent = data.weather_error || t("weatherUnavailable");
      we.classList.remove("hidden");
      $("weatherContent").classList.add("hidden");
    } else {
      we.classList.add("hidden");
      $("weatherContent").classList.remove("hidden");
      const w = data.weather;
      const c = w.current || {};
      const rf = w.rainfall || {};

      $("weatherLocationLine").textContent = `📍 ${w.location.name} (${w.location.latitude}, ${w.location.longitude}) · Source: ${w.source}`;
      $("wTemp").textContent = c.temperature_c != null ? `${c.temperature_c}°C` : "--";
      $("wHumidity").textContent = c.relative_humidity_pct != null ? `${c.relative_humidity_pct}%` : "--";
      $("wWind").textContent = c.wind_speed_kmh != null ? `${c.wind_speed_kmh} km/h` : "--";
      $("wCurRain").textContent = c.precipitation_mm != null ? `${c.precipitation_mm} mm` : "--";
      $("wRain24").textContent = rf.rainfall_prev_24h_mm != null ? `${rf.rainfall_prev_24h_mm} mm` : "--";
      $("wRain7d").textContent = rf.rainfall_prev_7d_mm != null ? `${rf.rainfall_prev_7d_mm} mm` : "--";
      $("wRainNext24").textContent = rf.rainfall_next_24h_mm != null ? `${rf.rainfall_next_24h_mm} mm` : "--";
      $("wProb24").textContent = rf.max_precip_prob_next_24h_pct != null ? `${rf.max_precip_prob_next_24h_pct}%` : "--";
      $("wLastRain").textContent = rf.time_since_last_rain_display || t("noRainData");
      $("wNextRain").textContent = rf.time_until_next_rain_display || t("noRainData");

      renderHourlyRainChart(rf.hourly_forecast_next_24h || []);

      $("dailyForecastStrip").innerHTML = (w.daily_forecast || [])
        .map(
          (d) =>
            `<div class="daily-tile">
              <div style="font-weight:700">${d.date}</div>
              <div>${d.temp_min_c ?? "--"}° / ${d.temp_max_c ?? "--"}°C</div>
              <div style="color:#1d4ed8">💧 ${d.precipitation_sum_mm ?? 0} mm</div>
              <div class="hint">${d.precipitation_prob_max_pct ?? 0}%</div>
            </div>`
        )
        .join("");
    }

    // 4. Risk Analysis
    const risk = data.risk_analysis || {};
    const orb = $("overallRiskBadge");
    orb.textContent = risk.overall_environmental_pressure || "Low";
    orb.className = levelBadgeClass(risk.overall_environmental_pressure);

    $("increasingList").innerHTML = (risk.factors_increasing_risk || []).length
      ? risk.factors_increasing_risk.map((x) => `<li>${x}</li>`).join("")
      : `<li class="hint">—</li>`;

    $("decreasingList").innerHTML = (risk.factors_decreasing_risk || []).length
      ? risk.factors_decreasing_risk.map((x) => `<li>${x}</li>`).join("")
      : `<li class="hint">—</li>`;

    const fr = risk.potential_future_risks || [];
    $("futureRisksContainer").innerHTML = fr.length
      ? fr
          .map(
            (r) =>
              `<div class="future-risk-item">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap">
                  <strong>${state.lang === "mr" ? r.disease_name_mr : r.disease_name}</strong>
                  <span class="${levelBadgeClass(r.environmental_risk_level)}">${r.environmental_risk_level}</span>
                </div>
                <div class="hint">${r.pathogen_type}</div>
                <ul class="list-clean">${(r.supporting_reasons || []).map((s) => `<li>${s}</li>`).join("")}</ul>
              </div>`
          )
          .join("")
      : `<div class="hint" style="margin-top:6px">${t("noFutureRisks")}</div>`;

    // 5. AI Agricultural Report
    const ai = data.ai_report || {};
    const rep = ai.report || {};
    const rsb = $("reportSourceBadge");
    rsb.textContent = ai.gemini_used ? t("sourceGemini") : t("sourceFallback");
    rsb.className = "badge " + (ai.gemini_used ? "badge-healthy" : "badge-moderate");

    const notice = $("reportNoticeBox");
    if (ai.notice) {
      notice.textContent = ai.notice;
      notice.classList.remove("hidden");
    } else {
      notice.classList.add("hidden");
    }

    // Simple AI paragraph summary (What, Why & Solution) shown BEFORE detailed blocks
    const summaryText =
      rep.simple_summary_paragraph ||
      [rep.detected_disease, rep.possible_causes, rep.recommended_treatment]
        .filter(Boolean)
        .join(" ");
    $("aiSummaryParagraph").textContent = summaryText || "—";

    const blocks = [
      ["rDetected", rep.detected_disease, false],
      ["rSymptoms", rep.symptoms, false],
      ["rCauses", rep.possible_causes, false],
      ["rEnv", rep.environmental_factors, false],
      ["rFuture", rep.potential_future_risks, false],
      ["rPrev", rep.preventive_measures, false],
      ["rTreat", rep.recommended_treatment, false],
      ["rSafety", rep.pesticide_fungicide_guidance_and_safety, true],
    ];
    $("reportGrid").innerHTML = blocks
      .map(
        ([labelKey, val, isSafety]) =>
          `<div class="report-block ${isSafety ? "safety" : ""}">
            <h4>${t(labelKey)}</h4>
            <p>${val || "—"}</p>
          </div>`
      )
      .join("");
  }

  async function runAnalysis() {
    hideError();
    if (!state.selectedFile) {
      showError(t("errNoImage"));
      return;
    }

    const btn = $("analyzeBtn");
    const origText = btn.textContent;
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> ${t("analyzingText")}`;

    const form = new FormData();
    form.append("image", state.selectedFile);
    form.append("crop_type", $("cropSelect").value || "Tomato");
    form.append("language", state.lang);

    const manualLoc = $("manualLocationInput").value.trim();
    if (state.latitude != null && state.longitude != null) {
      form.append("latitude", String(state.latitude));
      form.append("longitude", String(state.longitude));
    }
    if (state.locationName || manualLoc) {
      form.append("location_name", state.locationName || manualLoc);
    }

    const st = $("soilTypeSelect").value;
    const so = $("soilObsSelect").value;
    const irr = $("irrigationInput").value.trim();
    if (st) form.append("manual_soil_type", st);
    if (so) form.append("manual_soil_moisture", so);
    if (irr) form.append("manual_irrigation_notes", irr);

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        showError(data.detail || t("errGeneric"));
        return;
      }
      renderResults(data);
      $("resultsSection").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch {
      showError("Unable to reach the RAANVA backend server. Make sure FastAPI is running.");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  async function openModelModal() {
    $("modelModal").classList.remove("hidden");
    const body = $("modelModalBody");
    body.innerHTML = "Loading model metrics...";
    try {
      const [res, trRes] = await Promise.all([
        fetch("/api/model-info"),
        fetch("/api/training/status"),
      ]);
      const info = await res.json();
      const tr = await trRes.json();

      const autoTrainHtml = `
        <div class="alert-box ${tr.is_training ? "alert-warn" : (tr.phase === "error" ? "alert-error" : "alert-info")}" style="margin-top:0; margin-bottom:14px">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap">
            <strong>Auto-Train Watcher: ${tr.auto_train_enabled ? "ON" : "OFF"} · ${tr.phase}</strong>
            <div style="display:flex; gap:6px; flex-wrap:wrap">
              <button id="checkNewDatasetBtn" class="btn btn-secondary" type="button" style="padding:6px 10px; font-size:0.78rem">
                ${state.lang === "mr" ? "नवीन डेटासेट तपासा" : "Check New Dataset"}
              </button>
              <button id="toggleAutoTrainBtn" class="btn btn-secondary" type="button" style="padding:6px 10px; font-size:0.78rem">
                ${tr.auto_train_enabled ? (state.lang === "mr" ? "बंद करा" : "Disable") : (state.lang === "mr" ? "सुरू करा" : "Enable")}
              </button>
            </div>
          </div>
          <div class="hint" style="margin-top:4px; color:inherit">
            Watching <code>dataset/</code> — detected <strong>${tr.current_total_images}</strong> images across <strong>${tr.current_num_classes}</strong> classes (${(tr.current_crops || []).join(", ") || "—"}).
            ${tr.last_train_message ? `<br/>${tr.last_train_message}` : ""}
            ${tr.last_log_line && tr.is_training ? `<br/><code>${tr.last_log_line}</code>` : ""}
            ${tr.last_error ? `<br/><strong>Error:</strong> ${tr.last_error}` : ""}
          </div>
        </div>
      `;

      let metricsHtml = "";
      if (!info.model.model_ready || !info.metrics) {
        metricsHtml = `<div class="alert-box alert-warn">Trained model metrics are not available yet. Run <code>python -m backend.training.train_model</code>.</div>`;
      } else {
        const m = info.metrics.test_metrics;
        const ds = info.metrics.dataset_splits;
        metricsHtml = `
          <div class="hint" style="margin-bottom:8px">
            Architecture: <strong>${info.model.model_architecture}</strong> · Input: <strong>${info.model.image_size.join("×")}</strong> ·
            Splits — Train: ${ds.train_images}, Val: ${ds.validation_images}, Test: ${ds.test_images}
          </div>
          <div class="metrics-row cols-4">
            <div class="metric-box"><div class="metric-label">Test Accuracy</div><div class="metric-val">${(m.accuracy * 100).toFixed(2)}%</div></div>
            <div class="metric-box"><div class="metric-label">Weighted Precision</div><div class="metric-val">${(m.precision_weighted * 100).toFixed(2)}%</div></div>
            <div class="metric-box"><div class="metric-label">Weighted Recall</div><div class="metric-val">${(m.recall_weighted * 100).toFixed(2)}%</div></div>
            <div class="metric-box"><div class="metric-label">Weighted F1-Score</div><div class="metric-val">${(m.f1_weighted * 100).toFixed(2)}%</div></div>
          </div>
          <div class="modal-plots">
            ${info.artifacts.confusion_matrix_available ? `<div><div class="hint" style="font-weight:600;margin-bottom:4px">Confusion Matrix (Test Set)</div><img src="/api/model-artifacts/confusion_matrix.png?t=${Date.now()}" alt="Confusion Matrix" /></div>` : ""}
            ${info.artifacts.training_history_available ? `<div><div class="hint" style="font-weight:600;margin-bottom:4px">Training & Validation Curves</div><img src="/api/model-artifacts/training_history.png?t=${Date.now()}" alt="Training Curves" /></div>` : ""}
          </div>
        `;
      }
      body.innerHTML = autoTrainHtml + metricsHtml;

      $("checkNewDatasetBtn").addEventListener("click", async () => {
        const r = await fetch("/api/training/check", { method: "POST" });
        const d = await r.json();
        alert(d.reason || "Check completed.");
        openModelModal();
        refreshHealth();
      });
      $("toggleAutoTrainBtn").addEventListener("click", async () => {
        await fetch("/api/training/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: !tr.auto_train_enabled }),
        });
        openModelModal();
        refreshHealth();
      });
    } catch {
      body.innerHTML = `<div class="alert-box alert-error">Failed to fetch model metrics.</div>`;
    }
  }

  // Event listeners
  $("uploadBtn").addEventListener("click", () => $("fileInput").click());
  $("cameraBtn").addEventListener("click", () => $("cameraInput").click());
  $("fileInput").addEventListener("change", (e) => setSelectedFile(e.target.files[0]));
  $("cameraInput").addEventListener("change", (e) => setSelectedFile(e.target.files[0]));

  const uz = $("uploadZone");
  uz.addEventListener("dragover", (e) => {
    e.preventDefault();
    uz.classList.add("dragover");
  });
  uz.addEventListener("dragleave", () => uz.classList.remove("dragover"));
  uz.addEventListener("drop", (e) => {
    e.preventDefault();
    uz.classList.remove("dragover");
    if (e.dataTransfer.files.length) setSelectedFile(e.dataTransfer.files[0]);
  });

  $("gpsBtn").addEventListener("click", requestGpsLocation);
  $("lookupLocationBtn").addEventListener("click", lookupManualLocation);
  $("manualLocationInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      lookupManualLocation();
    }
  });
  $("analyzeBtn").addEventListener("click", runAnalysis);
  $("langEnBtn").addEventListener("click", () => {
    state.lang = "en";
    applyTranslations();
  });
  $("langMrBtn").addEventListener("click", () => {
    state.lang = "mr";
    applyTranslations();
  });
  $("openModelModalBtn").addEventListener("click", openModelModal);
  $("closeModelModalBtn").addEventListener("click", () => $("modelModal").classList.add("hidden"));
  $("modelModal").addEventListener("click", (e) => {
    if (e.target === $("modelModal")) $("modelModal").classList.add("hidden");
  });

  // Init
  applyTranslations();
})();
