(function () {
  var $ = function (id) { return document.getElementById(id); };
  var pill = $("pill"), pillText = $("pillText"), fps = $("fps"), pairedTag = $("paired");
  var top = $("top"), pct = $("pct"), barFill = $("barFill");
  var chips = $("chips"), english = $("english"), empty = $("empty");
  var voiceBtn = $("voice"), voiceBar = $("voiceBar"), voiceHint = $("voiceHint"), rateInput = $("rate");
  var debugEl = $("debug");
  var lastChips = "";
  var firstState = true;

  // Show only a word the model is fairly sure about; below this the headline stays "Ready".
  var SHOW_MIN = 0.8;

  function pretty(word) { return word.replace(/_/g, " "); }

  // ---------------------------------------------------------------- voice (off until the user taps)

  var canSpeak = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  var voiceOn = false;        // never saved: the page always starts silent
  var chosenVoice = null;
  var prevEnglish = "";       // so a sentence is spoken once, only when it changes
  var wakeLock = null;
  var debugOn = new URLSearchParams(window.location.search).get("debug") === "1";
  var lastGlossChangeAt = 0;  // performance.now() when the word list last changed
  var timing = { sentenceAfterGloss: null, speechStart: null };

  function savedRate() {
    try {
      var v = parseFloat(window.localStorage.getItem("asl_rate"));
      return v >= 0.7 && v <= 1.3 ? v : 1;
    } catch (e) { return 1; }
  }
  rateInput.value = String(savedRate());
  rateInput.addEventListener("input", function () {
    try { window.localStorage.setItem("asl_rate", rateInput.value); } catch (e) { /* private mode */ }
  });

  // Prefer an English voice stored on the phone: the hotspot has no internet for network voices.
  function pickVoice() {
    if (!canSpeak) return;
    var voices = window.speechSynthesis.getVoices() || [];
    var english_ = voices.filter(function (v) { return /^en([-_]|$)/i.test(v.lang); });
    chosenVoice = english_.filter(function (v) { return v.localService; })[0] || english_[0] || null;
    updateHint();
  }
  if (canSpeak) {
    pickVoice();
    if ("onvoiceschanged" in window.speechSynthesis) window.speechSynthesis.onvoiceschanged = pickVoice;
  }

  function updateHint() {
    var notes = [];
    if (!canSpeak) {
      notes.push("This browser cannot speak.");
    } else if (voiceOn) {
      var haveVoices = (window.speechSynthesis.getVoices() || []).length > 0;
      if (haveVoices && (!chosenVoice || !chosenVoice.localService)) {
        notes.push("No offline English voice found. Install one in the phone's text-to-speech settings.");
      }
      if (!("wakeLock" in navigator)) {
        notes.push("Keep the screen on, or speech stops when the phone locks.");
      }
    }
    voiceHint.textContent = notes.join(" ");
  }

  function speak(text, isTest) {
    if (!canSpeak || !voiceOn) return;
    var synth = window.speechSynthesis;
    synth.cancel();
    var u = new SpeechSynthesisUtterance(text);
    u.lang = chosenVoice ? chosenVoice.lang : "en-US";
    if (chosenVoice) u.voice = chosenVoice;
    u.rate = parseFloat(rateInput.value) || 1;
    var requestedAt = performance.now();
    u.onstart = function () {
      if (!isTest) {
        timing.speechStart = performance.now() - requestedAt;
        renderDebug();
      }
    };
    synth.speak(u);
  }

  function stopSpeaking() {
    if (canSpeak) window.speechSynthesis.cancel();
  }

  function acquireWakeLock() {
    if (!voiceOn || !("wakeLock" in navigator) || wakeLock) return;
    navigator.wakeLock.request("screen").then(function (lock) {
      wakeLock = lock;
      lock.addEventListener("release", function () { wakeLock = null; });
    }).catch(function () { wakeLock = null; });
  }
  function releaseWakeLock() {
    if (wakeLock) { wakeLock.release().catch(function () {}); wakeLock = null; }
  }
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible") acquireWakeLock();
  });

  function setVoice(on) {
    voiceOn = on;
    voiceBtn.setAttribute("aria-pressed", on ? "true" : "false");
    var label = on ? "Voice on" : "Voice off";
    voiceBtn.setAttribute("aria-label", label);
    voiceBtn.title = label;
    if (on) {
      voiceBar.hidden = false;
      pickVoice();
      speak("Voice on", true);   // inside the tap, which phones require before they allow sound
      acquireWakeLock();
    } else {
      stopSpeaking();
      releaseWakeLock();
      voiceBar.hidden = true;
    }
    updateHint();
  }

  if (!canSpeak) {
    voiceBtn.disabled = true;
    voiceBtn.title = "This browser cannot speak";
    voiceBar.hidden = false;
    updateHint();
  }
  voiceBtn.addEventListener("click", function () { setVoice(!voiceOn); });

  function renderDebug() {
    if (!debugOn) return;
    debugEl.hidden = false;
    var parts = [];
    if (timing.sentenceAfterGloss !== null) parts.push("last word to sentence shown: " + Math.round(timing.sentenceAfterGloss) + " ms");
    if (timing.speechStart !== null) parts.push("sentence shown to speech started: " + Math.round(timing.speechStart) + " ms");
    debugEl.textContent = parts.length ? parts.join("   |   ") : "debug on: waiting for a sentence";
  }

  // ---------------------------------------------------------------- state from the Nano

  var PHASE_TEXT = {
    idle: "Press the glasses button to start the camera.",
    positioning: "Camera on, model off: get into frame, then press the button to start translating.",
    translating: "Translating: sign now. Press the button when you are done.",
    interpreting: "Writing the sentence..."
  };

  function render(s) {
    var phaseEl = $("phase");
    var phaseText = PHASE_TEXT[s.phase] || "";   // an older Nano build sends no phase
    phaseEl.textContent = phaseText;
    phaseEl.className = "phase " + (s.phase || "");
    phaseEl.hidden = !phaseText;

    pill.className = "pill " + (s.has_frame ? "live" : "wait");
    pillText.textContent = s.has_frame ? "Live" : "Waiting";
    pairedTag.hidden = !s.paired;
    fps.textContent = s.fps ? s.fps.toFixed(0) + " fps" : "-- fps";

    var qualityHint = $("qualityHint");
    qualityHint.textContent = s.quality_reason || "";
    qualityHint.hidden = !s.quality_reason;
    var hasSign = !s.quality_reason && s.top && s.confidence >= SHOW_MIN;
    top.textContent = hasSign ? pretty(s.top) : "Ready";
    top.className = "top-word" + (hasSign ? "" : " idle");
    pct.textContent = hasSign ? Math.round(s.confidence * 100) + "%" : "";
    barFill.style.width = hasSign ? Math.round(s.confidence * 100) + "%" : "0";

    var key = s.glosses.join("|");
    if (key !== lastChips) {
      lastChips = key;
      lastGlossChangeAt = performance.now();
      chips.textContent = "";
      s.glosses.forEach(function (g) {
        var el = document.createElement("span");
        el.className = "chip";
        el.textContent = pretty(g);
        chips.appendChild(el);
      });
    }

    // The words and the sentence are always shown. The speaker button only adds sound.
    var sentence = s.english || "";
    english.textContent = sentence;
    if (firstState) {
      // A sentence already on screen when the page opens is old news: never speak it, never time it.
      firstState = false;
      prevEnglish = sentence;
    } else if (sentence !== prevEnglish) {
      if (sentence) {
        timing.sentenceAfterGloss = performance.now() - lastGlossChangeAt;
        timing.speechStart = null;
        renderDebug();
        speak(sentence, false);   // does nothing while voice is off
      }
      prevEnglish = sentence;
    }
    empty.hidden = s.glosses.length > 0 || !!s.english;
  }

  function offline() {
    pill.className = "pill wait";
    pillText.textContent = "Offline";
  }

  function poll() {
    fetch("/api/state", { cache: "no-store", credentials: "same-origin" })
      .then(function (r) {
        if (r.status === 403) { window.location.reload(); throw new Error("not paired"); }
        return r.json();
      })
      .then(render)
      .catch(offline)
      .then(function () { setTimeout(poll, 300); });
  }

  $("clear").addEventListener("click", function () {
    stopSpeaking();
    fetch("/api/clear", { method: "POST", credentials: "same-origin" }).then(function () {
      lastChips = "";
      prevEnglish = "";
      render({ has_frame: true, paired: true, fps: 0, glosses: [], english: "", top: "", confidence: 0 });
    });
  });

  // Fetch the newest JPEG only after the previous one has been decoded. A slow
  // phone never builds a stream of old JPEGs in its HTTP/browser buffers.
  var frameSeq = "", frameUrl = null;
  async function pullFrame() {
    if (document.visibilityState === "hidden") {
      setTimeout(pullFrame, 500);
      return;
    }
    var started = performance.now(), pause = 67, nextUrl = null;
    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, 2000);
    try {
      var response = await fetch("/api/frame.jpg?after=" + encodeURIComponent(frameSeq), {
        cache: "no-store", credentials: "same-origin", signal: controller.signal
      });
      if (response.status === 403) { window.location.reload(); return; }
      if (response.status !== 204) {
        if (!response.ok) throw new Error("preview HTTP " + response.status);
        nextUrl = URL.createObjectURL(await response.blob());
        var image = new Image();
        image.src = nextUrl;
        await image.decode();
        $("stream").src = nextUrl;
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        frameUrl = nextUrl;
        nextUrl = null;
        frameSeq = response.headers.get("X-Frame-Sequence") || "";
      }
    } catch (_error) {
      pause = 500;  // retry after a temporary Wi-Fi loss without reloading the page
    } finally {
      clearTimeout(timer);
      if (nextUrl) URL.revokeObjectURL(nextUrl);
      setTimeout(pullFrame, Math.max(0, pause - (performance.now() - started)));
    }
  }

  pullFrame();
  renderDebug();
  poll();
})();
