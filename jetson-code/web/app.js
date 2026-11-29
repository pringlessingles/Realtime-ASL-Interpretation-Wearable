(function () {
  var $ = function (id) { return document.getElementById(id); };
  var pill = $("pill"), pillText = $("pillText"), fps = $("fps");
  var top = $("top"), pct = $("pct"), barFill = $("barFill");
  var chips = $("chips"), english = $("english"), empty = $("empty");
  var lastChips = "";

  // Show only a word the model is fairly sure about; below this the headline stays "Ready".
  var SHOW_MIN = 0.4;

  function pretty(word) { return word.replace(/_/g, " "); }

  function render(s) {
    pill.className = "pill " + (s.has_frame ? "live" : "wait");
    pillText.textContent = s.has_frame ? "Live" : "Waiting";
    fps.textContent = s.fps ? s.fps.toFixed(0) + " fps" : "-- fps";

    var hasSign = s.top && s.confidence >= SHOW_MIN;
    top.textContent = hasSign ? pretty(s.top) : "Ready";
    top.className = "top-word" + (hasSign ? "" : " idle");
    pct.textContent = hasSign ? Math.round(s.confidence * 100) + "%" : "";
    barFill.style.width = hasSign ? Math.round(s.confidence * 100) + "%" : "0";

    var key = s.glosses.join("|");
    if (key !== lastChips) {
      lastChips = key;
      chips.textContent = "";
      s.glosses.forEach(function (g) {
        var el = document.createElement("span");
        el.className = "chip";
        el.textContent = pretty(g);
        chips.appendChild(el);
      });
    }
    english.textContent = s.english || "";
    empty.hidden = s.glosses.length > 0;
  }

  function offline() {
    pill.className = "pill wait";
    pillText.textContent = "Offline";
  }

  function poll() {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(render)
      .catch(offline)
      .then(function () { setTimeout(poll, 300); });
  }

  $("clear").addEventListener("click", function () {
    fetch("/api/clear", { method: "POST" }).then(function () {
      lastChips = "";
      render({ has_frame: true, fps: 0, glosses: [], english: "", top: "", confidence: 0 });
    });
  });

  poll();
})();
