// Browser-side collector UI for the Colab ASL TEST collection notebooks (many words per notebook).
//
// Same UI as training/collection/template/app.js, changed only so it steps through CFG.words:
// all takes of one word, then it waits for you to press "Start next word" before the next one.
//
// This file is inlined by make_test_notebooks.py into the "Run collection" cell and
// executed with IPython.display.Javascript. The config placeholder on the
// "const CFG" line below is replaced with a JSON object built by
// helpers.py:ui_config(). (The placeholder must appear exactly once in this file.)
//
// Flow per take:
//   flash word -> countdown 3..1 -> record N frames (corner counter) ->
//   upload frames to Python -> capture-timing check -> review/replay -> Good (save) / Bad (retry)
//
// Frames are always saved UNMIRRORED. MIRROR_PREVIEW only changes the live preview.
(async () => {
  const CFG = __CFG__;
  const FPS = CFG.fps;
  const N = CFG.numFrames;
  const W = CFG.width;
  const H = CFG.height;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const S = { stop: false };
  let cur = CFG.words[0]; // the word being recorded: { id, display }
  const ui = { mode: 'live', banner: null, count: null, rec: null, slate: null };
  let replay = null;
  // ---------------------------------------------------------------- DOM
  const root = document.createElement('div');
  root.style.cssText =
    'font-family:system-ui,Segoe UI,Roboto,sans-serif;max-width:780px;background:#16181d;' +
    'color:#e8eaed;padding:12px;border-radius:10px;box-sizing:border-box;';
  root.innerHTML = `
    <style>
      .aslb{padding:8px 14px;border:0;border-radius:6px;font-size:14px;cursor:pointer;background:#3a3f4b;color:#fff}
      .aslb:hover{filter:brightness(1.15)}
      .aslb.good{background:#1e8e3e;font-weight:600}
      .aslb.bad{background:#d93025;font-weight:600}
      .aslb.on{outline:2px solid #8ab4f8}
      .aslb:disabled{opacity:.5;cursor:default}
      .asl-row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
    </style>
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
      <div id="hdrWord" style="font-size:20px;font-weight:700;"></div>
      <div id="hdrCount" style="font-size:14px;opacity:.85;"></div>
    </div>
    <canvas id="view" width="${W}" height="${H}"
            style="width:100%;background:#000;border-radius:6px;display:block;"></canvas>
    <div id="msg" style="min-height:22px;margin:8px 0;font-size:14px;"></div>
    <div id="live" class="asl-row"></div>
    <div id="review" style="display:none;">
      <div id="qa" style="font-size:13px;line-height:1.5;margin-bottom:8px;"></div>
      <div class="asl-row">
        <button class="aslb" id="bPlay">Pause</button>
        <button class="aslb" id="bRestart">Replay</button>
        <span style="font-size:13px;">Speed:</span>
        <button class="aslb spd" data-s="1">1x</button>
        <button class="aslb spd" data-s="0.5">0.5x</button>
        <button class="aslb spd" data-s="0.25">0.25x</button>
      </div>
      <input type="range" id="scrub" min="0" max="${N - 1}" value="0" style="width:100%;">
      <div class="asl-row" style="margin-top:10px;">
        <button class="aslb good" id="bGood">Good - save</button>
        <button class="aslb bad" id="bBad">Bad - retry</button>
        <button class="aslb" id="bStop">Stop session</button>
      </div>
    </div>`;
  document.body.appendChild(root);
  const $ = (id) => root.querySelector('#' + id);
  const view = $('view');
  const vctx = view.getContext('2d');

  const say = (text, color) => {
    $('msg').textContent = text;
    $('msg').style.color = color || '#e8eaed';
  };
  const fail = (err) => {
    const m = err && err.message ? err.message : String(err);
    say('Error: ' + m + '  (re-run this cell to restart; saved takes are safe)', '#f28b82');
    $('live').innerHTML = '';
    $('review').style.display = 'none';
  };

  // ------------------------------------------------- Python bridge
  async function call(name, args) {
    if (!(window.google && google.colab && google.colab.kernel)) {
      throw new Error('google.colab.kernel not found - this notebook must run inside Google Colab.');
    }
    const r = await google.colab.kernel.invokeFunction(name, args || [], {});
    const out = r && r.data && r.data['application/json'];
    if (!out) throw new Error('No response from Python for ' + name);
    if (out.error) throw new Error(out.error);
    return out;
  }

  // ------------------------------------------------------ camera
  let stream = null;
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  const cap = document.createElement('canvas');
  cap.width = W;
  cap.height = H;
  const cctx = cap.getContext('2d');
  let presented = -1;
  let presentedSupported = false;
  let camFps = null;

  // Draw the current camera frame into the W x H capture canvas, center-cropped
  // to the target aspect ratio (never stretched) so geometry stays undistorted.
  function drawCap() {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return;
    const targetAR = W / H;
    const srcAR = vw / vh;
    let sx = 0, sy = 0, sw = vw, sh = vh;
    if (srcAR > targetAR) {
      sw = vh * targetAR;
      sx = (vw - sw) / 2;
    } else {
      sh = vw / targetAR;
      sy = (vh - sh) / 2;
    }
    cctx.drawImage(video, sx, sy, sw, sh, 0, 0, W, H);
  }

  async function startCamera() {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    for (let i = 0; i < 100 && !video.videoWidth; i++) await sleep(50);
    if (!video.videoWidth) throw new Error('Camera started but returned no video frames.');
    const track = stream.getVideoTracks()[0];
    const st = track && track.getSettings ? track.getSettings() : {};
    camFps = st.frameRate || null;
    if ('requestVideoFrameCallback' in video) {
      presentedSupported = true;
      const cb = (_now, md) => {
        presented = md.presentedFrames;
        video.requestVideoFrameCallback(cb);
      };
      video.requestVideoFrameCallback(cb);
    }
  }

  function stopCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }

  // ----------------------------------------------------- drawing
  function fitFont(ctx, text, maxW, startPx, weight) {
    let px = startPx;
    do {
      ctx.font = `${weight} ${px}px system-ui,Segoe UI,Roboto,sans-serif`;
      if (ctx.measureText(text).width <= maxW) break;
      px -= 4;
    } while (px > 16);
    return px;
  }

  function centerText(text, y, startPx, color, weight) {
    fitFont(vctx, text, W * 0.9, startPx, weight || 'bold');
    vctx.fillStyle = color;
    vctx.textAlign = 'center';
    vctx.textBaseline = 'middle';
    vctx.fillText(text, W / 2, y);
  }

  let lastT = performance.now();
  function render() {
    requestAnimationFrame(render);
    const now = performance.now();
    const dt = now - lastT;
    lastT = now;

    if (ui.mode === 'slate') {
      vctx.fillStyle = '#000';
      vctx.fillRect(0, 0, W, H);
      centerText(ui.slate || 'Done', H / 2, 36, '#e8eaed', 'bold');
      return;
    }

    if (ui.mode === 'replay' && replay) {
      const n = replay.imgs.length;
      if (!replay.paused) {
        replay.pos += (dt / 1000) * FPS * replay.speed;
        if (replay.pos >= n) replay.pos -= n;
        $('scrub').value = String(Math.floor(replay.pos));
      }
      const i = Math.max(0, Math.min(n - 1, Math.floor(replay.pos)));
      vctx.drawImage(replay.imgs[i], 0, 0, W, H);
      vctx.fillStyle = 'rgba(0,0,0,0.55)';
      vctx.fillRect(W - 150, 8, 142, 26);
      vctx.fillStyle = '#e8eaed';
      vctx.font = '15px system-ui,Segoe UI,Roboto,sans-serif';
      vctx.textAlign = 'right';
      vctx.textBaseline = 'middle';
      vctx.fillText(`replay ${i + 1}/${n}  ${replay.speed}x`, W - 14, 21);
      return;
    }

    // live preview (also used during flash / countdown / recording)
    drawCap();
    if (CFG.mirrorPreview) {
      vctx.save();
      vctx.translate(W, 0);
      vctx.scale(-1, 1);
      vctx.drawImage(cap, 0, 0, W, H);
      vctx.restore();
    } else {
      vctx.drawImage(cap, 0, 0, W, H);
    }

    // persistent word label (top-left)
    vctx.fillStyle = 'rgba(0,0,0,0.55)';
    vctx.fillRect(8, 8, 220, 30);
    vctx.fillStyle = '#e8eaed';
    vctx.font = 'bold 18px system-ui,Segoe UI,Roboto,sans-serif';
    vctx.textAlign = 'left';
    vctx.textBaseline = 'middle';
    vctx.fillText(cur.display, 16, 24, 204);

    if (ui.banner) {
      vctx.fillStyle = 'rgba(0,0,0,0.6)';
      vctx.fillRect(0, 0, W, H);
      centerText(ui.banner.text, H * 0.42, 96, '#ffffff', 'bold');
      if (ui.banner.sub) centerText(ui.banner.sub, H * 0.72, 26, '#bdc1c6', 'normal');
    }
    if (ui.count !== null) {
      vctx.fillStyle = 'rgba(0,0,0,0.35)';
      vctx.fillRect(0, 0, W, H);
      centerText(String(ui.count), H * 0.5, 180, '#ffffff', 'bold');
    }
    if (ui.rec) {
      // red dot + frame counter in the top-right corner, progress bar at the bottom
      vctx.fillStyle = 'rgba(0,0,0,0.6)';
      vctx.fillRect(W - 190, 8, 182, 34);
      vctx.fillStyle = '#ea4335';
      vctx.beginPath();
      vctx.arc(W - 172, 25, 8, 0, 6.2832);
      vctx.fill();
      vctx.fillStyle = '#ffffff';
      vctx.font = 'bold 20px system-ui,Segoe UI,Roboto,sans-serif';
      vctx.textAlign = 'right';
      vctx.textBaseline = 'middle';
      vctx.fillText(`REC ${ui.rec.n}/${N}`, W - 16, 26);
      vctx.fillStyle = '#ea4335';
      vctx.fillRect(0, H - 6, (W * ui.rec.n) / N, 6);
    }
  }

  // ----------------------------------------------------- phases
  let note = ''; // one-shot confirmation shown on the next take's banner ("Saved ..." / "Discarded ...")

  async function flashAndCountdown(takeNo, saved) {
    ui.banner = { text: cur.display, sub: `${note}take ${takeNo} of ${CFG.target}  -  get ready` };
    say(note + 'Get ready to sign: ' + cur.display, note.startsWith('Saved') ? '#81c995' : undefined);
    note = '';
    await sleep(CFG.flashMs);
    ui.banner = null;
    for (let c = CFG.countdown; c >= 1; c--) {
      if (S.stop) break;
      ui.count = c;
      await sleep(CFG.stepMs);
    }
    ui.count = null;
  }

  async function recordClip() {
    const frames = new Array(N);
    const stamps = [];
    const pres = [];
    ui.rec = { n: 0 };
    say('Recording - sign now!');
    const t0 = performance.now();
    for (let i = 0; i < N; i++) {
      if (S.stop) {
        ui.rec = null;
        return null;
      }
      const wait = t0 + (i * 1000) / FPS - performance.now();
      if (wait > 0) await sleep(wait);
      drawCap();
      frames[i] = cap.toDataURL('image/jpeg', CFG.jpegQuality);
      stamps.push(performance.now() - t0);
      pres.push(presented);
      ui.rec.n = i + 1;
    }
    await sleep(150); // let the final N/N counter be seen before the overlay clears
    ui.rec = null;
    let dups = -1;
    if (presentedSupported) {
      dups = 0;
      for (let i = 1; i < pres.length; i++) if (pres[i] === pres[i - 1]) dups++;
    }
    return {
      frames,
      meta: {
        ts: stamps.map((v) => Math.round(v * 10) / 10),
        dup_frames: dups,
        camera_fps: camFps,
        camera_w: video.videoWidth,
        camera_h: video.videoHeight,
      },
    };
  }

  async function sendAndCheck(takeId, frames, meta) {
    await call('asl.begin', [takeId, cur.id]);
    const CH = 6;
    for (let s = 0; s < frames.length; s += CH) {
      const chunk = frames.slice(s, s + CH).map((u) => u.slice(u.indexOf(',') + 1));
      say(`Uploading frames ${Math.min(s + CH, frames.length)}/${frames.length} ...`);
      await call('asl.upload', [takeId, s, ...chunk]);
    }
    say('Checking the capture ...');
    return await call('asl.check', [takeId, JSON.stringify(meta)]);
  }

  function describeQA(qa, meta) {
    const lines = [];
    lines.push(
      'Watch the replay: your head and <b>both hands</b> should stay in frame for the whole sign, ' +
        'and you should sign once. If not, click Bad - retry.'
    );
    const bits = [`${qa.measured_fps.toFixed(1)} fps measured`];
    if (meta.dup_frames >= 0) bits.push(`${meta.dup_frames} repeated frames`);
    if (meta.camera_fps) bits.push(`camera reports ${Math.round(meta.camera_fps)} fps`);
    bits.push(`max gap ${Math.round(qa.max_gap_ms)} ms`);
    lines.push(`<b>Capture</b> - ${bits.join(' | ')}`);
    const warn = [];
    if (qa.stuttered) {
      warn.push('Capture stuttered (low fps or many repeated frames) - check lighting / close other camera apps.');
    }
    if (warn.length) lines.push(`<span style="color:#fdd663;">&#9888; ${warn.join('<br>&#9888; ')}</span>`);
    return lines.join('<br>');
  }

  function review(frames, res, meta) {
    return new Promise(async (resolve, reject) => {
      let imgs;
      try {
        imgs = await Promise.all(
          frames.map((u) => {
            const im = new Image();
            im.src = u;
            return im.decode().then(() => im);
          })
        );
      } catch (e) {
        reject(e);
        return;
      }
      replay = { imgs, pos: 0, speed: 1, paused: false };
      $('qa').innerHTML = describeQA(res.qa, meta);
      $('scrub').value = '0';
      $('bPlay').textContent = 'Pause';
      root.querySelectorAll('.spd').forEach((b) => b.classList.toggle('on', b.dataset.s === '1'));
      $('live').style.display = 'none';
      $('review').style.display = 'block';
      ui.mode = 'replay';
      say('Replaying your take. Was it good?');

      const done = (decision) => {
        ui.mode = 'live';
        replay = null;
        $('review').style.display = 'none';
        $('live').style.display = 'flex';
        resolve(decision);
      };
      $('bGood').onclick = () => done('good');
      $('bBad').onclick = () => done('bad');
      $('bStop').onclick = () => {
        S.stop = true;
        done('stop');
      };
      $('bPlay').onclick = () => {
        replay.paused = !replay.paused;
        $('bPlay').textContent = replay.paused ? 'Play' : 'Pause';
      };
      $('bRestart').onclick = () => {
        replay.pos = 0;
        replay.paused = false;
        $('bPlay').textContent = 'Pause';
      };
      root.querySelectorAll('.spd').forEach((b) => {
        b.onclick = () => {
          replay.speed = parseFloat(b.dataset.s);
          root.querySelectorAll('.spd').forEach((x) => x.classList.toggle('on', x === b));
        };
      });
      $('scrub').oninput = () => {
        replay.paused = true;
        $('bPlay').textContent = 'Play';
        replay.pos = parseFloat($('scrub').value);
      };
    });
  }

  function waitForStartButton(label) {
    return new Promise((resolve) => {
      $('live').innerHTML = '';
      const go = document.createElement('button');
      go.className = 'aslb good';
      go.textContent = label || 'Start next take';
      go.onclick = () => resolve('go');
      const stop = document.createElement('button');
      stop.className = 'aslb';
      stop.textContent = 'Stop session';
      stop.onclick = () => {
        S.stop = true;
        resolve('stop');
      };
      $('live').append(go, stop);
      say('Ready when you are.');
    });
  }

  function showLiveControls() {
    $('live').innerHTML = '';
    const stop = document.createElement('button');
    stop.className = 'aslb';
    stop.textContent = 'Stop session';
    stop.onclick = () => {
      S.stop = true;
      stop.disabled = true;
      say('Stopping after the current step ...');
    };
    $('live').append(stop);
  }

  // ------------------------------------------------------- main
  try {
    say('Starting camera - click Allow when the browser asks ...');
    const init = await call('asl.init', []);
    const saved = init.saved; // { word id: good takes already saved }
    const nWords = CFG.words.length;
    const goal = nWords * CFG.target;
    const have = (w) => saved[w.id] || 0;
    const savedTotal = () => CFG.words.reduce((a, w) => a + Math.min(have(w), CFG.target), 0);
    const todo = CFG.words.filter((w) => have(w) < CFG.target);
    $('hdrWord').textContent = cur.display;
    $('hdrCount').textContent = `${savedTotal()} / ${goal} saved`;
    if (!todo.length) {
      say(
        `Already have ${CFG.target} takes of all ${nWords} words (${CFG.person}). ` +
          'Raise TAKES in the config cell if you want more.',
        '#fdd663'
      );
      ui.mode = 'slate';
      ui.slate = 'Nothing to do - every word is already done';
      requestAnimationFrame(render);
      return;
    }

    await startCamera();
    requestAnimationFrame(render);

    let takeId = 0;
    let first = true;
    for (const w of todo) {
      if (S.stop) break;
      cur = w;
      $('hdrWord').textContent = w.display;
      const wordNo = CFG.words.indexOf(w) + 1;
      let newWord = true;
      while (!S.stop && have(w) < CFG.target) {
        takeId++;
        $('hdrCount').textContent =
          `word ${wordNo}/${nWords}  -  take ${have(w) + 1}/${CFG.target}  (${savedTotal()}/${goal} saved)`;
        if (!first && (newWord || !CFG.autoContinue)) {
          // a new word always waits for you, so you can get ready for the next sign
          ui.banner = newWord ? { text: w.display, sub: 'next word  -  press the button when you are ready' } : null;
          await waitForStartButton(newWord ? `Start next word: ${w.display}` : 'Start next take');
          ui.banner = null;
          if (S.stop) break;
        }
        first = false;
        newWord = false;
        showLiveControls();
        await flashAndCountdown(have(w) + 1, have(w));
        if (S.stop) break;
        const rec = await recordClip();
        if (!rec) break;
        $('live').innerHTML = '';
        const res = await sendAndCheck(takeId, rec.frames, rec.meta);
        const decision = await review(rec.frames, res, rec.meta);
        if (decision === 'good') {
          say('Saving ...');
          const r = await call('asl.save', [takeId]);
          saved[w.id] = r.saved;
          note = `Saved ${r.file} (${r.saved}/${CFG.target}).  `;
          say(note, '#81c995');
        } else {
          await call('asl.discard', [takeId]);
          if (decision === 'bad') {
            note = 'Discarded - redoing.  ';
            say(note, '#fdd663');
          }
        }
      }
    }

    stopCamera();
    const fin = await call('asl.finish', []);
    const finTotal = CFG.words.reduce((a, w) => a + Math.min(fin.saved[w.id] || 0, CFG.target), 0);
    const left = CFG.words.filter((w) => (fin.saved[w.id] || 0) < CFG.target).map((w) => w.display);
    $('live').innerHTML = '';
    ui.mode = 'slate';
    ui.slate = left.length ? `Stopped - ${finTotal} of ${goal} clips saved` : `All done - ${finTotal} clips saved`;
    $('hdrCount').textContent = `${finTotal} / ${goal} saved`;
    say(
      left.length
        ? `Stopped. ${finTotal}/${goal} clips saved in ${fin.out_dir}. Still to do: ${left.join(', ')}. ` +
            'Run the Record cell again to continue where you left off.'
        : `Done. ${finTotal} clips saved in ${fin.out_dir}. Run the next cell for a summary / zip download.`,
      left.length ? '#fdd663' : '#81c995'
    );
  } catch (err) {
    stopCamera();
    fail(err);
  }
})();
