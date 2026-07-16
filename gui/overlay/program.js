/* Effects layer for the full program element: confetti, sponsor rotation,
   the game countdown, the winner takeover, and sound effects. Driven by the
   "apstate" CustomEvent that scoreboard.js dispatches each poll, so there's a
   single source of state. Everything degrades gracefully if an element is
   missing (e.g. on the bar-only scoreboard.html, which loads only
   scoreboard.js and none of this). Fully self-contained -- no external libs,
   sounds served from /assets/sounds, sponsors from /assets/sponsors. */
(() => {
  "use strict";

  let lastState = null;
  let lastEventT = 0;
  let seeded = false;

  // ------------------------------------------------------------------ audio
  const SFX = {
    scoreLeft:  new Audio("/assets/sounds/score-1.mp3"),
    scoreRight: new Audio("/assets/sounds/score-2.mp3"),
    cheer:      new Audio("/assets/sounds/crowd-cheer.mp3"),
    winner:     new Audio("/assets/sounds/final-winner.mp3"),
  };
  Object.values(SFX).forEach((a) => { a.preload = "auto"; a.volume = 0.9; });

  function play(a, vol) {
    if (!a) return;
    try {
      const n = a.cloneNode();        // clone so rapid repeats can overlap
      n.volume = vol == null ? a.volume : vol;
      n.play().catch(() => {});
    } catch (e) { /* ignore */ }
  }

  // WebAudio for the synthesized countdown beeps (no beep asset shipped).
  let actx = null;
  function beep(freq, dur, gain) {
    try {
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state === "suspended") actx.resume();
      const o = actx.createOscillator();
      const g = actx.createGain();
      o.type = "triangle";
      o.frequency.value = freq;
      g.gain.setValueAtTime(gain || 0.18, actx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.0001, actx.currentTime + dur);
      o.connect(g); g.connect(actx.destination);
      o.start(); o.stop(actx.currentTime + dur);
    } catch (e) { /* ignore */ }
  }

  // Browsers block audio until a user gesture; unlock on the first one.
  function unlock() {
    try { actx = actx || new (window.AudioContext || window.webkitAudioContext)(); actx.resume(); } catch (e) {}
    Object.values(SFX).forEach((a) => {
      a.play().then(() => { a.pause(); a.currentTime = 0; }).catch(() => {});
    });
    window.removeEventListener("pointerdown", unlock);
    window.removeEventListener("keydown", unlock);
  }
  window.addEventListener("pointerdown", unlock);
  window.addEventListener("keydown", unlock);

  // --------------------------------------------------------------- confetti
  const canvas = document.getElementById("confetti");
  const ctx = canvas ? canvas.getContext("2d") : null;
  let parts = [];
  let raf = 0;

  function fit() {
    if (!canvas) return;
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  window.addEventListener("resize", fit);
  fit();

  function burst(cx, cy, colors, count) {
    if (!ctx) return;
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 6 + Math.random() * 11;
      parts.push({
        x: cx, y: cy,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 6,
        g: 0.28 + Math.random() * 0.12,
        w: 6 + Math.random() * 7,
        h: 9 + Math.random() * 9,
        rot: Math.random() * Math.PI,
        vr: (Math.random() - 0.5) * 0.4,
        color: colors[(Math.random() * colors.length) | 0],
        life: 1,
        decay: 0.006 + Math.random() * 0.006,
      });
    }
    if (!raf) raf = requestAnimationFrame(tick);
  }

  function tick() {
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    parts = parts.filter((p) => p.life > 0 && p.y < canvas.height + 40);
    for (const p of parts) {
      p.vy += p.g;
      p.vx *= 0.99;
      p.x += p.vx;
      p.y += p.vy;
      p.rot += p.vr;
      p.life -= p.decay;
      ctx.save();
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = p.color;
      ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      ctx.restore();
    }
    if (parts.length) { raf = requestAnimationFrame(tick); }
    else { cancelAnimationFrame(raf); raf = 0; ctx.clearRect(0, 0, canvas.width, canvas.height); }
  }

  const GOLD = "#ffd54a", WHITE = "#ffffff";
  function goalConfetti(side, color) {
    const w = window.innerWidth, h = window.innerHeight;
    const cx = side === "right" ? w * 0.72 : w * 0.28;
    burst(cx, h * 0.62, [color, WHITE, GOLD, color], 130);
  }
  function winConfetti(color) {
    const w = window.innerWidth, h = window.innerHeight;
    for (let i = 0; i < 5; i++)
      setTimeout(() => burst(w * (0.15 + i * 0.175), h * 0.28,
                             [color, WHITE, GOLD, "#ff6ec7", "#4dd0e1"], 90), i * 220);
  }

  // --------------------------------------------------------------- countdown
  const cd = {
    box: document.getElementById("countdown"),
    num: document.querySelector("#countdown .cd-number"),
    ring: document.querySelector("#countdown .cd-prog"),
    label: document.querySelector("#countdown .cd-label"),
  };
  let cdCirc = 0;
  if (cd.ring) {
    const r = cd.ring.r.baseVal.value;
    cdCirc = 2 * Math.PI * r;
    cd.ring.style.strokeDasharray = String(cdCirc);
  }
  let cdShownNum = null;

  function showCountdown(state) {
    if (!cd.box) return;
    const total = state.countdown_total || 3;
    const rem = state.countdown_remaining || 0;
    cd.box.classList.add("show");
    if (cd.ring) cd.ring.style.strokeDashoffset = String(cdCirc * (1 - rem / total));
    const n = Math.ceil(rem);
    if (n !== cdShownNum) {
      cdShownNum = n;
      if (cd.num) {
        cd.num.textContent = n > 0 ? n : "";
        cd.num.classList.remove("pop"); void cd.num.offsetWidth; cd.num.classList.add("pop");
      }
      if (cd.label) cd.label.textContent = "Get Ready";
      if (n > 0) beep(520, 0.18);
    }
  }
  function goCountdown() {
    if (!cd.box) return;
    cd.box.classList.add("show");
    cdShownNum = 0;
    if (cd.ring) cd.ring.style.strokeDashoffset = "0";
    if (cd.num) {
      cd.num.textContent = "GO!";
      cd.num.classList.add("go");
      cd.num.classList.remove("pop"); void cd.num.offsetWidth; cd.num.classList.add("pop");
    }
    if (cd.label) cd.label.textContent = "Kickoff";
    beep(880, 0.4, 0.25);
    play(SFX.cheer, 0.6);
    setTimeout(hideCountdown, 1000);
  }
  function hideCountdown() {
    if (!cd.box) return;
    cd.box.classList.remove("show");
    if (cd.num) cd.num.classList.remove("go");
    cdShownNum = null;
  }

  // ----------------------------------------------------------------- winner
  const win = {
    box: document.getElementById("winner"),
    team: document.querySelector("#winner .win-team"),
    sub: document.querySelector("#winner .win-sub"),
    score: document.querySelector("#winner .win-score"),
  };
  let winnerShown = false;
  function showWinner(state) {
    if (!win.box || winnerShown || !state.winner) return;
    winnerShown = true;
    const w = state.winner;
    win.box.style.setProperty("--win-color", w.color || "#4dd0e1");
    if (win.team) win.team.textContent = (w.display || "").toUpperCase();
    if (win.sub) win.sub.textContent = "Wins the Game";
    if (win.score) win.score.textContent = `${state.left.score} – ${state.right.score}`;
    win.box.classList.add("show");
    play(SFX.winner);
    play(SFX.cheer);
    winConfetti(w.color || "#4dd0e1");
  }
  function hideWinner() {
    if (!win.box) return;
    winnerShown = false;
    win.box.classList.remove("show");
  }

  // ---------------------------------------------------------------- sponsor
  const sponsor = {
    box: document.getElementById("sponsor"),
    img: document.querySelector("#sponsor img"),
  };
  const SPONSOR_FIRST_MS = 18000;   // first appearance after load
  const SPONSOR_SHOW_MS = 6500;     // how long each stays up
  const SPONSOR_GAP_MS = 38000;     // quiet gap between appearances
  let sponsorIdx = 0;

  function sponsorCycle() {
    const list = (lastState && lastState.sponsors) || [];
    if (!sponsor.box || !sponsor.img || !list.length) {
      setTimeout(sponsorCycle, SPONSOR_GAP_MS);
      return;
    }
    // Hold off while a countdown or winner takeover owns the screen.
    const busy = lastState && (lastState.game_state === "countdown" ||
                               lastState.game_state === "final");
    if (busy) { setTimeout(sponsorCycle, 6000); return; }

    sponsor.img.src = list[sponsorIdx % list.length];
    sponsorIdx++;
    sponsor.box.classList.add("show");
    setTimeout(() => sponsor.box.classList.remove("show"), SPONSOR_SHOW_MS);
    setTimeout(sponsorCycle, SPONSOR_SHOW_MS + SPONSOR_GAP_MS);
  }
  setTimeout(sponsorCycle, SPONSOR_FIRST_MS);

  // ------------------------------------------------------------- state feed
  function onState(state) {
    lastState = state;

    if (state.game_state === "countdown") showCountdown(state);
    else if (cd.box && cd.box.classList.contains("show") && cdShownNum !== 0) hideCountdown();

    if (state.game_state === "final") showWinner(state);
    else if (winnerShown) hideWinner();

    const events = (state.events || []).slice().sort((a, b) => a.t - b.t);
    if (!seeded) {
      if (events.length) lastEventT = events[events.length - 1].t;
      seeded = true;
      return;
    }
    for (const ev of events) {
      if (ev.t <= lastEventT) continue;
      lastEventT = ev.t;
      if (ev.type === "goal_scored") {
        const side = (ev.params && ev.params.side) || "left";
        const color = (side === "right" ? state.right : state.left).color;
        goalConfetti(side, color);
        play(side === "right" ? SFX.scoreRight : SFX.scoreLeft);
        play(SFX.cheer, 0.55);
      } else if (ev.type === "game_start") {
        goCountdown();
      } else if (ev.type === "game_won") {
        showWinner(state);
      }
    }
  }
  window.addEventListener("apstate", (e) => onState(e.detail));
})();
