(() => {
  "use strict";

  const POLL_MS = 300;
  const BUMP_MS = 700;      // matches .tscore.bump animation-duration
  const KICK_MS = 350;
  const NEAR_MS = 1200;

  const $ = (id) => document.getElementById(id);
  const bar = $("scorebar");
  const barMain = document.querySelector(".bar-main");
  const formatChip = $("formatChip");
  const clockEl = $("clock");
  const el = {
    left:  { name: $("leftName"),  abbr: $("leftAbbr"),  score: $("leftScore"),
             team: $("teamLeft"),  pips: $("leftPips") },
    right: { name: $("rightName"), abbr: $("rightAbbr"), score: $("rightScore"),
             team: $("teamRight"), pips: $("rightPips") },
  };

  let prev = null;
  let lastEventT = 0;

  function bump(node) {
    if (!node) return;
    node.classList.remove("bump");
    void node.offsetWidth;
    node.classList.add("bump");
    setTimeout(() => node.classList.remove("bump"), BUMP_MS);
  }
  function pulse(node, cls, ms) {
    if (!node) return;
    node.classList.remove(cls);
    void node.offsetWidth;
    node.classList.add(cls);
    setTimeout(() => node.classList.remove(cls), ms);
  }
  function glowBar(color) {
    if (!barMain) return;
    barMain.style.setProperty("--glow-color", color);
    barMain.classList.remove("glow");
    void barMain.offsetWidth;
    barMain.classList.add("glow");
  }

  function applyTeam(side, data) {
    const t = el[side];
    if (!t) return;
    if (t.abbr && t.abbr.textContent !== data.abbr) t.abbr.textContent = data.abbr;
    if (t.name && t.name.textContent !== data.display) t.name.textContent = data.display;
    bar.style.setProperty(`--${side}-color`, data.color);
    if (t.team) t.team.title = data.display;
  }

  function renderPips(side, score, target) {
    const box = el[side] && el[side].pips;
    if (!box) return;
    if (!target || target <= 0) { box.innerHTML = ""; return; }
    if (box.childElementCount !== target) {
      box.innerHTML = "";
      for (let i = 0; i < target; i++) {
        const d = document.createElement("span");
        d.className = "pip";
        box.appendChild(d);
      }
    }
    [...box.children].forEach((p, i) => p.classList.toggle("on", i < score));
  }

  function render(state) {
    if (clockEl && (!prev || clockEl.textContent !== state.clock))
      clockEl.textContent = state.clock;

    applyTeam("left", state.left);
    applyTeam("right", state.right);

    const target = state.win_target || 0;
    renderPips("left", state.left.score, target);
    renderPips("right", state.right.score, target);

    // "FIRST TO N" chip, shown once a game format is active.
    if (formatChip) {
      const active = target > 0 && state.game_state !== "idle";
      formatChip.textContent = `First to ${target}`;
      formatChip.classList.toggle("off", !active);
    }

    // scores + bump animation on change
    ["left", "right"].forEach((side) => {
      const node = el[side] && el[side].score;
      if (node && node.textContent !== String(state[side].score)) {
        node.textContent = state[side].score;
        if (prev) bump(node);
      }
    });

    // winning-side shimmer while a game is decided
    const finalSide = state.game_state === "final" && state.winner ? state.winner.side : null;
    el.left.team && el.left.team.classList.toggle("winner", finalSide === "left");
    el.right.team && el.right.team.classList.toggle("winner", finalSide === "right");

    // Replay newly-arrived events exactly once (edge-triggered server-side).
    const events = (state.events || []).slice().sort((a, b) => a.t - b.t);
    if (prev === null) {
      if (events.length) lastEventT = events[events.length - 1].t;
    } else {
      for (const ev of events) {
        if (ev.t <= lastEventT) continue;
        lastEventT = ev.t;
        if (ev.type === "goal_scored") {
          const side = ev.params && ev.params.side;
          glowBar((side === "right" ? state.right : state.left).color);
        } else if (ev.type === "kick") {
          pulse(clockEl, "kick", KICK_MS);
        } else if (ev.type === "ball_near_goal") {
          const side = ev.params && ev.params.side;
          pulse(el[side] && el[side].team, "near", NEAR_MS);
        }
      }
    }

    prev = state;

    // Hand the full state to the effects layer (program.js): confetti,
    // sponsors, countdown, winner takeover, audio. No-op if nothing listens.
    window.dispatchEvent(new CustomEvent("apstate", { detail: state }));
  }

  async function poll() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (res.ok) render(await res.json());
    } catch (e) {
      /* keep last good frame */
    } finally {
      setTimeout(poll, POLL_MS);
    }
  }
  poll();
})();
