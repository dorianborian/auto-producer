import time


class EventSystem:
    """Evaluates data-driven condition -> action rules.

    Conditions come from config. Each condition matches a game event type (and
    optionally specific params) and, when it fires, runs a list of actions
    against the OBS controller. A per-condition cooldown prevents an action
    from re-triggering too rapidly (e.g. the kick SFX on every frame).

    Action types:
        {"type": "play_media",   "source": "<media source name>"}
        {"type": "switch_scene", "scene":  "<scene name>"}
        {"type": "set_filter",   "source": "<src>", "filter": "<name>",
                                 "enabled": true, "duration_s": 2.0}
    """

    def __init__(self, config):
        self.config = config
        self._last_fired = {}          # condition name -> monotonic time
        self._pending = []             # scheduled (time, action, obs) reversions
        self.log = []                  # recent (t, condition_name) for the GUI

    def reload(self):
        # Conditions are read live from config each evaluate(), so nothing to do
        # beyond clearing stale cooldowns for removed conditions.
        self._last_fired = {}

    # ------------------------------------------------------------------ tick
    def evaluate(self, new_events, world, obs):
        now = time.monotonic()
        self._run_pending(now, obs)

        conditions = self.config.get("conditions", [])
        for cond in conditions:
            if not cond.get("enabled", True):
                continue
            name = cond.get("name", "unnamed")
            cooldown = cond.get("cooldown_s", 0.0)
            for ev in new_events:
                if ev.type != cond.get("event"):
                    continue
                if not self._params_match(ev.params, cond.get("params", {})):
                    continue
                if now - self._last_fired.get(name, -1e9) < cooldown:
                    continue
                self._fire(cond, obs, now)
                self._last_fired[name] = now
                break   # one match per condition per tick is enough

    # -------------------------------------------------------------- internals
    @staticmethod
    def _params_match(event_params, condition_params):
        for key, value in condition_params.items():
            if event_params.get(key) != value:
                return False
        return True

    def _fire(self, cond, obs, now):
        name = cond.get("name", "unnamed")
        self.log.append((now, name))
        self.log = self.log[-50:]
        for action in cond.get("actions", []):
            self._run_action(action, obs, now)

    def _run_action(self, action, obs, now):
        atype = action.get("type")
        if atype == "play_media":
            obs.play_media(action.get("source", ""))
        elif atype == "switch_scene":
            obs.switch_scene(action.get("scene", ""))
        elif atype == "set_filter":
            src = action.get("source", "")
            flt = action.get("filter", "")
            enabled = action.get("enabled", True)
            obs.set_filter(src, flt, enabled)
            duration = action.get("duration_s")
            if duration:
                # Schedule the reverse toggle.
                self._pending.append((now + duration,
                                      {"type": "set_filter", "source": src,
                                       "filter": flt, "enabled": not enabled}))
        else:
            print(f"[Events] Unknown action type: {atype}")

    def _run_pending(self, now, obs):
        still_pending = []
        for when, action in self._pending:
            if now >= when:
                self._run_action(action, obs, now)
            else:
                still_pending.append((when, action))
        self._pending = still_pending

    def recent_log(self, n=12):
        return self.log[-n:]
