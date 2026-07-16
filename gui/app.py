import tkinter as tk
import customtkinter as ctk

import cv2
from PIL import Image, ImageTk

from gui.cambot_test import CamBotTestPanel
from gui.overhead_test import OverheadTestPanel


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

TRISTATE = {"Inherit": None, "On": True, "Off": False}
TRISTATE_INV = {None: "Inherit", True: "On", False: "Off"}
EVENT_TYPES = ["goal_scored", "kick", "ball_near_goal"]
SIDE_OPTIONS = ["any", "left", "right"]


class AutoProducerGUI(ctk.CTk):
    """Configuration dashboard + live multiview monitor for Auto Producer."""

    def __init__(self, config, engine):
        super().__init__()
        self.config = config
        self.engine = engine

        self.title("Auto Producer - Control Room")
        self.geometry("1200x760")
        self.minsize(1040, 680)

        self._bindings = []      # (dotted_key, widget, cast)
        self._tristate = []      # (dotted_key, combobox)
        self._robot_rows = []
        self._condition_rows = []
        self._photos = {}        # keep PhotoImage refs alive

        self._build_sidebar()
        self._build_tabs()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll()

    # =====================================================================
    #  Sidebar
    # =====================================================================
    def _build_sidebar(self):
        bar = ctk.CTkFrame(self, width=220, corner_radius=0)
        bar.pack(side="left", fill="y")
        bar.pack_propagate(False)

        ctk.CTkLabel(bar, text="AUTO PRODUCER",
                     font=("Arial", 20, "bold")).pack(pady=(20, 4))
        ctk.CTkLabel(bar, text="Autonomous OBS Director",
                     text_color="gray").pack(pady=(0, 16))

        self.status_dot = ctk.CTkLabel(bar, text="● STOPPED",
                                       text_color="#e53935",
                                       font=("Arial", 14, "bold"))
        self.status_dot.pack(pady=6)
        self.active_lbl = ctk.CTkLabel(bar, text="Program: -")
        self.active_lbl.pack(pady=(0, 8))

        self.btn_start = ctk.CTkButton(bar, text="▶  Start Engine",
                                       command=self._start_engine)
        self.btn_start.pack(pady=6, padx=20, fill="x")
        self.btn_pause = ctk.CTkButton(bar, text="⏸  Pause", fg_color="#616161",
                                       command=self._toggle_pause)
        self.btn_pause.pack(pady=6, padx=20, fill="x")
        self.btn_stop = ctk.CTkButton(bar, text="■  Stop Engine", fg_color="#8e2b2b",
                                      command=self._stop_engine)
        self.btn_stop.pack(pady=6, padx=20, fill="x")

        ctk.CTkFrame(bar, height=2, fg_color="gray30").pack(fill="x", pady=16, padx=20)

        # ---- Game / round control: pick a format, then Start Game runs an
        # on-screen countdown (with SFX) and plays first-to-N on the overlay.
        ctk.CTkLabel(bar, text="GAME", font=("Arial", 12, "bold"),
                     text_color="gray").pack(pady=(0, 2))
        self.game_format_var = tk.StringVar(value="First to 3")
        self.game_format = ctk.CTkSegmentedButton(
            bar, values=["First to 2", "First to 3", "First to 5"],
            variable=self.game_format_var)
        self.game_format.pack(pady=4, padx=20, fill="x")
        self.btn_game = ctk.CTkButton(bar, text="🏁  Start Game", fg_color="#00695c",
                                      hover_color="#00897b", command=self._start_game)
        self.btn_game.pack(pady=6, padx=20, fill="x")
        self.btn_game_stop = ctk.CTkButton(bar, text="✖  Abort Game", fg_color="#616161",
                                           command=self._stop_game)
        self.btn_game_stop.pack(pady=(0, 6), padx=20, fill="x")
        self.game_state_lbl = ctk.CTkLabel(bar, text="", text_color="#4dd0e1",
                                           font=("Arial", 12, "bold"))
        self.game_state_lbl.pack(pady=(0, 4))

        ctk.CTkFrame(bar, height=2, fg_color="gray30").pack(fill="x", pady=16, padx=20)

        self.sim_var = tk.BooleanVar(value=self.config.get("simulation", True))
        ctk.CTkCheckBox(bar, text="Simulation Mode", variable=self.sim_var,
                        command=self._toggle_sim).pack(pady=6, padx=20, anchor="w")

        self.tracking_var = tk.BooleanVar(
            value=self.config.get("ptz.tracking_enabled", True))
        ctk.CTkCheckBox(bar, text="CamBot Tracking", variable=self.tracking_var,
                        command=self._toggle_tracking).pack(pady=6, padx=20, anchor="w")

        ctk.CTkButton(bar, text="\U0001F4BE  Save Config",
                      command=self.save_all).pack(pady=(16, 6), padx=20, fill="x")
        ctk.CTkButton(bar, text="↻  Apply & Restart", fg_color="#00695c",
                      command=self._save_and_restart).pack(pady=6, padx=20, fill="x")

        self.save_status = ctk.CTkLabel(bar, text="", text_color="#66bb6a")
        self.save_status.pack(pady=8)

    # =====================================================================
    #  Tabs
    # =====================================================================
    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(side="left", fill="both", expand=True, padx=12, pady=12)

        for name in ("Multiview", "CamBot Test", "Overhead Test", "Overlay", "OBS",
                     "Cameras", "Robots", "Field", "ESP32", "Vision", "Director",
                     "Conditions"):
            self.tabs.add(name)
        self.tabs.set("Multiview")

        self.cambot_test = CamBotTestPanel(self.tabs.tab("CamBot Test"),
                                           self.config, self.engine)
        self.overhead_test = OverheadTestPanel(self.tabs.tab("Overhead Test"),
                                               self.config, self.engine,
                                               apply_restart=self._save_and_restart)
        self.bind("<Key>", self._on_key)

        self._build_multiview(self.tabs.tab("Multiview"))
        self._build_overlay(self.tabs.tab("Overlay"))
        self._build_obs(self.tabs.tab("OBS"))
        self._build_cameras(self.tabs.tab("Cameras"))
        self._build_robots(self.tabs.tab("Robots"))
        self._build_field(self.tabs.tab("Field"))
        self._build_esp32(self.tabs.tab("ESP32"))
        self._build_vision(self.tabs.tab("Vision"))
        self._build_director(self.tabs.tab("Director"))
        self._build_conditions(self.tabs.tab("Conditions"))

    # -------------------------------------------------- small field helpers
    def _entry(self, parent, label, key, cast=str, width=160):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text=label, width=170, anchor="w").pack(side="left")
        e = ctk.CTkEntry(row, width=width)
        val = self.config.get(key, "")
        e.insert(0, "" if val is None else str(val))
        e.pack(side="left")
        self._bindings.append((key, e, cast))
        return e

    def _bare_entry(self, parent, key, cast=str, width=100, padx=(0, 4)):
        """A label-less CTkEntry packed directly into `parent` (side=left) --
        for compact multi-column rows like the team-display table, where the
        row's own leading label already identifies the field."""
        e = ctk.CTkEntry(parent, width=width)
        val = self.config.get(key, "")
        e.insert(0, "" if val is None else str(val))
        e.pack(side="left", padx=padx)
        self._bindings.append((key, e, cast))
        return e

    def _tristate_combo(self, parent, label, key):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text=label, width=170, anchor="w").pack(side="left")
        combo = ctk.CTkComboBox(row, values=list(TRISTATE.keys()), width=140)
        combo.set(TRISTATE_INV.get(self.config.get(key, None), "Inherit"))
        combo.pack(side="left")
        self._tristate.append((key, combo))
        return combo

    def _section(self, parent, title):
        ctk.CTkLabel(parent, text=title,
                     font=("Arial", 15, "bold")).pack(anchor="w", padx=10, pady=(12, 2))

    # ---------------------------------------------------------- Multiview
    def _build_multiview(self, tab):
        # A scrollable outer frame so the dashboard below the feeds is
        # always reachable regardless of window size, instead of the two
        # sections fighting over a fixed-height tab.
        scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        ctk.CTkLabel(scroll, text="Live camera feeds — red border = PROGRAM (on air)",
                     font=("Arial", 13)).pack(pady=(4, 6))

        top = ctk.CTkFrame(scroll, fg_color="transparent")
        top.pack(pady=4)
        self.feed_topdown = tk.Label(top, bg="#101216")
        self.feed_topdown.pack()

        bottom = ctk.CTkFrame(scroll, fg_color="transparent")
        bottom.pack(pady=6)
        self.feed_cambot1 = tk.Label(bottom, bg="#101216")
        self.feed_cambot1.pack(side="left", padx=6)
        self.feed_cambot2 = tk.Label(bottom, bg="#101216")
        self.feed_cambot2.pack(side="left", padx=6)

        # Map camera keys to (label widget, width, height).
        self._feed_targets = {
            "topdown": (self.feed_topdown, 660, 300),
            "cambot1": (self.feed_cambot1, 330, 250),
            "cambot2": (self.feed_cambot2, 330, 250),
        }

        ctk.CTkFrame(scroll, height=2, fg_color="gray30").pack(fill="x", pady=14, padx=6)
        self._build_dashboard(scroll)

    # ----------------------------------------------------------- Dashboard
    def _build_dashboard(self, tab):
        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.pack(fill="x", padx=6, pady=6)
        self.lbl_score = ctk.CTkLabel(top, text="0  :  0", font=("Arial", 34, "bold"))
        self.lbl_score.pack(side="left", padx=20)

        info = ctk.CTkFrame(top, fg_color="transparent")
        info.pack(side="left", padx=20)
        self.lbl_scene = ctk.CTkLabel(info, text="Scene: -", anchor="w",
                                      font=("Arial", 14, "bold"))
        self.lbl_scene.pack(anchor="w")
        self.lbl_state = ctk.CTkLabel(info, text="Director: -", anchor="w")
        self.lbl_state.pack(anchor="w")
        self.lbl_track = ctk.CTkLabel(info, text="Tracking: -", anchor="w")
        self.lbl_track.pack(anchor="w")
        self.lbl_match = ctk.CTkLabel(info, text="Match: -", anchor="w", text_color="gray")
        self.lbl_match.pack(anchor="w")

        meters = ctk.CTkFrame(top, fg_color="transparent")
        meters.pack(side="right", padx=20)
        self.lbl_cams = ctk.CTkLabel(meters, text="", anchor="e", justify="right")
        self.lbl_cams.pack(anchor="e")
        self.lbl_fps = ctk.CTkLabel(meters, text="0 fps", anchor="e", text_color="gray")
        self.lbl_fps.pack(anchor="e")

        # Fixed height + pack_propagate(False): this frame now lives inside
        # the Multiview tab's scrollable container, which sizes itself to
        # its children's natural size rather than the available viewport --
        # without an explicit height the canvas would collapse to whatever
        # its tiny default size is instead of a usable field view.
        body = ctk.CTkFrame(tab, fg_color="transparent", height=360)
        body.pack(fill="x", padx=6, pady=6)
        body.pack_propagate(False)
        self.canvas = tk.Canvas(body, bg="#0f3d1f", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)

        log_frame = ctk.CTkFrame(body, width=250)
        log_frame.pack(side="right", fill="y", padx=(8, 0))
        log_frame.pack_propagate(False)
        ctk.CTkLabel(log_frame, text="Event Log",
                     font=("Arial", 14, "bold")).pack(pady=6)
        self.log_box = ctk.CTkTextbox(log_frame, width=240)
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

    # ------------------------------------------------------------- Overlay
    def _build_overlay(self, tab):
        self._section(tab, "Program Web Element (single OBS Browser Source)")
        ctk.CTkLabel(tab, text="Webcams stream into Auto Producer; it composites the "
                     "active camera + scoreboard + effects and streams the finished "
                     "picture from this URL. Add ONE Browser Source in OBS at this "
                     "address (match your canvas, e.g. 1920x1080) — no per-camera "
                     "scenes to manage. You can also just open it fullscreen in a "
                     "browser.", anchor="w", wraplength=580, justify="left"
                     ).pack(anchor="w", padx=10, pady=(0, 6))
        url_row = ctk.CTkFrame(tab, fg_color="transparent")
        url_row.pack(fill="x", padx=10, pady=(0, 8))
        self.overlay_url_entry = ctk.CTkEntry(url_row, width=360)
        self.overlay_url_entry.insert(0, self.engine.overlay.url)
        self.overlay_url_entry.configure(state="readonly")
        self.overlay_url_entry.pack(side="left")
        ctk.CTkButton(url_row, text="Copy", width=70,
                      command=lambda: self._copy_overlay_url(self.engine.overlay.url)
                      ).pack(side="left", padx=8)
        self.overlay_copy_status = ctk.CTkLabel(url_row, text="", text_color="#66bb6a")
        self.overlay_copy_status.pack(side="left")

        ctk.CTkLabel(tab, text="Scoreboard-only overlay (transparent bar, for layering "
                     "over a separately-captured feed):", anchor="w",
                     text_color="gray").pack(anchor="w", padx=10, pady=(2, 2))
        sb_row = ctk.CTkFrame(tab, fg_color="transparent")
        sb_row.pack(fill="x", padx=10, pady=(0, 10))
        sb_entry = ctk.CTkEntry(sb_row, width=360)
        sb_entry.insert(0, self.engine.overlay.scoreboard_url)
        sb_entry.configure(state="readonly")
        sb_entry.pack(side="left")
        ctk.CTkButton(sb_row, text="Copy", width=70,
                      command=lambda: self._copy_overlay_url(self.engine.overlay.scoreboard_url)
                      ).pack(side="left", padx=8)

        self._section(tab, "Program Feed (composited output)")
        self._entry(tab, "Width (px)", "overlay.program_width", int)
        self._entry(tab, "Height (px)", "overlay.program_height", int)
        self._entry(tab, "FPS", "overlay.program_fps", int)
        self._entry(tab, "JPEG quality", "overlay.program_quality", int)
        ctk.CTkLabel(tab, text="Feed size/fps/quality changes need 'Apply & Restart'.",
                     text_color="gray").pack(anchor="w", padx=10, pady=(2, 10))

        self._section(tab, "Server")
        self._entry(tab, "Host", "overlay.host")
        self._entry(tab, "Port", "overlay.port", int)
        row2 = ctk.CTkFrame(tab, fg_color="transparent")
        row2.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row2, text="Enabled", width=170, anchor="w").pack(side="left")
        self.overlay_enabled_var = tk.BooleanVar(
            value=self.config.get("overlay.enabled", True))
        ctk.CTkCheckBox(row2, text="", variable=self.overlay_enabled_var).pack(side="left")
        ctk.CTkLabel(tab, text="Host/port/enabled changes need 'Apply & Restart'.",
                     text_color="gray").pack(anchor="w", padx=10, pady=(2, 12))

        self._section(tab, "Team Display (scoreboard colors + abbreviations)")
        ctk.CTkLabel(tab, text="Separate from individual robot colors -- this is the "
                     "solid color + short code the scoreboard shows for each team key.",
                     text_color="gray", wraplength=560, justify="left"
                     ).pack(anchor="w", padx=10, pady=(0, 6))
        header = ctk.CTkFrame(tab, fg_color="transparent")
        header.pack(fill="x", padx=10)
        for text, w in (("Team key", 90), ("Display name", 160),
                        ("Abbr", 70), ("Color", 100)):
            ctk.CTkLabel(header, text=text, width=w, anchor="w").pack(side="left")
        for team_key in self.config.get("teams", {}):
            row = ctk.CTkFrame(tab, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=2)
            ctk.CTkLabel(row, text=team_key, width=90, anchor="w").pack(side="left")
            self._bare_entry(row, f"teams.{team_key}.display", width=150)
            self._bare_entry(row, f"teams.{team_key}.abbr", width=60, padx=(6, 6))
            self._bare_entry(row, f"teams.{team_key}.color", width=90)

        self._section(tab, "Match Control")
        ctk.CTkButton(tab, text="🔄  Reset Match (score + clock)", fg_color="#8e2b2b",
                      command=self._reset_match).pack(anchor="w", padx=10, pady=(0, 10))

    def _copy_overlay_url(self, url=None):
        self.clipboard_clear()
        self.clipboard_append(url or self.engine.overlay.url)
        self.overlay_copy_status.configure(text="Copied ✓")
        self.after(2000, lambda: self.overlay_copy_status.configure(text=""))

    def _reset_match(self):
        self.engine.world.reset_match()
        self._flash_status("Match reset ✓")

    # ----------------------------------------------------------------- OBS
    def _build_obs(self, tab):
        self._section(tab, "OBS WebSocket (v5)")
        self._entry(tab, "Host", "obs.host")
        self._entry(tab, "Port", "obs.port", int)
        self._entry(tab, "Password", "obs.password")
        self._tristate_combo(tab, "Simulate OBS", "obs.simulate")
        ctk.CTkLabel(tab, text="Connection changes need 'Apply & Restart'.",
                     text_color="gray").pack(anchor="w", padx=10, pady=8)

    # ------------------------------------------------------------- Cameras
    def _build_cameras(self, tab):
        ctk.CTkLabel(tab, text="Capture index / channel / range changes need 'Apply & Restart' "
                     "-- 'Save Config' alone won't reopen the camera or reconnect servos.",
                     text_color="gray").pack(anchor="w", padx=10, pady=(4, 0))
        scroll = ctk.CTkScrollableFrame(tab)
        scroll.pack(fill="both", expand=True, padx=4, pady=4)
        for key, cfg in self.config.get("cameras", {}).items():
            self._section(scroll, f"{cfg.get('name', key)}  ({cfg.get('type','')})")
            self._entry(scroll, "Display name", f"cameras.{key}.name")
            self._entry(scroll, "OBS scene", f"cameras.{key}.scene")
            self._entry(scroll, "Capture index", f"cameras.{key}.capture_index", int)
            if cfg.get("type") == "ptz":
                self._entry(scroll, "Position X (cm)", f"cameras.{key}.position.x", int)
                self._entry(scroll, "Position Y (cm)", f"cameras.{key}.position.y", int)
                self._entry(scroll, "Height (cm)", f"cameras.{key}.height_cm", int)
                self._entry(scroll, "Pan channel", f"cameras.{key}.pan_channel", int)
                self._entry(scroll, "Tilt channel", f"cameras.{key}.tilt_channel", int)
                self._entry(scroll, "Pan centre (us)", f"cameras.{key}.pan_center_us", int)
                self._entry(scroll, "Tilt centre (us)", f"cameras.{key}.tilt_center_us", int)
                self._entry(scroll, "Pan us/deg", f"cameras.{key}.pan_us_per_deg", float)
                self._entry(scroll, "Tilt us/deg", f"cameras.{key}.tilt_us_per_deg", float)
                self._entry(scroll, "Pan gain", f"cameras.{key}.pan_gain", float)
                self._entry(scroll, "Tilt gain", f"cameras.{key}.tilt_gain", float)

    # -------------------------------------------------------------- Robots
    def _build_robots(self, tab):
        self._section(tab, "Current Match (2v2)")
        teams = sorted({r.get("team", "") for r in self.config.get("robots", [])
                        if r.get("team")})
        match_teams = self.config.get("match.teams", []) or teams[:2]
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text="Team A", width=70, anchor="w").pack(side="left")
        self.match_team_a = ctk.CTkComboBox(row, values=teams, width=130)
        self.match_team_a.set(match_teams[0] if len(match_teams) > 0
                              else (teams[0] if teams else ""))
        self.match_team_a.pack(side="left", padx=(0, 16))
        ctk.CTkLabel(row, text="Team B", width=70, anchor="w").pack(side="left")
        self.match_team_b = ctk.CTkComboBox(row, values=teams, width=130)
        self.match_team_b.set(match_teams[1] if len(match_teams) > 1
                              else (teams[1] if len(teams) > 1 else ""))
        self.match_team_b.pack(side="left", padx=(0, 16))
        ctk.CTkButton(row, text="⇄  Swap (charging)", width=150,
                      command=self._swap_match_teams).pack(side="left")
        ctk.CTkLabel(tab, text="The other 2 teams are treated as benched/charging: "
                     "ignored as camera fallback targets and hidden from the live "
                     "field view. Needs Save/Apply to take effect.",
                     text_color="gray", wraplength=560, justify="left"
                     ).pack(anchor="w", padx=10, pady=(0, 8))

        self._section(tab, "Robots (ArUco marker → identity)")
        header = ctk.CTkFrame(tab, fg_color="transparent")
        header.pack(fill="x", padx=10)
        for text, w in (("Marker ID", 90), ("Name", 160), ("Team", 100), ("Color", 100)):
            ctk.CTkLabel(header, text=text, width=w, anchor="w").pack(side="left")
        self.robot_container = ctk.CTkScrollableFrame(tab, height=320)
        self.robot_container.pack(fill="both", expand=True, padx=6, pady=6)
        for r in self.config.get("robots", []):
            self._add_robot_row(r)
        ctk.CTkButton(tab, text="+ Add Robot",
                      command=lambda: self._add_robot_row({})).pack(pady=6)

    def _add_robot_row(self, r):
        row = ctk.CTkFrame(self.robot_container, fg_color="transparent")
        row.pack(fill="x", pady=2)
        mid = ctk.CTkEntry(row, width=90); mid.insert(0, str(r.get("marker_id", "")))
        mid.pack(side="left", padx=2)
        name = ctk.CTkEntry(row, width=160); name.insert(0, r.get("name", ""))
        name.pack(side="left", padx=2)
        team = ctk.CTkEntry(row, width=100); team.insert(0, r.get("team", ""))
        team.pack(side="left", padx=2)
        color = ctk.CTkEntry(row, width=100); color.insert(0, r.get("color", "#ffffff"))
        color.pack(side="left", padx=2)
        entry = {"row": row, "marker_id": mid, "name": name, "team": team, "color": color}
        ctk.CTkButton(row, text="✕", width=30, fg_color="#8e2b2b",
                      command=lambda: self._remove_row(row, self._robot_rows, entry)
                      ).pack(side="left", padx=2)
        self._robot_rows.append(entry)

    # --------------------------------------------------------------- Field
    def _build_field(self, tab):
        self._section(tab, "Field Geometry (cm, origin = centre)")
        self._entry(tab, "Field length", "field.length_cm", int)
        self._entry(tab, "Field width", "field.width_cm", int)
        self._entry(tab, "Left goal X", "field.goal_left.x", int)
        self._entry(tab, "Left goal width", "field.goal_left.width_cm", int)
        self._entry(tab, "Right goal X", "field.goal_right.x", int)
        self._entry(tab, "Right goal width", "field.goal_right.width_cm", int)

    # --------------------------------------------------------------- ESP32
    def _build_esp32(self, tab):
        self._section(tab, "ESP32-S3 (PCA9685 servos out, CamBot-1 + CamBot-2)")
        self._entry(tab, "Serial port", "esp32.serial_port")
        self._entry(tab, "Baud rate", "esp32.baud_rate", int)
        self._tristate_combo(tab, "Simulate ESP32", "esp32.simulate")
        ctk.CTkLabel(tab, text="Connection changes need 'Apply & Restart'.",
                     text_color="gray").pack(anchor="w", padx=10, pady=8)

    # --------------------------------------------------------------- Vision
    def _build_vision(self, tab):
        self._section(tab, "ArUco Vision (top-down camera)")
        self._entry(tab, "ArUco dictionary", "vision.aruco_dict")
        self._tristate_combo(tab, "Simulate vision", "vision.simulate")
        ctk.CTkLabel(tab, text="Connection changes need 'Apply & Restart'.",
                     text_color="gray").pack(anchor="w", padx=10, pady=8)

    # -------------------------------------------------------------- Director
    def _build_director(self, tab):
        self._section(tab, "Autonomous Director")
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text="Enabled", width=170, anchor="w").pack(side="left")
        self.dir_enabled = tk.BooleanVar(value=self.config.get("director.enabled", True))
        ctk.CTkCheckBox(row, text="", variable=self.dir_enabled).pack(side="left")
        self._entry(tab, "Min dwell (s)", "director.min_dwell_s", float)
        self._entry(tab, "Goal celebration (s)", "director.goal_celebration_s", float)
        self._entry(tab, "Idle timeout (s)", "director.idle_timeout_s", float)
        self._entry(tab, "Ball-near-goal (cm)", "director.ball_near_goal_cm", int)
        self._entry(tab, "Kick speed (cm/s)", "director.kick_speed_cmps", int)

    # ------------------------------------------------------------ Conditions
    def _build_conditions(self, tab):
        self._section(tab, "Conditions → Effects / Sounds")
        header = ctk.CTkFrame(tab, fg_color="transparent")
        header.pack(fill="x", padx=10)
        for text, w in (("Name", 150), ("Event", 130), ("Side", 80),
                        ("Media source", 150), ("CD", 50), ("On", 40)):
            ctk.CTkLabel(header, text=text, width=w, anchor="w").pack(side="left")
        self.cond_container = ctk.CTkScrollableFrame(tab, height=300)
        self.cond_container.pack(fill="both", expand=True, padx=6, pady=6)
        for c in self.config.get("conditions", []):
            self._add_condition_row(c)
        ctk.CTkButton(tab, text="+ Add Condition",
                      command=lambda: self._add_condition_row({})).pack(pady=6)

    def _add_condition_row(self, c):
        row = ctk.CTkFrame(self.cond_container, fg_color="transparent")
        row.pack(fill="x", pady=2)
        name = ctk.CTkEntry(row, width=150); name.insert(0, c.get("name", ""))
        name.pack(side="left", padx=2)
        event = ctk.CTkComboBox(row, values=EVENT_TYPES, width=130)
        event.set(c.get("event", "goal_scored")); event.pack(side="left", padx=2)
        side = ctk.CTkComboBox(row, values=SIDE_OPTIONS, width=80)
        side.set(c.get("params", {}).get("side", "any")); side.pack(side="left", padx=2)
        media = next((a.get("source", "") for a in c.get("actions", [])
                      if a.get("type") == "play_media"), "")
        source = ctk.CTkEntry(row, width=150); source.insert(0, media)
        source.pack(side="left", padx=2)
        cd = ctk.CTkEntry(row, width=50); cd.insert(0, str(c.get("cooldown_s", 1.0)))
        cd.pack(side="left", padx=2)
        enabled = tk.BooleanVar(value=c.get("enabled", True))
        ctk.CTkCheckBox(row, text="", variable=enabled, width=30).pack(side="left", padx=2)
        entry = {"row": row, "name": name, "event": event, "side": side,
                 "source": source, "cd": cd, "enabled": enabled, "raw": c}
        ctk.CTkButton(row, text="✕", width=30, fg_color="#8e2b2b",
                      command=lambda: self._remove_row(row, self._condition_rows, entry)
                      ).pack(side="left", padx=2)
        self._condition_rows.append(entry)

    def _remove_row(self, row, registry, entry):
        row.destroy()
        if entry in registry:
            registry.remove(entry)

    def _swap_match_teams(self):
        a, b = self.match_team_a.get(), self.match_team_b.get()
        self.match_team_a.set(b)
        self.match_team_b.set(a)

    # =====================================================================
    #  Persistence
    # =====================================================================
    def save_all(self):
        for key, widget, cast in self._bindings:
            self.config.set(key, self._cast(widget.get().strip(), cast))
        for key, combo in self._tristate:
            self.config.set(key, TRISTATE[combo.get()])
        self.config.set("simulation", bool(self.sim_var.get()))
        self.config.set("director.enabled", bool(self.dir_enabled.get()))
        self.config.set("overlay.enabled", bool(self.overlay_enabled_var.get()))
        self.config.set("match.teams",
                        [t for t in (self.match_team_a.get(), self.match_team_b.get()) if t])
        self.config.config["robots"] = self._collect_robots()
        self.config.config["conditions"] = self._collect_conditions()
        self.config.save_config()
        self.engine.apply_config()
        self._flash_status("Saved ✓")

    def _cast(self, raw, cast):
        if raw == "":
            return "" if cast is str else None
        try:
            if cast is int:
                return int(float(raw))
            if cast is float:
                return float(raw)
            return raw
        except ValueError:
            return raw

    def _collect_robots(self):
        robots = []
        for r in self._robot_rows:
            mid_raw = r["marker_id"].get().strip()
            if not mid_raw:
                continue
            try:
                mid = int(mid_raw)
            except ValueError:
                continue
            robots.append({
                "marker_id": mid,
                "name": r["name"].get().strip() or f"Robot {mid}",
                "team": r["team"].get().strip(),
                "color": r["color"].get().strip() or "#ffffff",
            })
        return robots

    def _collect_conditions(self):
        conditions = []
        for c in self._condition_rows:
            name = c["name"].get().strip()
            if not name:
                continue
            params = {}
            side = c["side"].get()
            if side and side != "any":
                params["side"] = side
            actions = [a for a in c["raw"].get("actions", [])
                       if a.get("type") != "play_media"]
            media = c["source"].get().strip()
            if media:
                actions.insert(0, {"type": "play_media", "source": media})
            try:
                cd = float(c["cd"].get())
            except ValueError:
                cd = 1.0
            conditions.append({
                "name": name, "event": c["event"].get(), "params": params,
                "actions": actions, "cooldown_s": cd,
                "enabled": bool(c["enabled"].get()),
            })
        return conditions

    # =====================================================================
    #  Engine control
    # =====================================================================
    def _start_engine(self):
        self.engine.start()

    def _stop_engine(self):
        self.engine.stop()

    def _toggle_pause(self):
        self.engine.pause(not self.engine.is_paused())
        self.btn_pause.configure(text="▶  Resume" if self.engine.is_paused()
                                 else "⏸  Pause")

    def _start_game(self):
        target = {"First to 2": 2, "First to 3": 3, "First to 5": 5}.get(
            self.game_format_var.get(), 3)
        self.engine.start_game(target)

    def _stop_game(self):
        self.engine.stop_game()

    def _toggle_sim(self):
        self.config.set("simulation", bool(self.sim_var.get()))

    def _toggle_tracking(self):
        enabled = bool(self.tracking_var.get())
        self.config.set("ptz.tracking_enabled", enabled)
        self.engine.tracker.set_tracking_enabled(enabled)

    def _save_and_restart(self):
        # A rebuilt engine gets a fresh CameraTracker with no manual_override,
        # so any test-tab control grab must be released first or the new
        # tracker and the test controller would both drive the same servos.
        self.cambot_test.shutdown()
        self.save_all()
        self.engine.restart()
        self._flash_status("Restarted ↻")

    def _flash_status(self, text):
        self.save_status.configure(text=text)
        self.after(2500, lambda: self.save_status.configure(text=""))

    def _on_key(self, event):
        """Route test-tool hotkeys (y/t/p/c/b/wasd) to the CamBot Test tab --
        only while it's the selected tab and typing focus isn't in a text
        field, so hotkeys never fire while editing config entries."""
        if self.tabs.get() != "CamBot Test":
            return
        focus = self.focus_get()
        if isinstance(focus, (tk.Entry, tk.Text)):
            return
        if event.char:
            self.cambot_test.handle_key(event.char.lower())

    def _on_close(self):
        try:
            self.cambot_test.shutdown()
            self.engine.stop()
        finally:
            self.destroy()

    # =====================================================================
    #  Live polling / rendering
    # =====================================================================
    def _poll(self):
        try:
            snap = self.engine.world.snapshot()
            self._update_status(snap)
            current = self.tabs.get()
            if current == "Multiview":
                self._update_multiview(snap)
                self._update_dashboard(snap)
            elif current == "CamBot Test":
                self.cambot_test.update_view()
            elif current == "Overhead Test":
                self.overhead_test.update_view()
        except Exception as exc:
            print(f"[GUI] poll error: {exc}")
        self.after(70, self._poll)

    def _update_status(self, s):
        running, paused = s["running"], self.engine.is_paused()
        if not running:
            self.status_dot.configure(text="● STOPPED", text_color="#e53935")
        elif paused:
            self.status_dot.configure(text="● PAUSED", text_color="#fbc02d")
        else:
            self.status_dot.configure(text="● LIVE", text_color="#43a047")
        cam = s.get("active_camera")
        name = self.config.get(f"cameras.{cam}.name", cam or "-")
        self.active_lbl.configure(text=f"Program: {name}")

        gs = s.get("game_state", "idle")
        target = s.get("win_target", 0)
        if gs == "countdown":
            txt = f"COUNTDOWN… ({int(round(s.get('countdown_remaining', 0)))})"
        elif gs == "live":
            txt = f"● LIVE — First to {target}" if target else "● LIVE"
        elif gs == "final":
            w = s.get("winner_side")
            teams = s.get("match_teams", [])
            tk = (teams[0] if w == "left" else teams[1]) if len(teams) > 1 else None
            wname = self.config.get(f"teams.{tk}.display", tk) if tk else (w or "-")
            txt = f"🏆 {wname} wins!"
        else:
            txt = ""
        self.game_state_lbl.configure(text=txt)

    def _update_multiview(self, s):
        renderer = self.engine.feed_renderer
        for key, (label, w, h) in self._feed_targets.items():
            if key not in s["cameras"]:
                continue
            try:
                bgr = renderer.render(key, w, h, s)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self._photos[key] = photo         # prevent GC
                label.configure(image=photo)
            except Exception as exc:
                print(f"[GUI] feed '{key}' render error: {exc}")

    def _update_dashboard(self, s):
        self.lbl_score.configure(text=f"{s['score']['left']}  :  {s['score']['right']}")
        self.lbl_scene.configure(text=f"Scene: {s['active_scene'] or '-'}")
        self.lbl_state.configure(text=f"Director: {s['director_state']}")
        self.lbl_track.configure(text=f"Tracking: {s['tracking_label']}")
        self.lbl_fps.configure(text=f"{s['fps']:.0f} fps")
        teams = s.get("match_teams", [])
        self.lbl_match.configure(
            text=f"Match: {' vs '.join(t.title() for t in teams)}" if teams else "Match: -")

        cam_lines = []
        for key, c in s["cameras"].items():
            flag = "● " if c["active"] else "   "
            z = f" {c['zoom']:.1f}x" if "zoom" in c else ""
            verify = ""
            if "verified" in c:
                verify = "  ✓" if c["verified"] else ("  ○" if c.get("ball_detected") else "")
            cam_lines.append(f"{flag}{self.config.get(f'cameras.{key}.name', key)}"
                             f" pan{c.get('pan',0):.0f}/tilt{c.get('tilt',0):.0f}{z}{verify}")
        self.lbl_cams.configure(text="\n".join(cam_lines))

        self._draw_field(s)
        self._update_log(s)

    def _update_log(self, s):
        lines = []
        for e in reversed(s["events"]):
            p = e["params"]
            extra = ""
            if e["type"] == "goal_scored":
                extra = f" ({p.get('side')})"
            elif e["type"] == "kick":
                extra = f" ({p.get('speed')} cm/s)"
            lines.append(f"{e['type']}{extra}")
        self.log_box.delete("1.0", "end")
        self.log_box.insert("1.0", "\n".join(lines))

    def _draw_field(self, s):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 20 or h < 20:
            return
        L = self.config.get("field.length_cm", 300)
        W = self.config.get("field.width_cm", 200)

        # Extent includes the pan-tilt cameras sitting behind the goals.
        ext_x, ext_y = L / 2, W / 2
        for cam in self.config.get("cameras", {}).values():
            pos = cam.get("position")
            if pos:
                ext_x = max(ext_x, abs(pos.get("x", 0)) + 25)
                ext_y = max(ext_y, abs(pos.get("y", 0)) + 25)
        margin = 24
        scale = min((w - 2 * margin) / (2 * ext_x), (h - 2 * margin) / (2 * ext_y))
        cx0, cy0 = w / 2, h / 2

        def to_px(fx, fy):
            return cx0 + fx * scale, cy0 + fy * scale

        x0, y0 = to_px(-L / 2, -W / 2)
        x1, y1 = to_px(L / 2, W / 2)
        c.create_rectangle(x0, y0, x1, y1, outline="#7bd88f", width=2)

        # Robot/ball positions below are only trustworthy once the vision
        # tracker has calibrated a pixel->field homography from all 4
        # corner markers (modules/vision_tracker.py); before that it's
        # using a crude image-scale fallback that can be very wrong.
        # Skipped in simulation, which never calibrates and would always
        # show this warning even though there's nothing to fix.
        vision = self.engine.vision
        if not vision.simulate:
            calibrated, visible, total = vision.get_calibration_status()
            if not calibrated:
                c.create_text(8, 10, anchor="nw", fill="#ff5252",
                              text=f"⚠ UNCALIBRATED ({visible}/{total} corner "
                                   f"markers seen) -- positions are rough estimates",
                              font=("Arial", 9, "bold"))
        c.create_line(cx0, y0, cx0, y1, fill="#3f8f57")
        c.create_oval(cx0 - 30 * scale, cy0 - 30 * scale,
                      cx0 + 30 * scale, cy0 + 30 * scale, outline="#3f8f57")

        # Faint goal detection zones -- the exact rectangles WorldState scores
        # a goal in (goal_zone_cm), so the schematic matches the live trigger.
        for side, col in (("left", "#ff8a50"), ("right", "#5b9bff")):
            zx0, zx1, zy0, zy1 = self.engine.world.goal_zone_cm(side)
            px0, py0 = to_px(zx0, zy0)
            px1, py1 = to_px(zx1, zy1)
            c.create_rectangle(px0, py0, px1, py1, outline=col, fill=col,
                               stipple="gray12", width=1)

        gw = self.config.get("field.goal_left.width_cm", 60)
        for gx in (-L / 2, L / 2):
            gx0, gy0 = to_px(gx, -gw / 2)
            gx1, gy1 = to_px(gx, gw / 2)
            c.create_line(gx0, gy0, gx1, gy1, fill="#ffffff", width=5)

        ball = s["ball"]
        bx = by = None
        if ball["visible"]:
            bx, by = to_px(ball["x"], ball["y"])

        # Pan-tilt cameras + aim lines.
        for key, cam in self.config.get("cameras", {}).items():
            pos = cam.get("position")
            if not pos:
                continue
            px, py = to_px(pos.get("x", 0), pos.get("y", 0))
            active = s["cameras"].get(key, {}).get("active")
            col = "#ff5252" if active else "#90a4ae"
            c.create_rectangle(px - 6, py - 6, px + 6, py + 6, fill=col, outline="white")
            c.create_text(px, py - 14, text=self.config.get(f"cameras.{key}.name", key),
                          fill=col, font=("Arial", 8, "bold"))
            if bx is not None:
                c.create_line(px, py, bx, by, fill=col, width=1, dash=(3, 2))

        rr = max(5, (self.config.get("objects.robot_size_cm", 16) / 2) * scale)
        rb = max(3, (self.config.get("objects.ball_diameter_cm", 10) / 2) * scale)
        match_teams = s.get("match_teams", [])
        for robot in s["robots"].values():
            if not robot["visible"]:
                continue
            if match_teams and robot["team"] not in match_teams:
                continue   # benched/charging -- not part of this match
            px, py = to_px(robot["x"], robot["y"])
            c.create_oval(px - rr, py - rr, px + rr, py + rr,
                          fill=robot["color"], outline="white")
            c.create_text(px, py - rr - 8, text=robot["name"], fill="white",
                          font=("Arial", 8))

        if bx is not None:
            c.create_oval(bx - rb, by - rb, bx + rb, by + rb,
                          fill="#ff7043", outline="white", width=2)
