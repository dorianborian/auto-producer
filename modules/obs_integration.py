import time


class OBSController:
    """Controls OBS Studio via the OBS WebSocket v5 protocol (obsws-python).

    Responsibilities:
      * Switch program scenes.
      * Trigger media sources (stingers, goal horns, SFX).
      * Toggle source filters (for effects).
      * Drive a "virtual PTZ": dynamically crop/zoom a camera source so the
        producer can pan and zoom into the action without physical hardware.

    In simulation mode every call is logged instead of sent, so the director
    and PTZ logic can be exercised with no OBS running.
    """

    MEDIA_RESTART = "OBS_WEBSOCKET_MEDIA_INPUT_ACTION_RESTART"

    def __init__(self, config):
        self.config = config
        self.simulate = config.simulate("obs")
        self.host = config.get("obs.host", "localhost")
        self.port = config.get("obs.port", 4455)
        self.password = config.get("obs.password", "")

        self.client = None
        self.connected = False
        self.current_scene = None

        # Caches so we don't re-query OBS every frame.
        self._item_id_cache = {}       # (scene, source) -> scene_item_id
        self._source_dims = {}         # source -> (w, h)
        self._canvas = (1920, 1080)
        self._last_sim_log = 0.0

    # ------------------------------------------------------------- lifecycle
    def connect(self):
        if self.simulate:
            print("[OBS] Simulation mode - actions will be logged only.")
            self.connected = True
            return
        try:
            from obsws_python import ReqClient
            self.client = ReqClient(host=self.host, port=self.port,
                                    password=self.password, timeout=3)
            self.connected = True
            try:
                v = self.client.get_video_settings()
                self._canvas = (v.base_width, v.base_height)
            except Exception:
                pass
            print(f"[OBS] Connected to {self.host}:{self.port}.")
        except Exception as exc:
            print(f"[OBS] Could not connect ({exc}); falling back to simulation.")
            self.simulate = True
            self.connected = True

    def disconnect(self):
        if self.client:
            try:
                self.client.disconnect()
            except Exception:
                pass
            self.client = None
        self.connected = False
        print("[OBS] Disconnected.")

    # --------------------------------------------------------------- scenes
    def switch_scene(self, scene_name):
        if not scene_name or scene_name == self.current_scene:
            return
        self.current_scene = scene_name
        if self.simulate:
            print(f"[OBS/sim] Switch scene -> {scene_name}")
            return
        try:
            self.client.set_current_program_scene(scene_name)
        except Exception as exc:
            print(f"[OBS] switch_scene({scene_name}) failed: {exc}")

    def get_scene_list(self):
        if self.simulate or not self.client:
            return list(self.config.get("scenes", {}).values())
        try:
            resp = self.client.get_scene_list()
            return [s["sceneName"] for s in resp.scenes]
        except Exception as exc:
            print(f"[OBS] get_scene_list failed: {exc}")
            return []

    # ---------------------------------------------------------------- media
    def play_media(self, source):
        if self.simulate:
            print(f"[OBS/sim] Play media -> {source}")
            return
        try:
            self.client.trigger_media_input_action(source, self.MEDIA_RESTART)
        except Exception as exc:
            print(f"[OBS] play_media({source}) failed: {exc}")

    def set_filter(self, source, filter_name, enabled):
        if self.simulate:
            print(f"[OBS/sim] Filter {source}:{filter_name} -> {enabled}")
            return
        try:
            self.client.set_source_filter_enabled(source, filter_name, enabled)
        except Exception as exc:
            print(f"[OBS] set_filter({source},{filter_name}) failed: {exc}")

    # ----------------------------------------------------------- virtual PTZ
    def apply_virtual_ptz(self, scene, source, cx, cy, zoom):
        """Crop/zoom `source` in `scene` to frame a region of interest.

        cx, cy are the normalised (0..1) centre of the region to show; zoom is
        the magnification (1 = full frame). Implemented with a source crop
        scaled to fill the canvas, giving smooth digital pan-and-zoom.
        """
        zoom = max(1.0, float(zoom))
        if self.simulate:
            now = time.monotonic()
            if now - self._last_sim_log > 1.0:   # rate-limit the log spam
                print(f"[OBS/sim] PTZ {source}: center=({cx:.2f},{cy:.2f}) zoom={zoom:.2f}x")
                self._last_sim_log = now
            return
        try:
            item_id = self._scene_item_id(scene, source)
            if item_id is None:
                return
            sw, sh = self._get_source_dims(scene, item_id)
            if not sw or not sh:
                return
            view_w, view_h = sw / zoom, sh / zoom
            center_x = min(max(cx * sw, view_w / 2), sw - view_w / 2)
            center_y = min(max(cy * sh, view_h / 2), sh - view_h / 2)
            crop_left = center_x - view_w / 2
            crop_top = center_y - view_h / 2
            transform = {
                "boundsType": "OBS_BOUNDS_SCALE_INNER",
                "boundsAlignment": 0,
                "boundsWidth": self._canvas[0],
                "boundsHeight": self._canvas[1],
                "positionX": 0,
                "positionY": 0,
                "cropLeft": max(0, crop_left),
                "cropTop": max(0, crop_top),
                "cropRight": max(0, sw - (crop_left + view_w)),
                "cropBottom": max(0, sh - (crop_top + view_h)),
            }
            self.client.set_scene_item_transform(scene, item_id, transform)
        except Exception as exc:
            print(f"[OBS] apply_virtual_ptz failed: {exc}")

    # -------------------------------------------------------------- helpers
    def _scene_item_id(self, scene, source):
        key = (scene, source)
        if key in self._item_id_cache:
            return self._item_id_cache[key]
        try:
            resp = self.client.get_scene_item_id(scene, source)
            self._item_id_cache[key] = resp.scene_item_id
            return resp.scene_item_id
        except Exception as exc:
            print(f"[OBS] scene item '{source}' not found in '{scene}': {exc}")
            self._item_id_cache[key] = None
            return None

    def _get_source_dims(self, scene, item_id):
        if item_id in self._source_dims:
            return self._source_dims[item_id]
        try:
            resp = self.client.get_scene_item_transform(scene, item_id)
            t = resp.scene_item_transform
            dims = (t["sourceWidth"], t["sourceHeight"])
            self._source_dims[item_id] = dims
            return dims
        except Exception:
            return (0, 0)
