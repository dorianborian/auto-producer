import threading


class ESP32Link:
    """Serial link to the ESP32-S3 that drives the two CamBots' PCA9685 servos.

    Write-only: the host sends pan/tilt pulse widths (microseconds) for each
    PCA9685 channel; there is no sensor data coming back. Goal detection is
    done on the host from the overhead camera instead of onboard sensors.

    Wire protocol (newline-delimited):
        host -> ESP32 (servos, one PCA9685 channel each, pulse in microseconds):
            S0:1500;1:1500;2:1450;3:1600

    In simulation mode no port is opened and servo writes are dropped.
    """

    def __init__(self, config, simulator=None):
        self.config = config
        self.simulate = config.simulate("esp32")
        self.simulator = simulator
        self.port = config.get("esp32.serial_port", "COM3")
        self.baud = config.get("esp32.baud_rate", 115200)

        self._serial = None
        self._running = False
        self._lock = threading.Lock()
        self._last_cmd = {}   # channel -> last pulse_us sent (write only on change)

    # ------------------------------------------------------------- lifecycle
    def connect(self):
        if self.simulate:
            print("[ESP32] Simulation mode - no serial connection.")
            return
        try:
            import serial
            self._serial = serial.Serial(self.port, self.baud, timeout=0.05)
            self._running = True
            print(f"[ESP32] Connected on {self.port} @ {self.baud} baud.")
        except Exception as exc:
            print(f"[ESP32] Could not open {self.port} ({exc}); falling back to simulation.")
            self.simulate = True

    def disconnect(self):
        self._running = False
        if self._serial:
            try:
                self._serial.close()
            except OSError:
                pass
            self._serial = None
        print("[ESP32] Disconnected.")

    # ----------------------------------------------------------------- servos
    def set_servos(self, pulses):
        """Send a batch of {channel: pulse_us} to the PCA9685.

        Only channels whose pulse changed by >=2us are transmitted, to keep
        the serial line quiet.
        """
        changed = {}
        for ch, us in pulses.items():
            us = int(round(us))
            if abs(self._last_cmd.get(ch, -9999) - us) >= 2:
                changed[ch] = us
                self._last_cmd[ch] = us
        if not changed:
            return
        if self.simulate or not self._serial:
            return
        try:
            payload = ";".join(f"{ch}:{us}" for ch, us in changed.items())
            self._serial.write(f"S{payload}\n".encode())
        except OSError as exc:
            print(f"[ESP32] servo write failed: {exc}")
