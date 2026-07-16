from gui.app import AutoProducerGUI
from core.engine import ProducerEngine
from utils.config import ConfigManager


def main():
    print("Starting Auto Producer...")

    # Load configuration (creates defaults on first run).
    config = ConfigManager("config.json")

    # Core engine handles logic, OBS, sensors, vision on its own thread.
    engine = ProducerEngine(config)
    engine.start()

    # GUI must own the main thread.
    app = AutoProducerGUI(config, engine)
    app.mainloop()


if __name__ == "__main__":
    main()
