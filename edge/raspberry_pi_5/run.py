from pathlib import Path
import argparse
import logging
import yaml

from backend.app import create_app

ROOT = Path(__file__).resolve().parent

def load_config():
    path = ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description="Run BeanVision AI edge application")
    parser.add_argument("--host", default=None, help="Bind address (default from config)")
    parser.add_argument("--port", type=int, default=None, help="Port (default from config)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config()
    app_cfg = cfg["app"]
    app = create_app(cfg)
    host = args.host or app_cfg.get("host", "127.0.0.1")
    port = args.port or int(app_cfg.get("port", 5000))
    logging.getLogger("beanvision").info("Starting on http://%s:%s", host, port)
    app.run(host=host, port=port, debug=False, threaded=True)

if __name__ == "__main__":
    main()
