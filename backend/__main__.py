# backend/__main__.py
"""python -m backend [--port 8000] [--no-demo] [--dashboard path/to/frontend/dist]"""

import argparse
import os

import uvicorn


def main():
    parser = argparse.ArgumentParser(prog="python -m backend", description="GreenLight backend")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-demo", action="store_true", help="don't start the simulated junction")
    parser.add_argument("--dashboard", help="also serve a built dashboard from this folder")
    args = parser.parse_args()

    if args.no_demo:
        os.environ["GREENLIGHT_DEMO"] = "0"
    if args.dashboard:
        os.environ["GREENLIGHT_DASHBOARD"] = os.path.abspath(args.dashboard)
    uvicorn.run("backend.server:APP", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
