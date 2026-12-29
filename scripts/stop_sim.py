#!/usr/bin/env python3
"""Stop the running MuJoCo simulation so it stops using credits."""
import _path  # noqa: F401
from tictacbot.config import load_settings


def main():
    from cyberwave import Cyberwave

    s = load_settings()
    if not s.environment_id:
        raise SystemExit("Set CYBERWAVE_ENVIRONMENT_ID first.")
    cw = Cyberwave(environment_id=s.environment_id)
    sim = cw.environments.simulations.get_active(s.environment_id)
    if sim is None:
        print("No simulation is running.")
    else:
        sim.stop()
        print("Stopped simulation", sim.simulation_id)


if __name__ == "__main__":
    main()
