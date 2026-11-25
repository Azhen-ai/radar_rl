"""Train the physics-uninformed control with the shared PPO pipeline."""
import sys
from train_jointppo import ROOT, main

if __name__ == "__main__":
    if not any(a == "--config" or a.startswith("--config=") for a in sys.argv):
        sys.argv.extend(["--config", str(ROOT / "configs/fw_no_physics.yaml")])
    if not any(a in ("--output-root", "--output-dir") or a.startswith(("--output-root=", "--output-dir=")) for a in sys.argv):
        sys.argv.extend(["--output-root", str(ROOT / "runs/fw_no_physics")])
    main()
