"""Train the Direct-Action PPO baseline with the shared training pipeline."""
from train_jointppo import ROOT, main
import sys

if __name__ == "__main__":
    if "--config" not in sys.argv and not any(arg.startswith("--config=") for arg in sys.argv):
        sys.argv.extend(["--config", str(ROOT / "configs/fw_direct_action.yaml")])
    if not any(arg in ("--output-root", "--output-dir") or arg.startswith(("--output-root=", "--output-dir=")) for arg in sys.argv):
        sys.argv.extend(["--output-root", str(ROOT / "runs/fw_direct_action")])
    main()
