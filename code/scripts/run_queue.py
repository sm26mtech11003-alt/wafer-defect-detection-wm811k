"""Resumable experiment queue.  Every command is idempotent (skips work whose metrics exist),
so an interrupted queue can simply be started again.

    python scripts/run_queue.py --stages supervised,ae,ssl,ssl_ft,label_eff,ablation

Final supervised hyper-parameters are read from experiments/configurations/final_supervised_config.json
(selected on the known-class validation set by scripts/select_config.py).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import CONFIG_DIR, LOG_DIR, load_json  # noqa: E402

PY = sys.executable


def sup_args(cfg):
    return ["--lr", str(cfg["lr"]), "--cw", cfg["class_weighting"], "--none-frac", str(cfg["none_frac"]),
            "--ema", str(cfg["ema"]), "--aug-mode", cfg["aug_mode"], "--epochs", str(cfg["epochs"]),
            "--patience", str(cfg["patience"])]


def stages(cfg):
    a = sup_args(cfg)
    S = {}
    S["cnn_open"] = [["scripts/05_train_deep.py", "--protocol", "open7", "--model", "cnn", "--seed", str(s)] + a
                     for s in (0, 1, 2)]
    S["supervised"] = (
        [["scripts/05_train_deep.py", "--protocol", "closed9", "--model", "cnn", "--seed", str(s)] + a for s in (0, 1, 2)]
        + [["scripts/05_train_deep.py", "--protocol", "open7", "--model", "mlp", "--seed", str(s)] + a for s in (0, 1, 2)]
        + [["scripts/05_train_deep.py", "--protocol", "closed9", "--model", "mlp", "--seed", str(s)] + a for s in (0, 1, 2)])
    S["ae"] = [["scripts/06_autoencoder.py", "--mode", "known"], ["scripts/06_autoencoder.py", "--mode", "pool"]]
    S["ssl"] = [["scripts/07_ssl_simclr.py", "--epochs", "50"]]
    enc = str(ROOT / "models" / "checkpoints" / "simclr_encoder.pt")
    S["ssl_ft"] = [["scripts/05_train_deep.py", "--protocol", "open7", "--model", "cnn", "--seed", str(s), "--init", enc,
                    "--tag-suffix", "simclr_ft"] + a for s in (0, 1, 2)]
    le = []
    for frac in ("0.01", "0.05", "0.2"):
        for s in (0, 1, 2):
            # patience 30 (= full schedule) AFTER `a` so it overrides: with ~100 steps/epoch the EMA weights need
            # ~15 epochs to warm up, and patience 10 stopped some runs before the EMA model became useful
            le.append(["scripts/05_train_deep.py", "--protocol", "open7", "--model", "cnn", "--seed", str(s),
                       "--train-fraction", frac, "--min-steps-per-epoch", "100"] + a + ["--patience", "30"])
            le.append(["scripts/05_train_deep.py", "--protocol", "open7", "--model", "cnn", "--seed", str(s),
                       "--train-fraction", frac, "--min-steps-per-epoch", "100", "--init", enc,
                       "--tag-suffix", "simclr_ft"] + a + ["--patience", "30"])
    S["label_eff"] = le
    S["ablation"] = [["scripts/05_train_deep.py", "--protocol", "closed9", "--model", "cnn", "--seed", "0",
                      "--none-cap-subset"] + a]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="supervised,ae,ssl,ssl_ft,label_eff,ablation")
    args = ap.parse_args()
    cfg = load_json(CONFIG_DIR / "final_supervised_config.json")
    S = stages(cfg)
    qlog = open(LOG_DIR / "queue.log", "a", encoding="utf-8")
    for st in args.stages.split(","):
        for cmd in S[st]:
            t0 = time.time()
            qlog.write(f"{time.strftime('%H:%M:%S')} START [{st}] {' '.join(cmd)}\n")
            qlog.flush()
            with open(LOG_DIR / "queue_output.log", "a", encoding="utf-8") as out:
                out.write(f"\n===== {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n")
                out.flush()
                rc = subprocess.call([PY] + cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            qlog.write(f"{time.strftime('%H:%M:%S')} END   [{st}] rc={rc} ({time.time() - t0:.0f}s)\n")
            qlog.flush()
    qlog.close()


if __name__ == "__main__":
    main()
