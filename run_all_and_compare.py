import os
import subprocess
import csv

# ---- CONFIG ----
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = r"C:\Users\HP\Downloads\jalnetra-dataset\UIEB100\raw"          # degraded images (model input)
REFER_DIR = r"C:\Users\HP\Downloads\jalnetra-dataset\UIEB100\reference"   # clean ground truth (for metrics)
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "pretrained")
TEST_NAME = "UIEB100"            # will appear as subfolder under each results dir
EPOCH = 95
WIDTH = 256
HEIGHT = 256

# Metrics output folder
METRICS_DIR = os.path.join(ROOT_DIR, "metrics")
os.makedirs(METRICS_DIR, exist_ok=True)

# model_id, nice_name, test_script, result_root_dir
MODELS = [
    ("raunet",   "RAUNE-Net",   "test_raunenet.py",   "results_raunet_uieb100"),
    ("waternet", "WaterNet",    "test_waternet.py",   "results_waternet_uieb100"),
    ("ugan",     "UGAN",        "test_ugan.py",       "results_ugan_uieb100"),
    ("funiegan", "FUnIE-GAN",   "test_funiegan.py",   "results_funiegan_uieb100"),
]

def run(cmd):
    print("\n>>>", " ".join(map(str, cmd)))
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.stdout

def main():
    os.chdir(ROOT_DIR)

    # 1) Run all test scripts on raw images
    print("\n" + "="*60)
    print("STEP 1: Running all models on raw images...")
    print("="*60)
    
    for mid, mname, script, result_root in MODELS:
        cmd = [
            "python", script,
            "--name", "test",
            "--checkpoint_dir", CHECKPOINT_DIR,
            "--data_dir", DATA_DIR,
            "--epoch", str(EPOCH),
            "--test_name", TEST_NAME,
            "--result_dir", result_root,
        ]
        # Extra args for RAUNE-Net
        if script == "test_raunenet.py":
            cmd += ["--num_down", "2", "--num_blocks", "30"]
        run(cmd)

    # 2) For each model, run PSNR/SSIM against reference and parse stdout
    print("\n" + "="*60)
    print("STEP 2: Computing metrics against ground truth...")
    print("="*60)
    
    all_rows = []  # rows for CSV: (image, model, psnr, ssim)

    for mid, mname, script, result_root in MODELS:
        predicted_dir = os.path.join(result_root, TEST_NAME, "single", "predicted")
        model_metrics_dir = os.path.join(METRICS_DIR, mid)
        
        metrics_stdout = run([
            "python", "calc_psnr_ssim.py",
            "--input_dir", predicted_dir,
            "--refer_dir", REFER_DIR,               # <-- compare to reference, not raw
            "--output_dir", model_metrics_dir,
            "--resize",
            "--width", str(WIDTH),
            "--height", str(HEIGHT),
        ])

        # stdout lines look like:
        # 1.jpg, psnr: 10.789, ssim: 0.602
        # average_value, psnr: 14.468, ssim: 0.672
        for line in metrics_stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            if "," not in line:
                continue

            name_part, rest = line.split(",", 1)
            name_part = name_part.strip()
            rest = rest.strip()

            # parse psnr and ssim
            try:
                parts = rest.split(",")
                psnr_str = parts[0].split(":")[1].strip()
                ssim_str = parts[1].split(":")[1].strip()
                psnr = float(psnr_str)
                ssim = float(ssim_str)
            except Exception:
                continue

            if name_part == "average_value":
                img_name = "AVERAGE"
            else:
                img_name = name_part

            all_rows.append((img_name, mname, psnr, ssim))

    # 3) Write a single comparison CSV in metrics/
    out_csv = os.path.join(METRICS_DIR, "comparison_all_models.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "model", "psnr", "ssim"])
        for row in all_rows:
            writer.writerow(row)

    print("\n" + "="*60)
    print(f"✓ All done! Combined metrics saved to:")
    print(f"  {out_csv}")
    print("="*60)

if __name__ == "__main__":
    main()
