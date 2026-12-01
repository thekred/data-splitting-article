# Effect of Temporal and Host-Level Data Splitting on the Evaluation of Log Anomaly Detectors: Evidence from BGL and Windows Security Logs (LMDG)

Code, result tables, execution logs, and label-verification records accompanying the research paper:

> **Sergey Klimov**, *"Effect of Temporal and Host-Level Data Splitting on the Evaluation of Log Anomaly Detectors: Evidence from BGL and Windows Security Logs (LMDG)"*, Al-Farabi Kazakh National University, Almaty, Kazakhstan (2026).

---

## Repository Structure

```text
data-splitting-article/
├── bgl_final_v2.py              # BGL benchmark pipeline (S1a, S1b, S5, chronological blocks, OOV ablation)
├── lmdg_final_v2.py             # LMDG 7-host pipeline (random, chronological, cross-host transfer, L4 threshold test)
├── evtx_range.py                # Fast binary EVTX chunk & RecordId integrity verification against LMDG labels
├── lmdg_convert.py              # EVTX-to-CSV.GZ parser & 6-field security tokenizer (via evtx_dump v0.12.3)
├── make_tables.py               # Post-processing script: generates paper tables (CSV/MD) and 300-DPI figures
├── requirements.txt             # Python dependencies
├── README.md                    # Documentation and reproduction guide
├── results/                     # Precomputed raw & aggregated CSV tables (bgl_results_v2.csv, T_*.csv, etc.)
└── logs/                        # Execution logs and label verification outputs (bgl_verdict_v2.txt, final_verdict_v2.txt)
```

---

## Environment Setup

1. **Python version:** Python 3.9 or higher is recommended.
2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **External parser for LMDG raw EVTX files (only needed if re-parsing `.evtx` from scratch):**
   Download [`evtx_dump`](https://github.com/omerbenamram/evtx/releases) (`v0.12.3`) and place `evtx_dump.exe` (Windows) or `./evtx_dump` (Linux/macOS) in the repository root.

---

## Datasets

* **Blue Gene/L (BGL):** Available in the [Loghub repository](https://github.com/logpai/loghub) / [Zenodo](https://zenodo.org/records/8196385). `bgl_final_v2.py` automatically downloads and extracts `BGL.zip` into `./data/` if no local `.log` file is provided.
* **Windows Security Logs (LMDG):** Available via Mabrouk et al. (*arXiv:2508.02942*, 2025). Place the extracted `Hosts_Logs/` (`*_Security_log.evtx`) and `Labeled_Malicious_Events/` (`Host-*_Log-*.csv`) directories inside `./LMDG/`.

---

## Reproduction Pipeline

### Step 1. Verify LMDG EVTX Label Alignment
Checks binary EVTX chunk headers (`ElfChnk`) without full XML parsing to confirm that 100% of labeled `RecordId` entries fall within host `EventRecordID` bounds:
```bash
python evtx_range.py LMDG/Hosts_Logs LMDG/Labeled_Malicious_Events
```

### Step 2. Parse and Tokenize LMDG EVTX Logs
Converts raw Windows Security EVTX files into compressed tabular streams (`lmdg_data/<HOST>.csv.gz`) with inductive 6-component tokens (`EventID|ProcessName|LogonType|ObjectType|Direction|SubjectClass`):
```bash
python lmdg_convert.py --hosts "LMT-IT-DC01,LMT-Marketing-DC01,LMT-HR-DC01,LMT-Sales-DC01,LMTWIN10-010,LMTWIN10-08,Jump-Server" --threads 4
```

### Step 3. Run BGL Control Experiments
Runs all BGL splitting protocols (`S1a_overlap_clean`, `S1b_random`, `S5_blocked`, and chronological blocks), OOV coordinate ablations, and bootstrap statistical tests across window sizes `W = 20` and `W = 50` over 5 seeds:
```bash
python bgl_final_v2.py --lines 1000000 --ws 20,50 --k 300 --seeds 5 --min_anom 30 --n_boot 2000 --out bgl_v2_out
```
Outputs `bgl_results_v2.csv`, `bgl_folds_v2.csv`, and `bgl_verdict_v2.txt` in `bgl_v2_out/`.

### Step 4. Run LMDG Temporal and Cross-Host Experiments
Runs stratified random splits, 101-day chronological evaluation (with static, 3-day rolling, and `L4 > 0.10` adaptive thresholds), zero-shot cross-host transfer, and OOV ablations across all qualifying hosts:
```bash
python lmdg_final_v2.py --data lmdg_data --ws 20,50 --k 300 --seeds 5 --min_anom_time 15 --min_anom_host 5 --n_boot 2000 --out lmdg_v2_out
```
Outputs `rnd_W20.csv`, `rnd_W50.csv`, `time_W20.csv`, `time_W50.csv`, `host_W20.csv`, `host_W50.csv`, and `final_verdict_v2.txt` in `lmdg_v2_out/`.

### Step 5. Generate Publication Tables and Figures
Place the CSV outputs from Steps 3 and 4 into a single directory (e.g., `results/`) and generate all summary tables (`T_*.csv`, `tables.md`) and 300-DPI figures (`fig_*.png`):
```bash
python make_tables.py --in_dir results --out_dir tables_out_en --lang en
```

---

## Key Experimental Parameters

| Parameter | Setting |
| :--- | :--- |
| Window sizes ($W$) | `20` and `50` events (non-overlapping; stride $W/4$ in `S1a` train only) |
| Feature space | Top `300` training tokens + `1` OOV bucket (`301` dimensions), $\ln(1 + x)$ |
| Detectors | PCA (`30` components), MLP Autoencoder (`301-64-16-64-301`, ReLU, Adam `lr=1e-3`, `30` epochs), Isolation Forest (`100` trees), OOV-share detector |
| Alarm threshold | 95th percentile of benign validation scores (nominal FPR = `5.0%`) |
| Equalized train cap | `10,595` (`W=20`) and `4,055` (`W=50`) on BGL; `60,000` on LMDG |
| Random seeds & bootstrap | `5` seeds (`0..4`); `2,000` bootstrap iterations (`5,000` for H3) |

---

## License & Citation

The source code in this repository is provided for academic reproducibility and non-commercial research use. If you use this code or experimental protocol in your work, please cite the accompanying paper.