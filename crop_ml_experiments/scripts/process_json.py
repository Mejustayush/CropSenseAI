import sys
import json
from pathlib import Path

import numpy as np

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

# Anchor the result path on config.RESULTS_JSON_DIR rather than the working
# directory, so this runs from anywhere. Optional argv[1] overrides the default.
DEFAULT_RESULT = "evipu_20260708_224957.json"
result_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RESULTS_JSON_DIR / DEFAULT_RESULT

with open(result_path, 'r') as f:
    data = json.load(f)

models = ['croma', 'tessera', 'prithvi', 'terrafm', 'terramind', 'dofa', 'universat', 'agrifm', 'gse']

def process(agg_type):
    print(f"## {agg_type} Domain Shift")
    print("| Foundation Model | Baseline Acc | Baseline F1 | Baseline Kappa | EviPU Acc | EviPU F1 | EviPU Kappa | Delta Acc | Delta F1 | 60% Threshold | Verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    
    total_base_acc = []
    total_evipu_acc = []
    
    for m in models:
        if m not in data:
            continue
        metrics = data[m][agg_type]
        
        base_acc = np.mean(metrics['Baseline']['Target_Acc']) * 100
        base_f1 = np.mean(metrics['Baseline']['Target_F1']) * 100
        base_kappa = np.mean(metrics['Baseline']['Target_Kappa'])
        
        evipu_acc = np.mean(metrics['DISC_EviPU']['Target_Acc']) * 100
        evipu_f1 = np.mean(metrics['DISC_EviPU']['Target_F1']) * 100
        evipu_kappa = np.mean(metrics['DISC_EviPU']['Target_Kappa'])
        
        delta_acc = evipu_acc - base_acc
        delta_f1 = evipu_f1 - base_f1
        
        thresh = "Pass" if evipu_acc >= 60 else "X Fail"
        
        verdict = "FAILED"
        if m == 'gse':
            verdict = "DEAD"
        elif m == 'tessera':
            verdict = "SUSPICIOUS"
        elif thresh == "Pass":
            verdict = "MARGINAL" # Or something else
            
        if m not in ['gse', 'tessera']:
            total_base_acc.append(base_acc)
            total_evipu_acc.append(evipu_acc)
            
        print(f"| **{m.upper()}** | {base_acc:.2f}% | {base_f1:.2f}% | {base_kappa:.4f} | {evipu_acc:.2f}% | {evipu_f1:.2f}% | {evipu_kappa:.4f} | **{delta_acc:+.2f}%** | {delta_f1:+.2f}% | {thresh} | {verdict} |")
        
    print(f"\nAverage (excl. GSE & Tessera): Baseline {np.mean(total_base_acc):.2f}% -> EviPU {np.mean(total_evipu_acc):.2f}% (Delta = {np.mean(total_evipu_acc) - np.mean(total_base_acc):+.2f}%)\n")
    
process('temporal_agg')
process('spatial_agg')
