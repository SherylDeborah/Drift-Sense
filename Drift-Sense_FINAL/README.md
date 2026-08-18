# Drift-Sense — AI-Powered Navigation-Error Recovery for Wafer Inspection Tools

A synthetic prototype demonstrating recovery of a reference SEM-like field inside a larger search image.

## Pipeline
1. Generate a 1000×1000 reference image.
2. Generate a 1000×1000 wide-search image representing a 10× larger physical field of view.
3. Insert the reference at a known center location after 10× downsampling.
4. Add realistic illumination variation and sensor noise.
5. Localize the reference using normalized template matching.
6. Compare predicted coordinates with ground truth and report success rate and runtime.

## Run
```powershell
python -m pip install -r requirements.txt
python dataset_generator.py --cases 30 --out generated_data
python localization.py --data generated_data --output results/results.csv
```

This is a synthetic educational/research prototype and uses no proprietary semiconductor data.
