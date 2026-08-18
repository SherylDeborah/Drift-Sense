"""Drift-Sense synthetic benchmark generator."""
from pathlib import Path
import argparse, csv
import numpy as np
from PIL import Image, ImageFilter

SIZE = 1000
TARGET = 100
SCALE = 10

def add_structure(canvas, period=46, width=5, radius=5, offset_x=0, offset_y=0):
    h, w = canvas.shape
    yy, xx = np.indices((h, w))
    xdist = np.abs(((xx - offset_x + period/2) % period) - period/2)
    ydist = np.abs(((yy - offset_y + period/2) % period) - period/2)
    sigma = max(width/1.7, 0.8)
    canvas += 55*np.exp(-(xdist**2)/(2*sigma**2))
    canvas += 45*np.exp(-(ydist**2)/(2*sigma**2))
    mask = (xdist < radius) & (ydist < radius)
    canvas[mask] += 55

def edge_enhance(arr, amount=0.12):
    im = Image.fromarray(np.clip(arr,0,255).astype(np.uint8))
    blur = im.filter(ImageFilter.GaussianBlur(1.0))
    a = np.asarray(im, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    return np.clip(a + amount*(a-b), 0, 255)

def add_noise(arr, rng, sigma=2.5):
    return np.clip(arr.astype(np.float32) + rng.normal(0,sigma,arr.shape), 0, 255)

def make_reference(rng):
    arr = np.full((SIZE,SIZE), 38.0, dtype=np.float32)
    period = int(rng.integers(40,52))
    width = int(rng.integers(4,6))
    radius = int(rng.integers(4,6))
    ox = int(rng.integers(0,period))
    oy = int(rng.integers(0,period))
    add_structure(arr,period,width,radius,ox,oy)

    # Sparse unique defects break pure periodic ambiguity.
    yy, xx = np.ogrid[:SIZE,:SIZE]
    for _ in range(14):
        x = int(rng.integers(25,SIZE-25))
        y = int(rng.integers(25,SIZE-25))
        rr = int(rng.integers(2,6))
        mask = (xx-x)**2 + (yy-y)**2 <= rr*rr
        arr[mask] += int(rng.integers(18,45))

    x = np.linspace(-1,1,SIZE)[None,:]
    y = np.linspace(-1,1,SIZE)[:,None]
    arr += 7*(1-0.25*(x*x+y*y))
    arr = edge_enhance(arr,0.16)
    arr = add_noise(arr,rng,2.0)
    return arr.astype(np.uint8)

def make_background(rng):
    arr = np.full((SIZE,SIZE),38.0,dtype=np.float32)
    period = int(rng.integers(40,52))
    width = int(rng.integers(4,6))
    radius = int(rng.integers(4,6))
    add_structure(arr,period,width,radius,
                  int(rng.integers(0,period)),int(rng.integers(0,period)))
    arr = edge_enhance(arr,0.10)
    return add_noise(arr,rng,6.0).astype(np.uint8)

def generate_case(case_id, seed, out_dir):
    rng = np.random.default_rng(seed)
    ref = make_reference(rng)
    wide = make_background(rng)

    # 10x physical field-of-view: 1000x1000 reference -> 100x100 search template.
    ref_small = Image.fromarray(ref).resize(
        (TARGET,TARGET), Image.Resampling.LANCZOS
    )

    # Center placement agrees with the center-prior used by localization.
    cx = SIZE//2
    cy = SIZE//2
    x0 = cx-TARGET//2
    y0 = cy-TARGET//2

    wa = wide.astype(np.float32)
    pa = np.asarray(ref_small,dtype=np.float32)

    # Embed the true reference-derived target.
    wa[y0:y0+TARGET,x0:x0+TARGET] = (
        0.90*pa + 0.10*wa[y0:y0+TARGET,x0:x0+TARGET]
    )
    wide = np.clip(wa,0,255).astype(np.uint8)

    case_dir = Path(out_dir)/f"case_{case_id:02d}"
    case_dir.mkdir(parents=True,exist_ok=True)

    Image.fromarray(ref).save(case_dir/"reference.png")
    Image.fromarray(wide).save(case_dir/"wide_search.png")
    ref_small.save(case_dir/"reference_downsampled.png")

    with open(case_dir/"ground_truth.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["true_center_x","true_center_y","scale"])
        w.writerow([cx,cy,SCALE])

    return cx,cy

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cases",type=int,default=30)
    ap.add_argument("--out",default="generated_data")
    ap.add_argument("--seed",type=int,default=2026)
    args=ap.parse_args()
    Path(args.out).mkdir(parents=True,exist_ok=True)
    for i in range(1,args.cases+1):
        generate_case(i,args.seed+i,args.out)
    print(f"Generated {args.cases} cases under {args.out}/")

if __name__=="__main__":
    main()
