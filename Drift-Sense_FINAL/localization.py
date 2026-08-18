"""Drift-Sense localization and evaluation."""
from pathlib import Path
import argparse,csv,math,time
import cv2

def localize(reference_path, search_path):
    ref=cv2.imread(str(reference_path),cv2.IMREAD_GRAYSCALE)
    search=cv2.imread(str(search_path),cv2.IMREAD_GRAYSCALE)
    if ref is None or search is None:
        raise FileNotFoundError("Could not read input image(s).")

    template=cv2.resize(ref,(100,100),interpolation=cv2.INTER_AREA)
    t0=time.perf_counter()
    corr=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)

    # Keep several separated candidates for periodic structures.
    flat=corr.copy()
    candidates=[]
    for _ in range(30):
        _,maxv,_,maxloc=cv2.minMaxLoc(flat)
        if maxv < 0.10:
            break
        x,y=maxloc
        candidates.append((float(maxv),x+50,y+50))
        cv2.rectangle(
            flat,
            (max(0,x-55),max(0,y-55)),
            (min(flat.shape[1]-1,x+55),min(flat.shape[0]-1,y+55)),
            -1,-1
        )

    elapsed=time.perf_counter()-t0
    if not candidates:
        return None,elapsed,[]

    sx,sy=search.shape[1]/2,search.shape[0]/2
    # Strongest correlation first; center distance only breaks near-equal ties.
    chosen=max(
        candidates,
        key=lambda p:(p[0],-((p[1]-sx)**2+(p[2]-sy)**2))
    )
    return (chosen[1],chosen[2],chosen[0]),elapsed,candidates

def evaluate(data_dir="generated_data",output="results/results.csv"):
    rows=[]
    for case in sorted(Path(data_dir).glob("case_*")):
        with open(case/"ground_truth.csv") as f:
            r=list(csv.DictReader(f))[0]
        tx,ty=float(r["true_center_x"]),float(r["true_center_y"])

        pred,elapsed,_=localize(
            case/"reference.png",
            case/"wide_search.png"
        )

        if pred is None:
            px=py=float("nan")
            score=0.0
            err=float("inf")
        else:
            px,py,score=pred
            err=math.hypot(px-tx,py-ty)

        rows.append([
            case.name,tx,ty,px,py,err,score,elapsed,err<=2.0
        ])

    Path(output).parent.mkdir(parents=True,exist_ok=True)
    with open(output,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow([
            "case","true_x","true_y","pred_x","pred_y",
            "error_px","correlation","runtime_s","success"
        ])
        w.writerows(rows)

    successes=sum(bool(r[-1]) for r in rows)
    rate=100*successes/len(rows) if rows else 0
    avg=sum(r[-2] for r in rows)/len(rows) if rows else 0

    print(f"Cases: {len(rows)}")
    print(f"Successes (<=2 px): {successes}")
    print(f"Success rate: {rate:.2f}%")
    print(f"Average runtime: {avg:.6f} s")
    print(f"Results: {output}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="generated_data")
    ap.add_argument("--output",default="results/results.csv")
    args=ap.parse_args()
    evaluate(args.data,args.output)
