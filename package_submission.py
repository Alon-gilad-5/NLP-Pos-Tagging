"""Build HW1_318280294.zip with the exact required structure (dev-only, NOT submitted).

Top level (exactly 5 items): code/, trained_models/, comp_m1_<sid>.wtag,
comp_m2_<sid>.wtag, report_<sid>.pdf. code/ holds ONLY the 5 required .py files
(error_analysis.py is a dev tool and is excluded); no __pycache__.
"""
import os
import sys
import zipfile

SID = "318280294"
ZIP = f"HW1_{SID}.zip"

CODE_FILES = ["main.py", "generate_comp_tagged.py", "preprocessing.py",
              "inference.py", "optimization.py"]

# arcname -> source path
ENTRIES = {f"code/{name}": os.path.join("code", name) for name in CODE_FILES}
ENTRIES["trained_models/weights_1.pkl"] = "trained_models/weights_1.pkl"
ENTRIES["trained_models/weights_2.pkl"] = "trained_models/weights_2.pkl"
ENTRIES[f"comp_m1_{SID}.wtag"] = f"comp_m1_{SID}.wtag"
ENTRIES[f"comp_m2_{SID}.wtag"] = f"comp_m2_{SID}.wtag"
ENTRIES[f"report_{SID}.pdf"] = f"report_{SID}.pdf"


def build():
    missing = [src for src in ENTRIES.values() if not os.path.exists(src)]
    if missing:
        print("MISSING source files, aborting:")
        for m in missing:
            print("  ", m)
        sys.exit(1)

    if os.path.exists(ZIP):
        os.remove(ZIP)

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for arcname, src in ENTRIES.items():
            z.write(src, arcname)

    size_mb = os.path.getsize(ZIP) / 1e6
    print(f"wrote {ZIP} ({size_mb:.1f} MB)")
    with zipfile.ZipFile(ZIP) as z:
        top = sorted({n.split('/')[0] for n in z.namelist()})
        print(f"top-level items ({len(top)}): {top}")


if __name__ == "__main__":
    build()
