"""
StreetTryOn images (DeepFashion2's, password-protected) into the
wardrobe-street Volume. Separate from download_data.py because Modal resolves every secret in
a file before running any function in it, and this is the only one that needs
the DeepFashion2 password. See the StreetTryOn notes in download_data.py.

    modal secret create deepfashion2 DF2_PASSWORD=<password>
    modal run modal_app/download_street.py                              # validation (eval)
    modal run modal_app/download_street.py --splits validation,train    # + train (fine-tuning)
"""

import modal

from modal_app.download_data import (
    DF2_ZIPS,
    STREET_DEST,
    street,
    street_image,
)

app = modal.App("wardrobe-street-data")


@app.function(
    image=street_image.add_local_python_source("modal_app"),
    volumes={"/street": street},
    secrets=[modal.Secret.from_name("deepfashion2")],
    timeout=6 * 3600,
)
def download_streettryon(splits: str = "validation"):
    import json
    import os
    import shutil
    import subprocess

    import gdown
    import numpy as np
    from PIL import Image

    work = "/tmp/street"
    os.makedirs(work, exist_ok=True)
    if not os.path.isdir(f"{STREET_DEST}/annotations"):
        raise SystemExit("run modal_app/download_data.py::download_street_annotations first")

    # 2. Images, cropped to the person exactly like the benchmark's
    # process_deepfashion2_images.py (its bbox is [row0, row1, col0, col1]).
    password = os.environ["DF2_PASSWORD"]
    for split in splits.split(","):
        target = f"{STREET_DEST}/{split}/image"
        with open(f"{STREET_DEST}/annotations/{split}_image_list.txt") as f:
            names = [line.strip() for line in f if line.strip()]
        if os.path.isdir(target) and len(os.listdir(target)) >= len(names):
            print(f"{split}: {len(names)} images already there, skipping")
            continue
        z = gdown.download(id=DF2_ZIPS[split], output=f"{work}/{split}.zip", quiet=False)
        subprocess.run(["unzip", "-q", "-o", "-P", password, z, "-d", f"{work}/df2"], check=True)
        os.remove(z)
        os.makedirs(target, exist_ok=True)
        for i, fn in enumerate(names):
            with open(f"{STREET_DEST}/{split}/raw_bbox/{fn}.json") as f:
                r0, r1, c0, c1 = json.load(f)["human_bbox"]
            img = np.array(Image.open(f"{work}/df2/{split}/image/{fn}").convert("RGB"))
            Image.fromarray(img[r0:r1, c0:c1]).save(f"{target}/{fn}")
            if i % 1000 == 0:
                print(f"{split}: {i}/{len(names)}", flush=True)
        shutil.rmtree(f"{work}/df2")
        street.commit()
        print(f"{split}: {len(names)} images")


@app.local_entrypoint()
def main(splits: str = "validation"):
    download_streettryon.remote(splits)
