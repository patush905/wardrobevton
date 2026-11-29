"""
One-off: download the try-on datasets into the "wardrobe-data" Modal Volume.

    modal run modal_app/download_data.py::download            # VITON-HD (tops)
    modal run modal_app/download_data.py::download_omniview   # OmniView (tops, bottoms, full body)

Runs on a CPU container (no GPU billing). The archive goes to the container's
local disk first, then is extracted into the Volume, so the Volume ends up
with only the extracted files under /viton-hd/zalando-hd-resized:

    train/{image,cloth,cloth-mask,agnostic-mask,image-densepose,openpose_json,...}
    test/...
    train_pairs.txt, test_pairs.txt, test_unpairs.txt

Source: the official zalando-hd-resized.tar.gz, mirrored on Hugging Face by
the CatVTON author. The Google Drive link in the VITON-HD README hits Drive's
"too many accesses" block. VITON-HD is for research purposes only - see
https://github.com/shadow2496/VITON-HD
"""

import modal

app = modal.App("wardrobe-data")

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")

data = modal.Volume.from_name("wardrobe-data", create_if_missing=True)

REPO = "zhengchong/VITON-HD"
ARCHIVE = "zalando-hd-resized.tar.gz"
DEST = "/data/viton-hd"


@app.function(image=image, volumes={"/data": data}, timeout=2 * 3600)
def download():
    import os
    import subprocess

    from huggingface_hub import hf_hub_download

    if os.path.isdir(DEST) and os.listdir(DEST):
        print(f"{DEST} already has data, skipping")
        return

    # Local container disk, not the Volume: we only want the extracted files kept.
    archive = hf_hub_download(REPO, ARCHIVE, repo_type="dataset", local_dir="/tmp/viton-hd")

    os.makedirs(DEST, exist_ok=True)
    subprocess.run(["tar", "-xzf", archive, "-C", DEST], check=True)

    # Make the files visible to other containers (e.g. the training job).
    data.commit()
    for root, dirs, files in os.walk(DEST):
        depth = root[len(DEST) :].count(os.sep)
        if depth <= 2:
            print(f"{root}: {len(dirs)} dirs, {len(files)} files")


# OmniView is gated: accept its terms on huggingface.co with your account, then
# store a read token as a Modal Secret named "hf-omniview" (key HF_TOKEN).
# Licence is CC BY-NC-SA 4.0 - non-commercial only.
OMNIVIEW_REPO = "zwpro/OmniView"
OMNIVIEW_DEST = "/data/omniview"


@app.function(
    image=image,
    volumes={"/data": data},
    secrets=[modal.Secret.from_name("hf-omniview")],
    timeout=4 * 3600,
)
def download_omniview():
    import os

    from huggingface_hub import snapshot_download

    # ~60k small files (images + anno.json per sample), so write straight into
    # the Volume rather than via an archive. snapshot_download skips files that
    # are already there, so a rerun after a timeout resumes instead of restarting.
    snapshot_download(
        OMNIVIEW_REPO, repo_type="dataset", local_dir=OMNIVIEW_DEST, max_workers=16
    )

    data.commit()
    for name in sorted(os.listdir(OMNIVIEW_DEST)):
        path = os.path.join(OMNIVIEW_DEST, name)
        if os.path.isdir(path):
            print(f"{name}: {sorted(os.listdir(path))}")


# ── StreetTryOn (in-the-wild street photos) ─────────────────────────────────
# https://github.com/cuiaiyu/street-tryon-benchmark - 12,364 train / 2,089
# validation person crops from DeepFashion2. Two parts:
#   1. the StreetTryOn annotations (pair lists, bboxes, parse maps, DensePose),
#      public on Google Drive
#   2. the images, which are DeepFashion2's: password-protected zips. Request the
#      password from the DeepFashion2 team (form linked in
#      https://github.com/switchablenorms/DeepFashion2#download-the-data), then
#          modal secret create deepfashion2 DF2_PASSWORD=<password>
# Licence: inherits DeepFashion2's and VITON-HD's - research only, no commercial use.
#
#     modal run modal_app/download_data.py::download_street_annotations            # public part only
#     modal run modal_app/download_street.py                                       # + validation images (eval)
#     modal run modal_app/download_street.py --splits validation,train
#
# Ends up in the wardrobe-street Volume as
# /street_tryon/{annotations,validation/{image,raw_bbox,...},train/...}.

# Its own Volume: the annotations alone are ~100k files, and wardrobe-data was
# near its 500k-inode limit with VITON-HD + OmniView.
street = modal.Volume.from_name("wardrobe-street", create_if_missing=True)
STREET_DEST = "/street/street_tryon"
STREET_ANNOTATIONS = "https://drive.google.com/drive/folders/1IxcCiG4FID1uRoMdm2wSapfNsYBCPXDH"
# DeepFashion2 zips, the same Drive ids get_street_images.sh uses.
DF2_ZIPS = {"validation": "1O45YqhREBOoLudjA06HcTehcEebR0o9y", "train": "1lQZOIkO-9L0QJuk_w1K8-tRuyno-KvLK"}

street_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("unzip").pip_install("gdown>=5.2", "pillow", "numpy")
)


@app.function(image=street_image, volumes={"/street": street}, timeout=3600)
def download_street_annotations():
    """Public part: pair lists, bboxes, parse maps, DensePose. No password needed."""
    import glob
    import os
    import shutil
    import subprocess

    import gdown

    if os.path.isdir(f"{STREET_DEST}/annotations"):
        print("annotations already there:", sorted(os.listdir(f"{STREET_DEST}/annotations")))
        return
    work = "/tmp/street"
    gdown.download_folder(STREET_ANNOTATIONS, output=f"{work}/anno", quiet=False)
    for z in glob.glob(f"{work}/anno/**/*.zip", recursive=True):
        subprocess.run(["unzip", "-q", "-o", z, "-d", f"{work}/anno_x"], check=True)
    found = glob.glob(f"{work}/anno*/**/annotations", recursive=True)
    if not found:
        listing = [os.path.relpath(p, work) for p in glob.glob(f"{work}/**", recursive=True)][:50]
        raise RuntimeError(f"no annotations/ folder in the download: {listing}")
    shutil.copytree(os.path.dirname(found[0]), STREET_DEST, dirs_exist_ok=True)
    street.commit()
    print("annotations:", sorted(os.listdir(f"{STREET_DEST}/annotations")))
    print("top level:", sorted(os.listdir(STREET_DEST)))


# ── Fashionpedia (everyday / street-style photos, no sign-up) ───────────────
# https://github.com/cvdfoundation/fashionpedia - 48k photos of people from
# daily life, street style, events. Annotations CC BY 4.0; the photos keep their
# own (mostly Flickr) licences. Used as a stand-in for StreetTryOn, whose
# images need a DeepFashion2 password.
#
#     modal run modal_app/download_data.py::download_fashionpedia
#
# Keeps the validation photos where a top is the main garment, and writes
# /fashionpedia/pairs_top.csv (index,garment,person - the StreetTryOn format)
# pairing each with a VITON-HD test top, for eval/street_eval.py.

FP_IMAGES = "https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip"
FP_ANNO = "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json"
FP_DEST = "/street/fashionpedia"
FP_TOPS = {"shirt, blouse", "top, t-shirt, sweatshirt", "sweater"}
# Covering garments: a dress or jumpsuit replaces the top, a jacket or coat
# hides it - both a different test from "swap my top".
FP_SKIP = {"dress", "jumpsuit", "jacket", "coat", "cape"}


@app.function(image=street_image, volumes={"/street": street, "/data": data}, timeout=2 * 3600)
def download_fashionpedia(min_top_area: float = 0.08):
    import collections
    import json
    import os
    import subprocess
    import urllib.request

    work = "/tmp/fp"
    os.makedirs(f"{FP_DEST}/images", exist_ok=True)
    os.makedirs(work, exist_ok=True)
    urllib.request.urlretrieve(FP_ANNO, f"{work}/anno.json")
    anno = json.load(open(f"{work}/anno.json"))
    cats = {c["id"]: c["name"] for c in anno["categories"]}
    imgs = {i["id"]: i for i in anno["images"]}
    by_img = collections.defaultdict(list)
    for a in anno["annotations"]:
        by_img[a["image_id"]].append(a)

    keep = []
    for iid, anns in by_img.items():
        im = imgs[iid]
        names = {cats[a["category_id"]] for a in anns}
        if names & FP_SKIP or not names & FP_TOPS:
            continue
        if im["height"] < 1.1 * im["width"]:  # portrait only: a person standing in frame
            continue
        top = max((a["bbox"][2] * a["bbox"][3] for a in anns if cats[a["category_id"]] in FP_TOPS), default=0)
        if top / (im["width"] * im["height"]) < min_top_area:  # top too small: person far away
            continue
        keep.append(im["file_name"])
    keep.sort()
    print(f"{len(keep)} of {len(by_img)} validation photos have a top as the main garment")

    urllib.request.urlretrieve(FP_IMAGES, f"{work}/images.zip")
    subprocess.run(["unzip", "-q", "-o", f"{work}/images.zip", "-d", f"{work}/x"], check=True)
    found = {}
    for root, _, files in os.walk(f"{work}/x"):
        for f in files:
            found.setdefault(f, os.path.join(root, f))
    keep = [k for k in keep if k in found]
    for k in keep:
        subprocess.run(["cp", found[k], f"{FP_DEST}/images/{k}"], check=True)

    # Pair with VITON-HD test tops, in a fixed order so reruns get the same pairs.
    with open("/data/viton-hd/zalando-hd-resized/test_pairs.txt") as f:
        cloths = sorted({line.split()[1] for line in f if line.strip()})
    with open(f"{FP_DEST}/pairs_top.csv", "w") as f:
        f.write("index,garment,person\n")
        for i, person in enumerate(keep):
            f.write(f"{i},{cloths[(i * 37) % len(cloths)]},{person}\n")
    json.dump({"source": FP_ANNO, "kept": keep}, open(f"{FP_DEST}/selection.json", "w"))
    street.commit()
    print(f"{len(keep)} photos + pairs_top.csv in wardrobe-street:{FP_DEST.removeprefix('/street')}")
