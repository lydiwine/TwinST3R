"""
Spring stereo data (left / right frames and disparities, camera data), for the stereo datasets. Run from data/.

The files are hosted on DaRUS (Dataverse). Their direct links are temporary, so the file list is read at run time
from the Dataverse API with the permanent DOI of the dataset, and each file is downloaded by its name.
The archives contain spring/train/<sequence>/...: they are extracted here, which gives spring/train/<sequence>/
{frame_left,frame_right,disp1_left,disp1_right,cam_data}, the layout of download_spring.sh.

Usage:
    python download_spring_stereo.py                                   # the 5 archives below
    python download_spring_stereo.py --files train_frame_right.zip     # only some of them
"""
import argparse
import json
import os
import shutil
import urllib.request
import zipfile

SERVER = 'https://darus.uni-stuttgart.de'
DOI = 'doi:10.18419/darus-3376'
FILES = ['train_frame_left.zip', 'train_frame_right.zip', 'train_disp1_left.zip', 'train_disp1_right.zip',
         'train_cam_data.zip']


def list_files():
    url = f'{SERVER}/api/datasets/:persistentId/?persistentId={DOI}'
    with urllib.request.urlopen(url) as r:
        files = json.load(r)['data']['latestVersion']['files']
    return {f['dataFile']['filename']: f['dataFile']['id'] for f in files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--files', nargs='+', default=FILES)
    args = parser.parse_args()

    available = list_files()
    missing = [f for f in args.files if f not in available]
    if missing:
        raise SystemExit(f'not found on DaRUS: {missing}\navailable: {sorted(available)}')

    for name in args.files:
        print(f'downloading {name} ...')
        with urllib.request.urlopen(f'{SERVER}/api/access/datafile/{available[name]}') as r, open(name, 'wb') as f:
            shutil.copyfileobj(r, f, length=16 * 1024 * 1024)
        print(f'extracting {name} ...')
        with zipfile.ZipFile(name) as z:
            z.extractall('.')
        os.remove(name)


if __name__ == '__main__':
    main()
