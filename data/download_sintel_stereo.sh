# MPI-Sintel stereo (left / right images and disparities), for the stereo datasets.
# Unzipped into the same folder as download_sintel.sh, which provides the depth and camdata_left used as GT:
# run download_sintel.sh first, then this script, from data/. Result: sintel/training/{clean,final,depth,
# camdata_left,clean_left,clean_right,final_left,final_right,disparities,...}
mkdir -p sintel
cd sintel
wget --no-proxy https://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-stereo-training-20150305.zip
# only the folders used by the stereo code: the archive also holds folders with the same names as the
# monocular ones (e.g. occlusions), which must not be overwritten
unzip -o -q MPI-Sintel-stereo-training-20150305.zip 'training/clean_left/*' 'training/clean_right/*' \
    'training/final_left/*' 'training/final_right/*' 'training/disparities/*'
rm MPI-Sintel-stereo-training-20150305.zip
cd ..
