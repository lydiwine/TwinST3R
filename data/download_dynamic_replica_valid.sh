# Dynamic Replica v2, valid split, both cameras (download_dynamic_replica.sh downloads the train split and
# deletes the right camera). Used by the stereo and temporal TwinST3R training. Run from data/.
# Result: dr_v2/valid/{frame_annotations_valid.jgz, <sequence>_source_left/, <sequence>_source_right/, ...}
mkdir -p dr_v2/valid
cd dr_v2/valid
for i in $(seq -w 000 005); do
    filename="valid_${i}.zip"
    wget "https://dl.fbaipublicfiles.com/dynamic_replica_v2/valid/${filename}"
    unzip -o -q "$filename"
    rm "$filename"
done
cd ../..
