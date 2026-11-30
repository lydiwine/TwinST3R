# TartanAir right camera (images + depth, Hard), for the stereo datasets.
# Complements download_tartanair.sh (left camera only): run it first, then this script, from data/.
TARGET_DIR="tartanair"
mkdir -p "$TARGET_DIR"

python download_tartanair.py --output-dir $TARGET_DIR --rgb --only-right --depth --only-hard

# unzip every archive next to itself, then delete it
find "$TARGET_DIR" -type f -name "*.zip" -print0 | while IFS= read -r -d '' zipfile; do
    zipdir=$(dirname "$zipfile")
    echo "Unzipping $zipfile to $zipdir"
    if unzip -o -q "$zipfile" -d "$zipdir"; then
        rm "$zipfile"
    else
        echo "Failed to unzip $zipfile"
    fi
done
