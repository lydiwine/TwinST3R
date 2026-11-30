# KITTI Stereo 2015 (images, disparities and calibration), for the stereo evaluation. Run from data/.
# Result: kitti_stereo_2015/training/{image_2,image_3,disp_occ_0,disp_noc_0,calib_cam_to_cam,...}
mkdir -p kitti_stereo_2015
cd kitti_stereo_2015
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow.zip
wget https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow_calib.zip
unzip -o -q data_scene_flow.zip
unzip -o -q data_scene_flow_calib.zip
rm data_scene_flow.zip data_scene_flow_calib.zip
cd ..
