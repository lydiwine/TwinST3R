def register():
    """Adds the 5 Stereo*DUSt3R dataset classes to dust3r.datasets, where the dataset strings are evaluated."""
    import dust3r.datasets as D
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    from stereo.datasets.stereo_sintel import StereoSintelDUSt3R
    from stereo.datasets.stereo_kitti import StereoKittiDUSt3R
    D.StereoSpringDUSt3R = StereoSpringDUSt3R
    D.StereoTartanAirDUSt3R = StereoTartanAirDUSt3R
    D.StereoDynamicReplicaDUSt3R = StereoDynamicReplicaDUSt3R
    D.StereoSintelDUSt3R = StereoSintelDUSt3R
    D.StereoKittiDUSt3R = StereoKittiDUSt3R
