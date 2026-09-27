# stereo/__init__.py
def register():
    import dust3r.datasets as D
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    D.StereoSpringDUSt3R = StereoSpringDUSt3R
    D.StereoTartanAirDUSt3R = StereoTartanAirDUSt3R
    D.StereoDynamicReplicaDUSt3R = StereoDynamicReplicaDUSt3R