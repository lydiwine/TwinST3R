import numpy as np
from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from stereo.sky_mask import compute_sky_mask


class StereoPairDataset(BaseStereoViewDataset):
    is_stereo = True
    dataset_label = None

    def _load_pair(self, idx):
        raise NotImplementedError

    def _get_views(self, idx, resolution, rng):
        pair = self._load_pair(idx)

        # Both views must get the same augmentation, otherwise K_L != K_R and the pair is no longer rectified.
        # `_crop_resize_if_necessary` (dust3r/datasets/base/base_stereo_view_dataset.py) draws the `aug_crop`
        # jitter from `rng` and the `aug_focal` crop scale from the global np.random: both states are captured
        # here and restored before each view. (Its random portrait/landscape swap is never reached for the
        # landscape resolutions used here.)
        rng_state = rng.bit_generator.state
        np_state = np.random.get_state()

        views = []
        for side in ('left', 'right'):
            p = pair[side]
            rng.bit_generator.state = rng_state  # restore before each view
            np.random.set_state(np_state)        # same aug_focal draw for both views
            img, depth, K = self._crop_resize_if_necessary(
                p['img'], p['depthmap'], p['K'], resolution, rng=rng,
                info=(pair['instance'], side))
            views.append(dict(
                img=img, depthmap=depth,
                camera_pose=p['cam2world'].astype(np.float32),
                camera_intrinsics=K.astype(np.float32),
                dataset=self.dataset_label, label=pair['label'],
                instance=f"{pair['instance']}_{side}",
                is_stereo=True,
            ))

        # the rng is left in the post-2nd-call state: normal progression
        # between pairs (each pair consumes the draws only once).

        # --- sanity check: K_L == K_R in rectified stereo ---
        KL = views[0]['camera_intrinsics']
        KR = views[1]['camera_intrinsics']
        if not np.allclose(KL, KR, atol=1e-3):
            print(f"WARNING {pair['instance']}: K_L != K_R "
                  f"(max diff = {np.abs(KL - KR).max():.4f})")

        return views

    def __getitem__(self, idx):
        views = super().__getitem__(idx)
        for v in views:
            d = np.asarray(v['depthmap'])
            v['sky_mask'] = compute_sky_mask(d, self.dataset_label)
        return views
