import os
import math
import cv2
import gc  # [MODIF] Import gc pour libération mémoire explicite entre séquences
import numpy as np
import torch
from dust3r.utils.vo_eval import load_traj, eval_metrics, plot_trajectory, save_trajectory_tum_format, process_directory, calculate_averages
import croco.utils.misc as misc
import torch.distributed as dist
from tqdm import tqdm
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.utils.image import load_images, rgb, enlarge_seg_masks
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.demo import get_3D_model_from_scene
import dust3r.eval_metadata
from dust3r.eval_metadata import dataset_metadata

# [MODIF] Datasets avec caméra à focale fixe connue (Kinect) et timestamps Unix dans les noms de fichiers.
# Ces datasets nécessitent des traitements spéciaux pour éviter les OOM et les erreurs de synchronisation EVO.
FIXED_FOCAL_DATASETS = ('bonn', 'tum')

# [MODIF] Utilitaire de logging VRAM pour le débogage des erreurs OOM.
# Affiche l'état de la mémoire GPU à chaque étape clé du pipeline.
def log_vram(step: str):
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved  = torch.cuda.memory_reserved()  / 1024**3
    free      = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1024**3
    print(f'[VRAM] {step:<40} | alloc={allocated:.2f} GiB  reserved={reserved:.2f} GiB  free={free:.2f} GiB')


def eval_pose_estimation(args, model, device, save_dir=None):
    metadata = dataset_metadata.get(args.eval_dataset, dataset_metadata['sintel'])
    img_path = metadata['img_path']
    mask_path = metadata['mask_path']

    ate_mean, rpe_trans_mean, rpe_rot_mean, outfile_list, bug = eval_pose_estimation_dist(
        args, model, device, save_dir=save_dir, img_path=img_path, mask_path=mask_path
    )
    return ate_mean, rpe_trans_mean, rpe_rot_mean, outfile_list, bug


def eval_pose_estimation_dist(args, model, device, img_path, save_dir=None, mask_path=None):

    metadata = dataset_metadata.get(args.eval_dataset, dataset_metadata['sintel'])
    anno_path = metadata.get('anno_path', None)

    silent = args.silent
    seq_list = args.seq_list
    if seq_list is None:
        if metadata.get('full_seq', False):
            args.full_seq = True
        else:
            seq_list = metadata.get('seq_list', [])
        if args.full_seq:
            seq_list = os.listdir(img_path)
            seq_list = [seq for seq in seq_list if os.path.isdir(os.path.join(img_path, seq))]
        seq_list = sorted(seq_list)

    if save_dir is None:
        save_dir = args.output_dir

    # Split seq_list across processes
    if misc.is_dist_avail_and_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    total_seqs = len(seq_list)
    seqs_per_proc = (total_seqs + world_size - 1) // world_size  # Ceiling division

    start_idx = rank * seqs_per_proc
    end_idx = min(start_idx + seqs_per_proc, total_seqs)

    seq_list = seq_list[start_idx:end_idx]

    ate_list = []
    rpe_trans_list = []
    rpe_rot_list = []
    outfile_list = []
    load_img_size = 512

    error_log_path = f'{save_dir}/_error_log_{rank}.txt'  # Unique log file per process
    bug = False

    # [MODIF] Paramètres conditionnels selon le dataset.
    # Pour bonn/tum : focale fixe (Kinect), pas de flow loss (éval depth uniquement).
    # Pour les autres datasets : comportement original préservé.
    if args.eval_dataset in FIXED_FOCAL_DATASETS:
        shared_focal     = True   # Focale partagée et gelée → réduit la matrice hessienne
        flow_loss_weight = 0.0 if args.eval_dataset == 'bonn' else args.flow_loss_weight   # Désactivé : inutile pour l'éval depth, coûteux en VRAM
    else:
        # Comportement original du dépôt
        shared_focal     = args.shared_focal
        flow_loss_weight = args.flow_loss_weight

    for seq in tqdm(seq_list):
        try:
            dir_path = metadata['dir_path_func'](img_path, seq)

            # Handle skip_condition
            skip_condition = metadata.get('skip_condition', None)
            if skip_condition is not None and skip_condition(save_dir, seq):
                continue

            mask_path_seq_func = metadata.get('mask_path_seq_func', lambda mask_path, seq: None)
            mask_path_seq = mask_path_seq_func(mask_path, seq)

            filelist = [os.path.join(dir_path, name) for name in os.listdir(dir_path)]
            filelist.sort()
            filelist = filelist[::args.pose_eval_stride]
            max_winsize = max(1, math.ceil((len(filelist)-1)/2))

            # [MODIF] Réduction du rayon de la sliding window uniquement pour bonn/tum.
            # Réduit le nombre de paires (560 au lieu de 840) pour tenir dans 24 Go de VRAM.
            # Pour les autres datasets : pas de cap → comportement original.
            if args.eval_dataset in FIXED_FOCAL_DATASETS:
                max_winsize = min(max_winsize, 2)

            scene_graph_type = args.scene_graph_type
            if int(scene_graph_type.split('-')[1]) > max_winsize:
                scene_graph_type = f'{args.scene_graph_type.split("-")[0]}-{max_winsize}'
                if len(scene_graph_type.split("-")) > 2:
                    scene_graph_type += f'-{args.scene_graph_type.split("-")[2]}'

            # Test de debhug de leval dr_v2
            print(f'[DEBUG] {seq} | frames={len(filelist)} | max_winsize={max_winsize} | scene_graph={scene_graph_type}')

            imgs = load_images(
                filelist, size=load_img_size, verbose=False,
                dynamic_mask_root=mask_path_seq, crop=not args.no_crop
            )
            if args.eval_dataset == 'davis' and len(imgs) > 95:
                # use swinstride-4
                scene_graph_type = scene_graph_type.replace('5', '4')

            pairs = make_pairs(
                imgs, scene_graph=scene_graph_type, prefilter=None, symmetrize=True
            )

            # Test debhug de leval dr_v2
            print(f'[DEBUG] {seq} | nb_pairs={len(pairs)}')

            # [MODIF] Extraction des vrais timestamps Unix depuis les noms de fichiers (bonn/tum).
            # Les fichiers Bonn/TUM sont nommés avec le timestamp Unix (ex: 1548266531.566620.png).
            # Pour les autres datasets : timestamps=None → indices entiers dans get_tum_poses (comportement original).
            if args.eval_dataset in FIXED_FOCAL_DATASETS:
                timestamps = [float(os.path.splitext(os.path.basename(f))[0]) for f in filelist]
            else:
                timestamps = None  # Comportement original : indices entiers générés dans get_tum_poses

            # [MODIF] Encapsulation de l'inférence MonST3R sous torch.no_grad() pour bonn/tum.
            # Évite d'accumuler les gradients sur les 560 paires → libère ~7 GiB de VRAM.
            # Pour les autres datasets : comportement original (pas de no_grad explicite ici).
            if args.eval_dataset in FIXED_FOCAL_DATASETS:
                with torch.no_grad():
                    output = inference(pairs, model, device, batch_size=1, verbose=not silent)
                log_vram('after inference')

                # [MODIF] Purge agressive de la VRAM entre l'inférence et l'aligneur global.
                # Libère les tenseurs résiduels de MonST3R avant que RAFT/global_aligner démarre.
                torch.cuda.empty_cache()
                gc.collect()
                log_vram('after empty_cache (pre-aligner)')
            else:
                # Comportement original
                output = inference(pairs, model, device, batch_size=1, verbose=not silent)

            with torch.enable_grad():
                if len(imgs) > 2:
                    mode = GlobalAlignerMode.PointCloudOptimizer
                    scene = global_aligner(
                        output, device=device, mode=mode, verbose=not silent,
                        # [MODIF] shared_focal conditionnel : True pour bonn/tum, args.shared_focal sinon
                        shared_focal=shared_focal,
                        flow_loss_weight=flow_loss_weight,  # [MODIF] 0.0 pour bonn/tum, args.flow_loss_weight sinon
                        flow_loss_fn=args.flow_loss_fn,
                        depth_regularize_weight=args.depth_regularize_weight,
                        num_total_iter=args.n_iter,
                        temporal_smoothing_weight=args.temporal_smoothing_weight,
                        motion_mask_thre=args.motion_mask_thre,
                        flow_loss_start_epoch=args.flow_loss_start_epoch,
                        flow_loss_thre=args.flow_loss_thre,
                        translation_weight=args.translation_weight,
                        sintel_ckpt=args.eval_dataset == 'sintel',
                        use_self_mask=not args.use_gt_mask,
                        sam2_mask_refine=args.sam2_mask_refine,
                        # [MODIF] empty_cache=True pour bonn/tum : force PyTorch à vider les tenseurs résiduels
                        empty_cache=(args.eval_dataset in FIXED_FOCAL_DATASETS),
                        pxl_thre=args.pxl_thresh,
                    )

                    if args.eval_dataset in FIXED_FOCAL_DATASETS:
                        log_vram('after global_aligner init')

                        # [MODIF] Libération de output dès que global_aligner l'a consommé (bonn/tum).
                        # output contient les pointmaps bruts (~7 GiB) qui ne sont plus nécessaires.
                        del output
                        torch.cuda.empty_cache()
                        log_vram('after del output')

                        # [MODIF] Gel forcé des tenseurs focaux pour bonn/tum.
                        # shared_focal=True crée 1 seul paramètre, mais requires_grad_(True) est forcé
                        # à window_idx=0 dans optimizer.py → on le neutralise ici.
                        with torch.no_grad():
                            for param in scene.im_focals:
                                param.requires_grad_(False)

                        # [MODIF] Preset de la focale partagée avec requires_grad=False (bonn/tum).
                        focal_val = scene.get_focals().mean().item()
                        scene.preset_focal([focal_val], requires_grad=False)

                        # [MODIF] Sécurité supplémentaire : gel via attributs internes si disponibles (bonn/tum).
                        if not args.use_gt_focal:
                            for attr in ['opt_focal', 'optimize_focal']:
                                if hasattr(scene, attr):
                                    setattr(scene, attr, False)

                    if args.use_gt_focal:
                        focal_path = os.path.join(
                            img_path.replace('final', 'camdata_left'), seq, 'focal.txt'
                        )
                        focals = np.loadtxt(focal_path)
                        focals = focals[::args.pose_eval_stride]
                        original_img_size = cv2.imread(filelist[0]).shape[:2]
                        resized_img_size = tuple(imgs[0]['img'].shape[-2:])
                        focals = focals * max(
                            (resized_img_size[0] / original_img_size[0]),
                            (resized_img_size[1] / original_img_size[1])
                        )
                        scene.preset_focal(focals, requires_grad=False)

                    lr = 0.01
                    loss = scene.compute_global_alignment(
                        init='mst', niter=args.n_iter, schedule=args.pose_schedule, lr=lr,
                    )

                    if args.eval_dataset in FIXED_FOCAL_DATASETS:
                        log_vram('after compute_global_alignment')

                else:
                    mode = GlobalAlignerMode.PairViewer
                    scene = global_aligner(output, device=device, mode=mode, verbose=not silent)
                    # [MODIF] Libération de output pour le cas PairViewer sur bonn/tum
                    if args.eval_dataset in FIXED_FOCAL_DATASETS:
                        del output

            if args.save_pose_qualitative:
                outfile = get_3D_model_from_scene(
                    outdir=save_dir, silent=silent, scene=scene, min_conf_thr=2, as_pointcloud=True, mask_sky=False,
                    clean_depth=True, transparent_cams=False, cam_size=0.01, save_name=seq
                )
            else:
                outfile = None

            # [MODIF] get_tum_poses avec timestamps réels pour bonn/tum, indices entiers sinon (comportement original).
            pred_traj = scene.get_tum_poses(timestamps=timestamps)

            os.makedirs(f'{save_dir}/{seq}', exist_ok=True)
            scene.clean_pointcloud()

            # [MODIF] save_tum_poses avec timestamps réels pour bonn/tum, indices entiers sinon (comportement original).
            scene.save_tum_poses(f'{save_dir}/{seq}/pred_traj.txt', timestamps=timestamps)
            scene.save_focals(f'{save_dir}/{seq}/pred_focal.txt')
            scene.save_intrinsics(f'{save_dir}/{seq}/pred_intrinsics.txt')
            scene.save_depth_maps(f'{save_dir}/{seq}')
            scene.save_dynamic_masks(f'{save_dir}/{seq}')
            scene.save_conf_maps(f'{save_dir}/{seq}')
            scene.save_init_conf_maps(f'{save_dir}/{seq}')
            scene.save_rgb_imgs(f'{save_dir}/{seq}')
            enlarge_seg_masks(f'{save_dir}/{seq}', kernel_size=5 if args.use_gt_mask else 3)

            gt_traj_file = metadata['gt_traj_func'](img_path, anno_path, seq)
            traj_format = metadata.get('traj_format', None)

            if args.eval_dataset == 'sintel':
                gt_traj = load_traj(gt_traj_file=gt_traj_file, stride=args.pose_eval_stride)
            elif traj_format is not None:
                gt_traj = load_traj(gt_traj_file=gt_traj_file, traj_format=traj_format)
            else:
                gt_traj = None

            if gt_traj is not None:
                ate, rpe_trans, rpe_rot = eval_metrics(
                    pred_traj, gt_traj, seq=seq, filename=f'{save_dir}/{seq}_eval_metric.txt'
                )
                plot_trajectory(
                    pred_traj, gt_traj, title=seq, filename=f'{save_dir}/{seq}.png'
                )
            else:
                ate, rpe_trans, rpe_rot = 0, 0, 0
                outfile = None
                bug = True

            # [MODIF] Libération explicite de scene après tous les save (bonn/tum).
            # Évite l'accumulation de 21+ GiB entre séquences consécutives.
            # Pour les autres datasets : comportement original (pas de del explicite).
            if args.eval_dataset in FIXED_FOCAL_DATASETS:
                del scene
                torch.cuda.empty_cache()
                gc.collect()
                log_vram('after del scene (end of seq)')

            ate_list.append(ate)
            rpe_trans_list.append(rpe_trans)
            rpe_rot_list.append(rpe_rot)
            outfile_list.append(outfile)

            # Write to error log after each sequence
            with open(error_log_path, 'a') as f:
                f.write(f'{args.eval_dataset}-{seq: <16} | ATE: {ate:.5f}, RPE trans: {rpe_trans:.5f}, RPE rot: {rpe_rot:.5f}\n')
                f.write(f'{ate:.5f}\n')
                f.write(f'{rpe_trans:.5f}\n')
                f.write(f'{rpe_rot:.5f}\n')

        except Exception as e:
            if 'out of memory' in str(e):
                # Handle OOM
                torch.cuda.empty_cache()
                # [MODIF] Affichage du message complet pour faciliter le diagnostic OOM
                print(f'OOM error in sequence {seq}: {str(e)}')
                with open(error_log_path, 'a') as f:
                    f.write(f'OOM error in sequence {seq}, skipping this sequence.\n')
                print(f'OOM error in sequence {seq}, skipping...')
            elif 'Degenerate covariance rank' in str(e) or 'Eigenvalues did not converge' in str(e):
                # Handle Degenerate covariance rank exception and Eigenvalues did not converge exception
                with open(error_log_path, 'a') as f:
                    f.write(f'Exception in sequence {seq}: {str(e)}\n')
                print(f'Traj evaluation error in sequence {seq}, skipping.')
            else:
                raise e  # Rethrow if it's not an expected exception

    # Aggregate results across all processes
    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()

    bug_tensor = torch.tensor(int(bug), device=device)

    bug = bool(bug_tensor.item())

    # Handle outfile_list
    outfile_list_all = [None for _ in range(world_size)]

    outfile_list_combined = []
    for sublist in outfile_list_all:
        if sublist is not None:
            outfile_list_combined.extend(sublist)

    results = process_directory(save_dir)
    avg_ate, avg_rpe_trans, avg_rpe_rot = calculate_averages(results)

    # Write the averages to the error log (only on the main process)
    if rank == 0:
        with open(f'{save_dir}/_error_log.txt', 'a') as f:
            # Copy the error log from each process to the main error log
            for i in range(world_size):
                with open(f'{save_dir}/_error_log_{i}.txt', 'r') as f_sub:
                    f.write(f_sub.read())
            f.write(f'Average ATE: {avg_ate:.5f}, Average RPE trans: {avg_rpe_trans:.5f}, Average RPE rot: {avg_rpe_rot:.5f}\n')

    return avg_ate, avg_rpe_trans, avg_rpe_rot, outfile_list_combined, bug