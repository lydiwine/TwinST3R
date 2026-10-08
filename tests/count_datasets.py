# tests/count_dataset_sizes.py
"""
Taille réelle (nombre de paires) des 3 datasets stéréo, splits d'entraînement
réels (pas quick=True), pour déterminer des poids N @ Classe informés.

Pour TartanAir, on affiche aussi len(ds.sequences) en plus de len(ds),
car ce dataset peut exposer un attribut `sequences` (liste des séquences).

Les kwargs (hors split/quick) reprennent ceux de tes tests existants.
À adapter si le split train diffère (ex. DynamicReplica 'train' vs 'valid').
"""
from stereo import register
register()

from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R

CONFIGS = [
    ("DynamicReplica", StereoDynamicReplicaDUSt3R, dict(
        dataset_location='data/dr_v2', dset='valid', resolution=(512, 288))),
    ("TartanAir-Hard", StereoTartanAirDUSt3R, dict(
        dataset_location='data/TartanAir', dset='Hard', resolution=(512, 288))),
    ("Spring", StereoSpringDUSt3R, dict(
        dataset_location='data/spring', dset='', resolution=(512, 288))),
]

if __name__ == '__main__':
    sizes = {}       # nom -> nb de paires (len(ds)) ou None
    seqs  = {}       # nom -> nb de séquences (len(ds.sequences)) ou None

    for name, cls, kwargs in CONFIGS:
        try:
            ds = cls(**kwargs)
            sizes[name] = len(ds)

            # Comptage additionnel : sequences, si l'attribut existe
            if hasattr(ds, "sequences"):
                try:
                    seqs[name] = len(ds.sequences)
                except Exception as e:
                    seqs[name] = None
                    print(f"{name}: ATTENTION len(ds.sequences) a échoué "
                          f"({type(e).__name__}: {e})")
            else:
                seqs[name] = None

        except Exception as e:
            sizes[name] = None
            seqs[name] = None
            print(f"{name}: ERREUR {type(e).__name__}: {e}")

    total = sum(v for v in sizes.values() if v)

    print("\n" + "=" * 60)
    if total == 0:
        print("Aucun dataset chargé — voir les erreurs ci-dessus.")
    else:
        print(f"{'Dataset':16s} {'Paires':>10s} {'% total':>9s} {'Séquences':>11s}")
        print("-" * 60)
        for name, n in sizes.items():
            if n is None:
                print(f"{name:16s} {'---':>10s} {'---':>9s} "
                      f"{(seqs.get(name) if seqs.get(name) is not None else '---'):>11}")
                continue
            pct = 100 * n / total
            nseq = seqs.get(name)
            nseq_str = str(nseq) if nseq is not None else "n/a"
            print(f"{name:16s} {n:10d} {pct:8.1f}% {nseq_str:>11s}")
        print("-" * 60)
        print(f"{'TOTAL':16s} {total:10d} paires")