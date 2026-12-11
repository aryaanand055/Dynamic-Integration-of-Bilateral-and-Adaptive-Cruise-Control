"""Run the repo DII suite (evaluation/driver_intuitiveness.py, HEAD code) for a given TD3 zip, numpy actor."""
import sys, os, json, io, contextlib
REPO, ZIP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, '/mnt/project-files/dii/literature_indices'); import np_td3
sys.path.insert(0, REPO); os.chdir(REPO)
import matplotlib; matplotlib.use('Agg')
import evaluation.driver_intuitiveness as di
class T:
    @staticmethod
    def load(p, *a, **k): return np_td3.NumpyTD3(p)
di.TD3 = T
di.resolve_model_path = lambda p: p
res = di.run_driver_intuitiveness_suite(model_path=ZIP, save_outputs=False)
json.dump(res, open(OUT, 'w'), default=float, indent=1)
