import sys, os, time, json
opened = []
sys.addaudithook(lambda ev, a: opened.append(str(a[0])) if ev == "open" and a and isinstance(a[0], (str, bytes, os.PathLike)) else None)
sys.path.insert(0, os.getcwd())
t_all = time.perf_counter()
from utils.runinfo import load_config
import pilot.identity as I
import train as T
cfg = load_config("configs/default.yaml")
stage = int(sys.argv[1])
t = {}
t0 = time.perf_counter(); ds, cache, val = T.training_inputs(cfg, 200); t["dataset+cache check"] = time.perf_counter() - t0
t0 = time.perf_counter(); m = I.model_component(cfg, stage, True); t["model (arch,init,stats,VGG,AlexNet,LPIPS)"] = time.perf_counter() - t0
t0 = time.perf_counter(); d = I.data_component(cfg["paths"]["data_root"], ds.pairs, val, cache); t["data (400 train png,400 npy,200 val png,manifest)"] = time.perf_counter() - t0
t0 = time.perf_counter(); c = I.code_component(); t["code (11 files)"] = time.perf_counter() - t0
t0 = time.perf_counter(); full = I.build_identity(cfg, stage, "baseline" if stage == 1 else "dual", 2000 if stage == 1 else 4000, 200, ds.pairs, val, cache, with_validation=True); t["build_identity again, same process (VGG/AlexNet memoised, files in page cache)"] = time.perf_counter() - t0
size = lambda ps: sum(os.path.getsize(p) for p in ps)
b = {"train png": size([p for _, h, l in ds.pairs for p in (h, l)]), "npy cache": size([p for v in cache.values() for p in v]),
     "val png": size([p for _, h, l in val for p in (h, l)]),
     "weights+init+stats": size([cfg["generator"]["init_checkpoint"], cfg["spectral_map"]["stats_file"]])}
print(json.dumps({"stage": stage, "train_pairs": len(ds.pairs), "val_pairs": len(val), "names": [ds.pairs[0][0], ds.pairs[-1][0]],
                  "val_names": [val[0][0], val[-1][0]], "MB": {k: round(v / 1e6, 1) for k, v in b.items()},
                  "seconds": {k: round(v, 2) for k, v in t.items()}, "process_total_s": round(time.perf_counter() - t_all, 2),
                  "identity_json_bytes": len(json.dumps(full)), "files_opened": len(set(opened)),
                  "opened_under_data/benchmark_or_BSD/Urban": sorted({p for p in opened if "benchmark" in p or "BSD" in p or "rban100" in p})}, indent=1))
