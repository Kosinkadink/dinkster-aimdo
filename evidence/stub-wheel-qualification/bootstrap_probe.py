import logging, sys
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="LOG %(levelname)s %(name)s: %(message)s")
sys.path.insert(0, sys.argv[1])
from dinkster_workers_probe.aimdo_bootstrap import bootstrap_aimdo
print("torch imported:", "torch" in sys.modules)
print("bootstrap_aimdo(True) ->", bootstrap_aimdo(True))
print("bootstrap_aimdo(True, simple_vram_headroom=1<<30) ->", bootstrap_aimdo(True, simple_vram_headroom=1 << 30))
