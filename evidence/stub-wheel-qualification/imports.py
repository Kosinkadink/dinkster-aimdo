import glob, importlib, importlib.metadata as md, logging, os, sys
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="LOG %(levelname)s %(message)s")
logging.getLogger().addFilter(lambda r: "comfy_kitchen backend" not in r.getMessage())
import torch
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda available", torch.cuda.is_available(), "nvidia nodes", len(glob.glob("/dev/nvidia*")))
print("dinkster-aimdo", md.version("dinkster-aimdo"), "wheel tag", [l for l in md.distribution("dinkster-aimdo").read_text("WHEEL").splitlines() if l.startswith("Tag")])
natives = [p for base in sys.path if base for p in glob.glob(os.path.join(base, "dinkster_aimdo", "*.so")) + glob.glob(os.path.join(base, "dinkster_aimdo", "*.dll"))]
print("native libraries on sys.path:", [os.path.basename(p) for p in natives])
import dinkster_inference.cli_args as cli
cli.args.cpu = True  # the form dinkster-inference CI uses for its CPU import check
mods = ["memory_management", "model_management", "model_patcher", "model_prefetch", "ops", "pinned_memory", "storage", "utils", "sd", "samplers", "offloader_writeback", "memory_reservations"]
for name in mods:
    try:
        importlib.import_module("dinkster_inference." + name)
        print("import dinkster_inference." + name, "ok")
    except Exception as e:
        print("import dinkster_inference." + name, "FAILED", type(e).__name__, e)
import dinkster_aimdo.model_mmap
loaded = sorted(m for m in sys.modules if m.startswith("dinkster_aimdo"))
print("dinkster_aimdo modules loaded:", loaded)
import dinkster_aimdo.control as c
import dinkster_inference.memory_management as mm, dinkster_inference.model_management as mgmt
print("control.lib before init:", c.lib, "| aimdo_enabled:", mm.aimdo_enabled)
print("control.init() ->", c.init())
print("control.init('cuda') ->", c.init("cuda"), "| lib loaded:", c.lib is not None)
print("init_devices([0]) ->", c.init_devices([0]))
for call in ("c.get_total_vram_usage()", "c.trim_pool(0, 1)", "c.analyze()", "c.deinit()"):
    try:
        print(call, "->", eval(call))
    except Exception as e:
        print(call, "raises", type(e).__name__, e)
print("device", mgmt.get_torch_device(), "| vram state", mgmt.vram_state)
