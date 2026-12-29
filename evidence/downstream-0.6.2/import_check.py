import glob, importlib.metadata as md, inspect, sys
import dinkster_inference.cli_args as c
c.args.cpu = True  # dinkster-inference CI's standalone import form
import dinkster_inference.sd, dinkster_inference.samplers, dinkster_inference.model_management as mm
import dinkster_inference, dinkster_aimdo.control as control, torch
print("nvidia nodes", len(glob.glob("/dev/nvidia*")), "| cuda available", torch.cuda.is_available(), "| python", sys.version.split()[0], "| torch", torch.__version__)
print("dinkster-inference", md.version("dinkster-inference"), "from", dinkster_inference.sd.__file__.split("/down/")[1])
print("requires", [r for r in md.requires("dinkster-inference") if "aimdo" in r or "kitchen" in r])
print("dinkster-aimdo", md.version("dinkster-aimdo"), "from", control.__file__.split("/down/")[1], "| comfy-kitchen", md.version("comfy-kitchen"))
print("device", mm.get_torch_device(), "| vram state", mm.vram_state)
print("control.trim_pool", inspect.signature(control.trim_pool), "| PoolTrim", hasattr(control, "PoolTrim"), "| trim_graph_pool", hasattr(control, "trim_graph_pool"))
allocator = mm.dinkster_inference.memory_management.dinkster_aimdo if hasattr(mm.dinkster_inference.memory_management, "dinkster_aimdo") else None
print("inference's lookup:", getattr(getattr(allocator, "control", None), "trim_pool", None) is control.trim_pool)
try:
    control.trim_pool(0, 1)
except RuntimeError as e:
    print("trim_pool before init raises RuntimeError:", e)
print("init ->", control.init("cuda"), "| init_devices ->", control.init_devices([0]))
