"""xD Nodes: loads every node file in this folder."""
import importlib
import pkgutil
import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for info in pkgutil.iter_modules(__path__):
    try:
        module = importlib.import_module(f".{info.name}", __name__)
    except Exception:
        print(f"[xD] failed to load {info.name}")
        traceback.print_exc()
        continue
    NODE_CLASS_MAPPINGS.update(getattr(module, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", {}))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
