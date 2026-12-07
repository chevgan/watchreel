"""watchreel turns ONNX Runtime's telemetry off before the library is loaded."""

import os
import subprocess
import sys

# Loads watchreel and the modules that use ONNX Runtime, then asks for onnxruntime and
# records what ORT_DISABLE_TELEMETRY is at that moment. The library itself is never
# loaded: if the fix were gone, loading it would send telemetry from the test.
ASKS_FOR_ONNXRUNTIME = """
import importlib.abc, os, sys

class Spy(importlib.abc.MetaPathFinder):
    seen = None
    def find_spec(self, name, path, target=None):
        if name == "onnxruntime":
            if Spy.seen is None:
                Spy.seen = os.environ.get("ORT_DISABLE_TELEMETRY", "unset")
            raise ImportError("onnxruntime is not loaded in this test")
        return None

sys.meta_path.insert(0, Spy())
import watchreel.cli, watchreel.mcp_server
try:
    import onnxruntime
except ImportError:
    pass
print(Spy.seen, "onnxruntime" in sys.modules)
"""

# The same for a value the user set: "0" would turn telemetry on if the library loaded.
ONLY_WATCHREEL = """
import os, sys
import watchreel
print(os.environ.get("ORT_DISABLE_TELEMETRY"), "onnxruntime" in sys.modules)
"""


def run(code: str, **env: str) -> str:
    clean = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"} | env
    return subprocess.run([sys.executable, "-c", code], env=clean, capture_output=True, text=True, check=True).stdout.strip()


def test_telemetry_is_off_when_onnxruntime_loads():
    assert run(ASKS_FOR_ONNXRUNTIME) == "1 False"


def test_a_value_the_user_set_is_kept():
    assert run(ONLY_WATCHREEL, ORT_DISABLE_TELEMETRY="0") == "0 False"
