"""Runs Isaac Lab's convert_mjcf.py with one fix: explicitly enables the
isaacsim.asset.importer.mjcf extension before use. mjcf_converter.py never
calls enable_extension() for its own extension (unlike mesh_converter.py,
which does this for omni.kit.asset_converter) -- without it, Kit's command
registry never gets "MJCFCreateImportConfig" registered and conversion fails
with a confusing "wasn't registered or ambigious" error, not a missing-symbol
one. Confirmed by direct test: import isaacsim.asset.importer.mjcf fails
after AppLauncher starts, succeeds immediately after calling enable_extension
first. Patches the script's source in memory only -- the vendored file on
disk is untouched.
"""
import os
import sys

IL = os.path.expanduser(os.environ.get("ISAACLAB_DIR", "~/code/rl-sim/references/IsaacLab"))
CONVERT_PY = os.path.join(IL, "scripts/tools/convert_mjcf.py")

with open(CONVERT_PY) as f:
    src = f.read()

MARKER = "app_launcher = AppLauncher(args_cli)"
assert MARKER in src, f"expected line not found in {CONVERT_PY} -- script structure changed, update this wrapper"
INJECT = (
    MARKER + "\n"
    "from isaacsim.core.utils.extensions import enable_extension as _ee\n"
    "_ee('isaacsim.asset.importer.mjcf')\n"
)
src = src.replace(MARKER, INJECT, 1)

sys.argv[0] = CONVERT_PY
code = compile(src, CONVERT_PY, "exec")
exec(code, {"__name__": "__main__", "__file__": CONVERT_PY})
