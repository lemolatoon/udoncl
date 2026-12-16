import os
import shlex
import subprocess
import sys

import lit.formats


config.name = "UdonCL"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
# Inputs directories hold modules that tests load, not tests.
config.excludes = ["Inputs"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.udoncl_obj_root, "tests", "lit")

config.substitutions.append(("%vrc-opt", config.vrc_opt))
config.substitutions.append(("%vrccl", shlex.quote(config.vrccl)))
config.substitutions.append(("%vrc-translate", config.vrc_translate))
config.substitutions.append(("%FileCheck", config.filecheck))
config.substitutions.append(("%clang", config.clang))
config.substitutions.append(("%mlir-opt", config.mlir_opt))
config.substitutions.append(("%mlir-translate", config.mlir_translate))
config.substitutions.append(("%python", shlex.quote(sys.executable)))

help_text = subprocess.check_output([config.vrc_opt, "--help"], text=True)
if "--vrc-lower-triton-to-gather" in help_text:
    config.available_features.add("triton")
