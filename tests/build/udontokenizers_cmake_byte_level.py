"""A CMake consumer embeds the LFM2 ByteLevel tokenizer as `lfm2_tokenizer`.

The consumer calls udontokenizers_add_huggingface_model on the pinned LFM2
tokenizer bundle (no tokenizer.model or special_tokens_map.json; the chat
template comes from chat_template.jinja) and links the generated host library
into a native executable, which encodes a chat prompt and must produce Hugging
Face's IDs. Only native C is built: UdonCLConfig requires its compiler tools
to exist, so the test points them at an existing file it never runs.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--cmake", required=True)
parser.add_argument("--generator", required=True)
parser.add_argument("--make-program", default="")
parser.add_argument("--c-compiler", required=True)
args = parser.parse_args()
root = args.root.resolve()
output = args.output.resolve()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def utf16_units(text: str) -> list[int]:
    encoded = text.encode("utf-16-le")
    return [
        int.from_bytes(encoded[index : index + 2], "little")
        for index in range(0, len(encoded), 2)
    ]


fetch = load("fetch_lfm2_tokenizer", root / "scripts/fetch_lfm2_tokenizer.py")
bundle = fetch.ensure(fetch.default_cache())
assert not (bundle / "tokenizer.model").exists()
assert not (bundle / "special_tokens_map.json").exists()
tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
    (bundle / "chat_template.jinja").read_text(encoding="utf-8")
)
content = "こんにちは！今日はいい天気ですね。"
rendered = template.render(
    messages=[{"role": "user", "content": content}],
    add_generation_prompt=True,
    bos_token="<|startoftext|>",
)
expected = tokenizer.encode(rendered, add_special_tokens=False).ids

if output.exists():
    shutil.rmtree(output)
source = output / "consumer"
build = output / "build"
source.mkdir(parents=True)
(source / "CMakeLists.txt").write_text(
    """cmake_minimum_required(VERSION 3.30)
project(lfm2_tokenizer_consumer C)
find_package(UdonTokenizers 0.1 REQUIRED CONFIG)
udontokenizers_add_huggingface_model(lfm2_tokenizer_model
  TOKENIZER_DIRECTORY "${LFM2_TOKENIZER_DIRECTORY}"
  SYMBOL lfm2_tokenizer)
add_executable(consumer main.c)
set_target_properties(consumer PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
target_link_libraries(consumer PRIVATE lfm2_tokenizer_model udontokenizers_host)
""",
    encoding="utf-8",
)
units = utf16_units(content)
(source / "main.c").write_text(
    f"""#include <stdio.h>
#include <udoncl/string.h>
#include "lfm2_tokenizer.h"

#if LFM2_TOKENIZER_VOCAB_COUNT != 64400 || LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS != 32767
#error unexpected LFM2 tokenizer limits
#endif

static int32_t workspace[LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS];

int main(void) {{
  static const uint16_t content_units[] = {{{", ".join(map(str, units))}}};
  static const int32_t expected[] = {{{", ".join(map(str, expected))}}};
  udon_string_native_t content = {{content_units, {len(units)}}};
  udontokenizers_model_t model;
  udontokenizers_chat_template_t chat;
  udontokenizers_encoder_t encoder;
  int32_t count = -1;
  int32_t index;
  udontokenizersStatus_t status;
  lfm2_tokenizerInitializeModel(&model);
  lfm2_tokenizerInitializeChatTemplate(&chat);
  status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace,
                                         LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS, 1);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderAppendChatMessageRaw(
        &model, &chat, &encoder, UDONTOKENIZERS_CHAT_ROLE_USER, &content,
        workspace);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderAppendChatGenerationPromptRaw(
        &model, &chat, &encoder, workspace);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS || count != {len(expected)}) {{
    fprintf(stderr, "status %d count %d\\n", (int)status, (int)count);
    return 1;
  }}
  for (index = 0; index < count; ++index)
    if (workspace[index] != expected[index]) {{
      fprintf(stderr, "token %d: %d != %d\\n", (int)index, (int)workspace[index],
              (int)expected[index]);
      return 1;
    }}
  printf("consumer=passed tokens=%d\\n", (int)count);
  return 0;
}}
""",
    encoding="utf-8",
)
configure = [
    args.cmake,
    "-S",
    str(source),
    "-B",
    str(build),
    "-G",
    args.generator,
    f"-DCMAKE_C_COMPILER={args.c_compiler}",
    "-DCMAKE_BUILD_TYPE=Release",
    f"-DUdonCL_DIR={root / 'cmake'}",
    f"-DUdonTokenizers_DIR={root / 'cmake'}",
    f"-DLFM2_TOKENIZER_DIRECTORY={bundle}",
    # Never run: this consumer builds only native C.
    f"-DUDONCLC_EXECUTABLE={sys.executable}",
    f"-DUDONCL_CLANG_EXECUTABLE={sys.executable}",
    f"-DUDONCL_LLVM_LINK_EXECUTABLE={sys.executable}",
    f"-DPython3_EXECUTABLE={sys.executable}",
]
if args.make_program:
    configure.append(f"-DCMAKE_MAKE_PROGRAM={args.make_program}")
subprocess.run(configure, check=True)
subprocess.run([args.cmake, "--build", str(build), "--target", "consumer"], check=True)
manifest = json.loads(
    (build / "udontokenizers/lfm2_tokenizer_model/manifest.json").read_text(
        encoding="utf-8"
    )
)
assert manifest["mode"] == "byte_level"
assert "chat_template.jinja" in manifest["assets"]
executables = [path for path in build.rglob("consumer*") if path.suffix in ("", ".exe") and path.is_file()]
assert executables, "consumer executable was not built"
result = subprocess.run([str(executables[0])], capture_output=True, text=True)
assert result.returncode == 0, result.stderr
print(f"udontokenizers_cmake_byte_level=passed {result.stdout.strip()}")
