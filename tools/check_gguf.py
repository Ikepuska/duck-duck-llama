#!/usr/bin/env python3
"""Read GGUF metadata with the selected engine before stopping a working model.

No tensor data is loaded. This checks presence, split numbering, truncation,
optional --ple single-tensor files (including a guard against MXFP8 type-43
collision with F8_E4M3 in upstream llama.cpp), not checksums, model quality,
available RAM, or the ability to start a server.
"""
import argparse
import ctypes as c
import os
from pathlib import Path
import re
import sys


class InitParams(c.Structure):
    _fields_ = [("no_alloc", c.c_bool), ("ctx", c.c_void_p)]


def reader(directory):
    server = directory / "llama-server"
    if not server.is_file() or not os.access(server, os.X_OK):
        raise OSError(f"Cannot execute {server}")
    lib = c.CDLL(str((directory / "libggml-base.so").resolve()))
    ptr, i64, size = c.c_void_p, c.c_int64, c.c_size_t
    for name, result, args in [
        ("gguf_init_from_file", ptr, [c.c_char_p, InitParams]),
        ("gguf_free", None, [ptr]),
        ("gguf_get_n_tensors", i64, [ptr]),
        ("gguf_get_tensor_name", c.c_char_p, [ptr, i64]),
        ("gguf_get_tensor_type", c.c_int, [ptr, i64]),
        ("gguf_get_data_offset", size, [ptr]),
        ("gguf_get_tensor_offset", size, [ptr, i64]),
        ("gguf_get_tensor_size", size, [ptr, i64]),
        ("gguf_find_key", i64, [ptr, c.c_char_p]),
        ("gguf_get_kv_type", c.c_int, [ptr, i64]),
        ("gguf_get_val_u16", c.c_uint16, [ptr, i64]),
    ]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


def check_ple(lib, path):
    if not path.is_file():
        raise ValueError(f"missing {path}")
    ctx = lib.gguf_init_from_file(os.fsencode(path), InitParams(True, None))
    if not ctx:
        raise ValueError(f"invalid GGUF metadata in {path}")
    try:
        n = lib.gguf_get_n_tensors(ctx)
        if n != 1 or lib.gguf_get_tensor_name(ctx, 0) != b"per_layer_token_embd.weight":
            raise ValueError(f"expected single per_layer_token_embd.weight tensor in --ple file {path}")
        ttype = lib.gguf_get_tensor_type(ctx, 0)
        if "mxfp8" in path.name.lower() and ttype == 43:
            raise ValueError(
                f"refusing MXFP8 --ple file {path} (ggml type 43 collides with F8_E4M3 in upstream llama.cpp; use Q5_K/Q6_K/IQ4_NL)"
            )
        end = lib.gguf_get_data_offset(ctx) + lib.gguf_get_tensor_offset(ctx, 0) + lib.gguf_get_tensor_size(ctx, 0)
        size = path.stat().st_size
        if size < end:
            raise ValueError(f"truncated {path}, {size} bytes, need at least {end}")
        return size
    finally:
        lib.gguf_free(ctx)


def shards(first):
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first.name)
    if not match:
        yield first, 0, 1
        return
    stem, number, count = match.groups()
    if int(number) != 1 or int(count) < 1:
        raise ValueError(f"Expected first GGUF shard, got {first}")
    for i in range(int(count)):
        yield first.with_name(f"{stem}-{i+1:05d}-of-{count}.gguf"), i, int(count)


def check(lib, path, index, count):
    if not path.is_file():
        raise ValueError(f"missing {path}")
    ctx = lib.gguf_init_from_file(os.fsencode(path), InitParams(True, None))
    if not ctx:
        raise ValueError(f"invalid GGUF metadata in {path}")
    try:
        if count > 1:
            for key, expected in [(b"split.no", index), (b"split.count", count)]:
                field = lib.gguf_find_key(ctx, key)
                # Only call the typed accessor on GGUF_TYPE_UINT16.
                if field < 0 or lib.gguf_get_kv_type(ctx, field) != 2 or lib.gguf_get_val_u16(ctx, field) != expected:
                    raise ValueError(f"unexpected {key.decode()} in {path}, expected {expected}")
        n = lib.gguf_get_n_tensors(ctx)
        if not n and (count == 1 or index != 0):
            raise ValueError(f"no tensors in {path}")
        end = lib.gguf_get_data_offset(ctx) + max(
            (lib.gguf_get_tensor_offset(ctx, i) + lib.gguf_get_tensor_size(ctx, i) for i in range(n)), default=0)
        size = path.stat().st_size
        if size < end:
            raise ValueError(f"truncated {path}, {size} bytes, need at least {end}")
        return size
    finally:
        lib.gguf_free(ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("--ple", type=Path, default=None, help="Optional per-layer embedding (--ple) GGUF file")
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    lib = reader(args.bin)
    failed = False
    ple_ok = False
    if args.ple is not None:
        try:
            ple_size = check_ple(lib, args.ple)
            ple_ok = True
            print(f"checked --ple {args.ple.name} ({ple_size/2**30:.2f} GiB)")
        except (ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            failed = True
    for first in args.models:
        size = 0
        complete = True
        skipped_ple_shards = 0
        for path, index, count in shards(first):
            if ple_ok and count > 1 and index > 0 and not path.is_file() and skipped_ple_shards == 0:
                skipped_ple_shards += 1
                print(f"skipped omitted PLE shard {path.name} (supplied by --ple {args.ple.name})")
                continue
            try:
                size += check(lib, path, index, count)
            except (ValueError, OSError) as exc:
                print(exc, file=sys.stderr)
                complete = False
                failed = True
        if complete:
            present = count - skipped_ple_shards
            print(f"checked {first.name} ({present}/{count} file(s), {size/2**30:.2f} GiB)")
    return int(failed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, AttributeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
