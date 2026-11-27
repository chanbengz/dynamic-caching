# Include directory

- `Metal.hpp` and `LICENSE.txt` are the vendored Apple metal-cpp single header
  and its Apache 2.0 license, copied unchanged from AGXBleed.
- `common.hpp` enables the metal-cpp private implementation. It is included by
  exactly one translation unit, `src/metal_context.cpp`, in each executable.
- `metal_context.hpp` declares the small host-side Metal wrapper.
- `stats.hpp` provides summary statistics for raw cache-timing samples.

Do not define the `*_PRIVATE_IMPLEMENTATION` macros in additional translation
units; doing so creates duplicate Objective-C runtime definitions at link time.
