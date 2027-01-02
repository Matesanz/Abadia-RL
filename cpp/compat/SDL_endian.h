// The engine only uses SDL for this; this way it need not be installed.
#pragma once
#include <cstdint>
#include <cstring>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "only tested on little-endian machines"
#endif

#define SDL_SwapLE16(x) (x)
#define SDL_SwapLE32(x) (x)
