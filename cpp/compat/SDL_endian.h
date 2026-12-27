// El motor solo usa SDL para esto; así no hace falta instalarlo.
#pragma once
#include <cstdint>
#include <cstring>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "solo se ha probado en máquinas little-endian"
#endif

#define SDL_SwapLE16(x) (x)
#define SDL_SwapLE32(x) (x)
