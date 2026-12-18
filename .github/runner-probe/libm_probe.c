/* per-function hash of the host libm's float results over a fixed input set (FNV-1a of the result bits) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint64_t h(uint64_t a, float v) { uint32_t b; memcpy(&b, &v, 4); for (int i = 0; i < 4; i++) { a ^= (b >> (8 * i)) & 0xff; a *= 1099511628211ull; } return a; }
int main(void) {
    uint64_t hs[7]; for (int k = 0; k < 7; k++) hs[k] = 1469598103934665603ull;
    uint32_t s = 0x2EAD5EE5u;
    for (int i = 0; i < 1000000; i++) {
        s = s * 1664525u + 1013904223u; float x = ((float)(s >> 8) / 16777216.0f - 0.5f) * 20.0f;
        s = s * 1664525u + 1013904223u; float y = ((float)(s >> 8) / 16777216.0f - 0.5f) * 20.0f;
        volatile float vx = x, vy = y;
        hs[0] = h(hs[0], sinf(vx)); hs[1] = h(hs[1], cosf(vx)); hs[2] = h(hs[2], expf(vx * 0.4f));
        hs[3] = h(hs[3], powf(fabsf(vx) + 0.01f, vy * 0.3f)); hs[4] = h(hs[4], atan2f(vy, vx));
        hs[5] = h(hs[5], asinf(vx / 10.0f)); hs[6] = h(hs[6], acosf(vy / 10.0f));
    }
    const char *n[7] = {"sinf", "cosf", "expf", "powf", "atan2f", "asinf", "acosf"};
    for (int k = 0; k < 7; k++) printf("LIBM %s %016llx\n", n[k], (unsigned long long)hs[k]);
    return 0;
}
