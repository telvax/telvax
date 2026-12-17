/* ort's prebuilt ONNX Runtime calls the C23 strtol family introduced in glibc 2.38.
 * Define them locally so the release binary still runs on glibc 2.35 (Ubuntu 22.04).
 * The semantics for these inputs are identical to the classic functions. */
#include <stdlib.h>

long __isoc23_strtol(const char *nptr, char **endptr, int base) {
    return strtol(nptr, endptr, base);
}
long long __isoc23_strtoll(const char *nptr, char **endptr, int base) {
    return strtoll(nptr, endptr, base);
}
unsigned long long __isoc23_strtoull(const char *nptr, char **endptr, int base) {
    return strtoull(nptr, endptr, base);
}
