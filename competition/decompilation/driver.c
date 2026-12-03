#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The grader inserts the prototype and one call for the item's ABI. */
PILOT_PROTOTYPE;

int main(void) {
    uint32_t x, y, n;
    uint8_t storage[80];
    while (fread(&x, sizeof(x), 1, stdin) == 1) {
        if (fread(&y, sizeof(y), 1, stdin) != 1 ||
            fread(&n, sizeof(n), 1, stdin) != 1 || n > 64)
            return 2;
        memset(storage, 0xa5, sizeof(storage));
        uint8_t *p = storage + 8;
        if (fread(p, 1, n, stdin) != n)
            return 2;
        int32_t result = PILOT_CALL;
        if (fwrite(&result, sizeof(result), 1, stdout) != 1 ||
            fwrite(storage, 1, sizeof(storage), stdout) != sizeof(storage))
            return 3;
    }
    return ferror(stdin) || fflush(stdout) == EOF;
}
