/* Smoke test for the installed gpridge C library. */
#include <gpr/capi/gpridge_c.h>
#include <stdio.h>

int main(void)
{
    const char* version;
    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    version = gpr_version();
    if (version == 0 || version[0] == '\0') {
        fprintf(stderr, "gpr_version() was empty\n");
        return 1;
    }
    printf("gpridge %s\n", version);
    return 0;
}
