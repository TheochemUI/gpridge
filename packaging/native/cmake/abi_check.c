#include <gpr/capi/gpr_optim_c.h>
#include <stdio.h>

int main(void)
{
    int major = 0;
    int minor = 0;
    int status = GPR_ABI_CHECK();
    if (status != GPR_SUCCESS) {
        fprintf(stderr, "%s: %s\n", gpr_status_name(status),
                gpr_last_error_message());
        return 1;
    }
    gpr_abi_version(&major, &minor);
    printf("gpr_optim %s, C ABI %d.%d\n", gpr_version(), major, minor);
    return 0;
}
