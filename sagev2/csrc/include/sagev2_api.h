#pragma once

#include "sagev2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

int sagev2_forward(const SageV2ForwardParams* params);
const char* sagev2_get_last_error(void);

#ifdef __cplusplus
}
#endif
