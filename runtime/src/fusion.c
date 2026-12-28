// Use the same x-io Fusion release and settings as imufusion 1.2.11.
#include "FusionAhrs.h"
#include "FusionOffset.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    FusionAhrs ahrs;
    FusionOffset offset;
} Estimator;

Estimator *wr2_fusion_new(void) {
    Estimator *e = calloc(1, sizeof *e);
    if (e) {
        FusionAhrsInitialise(&e->ahrs);
        FusionAhrsSettings settings = {FusionConventionNwu, 0.5f, 2000, 10, 10, 1000};
        FusionAhrsSetSettings(&e->ahrs, &settings);
        FusionOffsetInitialise(&e->offset, 200);
    }
    return e;
}

void wr2_fusion_free(Estimator *e) { free(e); }

void wr2_offset(Estimator *e, float *gyro) {
    FusionVector g;
    memcpy(g.array, gyro, sizeof g.array);
    g = FusionOffsetUpdate(&e->offset, g);
    memcpy(gyro, g.array, sizeof g.array);
}

bool wr2_fusion_step(Estimator *e, const float *gyro, const float *accel,
                     float dt, bool gravity_valid, float *out) {
    if (FusionAhrsGetFlags(&e->ahrs).initialising && !gravity_valid) {
        FusionAhrsReset(&e->ahrs);
        return false;
    }
    FusionVector g, a;
    memcpy(g.array, gyro, sizeof g.array);
    memcpy(a.array, accel, sizeof a.array);
    FusionAhrsUpdateNoMagnetometer(&e->ahrs, g, a, dt);
    FusionAhrsFlags flags = FusionAhrsGetFlags(&e->ahrs);
    FusionQuaternion q = FusionAhrsGetQuaternion(&e->ahrs);
    memcpy(out, q.array, sizeof q.array);
    return !flags.initialising && !flags.angularRateRecovery;
}
