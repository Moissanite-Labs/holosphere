// cdqi_v4_ane_runner.mm - Standalone CoreML / 16-core ANE harness for CDQI v4 study.
//
// Features:
//   - MLComputePlan exact per-op ANE / GPU / CPU preferred-device verification
//   - Contiguous MLMultiArray input/output backings (zero V023 64 B IOSurface stride shift)
//   - Fail-closed CLI & I/O validation (unknown flags, bad --units even with --selftest,
//     bad integer args, duplicate/extra/missing/short/oversized --input-bin, bad --dump-name,
//     --dump-name without --dump-output, failed dump write)
//   - Portable optional m1max_sense_helper telemetry (-DHAVE_M1MAX_SENSE=0/1):
//       * 120 Hz IOReport AMC Stats (ANE0/CPU/GFX DCS & fabric bytes in KiB & MiB, GPU Energy)
//       * Strict Tick-2+ AppleSMC sampler requiring >=2 complete valid non-zero post-tick-2
//         frames across PHPC, PMVR, PSVR, and PSTR (no zero-fill or denominator dilution)
//   - Built-in --selftest verifying binary16 CBNorm64 silent-zero overflow vs separate-prescale
//     fix, Q15.16 RNA drift identities (K=64 -> 1/2048, K=128 -> 1/1024), and Mach timebase.

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <Accelerate/Accelerate.h>
#include <mach/mach_time.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "sense_compat.h"

static double g_ticks_to_us = 1.0 / 24.0;

static void init_timebase(void) {
    mach_timebase_info_data_t tb = {0, 0};
    mach_timebase_info(&tb);
    if (tb.denom > 0) {
        g_ticks_to_us = ((double)tb.numer / (double)tb.denom) / 1000.0;
    }
}

static inline uint64_t now_ticks(void) {
    return mach_continuous_time();
}

static double safe_json_num(double v) {
    return std::isfinite(v) ? v : -1.0;
}

static bool parse_strict_int(const char *s, int min_v, int max_v, int *out) {
    if (!s || s[0] == '\0') return false;
    errno = 0;
    char *end = nullptr;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    if (v < (long)min_v || v > (long)max_v) return false;
    *out = (int)v;
    return true;
}

static NSDictionary *latency_stats(std::vector<double> v) {
    if (v.empty()) return @{};
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    size_t n = v.size();
    auto pct = [&](double p) -> double {
        double idx = p * (double)(n - 1);
        size_t lo = (size_t)floor(idx);
        size_t hi = std::min(lo + 1, n - 1);
        double frac = idx - (double)lo;
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };
    return @{
        @"count": @(n),
        @"min_us": @(v.front()),
        @"p50_us": @(pct(0.50)),
        @"p95_us": @(pct(0.95)),
        @"max_us": @(v.back()),
        @"mean_us": @(sum / (double)n),
    };
}

// ============================================================================
// Strict Tick-2+ Synchronized AppleSMC Power Sampler (PHPC, PMVR, PSVR, PSTR)
// ============================================================================
struct SmcTick2Reading {
    double phpc_w = NAN;
    double pmvr_w = NAN;
    double soc_phpc_pmvr_w = NAN;
    double psvr_w = NAN;
    double pstr_w = NAN;
    double tdie0_c = NAN;
    int ticks_seen = 0;
    int valid_samples = 0;
    int rejected_reads = 0;
    int valid = 0;
};

struct SmcTick2Tracker {
    uint32_t last_phpc_raw = 0u;
    int ticks_seen = 0;
    int valid_samples = 0;
    int rejected_reads = 0;
    double sum_phpc = 0.0;
    double sum_pmvr = 0.0;
    double sum_psvr = 0.0;
    double sum_pstr = 0.0;
    double last_tdie0 = NAN;
    SmcTick2Reading latest;
};

static SmcTick2Tracker smc_tick2_start(m1max_sense_ctx_t *sense) {
    SmcTick2Tracker tr;
#if HAVE_M1MAX_SENSE
    float v = 0.0f;
    (void)m1max_smc_read_f32(sense, "PHPC", &v, &tr.last_phpc_raw);
#else
    (void)sense;
#endif
    return tr;
}

static bool smc_tick2_poll(m1max_sense_ctx_t *sense, SmcTick2Tracker &tr, int min_valid_samples) {
#if HAVE_M1MAX_SENSE
    float phpc = 0.0f;
    uint32_t raw = 0u;
    if (m1max_smc_read_f32(sense, "PHPC", &phpc, &raw) != 0 || !std::isfinite(phpc) || phpc <= 0.0f) {
        tr.rejected_reads++;
        return false;
    }
    if (raw != tr.last_phpc_raw) {
        tr.last_phpc_raw = raw;
        tr.ticks_seen++;
        if (tr.ticks_seen >= 2) {
            float pmvr = 0.0f, psvr = 0.0f, pstr = 0.0f;
            const bool pmvr_ok = (m1max_smc_read_f32(sense, "PMVR", &pmvr, nullptr) == 0 && std::isfinite(pmvr) && pmvr > 0.0f);
            const bool psvr_ok = (m1max_smc_read_f32(sense, "PSVR", &psvr, nullptr) == 0 && std::isfinite(psvr) && psvr > 0.0f);
            const bool pstr_ok = (m1max_smc_read_f32(sense, "PSTR", &pstr, nullptr) == 0 && std::isfinite(pstr) && pstr > 0.0f);
            if (!pmvr_ok || !psvr_ok || !pstr_ok) {
                tr.rejected_reads++;
                return false;
            }
            m1max_hid_sample_t hid = {};
            if (m1max_hid_read_tdie0(sense, &hid) == 0 && hid.ok && std::isfinite(hid.decoded_val)) {
                tr.last_tdie0 = hid.decoded_val;
            }
            tr.sum_phpc += (double)phpc;
            tr.sum_pmvr += (double)pmvr;
            tr.sum_psvr += (double)psvr;
            tr.sum_pstr += (double)pstr;
            tr.valid_samples++;

            const double n = (double)tr.valid_samples;
            tr.latest.phpc_w = tr.sum_phpc / n;
            tr.latest.pmvr_w = tr.sum_pmvr / n;
            tr.latest.soc_phpc_pmvr_w = tr.latest.phpc_w + tr.latest.pmvr_w;
            tr.latest.psvr_w = tr.sum_psvr / n;
            tr.latest.pstr_w = tr.sum_pstr / n;
            tr.latest.tdie0_c = tr.last_tdie0;
            tr.latest.ticks_seen = tr.ticks_seen;
            tr.latest.valid_samples = tr.valid_samples;
            tr.latest.rejected_reads = tr.rejected_reads;
            tr.latest.valid = (tr.valid_samples >= min_valid_samples) ? 1 : 0;
            return (tr.latest.valid == 1);
        }
    }
    return (tr.latest.valid == 1);
#else
    (void)sense;
    (void)tr;
    (void)min_valid_samples;
    return true;
#endif
}

// ============================================================================
// MLComputePlan inspection helper
// ============================================================================
static NSString *device_name(id<MLComputeDeviceProtocol> dev) {
    if (!dev) return @"none";
    if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) return @"ANE";
    if ([dev isKindOfClass:[MLGPUComputeDevice class]]) return @"GPU";
    if ([dev isKindOfClass:[MLCPUComputeDevice class]]) return @"CPU";
    return NSStringFromClass([dev class]);
}

static NSDictionary *inspect_compute_plan(NSURL *compiledURL, MLModelConfiguration *cfg) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block MLComputePlan *plan = nil;
    __block NSError *planErr = nil;

    [MLComputePlan loadContentsOfURL:compiledURL
                       configuration:cfg
                   completionHandler:^(MLComputePlan * _Nullable cp, NSError * _Nullable err) {
        plan = cp;
        planErr = err;
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    if (!plan) {
        return @{@"error": planErr ? [planErr localizedDescription] : @"unknown"};
    }

    NSMutableDictionary *res = [NSMutableDictionary dictionary];
    NSMutableArray *opsList = [NSMutableArray array];
    int n_ane = 0, n_gpu = 0, n_cpu = 0, n_other = 0;
    NSInteger ane_cores = -1;

    MLModelStructure *st = plan.modelStructure;
    if (st.program) {
        res[@"type"] = @"MLProgram";
        NSDictionary<NSString *, MLModelStructureProgramFunction *> *funcs = st.program.functions;
        for (NSString *fname in funcs) {
            MLModelStructureProgramFunction *fn = funcs[fname];
            for (MLModelStructureProgramOperation *op in fn.block.operations) {
                if ([op.operatorName isEqualToString:@"const"]) continue;
                MLComputePlanDeviceUsage *du = [plan computeDeviceUsageForMLProgramOperation:op];
                NSString *pref = du ? device_name(du.preferredComputeDevice) : @"none";
                if (du) {
                    for (id<MLComputeDeviceProtocol> d in du.supportedComputeDevices) {
                        if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                            ane_cores = ((MLNeuralEngineComputeDevice *)d).totalCoreCount;
                        }
                    }
                    if ([du.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                        ane_cores = ((MLNeuralEngineComputeDevice *)du.preferredComputeDevice).totalCoreCount;
                    }
                }
                if ([pref isEqualToString:@"ANE"]) n_ane++;
                else if ([pref isEqualToString:@"GPU"]) n_gpu++;
                else if ([pref isEqualToString:@"CPU"]) n_cpu++;
                else n_other++;
                if (opsList.count < 256) {
                    [opsList addObject:@{@"op": op.operatorName, @"preferred": pref}];
                }
            }
        }
    } else {
        res[@"type"] = @"other";
    }

    res[@"ane_total_cores"] = @(ane_cores);
    res[@"counts"] = @{@"ANE": @(n_ane), @"GPU": @(n_gpu), @"CPU": @(n_cpu), @"other": @(n_other)};
    res[@"ops"] = opsList;
    return res;
}

// ============================================================================
// Offline Self-Test: CDQI v4 Binary16 CBNorm64 & Q15.16 Identities
// ============================================================================
static int run_selftest(void) {
    const double rna_k64 = 64.0 / 131072.0;    // exact 1/2048 = 0.00048828125
    const double rna_k128 = 128.0 / 131072.0;  // exact 1/1024 = 0.0009765625
    const double eps0_sq = 0.125 * 0.125;      // exact 1/64 = 0.015625

    // Witness 1: Naive binary16 CBNorm64 silent-zero overflow on g=380, u=360 (product=136800 > 65504 -> +inf!)
    // and on g=200, u=150 (product=30000 finite, product^2 = 9e8 -> +inf -> rsqrt(+inf) = 0 -> silent zero!)
    volatile __fp16 g_mid = (__fp16)200.0f;
    volatile __fp16 u_mid = (__fp16)150.0f;
    __fp16 prod_mid = (__fp16)((float)g_mid * (float)u_mid);
    __fp16 sq_mid = (__fp16)((float)prod_mid * (float)prod_mid);
    const bool naive_sq_inf = std::isinf((float)sq_mid) && ((float)sq_mid > 0.0f);
    const float rsqrt_inf = 1.0f / std::sqrt((float)sq_mid);
    const float naive_y_silent_zero = (float)prod_mid * rsqrt_inf;
    const bool silent_zero_witness = naive_sq_inf && (naive_y_silent_zero == 0.0f);

    // Witness 2: Separate gate & up prescaling on g=380, u=360 (raw product=136,800 > 65,504!):
    // m_g=380, m_u=360 -> gs=1.0, us=1.0, xs=1.0, inv_m = (1/380)*(1/360) = 7.31e-6 -> finite accurate norm!
    const __fp16 g_hi = (__fp16)380.0f;
    const __fp16 u_hi = (__fp16)360.0f;
    const __fp16 raw_prod_hi = (__fp16)((float)g_hi * (float)u_hi);
    const bool product_prescale_fails = std::isinf((float)raw_prod_hi);
    const __fp16 mg = g_hi;
    const __fp16 mu = u_hi;
    const __fp16 gs = (__fp16)((float)g_hi / (float)mg);
    const __fp16 us = (__fp16)((float)u_hi / (float)mu);
    const __fp16 xs = (__fp16)((float)gs * (float)us);
    const __fp16 inv_mg = (__fp16)(1.0f / (float)mg);
    const __fp16 inv_mu = (__fp16)(1.0f / (float)mu);
    const __fp16 inv_m = (__fp16)((float)inv_mg * (float)inv_mu);
    const __fp16 mean_sq_s = (__fp16)(((float)xs * (float)xs) / 64.0f);
    const __fp16 denom_s = (__fp16)((float)inv_m * (float)inv_m + (float)mean_sq_s);
    const float y_sep = (float)xs / std::sqrt((float)denom_s);
    const double y_ref64 = 136800.0 / std::sqrt(1.0 + (136800.0 * 136800.0) / 64.0); // ~8.0
    const bool sep_prescale_ok = std::isfinite(y_sep) && (std::fabs((double)y_sep - y_ref64) < 1e-2);

    const bool ok = (sizeof(__fp16) == 2u) &&
                    (std::fabs(rna_k64 - 0.00048828125) < 1e-15) &&
                    (std::fabs(rna_k128 - 0.0009765625) < 1e-15) &&
                    (std::fabs(eps0_sq - 0.015625) < 1e-15) &&
                    silent_zero_witness && product_prescale_fails && sep_prescale_ok;

    m1max_sense_ctx_t *ctx = m1max_sense_create();
    uint64_t frq = m1max_read_cntfrq();
    m1max_sense_destroy(ctx);

    NSDictionary *out = @{
        @"selftest_ok": @(ok && frq > 0),
        @"have_m1max_sense": @(HAVE_M1MAX_SENSE),
        @"cntfrq_hz": @(frq),
        @"sizeof_fp16": @(sizeof(__fp16)),
        @"rna_drift_k64": @(rna_k64),
        @"rna_drift_k128": @(rna_k128),
        @"silent_zero_witness_ok": @(silent_zero_witness),
        @"product_overflow_witness_ok": @(product_prescale_fails),
        @"separate_prescale_witness_ok": @(sep_prescale_ok),
        @"separate_prescale_y": @(y_sep),
        @"separate_prescale_ref64": @(y_ref64),
    };
    NSError *err = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:out options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
    if (json) {
        fwrite(json.bytes, 1, json.length, stdout);
        printf("\n");
    }
    return (ok && frq > 0) ? 0 : 1;
}

static int run_idle_smc(int ms) {
    m1max_sense_ctx_t *sense = m1max_sense_create();
    SmcTick2Tracker tr = smc_tick2_start(sense);
    uint64_t t0 = now_ticks();
    while (true) {
        usleep(40000);
        (void)smc_tick2_poll(sense, tr, 2);
        double el_ms = (double)(now_ticks() - t0) * g_ticks_to_us / 1000.0;
        if (el_ms >= (double)ms && tr.latest.valid) break;
        if (el_ms >= 6500.0) break;
    }
    SmcTick2Reading r = tr.latest;
    r.rejected_reads = tr.rejected_reads;
    r.ticks_seen = tr.ticks_seen;
    m1max_sense_destroy(sense);
    NSDictionary *out = @{
        @"have_m1max_sense": @(HAVE_M1MAX_SENSE),
        @"smc_valid": @(r.valid),
        @"smc_ticks_seen": @(r.ticks_seen),
        @"smc_valid_samples": @(r.valid_samples),
        @"smc_rejected_reads": @(r.rejected_reads),
        @"smc_phpc_w": @(safe_json_num(r.phpc_w)),
        @"smc_pmvr_w": @(safe_json_num(r.pmvr_w)),
        @"smc_soc_phpc_pmvr_w": @(safe_json_num(r.soc_phpc_pmvr_w)),
        @"smc_psvr_w": @(safe_json_num(r.psvr_w)),
        @"smc_pstr_w": @(safe_json_num(r.pstr_w)),
        @"hid_tdie0_c": @(safe_json_num(r.tdie0_c)),
    };
    NSError *err = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:out options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
    if (json) {
        fwrite(json.bytes, 1, json.length, stdout);
        printf("\n");
    }
    return (HAVE_M1MAX_SENSE == 0 || r.valid == 1) ? 0 : 1;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        init_timebase();

        NSString *modelPath = nil;
        NSString *unitsStr = @"cpuAndNE";
        NSString *dumpOutputPath = nil;
        NSString *dumpOutputName = nil;
        NSMutableDictionary<NSString *, NSString *> *inputBins = [NSMutableDictionary dictionary];
        int warmup = 2;
        int iters = 6;
        int minBurstMs = 0;
        bool tick2Smc = false;
        bool doSelftest = false;
        int idleSmcMs = 0;

        for (int i = 1; i < argc; i++) {
            const char *a = argv[i];
            if (strcmp(a, "--selftest") == 0) {
                doSelftest = true;
            } else if (strcmp(a, "--idle-smc-ms") == 0) {
                if (i + 1 >= argc || !parse_strict_int(argv[++i], 1, 60000, &idleSmcMs)) {
                    fprintf(stderr, "Invalid --idle-smc-ms integer argument\n");
                    return 1;
                }
            } else if (strcmp(a, "--model") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for --model\n"); return 1; }
                modelPath = [NSString stringWithUTF8String:argv[++i]];
            } else if (strcmp(a, "--units") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for --units\n"); return 1; }
                unitsStr = [NSString stringWithUTF8String:argv[++i]];
            } else if (strcmp(a, "--dump-output") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for --dump-output\n"); return 1; }
                dumpOutputPath = [NSString stringWithUTF8String:argv[++i]];
            } else if (strcmp(a, "--dump-name") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for --dump-name\n"); return 1; }
                dumpOutputName = [NSString stringWithUTF8String:argv[++i]];
            } else if (strcmp(a, "--input-bin") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for --input-bin\n"); return 1; }
                NSString *spec = [NSString stringWithUTF8String:argv[++i]];
                NSRange eq = [spec rangeOfString:@"="];
                if (eq.location == NSNotFound || eq.location == 0 || eq.location + 1 >= spec.length) {
                    fprintf(stderr, "Malformed --input-bin (expected name=path): %s\n", [spec UTF8String]);
                    return 1;
                }
                NSString *inKey = [spec substringToIndex:eq.location];
                if (inputBins[inKey]) {
                    fprintf(stderr, "Duplicate --input-bin key: %s\n", [inKey UTF8String]);
                    return 1;
                }
                inputBins[inKey] = [spec substringFromIndex:eq.location + 1];
            } else if (strcmp(a, "--warmup") == 0) {
                if (i + 1 >= argc || !parse_strict_int(argv[++i], 0, 10000, &warmup)) {
                    fprintf(stderr, "Invalid --warmup integer argument\n");
                    return 1;
                }
            } else if (strcmp(a, "--iters") == 0) {
                if (i + 1 >= argc || !parse_strict_int(argv[++i], 1, 1000000, &iters)) {
                    fprintf(stderr, "Invalid --iters integer argument\n");
                    return 1;
                }
            } else if (strcmp(a, "--min-burst-ms") == 0) {
                if (i + 1 >= argc || !parse_strict_int(argv[++i], 0, 60000, &minBurstMs)) {
                    fprintf(stderr, "Invalid --min-burst-ms integer argument\n");
                    return 1;
                }
            } else if (strcmp(a, "--tick2-smc") == 0) {
                tick2Smc = true;
            } else {
                fprintf(stderr, "Unknown CLI argument: %s\n", a);
                return 1;
            }
        }

        if (dumpOutputName && !dumpOutputPath) {
            fprintf(stderr, "--dump-name requires --dump-output\n");
            return 1;
        }
        MLComputeUnits parsedUnits = MLComputeUnitsCPUAndNeuralEngine;
        if ([unitsStr isEqualToString:@"cpuOnly"]) parsedUnits = MLComputeUnitsCPUOnly;
        else if ([unitsStr isEqualToString:@"cpuAndGPU"]) parsedUnits = MLComputeUnitsCPUAndGPU;
        else if ([unitsStr isEqualToString:@"all"]) parsedUnits = MLComputeUnitsAll;
        else if ([unitsStr isEqualToString:@"cpuAndNE"]) parsedUnits = MLComputeUnitsCPUAndNeuralEngine;
        else {
            fprintf(stderr, "Invalid --units value '%s' (expected cpuAndNE|cpuAndGPU|cpuOnly|all)\n", [unitsStr UTF8String]);
            return 1;
        }

        if (doSelftest) return run_selftest();
        if (idleSmcMs > 0) return run_idle_smc(idleSmcMs);
        if (!modelPath) {
            fprintf(stderr, "Usage: cdqi_v4_ane_runner --selftest | --idle-smc-ms M | --model <path.mlmodelc> [options]\n");
            return 1;
        }

        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = parsedUnits;

        NSURL *modelURL = [NSURL fileURLWithPath:modelPath];
        NSDictionary *planDict = inspect_compute_plan(modelURL, cfg);

        NSError *err = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&err];
        if (!model) {
            fprintf(stderr, "Model load failed: %s\n", [[err description] UTF8String]);
            return 1;
        }

        NSMutableDictionary<NSString *, MLFeatureValue *> *inDict = [NSMutableDictionary dictionary];
        NSDictionary<NSString *, MLFeatureDescription *> *inDescs = model.modelDescription.inputDescriptionsByName;
        for (NSString *providedName in inputBins) {
            if (!inDescs[providedName]) {
                fprintf(stderr, "Unexpected --input-bin name '%s' not in model inputs\n", [providedName UTF8String]);
                return 1;
            }
        }
        for (NSString *name in inDescs) {
            MLFeatureDescription *fd = inDescs[name];
            if (fd.type != MLFeatureTypeMultiArray) continue;
            MLMultiArrayConstraint *c = fd.multiArrayConstraint;
            MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
            if (!arr) {
                fprintf(stderr, "Input alloc failed: %s\n", [[err description] UTF8String]);
                return 1;
            }
            NSString *binPath = inputBins[name];
            if (!binPath) {
                fprintf(stderr, "Missing required --input-bin for tensor '%s'\n", [name UTF8String]);
                return 1;
            }
            NSData *data = [NSData dataWithContentsOfFile:binPath];
            if (!data) {
                fprintf(stderr, "Unable to read input bin: %s\n", [binPath UTF8String]);
                return 1;
            }
            size_t elemSz = (c.dataType == MLMultiArrayDataTypeFloat16) ? 2u : 4u;
            size_t expectedBytes = (size_t)arr.count * elemSz;
            if ((size_t)data.length != expectedBytes) {
                fprintf(stderr, "Input bin size mismatch for '%s': got %zu bytes, expected exactly %zu\n",
                        [name UTF8String], (size_t)data.length, expectedBytes);
                return 1;
            }
            __block bool copyOk = false;
            [arr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
                (void)strides;
                if (mutableBytes && (size_t)size >= expectedBytes) {
                    memcpy(mutableBytes, data.bytes, expectedBytes);
                    copyOk = true;
                }
            }];
            if (!copyOk) {
                fprintf(stderr, "Input buffer size mismatch for '%s'\n", [name UTF8String]);
                return 1;
            }
            inDict[name] = [MLFeatureValue featureValueWithMultiArray:arr];
        }
        MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&err];
        if (!provider) {
            fprintf(stderr, "Provider failed: %s\n", [[err description] UTF8String]);
            return 1;
        }

        MLPredictionOptions *predOpts = [[MLPredictionOptions alloc] init];
        NSMutableDictionary<NSString *, id> *outBackings = [NSMutableDictionary dictionary];
        for (NSString *name in model.modelDescription.outputDescriptionsByName) {
            MLFeatureDescription *fd = model.modelDescription.outputDescriptionsByName[name];
            if (fd.type == MLFeatureTypeMultiArray) {
                MLMultiArrayConstraint *c = fd.multiArrayConstraint;
                MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
                if (arr) outBackings[name] = arr;
            }
        }
        if (outBackings.count > 0) predOpts.outputBackings = outBackings;

        id<MLFeatureProvider> lastOut = nil;
        for (int w = 0; w < warmup; w++) {
            lastOut = [model predictionFromFeatures:provider options:predOpts error:&err];
            if (!lastOut) {
                fprintf(stderr, "Warmup prediction failed: %s\n", [[err description] UTF8String]);
                return 1;
            }
        }

        m1max_sense_ctx_t *sense = m1max_sense_create();
        SmcTick2Tracker smcTr = smc_tick2_start(sense);
        m1max_ior_snapshot_t ior0 = {}, ior1 = {};
        (void)m1max_ior_snapshot(sense, &ior0);

        uint64_t t_burst0 = now_ticks();
        std::vector<double> lats;
        lats.reserve((size_t)std::max(iters, 64));
        int completed = 0;

        while (true) {
            uint64_t t0 = now_ticks();
            lastOut = [model predictionFromFeatures:provider options:predOpts error:&err];
            uint64_t t1 = now_ticks();
            if (!lastOut) {
                fprintf(stderr, "Prediction failed: %s\n", [[err description] UTF8String]);
                m1max_sense_destroy(sense);
                return 1;
            }
            lats.push_back((double)(t1 - t0) * g_ticks_to_us);
            completed++;

            if (tick2Smc && (completed % 16 == 0)) {
                (void)smc_tick2_poll(sense, smcTr, 2);
            }
            double el_ms = (double)(now_ticks() - t_burst0) * g_ticks_to_us / 1000.0;
            bool smc_done = (!tick2Smc) || (smcTr.latest.valid == 1);
            if (completed >= iters && el_ms >= (double)minBurstMs && smc_done) break;
            if (el_ms >= 6500.0) break;
        }

        uint64_t t_burst1 = now_ticks();
        (void)m1max_ior_snapshot(sense, &ior1);
        double burst_s = ((double)(t_burst1 - t_burst0) * g_ticks_to_us) / 1e6;

        m1max_ior_delta_t delta = {};
        (void)m1max_ior_compute_delta(&ior0, &ior1, (int64_t)completed, &delta);
        SmcTick2Reading smcR = smcTr.latest;
        smcR.rejected_reads = smcTr.rejected_reads;
        smcR.ticks_seen = smcTr.ticks_seen;
        m1max_sense_destroy(sense);

        // Inspect all MultiArray outputs after the timed loop to verify 100% finite outputs
        int64_t outTotalElems = 0;
        int64_t outNonfinite = 0;
        double outMaxAbs = 0.0;
        if (lastOut) {
            for (NSString *fn in lastOut.featureNames) {
                MLFeatureValue *fv = [lastOut featureValueForName:fn];
                if (fv.type != MLFeatureTypeMultiArray || !fv.multiArrayValue) continue;
                MLMultiArray *ma = fv.multiArrayValue;
                const size_t n = (size_t)ma.count;
                const MLMultiArrayDataType dt = ma.dataType;
                __block int64_t localNonfin = 0;
                __block double localMax = 0.0;
                [ma getBytesWithHandler:^(const void *bytes, NSInteger size) {
                    if (!bytes) return;
                    if (dt == MLMultiArrayDataTypeFloat16 && (size_t)size >= n * 2u) {
                        const __fp16 *p = (const __fp16 *)bytes;
                        for (size_t idx = 0; idx < n; idx++) {
                            const float v = (float)p[idx];
                            if (!std::isfinite(v)) localNonfin++;
                            else {
                                const double av = std::fabs((double)v);
                                if (av > localMax) localMax = av;
                            }
                        }
                    } else if (dt == MLMultiArrayDataTypeFloat32 && (size_t)size >= n * 4u) {
                        const float *p = (const float *)bytes;
                        for (size_t idx = 0; idx < n; idx++) {
                            const float v = p[idx];
                            if (!std::isfinite(v)) localNonfin++;
                            else {
                                const double av = std::fabs((double)v);
                                if (av > localMax) localMax = av;
                            }
                        }
                    }
                }];
                outTotalElems += (int64_t)n;
                outNonfinite += localNonfin;
                if (localMax > outMaxAbs) outMaxAbs = localMax;
            }
        }

        if (dumpOutputPath) {
            if (!lastOut) {
                fprintf(stderr, "No prediction output available to dump\n");
                return 1;
            }
            NSString *chosen = nil;
            if (dumpOutputName) {
                if (![lastOut.featureNames containsObject:dumpOutputName]) {
                    fprintf(stderr, "Requested --dump-name '%s' not found in model outputs\n", [dumpOutputName UTF8String]);
                    return 1;
                }
                chosen = dumpOutputName;
            } else {
                for (NSString *fn in lastOut.featureNames) {
                    MLFeatureValue *fv = [lastOut featureValueForName:fn];
                    if (fv.type == MLFeatureTypeMultiArray && fv.multiArrayValue) {
                        chosen = fn;
                        break;
                    }
                }
            }
            if (!chosen) {
                fprintf(stderr, "No MultiArray output available for dump\n");
                return 1;
            }
            MLMultiArray *ma = [lastOut featureValueForName:chosen].multiArrayValue;
            if (!ma) {
                fprintf(stderr, "Output '%s' is not a MultiArray\n", [chosen UTF8String]);
                return 1;
            }
            size_t elemSz = (ma.dataType == MLMultiArrayDataTypeFloat16) ? 2u : 4u;
            size_t nbytes = (size_t)ma.count * elemSz;
            __block bool writeOk = false;
            [ma getBytesWithHandler:^(const void *bytes, NSInteger size) {
                if (bytes && (size_t)size >= nbytes) {
                    NSData *d = [NSData dataWithBytes:bytes length:nbytes];
                    writeOk = ([d writeToFile:dumpOutputPath atomically:YES] == YES);
                }
            }];
            if (!writeOk) {
                fprintf(stderr, "Failed writing output dump to %s\n", [dumpOutputPath UTF8String]);
                return 1;
            }
        }

        double denom = (double)std::max(completed, 1);
        double ane_dcs_rd_kib = ((double)delta.ane0_dcs_rd_bytes / denom) / 1024.0;
        double ane_fab_rd_kib = ((double)delta.ane0_fabric_rd_bytes / denom) / 1024.0;
        double cpu_dcs_rd_kib = ((double)delta.cpu_dcs_rd_bytes / denom) / 1024.0;
        double ane_dcs_rd_mib = ane_dcs_rd_kib / 1024.0;
        double ane_fab_rd_mib = ane_fab_rd_kib / 1024.0;
        double cpu_dcs_rd_mib = cpu_dcs_rd_kib / 1024.0;
        double soc_mj_per_iter = (smcR.valid && std::isfinite(smcR.soc_phpc_pmvr_w))
                                     ? (smcR.soc_phpc_pmvr_w * burst_s * 1000.0 / denom)
                                     : NAN;
        double psvr_mj_per_iter = (smcR.valid && std::isfinite(smcR.psvr_w))
                                      ? (smcR.psvr_w * burst_s * 1000.0 / denom)
                                      : NAN;
        double pstr_mj_per_iter = (smcR.valid && std::isfinite(smcR.pstr_w))
                                      ? (smcR.pstr_w * burst_s * 1000.0 / denom)
                                      : NAN;

        NSDictionary *out = @{
            @"have_m1max_sense": @(HAVE_M1MAX_SENSE),
            @"units": unitsStr,
            @"completed_iters": @(completed),
            @"burst_s": @(burst_s),
            @"throughput_ips": @((double)completed / std::max(burst_s, 1e-9)),
            @"output_elements": @(outTotalElems),
            @"output_nonfinite_count": @(outNonfinite),
            @"output_max_abs": @(safe_json_num(outMaxAbs)),
            @"compute_plan": planDict,
            @"latency": latency_stats(lats),
            @"telemetry": @{
                @"ane0_dcs_rd_kib_per_iter": @(ane_dcs_rd_kib),
                @"ane0_fabric_rd_kib_per_iter": @(ane_fab_rd_kib),
                @"cpu_dcs_rd_kib_per_iter": @(cpu_dcs_rd_kib),
                @"ane0_dcs_rd_mib_per_iter": @(ane_dcs_rd_mib),
                @"ane0_fabric_rd_mib_per_iter": @(ane_fab_rd_mib),
                @"cpu_dcs_rd_mib_per_iter": @(cpu_dcs_rd_mib),
                @"gpu_energy_nj": @(delta.gpu_energy_nj),
                @"gpu_avg_watts": @(safe_json_num(delta.gpu_avg_watts)),
                @"smc_valid": @(smcR.valid),
                @"smc_ticks_seen": @(smcR.ticks_seen),
                @"smc_valid_samples": @(smcR.valid_samples),
                @"smc_rejected_reads": @(smcR.rejected_reads),
                @"smc_phpc_w": @(safe_json_num(smcR.phpc_w)),
                @"smc_pmvr_w": @(safe_json_num(smcR.pmvr_w)),
                @"smc_soc_phpc_pmvr_w": @(safe_json_num(smcR.soc_phpc_pmvr_w)),
                @"smc_psvr_w": @(safe_json_num(smcR.psvr_w)),
                @"smc_pstr_w": @(safe_json_num(smcR.pstr_w)),
                @"soc_phpc_pmvr_mj_per_iter": @(safe_json_num(soc_mj_per_iter)),
                @"smc_psvr_mj_per_iter": @(safe_json_num(psvr_mj_per_iter)),
                @"smc_pstr_mj_per_iter": @(safe_json_num(pstr_mj_per_iter)),
                @"hid_tdie0_c": @(safe_json_num(smcR.tdie0_c)),
            },
        };

        NSData *json = [NSJSONSerialization dataWithJSONObject:out options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
        if (!json) {
            fprintf(stderr, "JSON failed: %s\n", [[err description] UTF8String]);
            return 1;
        }
        fwrite(json.bytes, 1, json.length, stdout);
        printf("\n");
    }
    return 0;
}
