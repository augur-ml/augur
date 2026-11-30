#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "march_ffi.h"
#include <math.h>
#include <string.h>
#include <time.h>

enum { WIDTH = 512, HEADS = 8, HEAD_WIDTH = 64, EXPANDED = 2048, LAYERS = 6 };
enum { SCALE, QUERY, KEY, VALUE, OUTPUT, ATTN_WEIGHTS };
enum { FF_SCALE = 2 * ATTN_WEIGHTS, EXPAND, PROJECT, LAYER_WEIGHTS };

static const int sizes[LAYER_WEIGHTS][2] = {
    {1, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH},
    {1, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH},
    {1, WIDTH}, {EXPANDED, WIDTH}, {WIDTH, EXPANDED}
};

@interface ForecastMetalPlan : NSObject {
@public
    MPSGraph *graph;
    MPSGraphTensor *input, *visible, *output;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *weightFeeds;
}
@end

@implementation ForecastMetalPlan
- (void)dealloc {
    [weightFeeds release];
    [graph release];
    [super dealloc];
}
@end

@interface ForecastMetalEncoder : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSArray<MPSGraphTensorData *> *weights;
    NSMutableDictionary<NSString *, ForecastMetalPlan *> *plans;
}
@end

@implementation ForecastMetalEncoder
- (void)dealloc {
    [plans release];
    [weights release];
    [queue release];
    [device release];
    [super dealloc];
}
@end

static int32_t encoder_type;

static void release_encoder(void *value) {
    @autoreleasepool {
        [(ForecastMetalEncoder *)value release];
    }
}

__attribute__((constructor))
static void register_encoder(void) {
    encoder_type = march_resource_type("ChronosMetal.Encoder", release_encoder);
}

static march_value error_value(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static MPSGraphTensorData *tensor_data(id<MTLBuffer> buffer, NSArray<NSNumber *> *shape) {
    return [[[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape dataType:MPSDataTypeFloat32] autorelease];
}

static MPSGraphTensorData *weight_data(id<MTLDevice> device, march_f32_slice data, int component) {
    int outputs = sizes[component][0], inputs = sizes[component][1];
    if (data.len != outputs * inputs) return nil;
    id<MTLBuffer> buffer = [device newBufferWithLength:(NSUInteger)data.len * sizeof(float)
                                             options:MTLResourceStorageModeShared];
    if (!buffer) return nil;

    float *dst = buffer.contents;
    NSArray<NSNumber *> *shape;
    if (outputs == 1) {
        memcpy(dst, data.ptr, inputs * sizeof(float));
        shape = @[@(inputs)];
    } else {
        // Upload once in input-by-output order for MPSGraph's projection matmul.
        for (int i = 0; i < inputs; ++i) {
            for (int o = 0; o < outputs; ++o) dst[i * outputs + o] = data.ptr[o * inputs + i];
        }
        shape = @[@(inputs), @(outputs)];
    }
    MPSGraphTensorData *result = tensor_data(buffer, shape);
    [buffer release];
    return result;
}

march_value march_forecast_metal_create(march_value arrays) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            if (march_list_length(arrays) != LAYERS * LAYER_WEIGHTS) {
                return error_value("Chronos Metal needs six complete encoder layers");
            }
            ForecastMetalEncoder *model = [[[ForecastMetalEncoder alloc] init] autorelease];
            model->device = MTLCreateSystemDefaultDevice();
            model->queue = [model->device newCommandQueue];
            if (!model->queue) return error_value("Metal command queue is unavailable");
            NSMutableArray<MPSGraphTensorData *> *weights = [NSMutableArray array];
            for (int i = 0; i < LAYERS * LAYER_WEIGHTS; ++i) {
                march_f32_slice source = march_f32_arr_borrow(march_variant_field(arrays, 0));
                MPSGraphTensorData *data = weight_data(model->device, source, i % LAYER_WEIGHTS);
                if (!data) return error_value("Invalid Chronos encoder weight or Metal allocation failure");
                [weights addObject:data];
                arrays = march_variant_field(arrays, 1);
            }
            model->weights = [weights copy];
            model->plans = [[NSMutableDictionary alloc] init];
            return march_ok(march_resource_new(encoder_type, [model retain]));
        }
    }
    return error_value("The Chronos Metal prototype requires macOS 15 or later");
}

typedef MPSGraphTensor Tensor;
static Tensor *rms_norm(MPSGraph *graph, Tensor *x, Tensor *scale) {
    Tensor *squared = [graph squareWithTensor:x name:nil];
    Tensor *mean = [graph meanOfTensor:squared axes:@[@-1] name:nil];
    Tensor *epsilon = [graph constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
    Tensor *denominator = [graph additionWithPrimaryTensor:mean secondaryTensor:epsilon name:nil];
    Tensor *inverse = [graph reciprocalSquareRootWithTensor:denominator name:nil];
    Tensor *normalized = [graph multiplicationWithPrimaryTensor:x secondaryTensor:inverse name:nil];
    return [graph multiplicationWithPrimaryTensor:normalized secondaryTensor:scale name:nil];
}

static Tensor *linear(MPSGraph *graph, Tensor *x, Tensor *weight) {
    return [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:weight name:nil];
}

static Tensor *split_heads(MPSGraph *graph, Tensor *x, int groups, int tokens) {
    Tensor *unpacked = [graph reshapeTensor:x withShape:@[@(groups), @(tokens), @(HEADS), @(HEAD_WIDTH)] name:nil];
    return [graph transposeTensor:unpacked dimension:1 withDimension:2 name:nil];
}

static Tensor *rope(MPSGraph *graph, Tensor *x, Tensor *cosine, Tensor *sine) {
    Tensor *left = [graph sliceTensor:x dimension:3 start:0 length:HEAD_WIDTH / 2 name:nil];
    Tensor *right = [graph sliceTensor:x dimension:3 start:HEAD_WIDTH / 2 length:HEAD_WIDTH / 2 name:nil];
    Tensor *a = [graph multiplicationWithPrimaryTensor:left secondaryTensor:cosine name:nil];
    Tensor *b = [graph multiplicationWithPrimaryTensor:right secondaryTensor:sine name:nil];
    Tensor *c = [graph multiplicationWithPrimaryTensor:right secondaryTensor:cosine name:nil];
    Tensor *d = [graph multiplicationWithPrimaryTensor:left secondaryTensor:sine name:nil];
    Tensor *first = [graph subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
    Tensor *second = [graph additionWithPrimaryTensor:c secondaryTensor:d name:nil];
    return [graph concatTensor:first withTensor:second dimension:3 name:nil];
}

static Tensor *mask_for_attention(MPSGraph *graph, Tensor *valid, int groups, int tokens) {
    Tensor *visible = [graph reshapeTensor:valid withShape:@[@(groups), @1, @1, @(tokens)] name:nil];
    Tensor *one = [graph constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    Tensor *minus = [graph constantWithScalar:-1e9 dataType:MPSDataTypeFloat32];
    Tensor *hidden = [graph subtractionWithPrimaryTensor:one secondaryTensor:visible name:nil];
    return [graph multiplicationWithPrimaryTensor:hidden secondaryTensor:minus name:nil];
}

static Tensor *attention(MPSGraph *graph, Tensor *x, Tensor *const *weights, Tensor *mask,
                         int groups, int tokens, Tensor *cosine, Tensor *sine) API_AVAILABLE(macos(15.0)) {
    Tensor *normalized = rms_norm(graph, x, weights[SCALE]);
    Tensor *value = linear(graph, normalized, weights[VALUE]);
    Tensor *mix = value;
    if (tokens > 1) {
        Tensor *query = split_heads(graph, linear(graph, normalized, weights[QUERY]), groups, tokens);
        Tensor *key = split_heads(graph, linear(graph, normalized, weights[KEY]), groups, tokens);
        if (cosine) {
            query = rope(graph, query, cosine, sine);
            key = rope(graph, key, cosine, sine);
        }
        Tensor *heads = [graph scaledDotProductAttentionWithQueryTensor:query keyTensor:key
            valueTensor:split_heads(graph, value, groups, tokens) maskTensor:mask scale:1.0f name:nil];
        Tensor *packed = [graph transposeTensor:heads dimension:1 withDimension:2 name:nil];
        mix = [graph reshapeTensor:packed withShape:@[@(groups), @(tokens), @(WIDTH)] name:nil];
    }
    Tensor *projected = linear(graph, mix, weights[OUTPUT]);
    return [graph additionWithPrimaryTensor:x secondaryTensor:projected name:nil];
}

static ForecastMetalPlan *build_plan(ForecastMetalEncoder *model, int batch, int series,
                                    int tokens, int future) API_AVAILABLE(macos(15.0)) {
    ForecastMetalPlan *plan = [[[ForecastMetalPlan alloc] init] autorelease];
    MPSGraph *graph = [[MPSGraph alloc] init];
    plan->graph = graph;
    plan->input = [graph placeholderWithShape:@[@(batch), @(series), @(tokens), @(WIDTH)]
                                    dataType:MPSDataTypeFloat32 name:@"hidden"];
    plan->visible = [graph placeholderWithShape:@[@(batch), @(series), @(tokens)]
                                      dataType:MPSDataTypeFloat32 name:@"visible"];
    Tensor *timeMask = mask_for_attention(graph, plan->visible, batch * series, tokens);
    Tensor *groupMask = nil;
    if (series > 1) {
        Tensor *flipped = [graph transposeTensor:plan->visible dimension:1 withDimension:2 name:nil];
        groupMask = mask_for_attention(graph, flipped, batch * tokens, series);
    }

    NSMutableData *cosines = [NSMutableData dataWithLength:tokens * (HEAD_WIDTH / 2) * sizeof(float)];
    NSMutableData *sines = [NSMutableData dataWithLength:cosines.length];
    float *cosineData = cosines.mutableBytes, *sineData = sines.mutableBytes;
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < HEAD_WIDTH / 2; ++k) {
            float angle = (float)t / powf(10000.0f, (float)k / (HEAD_WIDTH / 2));
            cosineData[t * (HEAD_WIDTH / 2) + k] = cosf(angle);
            sineData[t * (HEAD_WIDTH / 2) + k] = sinf(angle);
        }
    }
    NSArray<NSNumber *> *ropeShape = @[@1, @1, @(tokens), @(HEAD_WIDTH / 2)];
    Tensor *cosine = [graph constantWithData:cosines shape:ropeShape dataType:MPSDataTypeFloat32];
    Tensor *sine = [graph constantWithData:sines shape:ropeShape dataType:MPSDataTypeFloat32];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    Tensor *current = plan->input;
    NSArray *blockShape = @[@(batch), @(series), @(tokens), @(WIDTH)];
    for (int layer = 0; layer < LAYERS; ++layer) {
        Tensor *w[LAYER_WEIGHTS];
        for (int i = 0; i < LAYER_WEIGHTS; ++i) {
            MPSGraphTensorData *data = model->weights[layer * LAYER_WEIGHTS + i];
            w[i] = [graph placeholderWithShape:data.shape dataType:MPSDataTypeFloat32 name:nil];
            feeds[w[i]] = data;
        }
        Tensor *temporal = [graph reshapeTensor:current withShape:@[@(batch * series), @(tokens), @(WIDTH)] name:nil];
        temporal = attention(graph, temporal, w, timeMask, batch * series, tokens, cosine, sine);
        Tensor *group = [graph reshapeTensor:temporal withShape:blockShape name:nil];
        group = [graph transposeTensor:group dimension:1 withDimension:2 name:nil];
        group = [graph reshapeTensor:group withShape:@[@(batch * tokens), @(series), @(WIDTH)] name:nil];
        group = attention(graph, group, w + ATTN_WEIGHTS, groupMask, batch * tokens, series, nil, nil);
        group = [graph reshapeTensor:group withShape:@[@(batch), @(tokens), @(series), @(WIDTH)] name:nil];
        Tensor *residual = [graph transposeTensor:group dimension:1 withDimension:2 name:nil];
        Tensor *ff = linear(graph, rms_norm(graph, residual, w[FF_SCALE]), w[EXPAND]);
        ff = linear(graph, [graph reLUWithTensor:ff name:nil], w[PROJECT]);
        current = [graph additionWithPrimaryTensor:residual secondaryTensor:ff name:nil];
    }
    Tensor *target = [graph sliceTensor:current dimension:1 start:0 length:1 name:nil];
    Tensor *forecast = [graph sliceTensor:target dimension:2 start:tokens - future length:future name:nil];
    plan->output = [graph reshapeTensor:forecast withShape:@[@(batch), @(future), @(WIDTH)] name:@"future_rows"];
    plan->weightFeeds = [feeds copy];
    return plan;
}

static id<MTLBuffer> pack_inputs(id<MTLDevice> device, march_value arrays, int64_t batch, int64_t count) {
    id<MTLBuffer> buffer = [[device newBufferWithLength:(NSUInteger)(batch * count) * sizeof(float)
                                               options:MTLResourceStorageModeShared] autorelease];
    if (!buffer) return nil;
    float *dst = buffer.contents;
    for (int64_t i = 0; i < batch; ++i) {
        march_f32_slice values = march_f32_arr_borrow(march_variant_field(arrays, 0));
        if (values.len != count) return nil;
        memcpy(dst + i * count, values.ptr, (size_t)count * sizeof(float));
        arrays = march_variant_field(arrays, 1);
    }
    return buffer;
}

double march_forecast_metal_clock_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1e6;
}

march_value march_forecast_metal_encode(march_value handle, march_value hidden, march_value masks,
                                        int64_t series, int64_t tokens, int64_t future) {
    int64_t batch = march_list_length(hidden);
    if (batch < 1 || batch > 32 || march_list_length(masks) != batch || series < 1 || series > 8 ||
        tokens < 3 || tokens > 577 || future < 1 || future > 64 || future >= tokens - 1) {
        return error_value("Invalid batched Chronos encoder shape");
    }

    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            ForecastMetalEncoder *model = march_resource_get(handle, encoder_type);
            @synchronized(model) {
                @try {
                    NSString *key = [NSString stringWithFormat:@"%lld/%lld/%lld/%lld",
                        (long long)batch, (long long)series, (long long)tokens, (long long)future];
                    ForecastMetalPlan *plan = model->plans[key];
                    if (!plan) {
                        plan = build_plan(model, (int)batch, (int)series, (int)tokens, (int)future);
                        model->plans[key] = plan;
                    }
                    id<MTLBuffer> x = pack_inputs(model->device, hidden, batch, series * tokens * WIDTH);
                    id<MTLBuffer> mask = pack_inputs(model->device, masks, batch, series * tokens);
                    if (!x || !mask) return error_value("Could not pack Metal inputs for the requested encoder shape");
                    NSMutableDictionary *feeds = [NSMutableDictionary dictionaryWithDictionary:plan->weightFeeds];
                    feeds[plan->input] = tensor_data(x, plan->input.shape);
                    feeds[plan->visible] = tensor_data(mask, plan->visible.shape);

                    NSDictionary *output = [plan->graph runWithMTLCommandQueue:model->queue feeds:feeds
                        targetTensors:@[plan->output] targetOperations:nil];
                    MPSGraphTensorData *result = output[plan->output];
                    if (!result) return error_value("Metal returned no Chronos encoder output");
                    int64_t count = future * WIDTH;
                    NSMutableData *storage = [NSMutableData dataWithLength:(NSUInteger)(batch * count) * sizeof(float)];
                    [result.mpsndarray readBytes:storage.mutableBytes strideBytes:NULL];
                    const float *src = storage.bytes;
                    march_value output_rows = march_list_nil();
                    for (int64_t i = batch; i > 0; --i) {
                        float *dst;
                        march_value rows = march_f32_arr_alloc(count, &dst);
                        if (!rows) {
                            march_drop(output_rows);
                            return error_value("Could not allocate Chronos encoder output");
                        }
                        memcpy(dst, src + (i - 1) * count, (size_t)count * sizeof(float));
                        output_rows = march_list_cons(rows, output_rows);
                    }
                    return march_ok(output_rows);
                } @catch (NSException *exception) {
                    const char *detail = exception.reason.UTF8String;
                    return error_value(detail ? detail : "Metal Chronos graph execution failed");
                }
            }
        }
    }
    return error_value("The Chronos Metal prototype requires macOS 15 or later");
}
