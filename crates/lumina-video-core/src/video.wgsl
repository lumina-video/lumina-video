struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

struct ToneBlock {
    kinds: vec4<f32>,
    peaks: vec4<f32>,
    levels: vec4<f32>,
    codes: vec4<f32>,
};

struct ColorParams {
    full_range: f32,
    bt601: f32,
    bt2020: f32,
    pad1: f32,
    uv: vec4<f32>,
    tone: ToneBlock,
};

@group(0) @binding(0) var<uniform> params: ColorParams;
@group(0) @binding(1) var y_texture: texture_2d<f32>;
@group(0) @binding(2) var u_texture: texture_2d<f32>;
@group(0) @binding(3) var v_texture: texture_2d<f32>;
@group(0) @binding(4) var tex_sampler: sampler;

var<private> QUAD_POSITIONS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
);

var<private> QUAD_TEX_COORDS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0),
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(1.0, 0.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var output: VertexOutput;
    let pos = QUAD_POSITIONS[vertex_index];
    output.position = vec4<f32>(pos.x, pos.y, 0.0, 1.0);
    output.tex_coord = QUAD_TEX_COORDS[vertex_index] * params.uv.xy + params.uv.zw;
    return output;
}

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn pq_eotf(e: f32) -> f32 {
    let p = pow(clamp(e, 0.0, 1.0), 1.0 / PQ_M2);
    let num = max(p - PQ_C1, 0.0);
    let den = PQ_C2 - PQ_C3 * p;
    return 10000.0 * pow(num / den, 1.0 / PQ_M1);
}

fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = pow(clamp(nits / 10000.0, 0.0, 1.0), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y), PQ_M2);
}

fn bt2390(e: f32) -> f32 {
    let ew = params.tone.codes.x;
    let eb = params.tone.codes.y;
    let etw = params.tone.codes.z;
    let etb = params.tone.codes.w;
    let range = max(ew - eb, 0.000001);
    let e1 = min((e - eb) / range, 1.0);
    let max_lum = (etw - eb) / range;
    let min_lum = (etb - eb) / range;
    let ks = 1.5 * max_lum - 0.5;
    var e2 = e1;
    if (e1 >= ks && ks < 1.0) {
        let t = (e1 - ks) / (1.0 - ks);
        let t2 = t * t;
        let t3 = t2 * t;
        e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * max_lum;
    }
    let inv = 1.0 - e2;
    let inv2 = inv * inv;
    let e3 = e2 + min_lum * inv2 * inv2;
    return max(e3, 0.0) * range + eb;
}

fn hlg_inverse_oetf(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    if (c <= 0.5) {
        return c * c / 3.0;
    }
    return (exp((c - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
}

fn hlg_oetf(e: f32) -> f32 {
    let c = clamp(e, 0.0, 1.0);
    if (c <= 1.0 / 12.0) {
        return sqrt(3.0 * c);
    }
    return 0.17883277 * log(12.0 * c - 0.28466892) + 0.55991073;
}

fn srgb_encode(l: f32) -> f32 {
    let c = clamp(l, 0.0, 1.0);
    if (c <= 0.0031308) {
        return 12.92 * c;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_decode(e: f32) -> f32 {
    let c = clamp(e, 0.0, 1.0);
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn luma2020(c: vec3<f32>) -> f32 {
    return 0.2627 * c.x + 0.6780 * c.y + 0.0593 * c.z;
}

fn gamut_to_709(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        1.660491 * c.x - 0.5876411 * c.y - 0.07284986 * c.z,
        -0.12455048 * c.x + 1.1328999 * c.y - 0.00834942 * c.z,
        -0.01815076 * c.x - 0.1005789 * c.y + 1.1187297 * c.z
    );
}

fn finish(rgba: vec4<f32>) -> vec4<f32> {
    let code = rgba.xyz;
    let source = params.tone.kinds.x;
    let output = params.tone.kinds.y;
    let tone_map = params.tone.kinds.z;
    let gamut = params.tone.kinds.w;
    if (source < 0.5 && output < 0.5 && gamut < 0.5) {
        return rgba;
    }
    if (source > 0.5 && source < 1.5 && output > 0.5 && output < 1.5 && tone_map < 0.5 && gamut < 0.5) {
        return rgba;
    }
    if (source > 1.5 && output > 1.5 && output < 2.5 && tone_map < 0.5 && gamut < 0.5) {
        return rgba;
    }
    var nits: vec3<f32>;
    if (source > 0.5 && source < 1.5) {
        var mapped = code;
        if (tone_map > 0.5) {
            mapped = vec3<f32>(bt2390(code.x), bt2390(code.y), bt2390(code.z));
        }
        nits = vec3<f32>(pq_eotf(mapped.x), pq_eotf(mapped.y), pq_eotf(mapped.z));
    } else if (source > 1.5) {
        let scene = vec3<f32>(hlg_inverse_oetf(code.x), hlg_inverse_oetf(code.y), hlg_inverse_oetf(code.z));
        let ys = max(luma2020(scene), 0.0);
        var k = 0.0;
        if (ys > 0.0) {
            k = pow(ys, params.tone.levels.y - 1.0);
        }
        nits = scene * k * params.tone.peaks.z;
    } else {
        var white = params.tone.levels.x;
        if (output < 0.5) {
            white = max(params.tone.peaks.z, 1.0);
        }
        nits = vec3<f32>(srgb_decode(code.x), srgb_decode(code.y), srgb_decode(code.z)) * white;
    }
    if (gamut > 0.5) {
        nits = gamut_to_709(nits);
    }
    if (output < 0.5) {
        let peak = max(params.tone.peaks.z, 1.0);
        return vec4<f32>(srgb_encode(nits.x / peak), srgb_encode(nits.y / peak), srgb_encode(nits.z / peak), 1.0);
    }
    if (output < 1.5) {
        return vec4<f32>(pq_inverse_eotf(nits.x), pq_inverse_eotf(nits.y), pq_inverse_eotf(nits.z), 1.0);
    }
    if (output < 2.5) {
        let peak = max(params.tone.peaks.z, 1.0);
        let norm = nits / peak;
        let yd = max(luma2020(norm), 0.0);
        var k = 0.0;
        if (yd > 0.0) {
            k = pow(yd, (1.0 - params.tone.levels.y) / params.tone.levels.y);
        }
        let scene = norm * k;
        return vec4<f32>(hlg_oetf(scene.x), hlg_oetf(scene.y), hlg_oetf(scene.z), 1.0);
    }
    return vec4<f32>(nits / 80.0, 1.0);
}

fn yuv_to_rgb(y: f32, u: f32, v: f32) -> vec4<f32> {
    var y_scaled = y;
    var u_shifted = u - 0.5;
    var v_shifted = v - 0.5;
    if (params.full_range < 0.5) {
        y_scaled = (y - 0.0627) * 1.164;
        u_shifted = u_shifted * 1.138;
        v_shifted = v_shifted * 1.138;
    }
    var r: f32;
    var g: f32;
    var b: f32;
    if (params.bt601 > 0.5) {
        r = y_scaled + 1.402 * v_shifted;
        g = y_scaled - 0.3441 * u_shifted - 0.7141 * v_shifted;
        b = y_scaled + 1.772 * u_shifted;
    } else if (params.bt2020 > 0.5) {
        r = y_scaled + 1.4746 * v_shifted;
        g = y_scaled - 0.16455 * u_shifted - 0.57135 * v_shifted;
        b = y_scaled + 1.8814 * u_shifted;
    } else {
        r = y_scaled + 1.5748 * v_shifted;
        g = y_scaled - 0.1873 * u_shifted - 0.4681 * v_shifted;
        b = y_scaled + 1.8556 * u_shifted;
    }
    return vec4<f32>(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}

const YUV420P10_SCALE: f32 = 64.06158;
const P010_SCALE: f32 = 1.0009622;
const Y10_OFFSET: f32 = 0.06256109;
const Y10_SCALE: f32 = 1.1678082;
const C10_CENTRE: f32 = 0.50048876;
const C10_SCALE: f32 = 1.1417410;

fn yuv10_to_rgb(sy: f32, su: f32, sv: f32, scale: f32) -> vec4<f32> {
    let y = sy * scale;
    let u = su * scale;
    let v = sv * scale;
    var y_scaled = y;
    var u_shifted = u - C10_CENTRE;
    var v_shifted = v - C10_CENTRE;
    if (params.full_range < 0.5) {
        y_scaled = (y - Y10_OFFSET) * Y10_SCALE;
        u_shifted = u_shifted * C10_SCALE;
        v_shifted = v_shifted * C10_SCALE;
    }
    var r: f32;
    var g: f32;
    var b: f32;
    if (params.bt601 > 0.5) {
        r = y_scaled + 1.402 * v_shifted;
        g = y_scaled - 0.3441 * u_shifted - 0.7141 * v_shifted;
        b = y_scaled + 1.772 * u_shifted;
    } else if (params.bt2020 > 0.5) {
        r = y_scaled + 1.4746 * v_shifted;
        g = y_scaled - 0.16455 * u_shifted - 0.57135 * v_shifted;
        b = y_scaled + 1.8814 * u_shifted;
    } else {
        r = y_scaled + 1.5748 * v_shifted;
        g = y_scaled - 0.1873 * u_shifted - 0.4681 * v_shifted;
        b = y_scaled + 1.8556 * u_shifted;
    }
    return vec4<f32>(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}

@fragment
fn fs_yuv420p10(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let u = textureSample(u_texture, tex_sampler, in.tex_coord).r;
    let v = textureSample(v_texture, tex_sampler, in.tex_coord).r;
    return finish(yuv10_to_rgb(y, u, v, YUV420P10_SCALE));
}

@fragment
fn fs_yuv420p10_half(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let u = textureSample(u_texture, tex_sampler, in.tex_coord).r;
    let v = textureSample(v_texture, tex_sampler, in.tex_coord).r;
    return finish(yuv10_to_rgb(y, u, v, P010_SCALE));
}

@fragment
fn fs_p010(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let uv = textureSample(u_texture, tex_sampler, in.tex_coord).rg;
    return finish(yuv10_to_rgb(y, uv.r, uv.g, P010_SCALE));
}

@fragment
fn fs_yuv420p(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let u = textureSample(u_texture, tex_sampler, in.tex_coord).r;
    let v = textureSample(v_texture, tex_sampler, in.tex_coord).r;
    return finish(yuv_to_rgb(y, u, v));
}

@fragment
fn fs_nv12(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let uv = textureSample(u_texture, tex_sampler, in.tex_coord).rg;
    return finish(yuv_to_rgb(y, uv.r, uv.g));
}

@fragment
fn fs_rgb(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(y_texture, tex_sampler, in.tex_coord);
}
