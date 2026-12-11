struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

struct ColorParams {
    full_range: f32,
    bt601: f32,
    bt2020: f32,
    pad1: f32,
    uv: vec4<f32>,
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
    return yuv10_to_rgb(y, u, v, YUV420P10_SCALE);
}

@fragment
fn fs_p010(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let uv = textureSample(u_texture, tex_sampler, in.tex_coord).rg;
    return yuv10_to_rgb(y, uv.r, uv.g, P010_SCALE);
}

@fragment
fn fs_yuv420p(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let u = textureSample(u_texture, tex_sampler, in.tex_coord).r;
    let v = textureSample(v_texture, tex_sampler, in.tex_coord).r;
    return yuv_to_rgb(y, u, v);
}

@fragment
fn fs_nv12(in: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_texture, tex_sampler, in.tex_coord).r;
    let uv = textureSample(u_texture, tex_sampler, in.tex_coord).rg;
    return yuv_to_rgb(y, uv.r, uv.g);
}

@fragment
fn fs_rgb(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(y_texture, tex_sampler, in.tex_coord);
}
