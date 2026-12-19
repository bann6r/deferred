struct SceneUniforms {
    model: mat4x4<f32>,
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    camera_position: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

@group(1) @binding(0) var g_albedo_roughness: texture_2d<f32>;
@group(1) @binding(1) var g_normal_metallic: texture_2d<f32>;
@group(1) @binding(2) var g_position_ao: texture_2d<f32>;
@group(1) @binding(3) var g_sampler: sampler;

const PI: f32 = 3.14159265359;

struct FullscreenOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_index: u32) -> FullscreenOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let point = positions[vertex_index];
    var output: FullscreenOutput;
    output.position = vec4<f32>(point, 0.0, 1.0);
    output.uv = vec2<f32>(point.x * 0.5 + 0.5, 0.5 - point.y * 0.5);
    return output;
}

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let n_dot_h = max(dot(n, h), 0.0);
    let denominator = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denominator * denominator, 0.0001);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let n_dot_v = max(dot(n, v), 0.0);
    let n_dot_l = max(dot(n, l), 0.0);
    return geometry_schlick_ggx(n_dot_v, roughness)
        * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - clamp(cos_theta, 0.0, 1.0), 5.0);
}

fn evaluate_light(
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>
) -> vec3<f32> {
    let h = normalize(v + l);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let d = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let specular = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
    let diffuse_weight = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = diffuse_weight * albedo / PI;
    return (diffuse + specular) * radiance * n_dot_l;
}

@fragment
fn fs_main(input: FullscreenOutput) -> @location(0) vec4<f32> {
    let albedo_roughness = textureSample(
        g_albedo_roughness, g_sampler, input.uv
    );
    let normal_metallic = textureSample(
        g_normal_metallic, g_sampler, input.uv
    );
    let position_ao = textureSample(g_position_ao, g_sampler, input.uv);

    if (dot(normal_metallic.xyz, normal_metallic.xyz) < 0.25) {
        return vec4<f32>(0.018, 0.024, 0.035, 1.0);
    }

    let albedo = albedo_roughness.rgb;
    let roughness = clamp(albedo_roughness.a, 0.045, 1.0);
    let normal = normalize(normal_metallic.xyz);
    let metallic = clamp(normal_metallic.a, 0.0, 1.0);
    let world_position = position_ao.xyz;
    let ao = clamp(position_ao.a, 0.0, 1.0);
    let view_direction = normalize(scene.camera_position.xyz - world_position);

    let directional_direction = normalize(vec3<f32>(-0.45, 0.82, 0.34));
    let directional_radiance = vec3<f32>(3.2, 3.0, 2.75);
    let directional = evaluate_light(
        albedo, metallic, roughness, normal, view_direction,
        directional_direction, directional_radiance
    );

    let point_position = vec3<f32>(2.4, 3.1, 2.2);
    let to_point = point_position - world_position;
    let distance_squared = max(dot(to_point, to_point), 0.05);
    let point_direction = normalize(to_point);
    let point_radiance = vec3<f32>(26.0, 20.0, 15.0) / distance_squared;
    let point = evaluate_light(
        albedo, metallic, roughness, normal, view_direction,
        point_direction, point_radiance
    );

    let ambient = 0.035 * albedo * ao;
    let hdr_color = ambient + directional + point;
    let mapped = hdr_color / (hdr_color + vec3<f32>(1.0));
    let display_color = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(display_color, 1.0);
}
