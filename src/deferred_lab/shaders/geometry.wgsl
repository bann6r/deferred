struct SceneUniforms {
    model: mat4x4<f32>,
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    camera_position: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

@group(1) @binding(0) var albedo_map: texture_2d<f32>;
@group(1) @binding(1) var normal_map: texture_2d<f32>;
@group(1) @binding(2) var roughness_map: texture_2d<f32>;
@group(1) @binding(3) var metallic_map: texture_2d<f32>;
@group(1) @binding(4) var ao_map: texture_2d<f32>;
@group(1) @binding(5) var material_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct GBufferOutput {
    @location(0) albedo_roughness: vec4<f32>,
    @location(1) normal_metallic: vec4<f32>,
    @location(2) position_ao: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world = scene.model * vec4<f32>(input.position, 1.0);
    let normal_matrix = mat3x3<f32>(
        scene.model[0].xyz,
        scene.model[1].xyz,
        scene.model[2].xyz
    );
    output.world_position = world.xyz;
    output.world_normal = normalize(normal_matrix * input.normal);
    output.uv = input.uv;
    output.clip_position = scene.projection * scene.view * world;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> GBufferOutput {
    let albedo_sample = textureSample(albedo_map, material_sampler, input.uv).rgb;
    let roughness = clamp(
        textureSample(roughness_map, material_sampler, input.uv).r,
        0.045,
        1.0
    );
    let metallic = clamp(
        textureSample(metallic_map, material_sampler, input.uv).r,
        0.0,
        1.0
    );
    let ao = clamp(textureSample(ao_map, material_sampler, input.uv).r, 0.0, 1.0);

    let geometric_normal = normalize(input.world_normal);
    let dp1 = dpdx(input.world_position);
    let dp2 = dpdy(input.world_position);
    let duv1 = dpdx(input.uv);
    let duv2 = dpdy(input.uv);
    let tangent_raw = dp1 * duv2.y - dp2 * duv1.y;
    let tangent = normalize(tangent_raw);
    let bitangent = normalize(cross(geometric_normal, tangent));
    let tangent_normal = textureSample(normal_map, material_sampler, input.uv).xyz
        * 2.0 - vec3<f32>(1.0, 1.0, 1.0);
    let mapped_normal = normalize(
        tangent * tangent_normal.x
        + bitangent * tangent_normal.y
        + geometric_normal * tangent_normal.z
    );

    var output: GBufferOutput;
    output.albedo_roughness = vec4<f32>(albedo_sample, roughness);
    output.normal_metallic = vec4<f32>(mapped_normal, metallic);
    output.position_ao = vec4<f32>(input.world_position, ao);
    return output;
}
