@group(0) @binding(0) var old_maps: texture_2d<f32>;
@group(0) @binding(1) var new_bake: texture_2d<f32>;
@group(0) @binding(2) var merged_maps: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_merge_ao(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(old_maps);
    if (invocation.x >= dimensions.x || invocation.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(invocation.xy);
    let old_value = textureLoad(old_maps, coordinate, 0);
    let new_value = textureLoad(new_bake, coordinate, 0);
    textureStore(merged_maps, coordinate, vec4<f32>(new_value.r, old_value.g, old_value.b, old_value.a));
}
