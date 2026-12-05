#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint i = thread_position_in_grid.x;
float scale = inverse[i / GROUP_WIDTH];
auto original = input[i];
float normalized = float(Normalized(float(original) * scale));
float scaled = float(Product(normalized * float(weight[i % WIDTH])));
float x = float(gate[i]);
// Use the same sign split as the native MLX sigmoid.
float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
float probability = x < 0.0f ? tail : 1.0f - tail;
float activated = SILU ? x * probability : probability;
out[i] = decltype(original)(scaled * activated);
