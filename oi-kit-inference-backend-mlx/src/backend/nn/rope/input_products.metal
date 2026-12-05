#pragma clang fp contract(off)
uint column = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
uint plane = thread_position_in_grid.z;
constexpr uint half_width = DIMENSIONS / 2;
size_t base = (size_t(plane) * threads_per_grid.y + token) * WIDTH;
size_t src = token * input_strides[input_ndim - 2];
for (int axis = input_ndim - 3; axis >= 0; --axis) {
  src += (plane % input_shape[axis]) * input_strides[axis];
  plane /= input_shape[axis];
}
auto row = input + src;
auto stride = input_strides[input_ndim - 1];
if (column >= half_width) {
  uint tail = DIMENSIONS + column - half_width;
  output[base + tail] = row[tail * stride];
  return;
}
float offset_position = position + float(token);
float angle = offset_position * frequencies[column * frequencies_strides[0]];
float cosine = metal::precise::cos(angle) * amplitude;
float sine = metal::precise::sin(angle) * amplitude;
if constexpr (INPUT_TABLE) {
  cosine = float(T(cosine));
  sine = float(T(sine));
}
uint left = TRADITIONAL ? 2 * column : column;
uint right = TRADITIONAL ? 2 * column + 1 : column + half_width;
// Separate rounded products prevent contraction into an FMA.
float first_cosine = float(row[left * stride]) * cosine;
float second_sine = float(row[right * stride]) * sine;
float second_cosine = float(row[right * stride]) * cosine;
float first_sine = float(row[left * stride]) * sine;
output[base + left] = T(first_cosine - second_sine);
output[base + right] = T(second_cosine + first_sine);
