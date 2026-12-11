#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use safemlx::ops::{quantized_matmul_with_mode, QuantizationMode};
    use safemlx::{Array, Device, DeviceType, Stream};

    if !safemlx::cuda::is_available()? {
        return Err("MLX was built with CUDA, but no CUDA device is available".into());
    }

    let gpu = Stream::new_with_device(&Device::new(DeviceType::Gpu, 0));
    let cpu = Stream::new_with_device(&Device::new(DeviceType::Cpu, 0));
    let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
    let b = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[2, 2]);

    let gpu_a = a.ensure_device_storage(&gpu)?;
    let gpu_b = b.ensure_device_storage(&gpu)?;
    let gpu_result = gpu_a.matmul(&gpu_b, &gpu)?.into_evaluated()?;
    let cpu_result = a.matmul(&b, &cpu)?.into_evaluated()?;
    let gpu_values: &[f32] = gpu_result.as_slice();
    let cpu_values: &[f32] = cpu_result.as_slice();
    if gpu_values
        .iter()
        .zip(cpu_values)
        .any(|(gpu, cpu)| (gpu - cpu).abs() > 1e-4)
    {
        return Err(format!("CUDA result {gpu_values:?} != CPU result {cpu_values:?}").into());
    }

    // Eight input rows select the JIT matrix kernel on the image's CUDA targets.
    // E2M1 nibble 2 and E8M0 scale 127 both encode 1.0.
    let input = Array::ones::<f32>(&[8, 64], &gpu)?;
    let weight = Array::from_slice(&[0x2222_2222u32; 64], &[8, 8]).ensure_device_storage(&gpu)?;
    let scales = Array::from_slice(&[127u8; 16], &[8, 2]).ensure_device_storage(&gpu)?;
    let projection = quantized_matmul_with_mode(
        &input,
        &weight,
        &scales,
        None,
        true,
        32,
        4,
        QuantizationMode::MxFp4,
        &gpu,
    )?
    .into_evaluated()?;
    let values = projection.try_as_slice::<f32>()?;
    if values != [64.0; 64] {
        return Err(format!("unexpected CUDA MXFP4 projection: {values:?}").into());
    }

    println!("CUDA dense and MXFP4 smoke tests passed");
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("re-run with `--features cuda`");
    std::process::exit(2);
}
