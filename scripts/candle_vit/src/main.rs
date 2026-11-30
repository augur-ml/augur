use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::vit::{Config, Model};
use image::imageops::{resize, FilterType};

const SIZE: u32 = 224;
const CLASSES: usize = 1000;

fn input_tensor(path: &Path) -> Result<Tensor, Box<dyn Error>> {
    let pixels = image::open(path)?.into_rgb8();
    let pixels = resize(&pixels, SIZE, SIZE, FilterType::Triangle);
    // The pinned Google checkpoint rescales bytes to [0, 1] and uses mean
    // and standard deviation 0.5 in each channel.
    let chw: Vec<f32> = (0..3)
        .flat_map(|channel| {
            pixels
                .pixels()
                .map(move |pixel| (f32::from(pixel[channel]) / 255.0 - 0.5) / 0.5)
        })
        .collect();
    Ok(Tensor::from_vec(
        chw,
        (1, 3, SIZE as usize, SIZE as usize),
        &Device::Cpu,
    )?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let usage = "usage: candle-vit-reference MODEL_DIRECTORY IMAGE [IMAGE ...]";
    let model_dir = args.next().ok_or(usage)?;
    let images: Vec<_> = args.collect();
    if images.is_empty() {
        return Err(usage.into());
    }

    let config: Config = serde_json::from_slice(&std::fs::read(model_dir.join("config.json"))?)?;
    let weights = model_dir.join("model.safetensors");
    // The checkpoint is fixed for the duration of the reference run.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &Device::Cpu)? };
    let model = Model::new(&config, CLASSES, vb)?;
    let mut logits = Vec::with_capacity(images.len());
    for image in images {
        logits.push(
            model
                .forward(&input_tensor(&image)?)?
                .squeeze(0)?
                .to_vec1::<f32>()?,
        );
    }
    serde_json::to_writer(io::stdout().lock(), &logits)?;
    Ok(())
}
