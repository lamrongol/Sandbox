use crate::dataset::{PlainDataset, RegressionBatcher};
use crate::model::{RegressionModelConfig, RegressionModelRecord};
use burn::backend::Autodiff;
use burn::backend::ndarray::{NdArray, NdArrayDevice};
use burn::data::dataloader::batcher::Batcher;
use burn::prelude::{Backend, Module};
use burn::record::{NoStdTrainingRecorder, Recorder};
use rgb::RGB8;
use std::collections::HashSet;
use textplots::{Chart, ColorPlot, Shape};

mod dataset;
mod model;
mod training;
static ARTIFACT_DIR: &str = "tmp/";

fn main() {
    // let device = NdArrayDevice::Cpu;
    // run::<NdArray>(device.clone());
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn run<B: Backend>(device: B::Device) {
    create_artifact_dir(ARTIFACT_DIR);

    let mut builder = csv::ReaderBuilder::new();
    builder.delimiter(b'\t');
    let mut ignore_variables = HashSet::new();
    ignore_variables.insert("futan".to_string());
    ignore_variables.insert("barei".to_string());
    ignore_variables.insert("race_id".to_string());
    ignore_variables.insert("junni".to_string());
    ignore_variables.insert("Modoshi".to_string());

    let (test_dataset, min_list, max_list) = training::run::<Autodiff<B>>(
        r"E:\workspaces\Gamble\Keiba\SumarizedData\features.tsv",
        builder,
        ignore_variables,
        ARTIFACT_DIR,
        device.clone(),
    );
    infer::<B>(ARTIFACT_DIR, device, test_dataset, &min_list, &max_list)
}

pub fn infer<B: Backend>(
    artifact_dir: &str,
    device: B::Device,
    test_dataset: PlainDataset,
    min_list: &Vec<f32>,
    max_list: &Vec<f32>,
) {
    let record: RegressionModelRecord<B> = NoStdTrainingRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = RegressionModelConfig::new()
        .init(&device, min_list.len())
        .load_record(record);

    let batcher = RegressionBatcher::new(device.clone(), min_list, max_list);
    let batch = batcher.batch(test_dataset.vec, &device);
    let predicted = model.forward(batch.inputs);
    let targets = batch.targets;

    // Display the predicted vs expected values
    let predicted = predicted.squeeze_dim::<1>(1).into_data();
    let expected = targets.into_data();

    let points = predicted
        .iter::<f32>()
        .zip(expected.iter::<f32>())
        .collect::<Vec<_>>();

    println!("Predicted vs. Expected Median House Value (in 100,000$)");
    Chart::new_with_y_range(120, 60, 0., 500., 0., 20000.)
        .linecolorplot(
            &Shape::Points(&points),
            RGB8 {
                r: 255,
                g: 85,
                b: 85,
            },
        )
        .display();

    // Print a single numeric value as an example
    println!("Predicted {} Expected {}", points[0].0, points[0].1);
}

#[cfg(test)]
mod tests {
    use crate::{ARTIFACT_DIR, create_artifact_dir, infer, run, training};
    use burn::backend::ndarray::NdArrayDevice;
    use burn::backend::{Autodiff, NdArray};
    use burn::prelude::Backend;
    use rand::{RngExt, rng};
    use std::collections::HashSet;
    use std::fs;

    #[test]
    fn it_works() {
        let device = NdArrayDevice::Cpu;
        test::<NdArray>(device.clone());
    }
    fn test<B: Backend<Device = NdArrayDevice>>(device: B::Device) {
        const SAMPLE_FILE: &str = "sample_data.tsv";
        const DATA_NUM: i32 = 5000;

        let mut writer = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_path(SAMPLE_FILE)
            .unwrap();
        writer
            .write_record(["y", "x0"]) // "x1", "x2", "x3", "x4", "x5"])
            .unwrap();

        for _i in 0..DATA_NUM {
            let x0 = rng().random_range(1000.0..10000.0);
            let x1 = rng().random_range(5000.0..50000.0);
            let x2: f64 = rng().random_range(0.01..0.15);
            let x3: f64 = rng().random_range(-62.0..62.0);
            let x4: f64 = rng().random_range(1000.0..80001000.0);
            let x5 = rng().random_range(0.0..50.0);
            let noise = 0.0; //rng().random_range(-0.50..0.50) ;

            let y = function(x0, x1, x2, x3, x4, x5) + noise;
            writer
                .write_record([y.to_string(), x0.to_string()])
                .unwrap();
        }
        writer.flush().unwrap();

        let mut reader_builder = csv::ReaderBuilder::new();
        reader_builder.delimiter(b'\t');

        create_artifact_dir(ARTIFACT_DIR);

        let mut builder = csv::ReaderBuilder::new();
        builder.delimiter(b'\t');
        let ignore_variables = HashSet::new();
        let device = NdArrayDevice::Cpu;

        let (test_dataset, min_list, max_list) = training::run::<Autodiff<B>>(
            SAMPLE_FILE,
            builder,
            ignore_variables,
            ARTIFACT_DIR,
            device.clone(),
        );
        infer::<B>(ARTIFACT_DIR, device, test_dataset, &min_list, &max_list)
    }

    fn function(x0: f64, _x1: f64, x2: f64, x3: f64, x4: f64, x5: f64) -> f64 {
        2.0 * x0
    }
}
