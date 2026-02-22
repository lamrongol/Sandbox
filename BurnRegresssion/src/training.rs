use crate::dataset::{PlainDataItem, PlainDataset, RegressionBatcher};
use crate::model::RegressionModelConfig;
use burn::optim::AdamConfig;
use burn::train::{Learner, SupervisedTraining};
use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::Dataset},
    prelude::*,
    record::{CompactRecorder, NoStdTrainingRecorder},
    tensor::backend::AutodiffBackend,
    train::metric::LossMetric,
};
use csv::Reader;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Config, Debug)]
pub struct ExpConfig {
    #[config(default = 100)]
    pub num_epochs: usize,

    #[config(default = 2)]
    pub num_workers: usize,

    #[config(default = 1337)]
    pub seed: u64,

    pub optimizer: AdamConfig,

    #[config(default = 256)]
    pub batch_size: usize,
}

pub fn run<B: AutodiffBackend>(
    input_file: &str,
    csv_reader_builder: csv::ReaderBuilder,
    ignore_variables: HashSet<String>,
    artifact_dir: &str,
    device: B::Device,
) -> (PlainDataset, Vec<f32>, Vec<f32>) {
    // Config
    let optimizer = AdamConfig::new();
    let config = ExpConfig::new(optimizer);
    B::seed(&device, config.seed);
    let mut csv_reader = csv_reader_builder.from_path(input_file).unwrap();
    let data_count = count_data_num(input_file);
    if data_count < 100 {
        eprintln!("data count is too small: {}, no result", data_count);
    }

    let mut ignore_column_idxes = HashSet::new();

    let mut target_idx = 0;
    let headers = csv_reader.headers().unwrap();
    let mut param_names = vec![];
    let mut is_first = true;
    for (i, name) in headers.iter().enumerate() {
        if ignore_variables.contains(name) {
            ignore_column_idxes.insert(i);
            continue;
        }

        if is_first {
            target_idx = i;
            is_first = false;
            continue;
        }
        param_names.push(name);
    }
    let param_num = param_names.len();

    // let mut target_list = vec![];
    let mut min_list = vec![f32::INFINITY; param_num];
    let mut max_list = vec![f32::NEG_INFINITY; param_num];
    let mut data_vec = vec![];

    for result in csv_reader.records() {
        let record = result.unwrap();
        let target = record[target_idx].parse::<f32>().unwrap();
        // target_list.push();

        let mut params = vec![];
        let mut idx = 0;
        for (i, rec) in record.iter().enumerate() {
            if i == target_idx || ignore_column_idxes.contains(&i) {
                continue;
            }
            let param = rec.parse::<f32>().unwrap();
            if param < min_list[idx] {
                min_list[idx] = param;
            }
            if param > max_list[idx] {
                max_list[idx] = param;
            }
            params.push(param);
            idx += 1;
        }
        data_vec.push(PlainDataItem { target, params });
    }
    // Define train/valid datasets and dataloaders
    let mut dataset = PlainDataset { vec: data_vec };
    let (train_dataset, valid_dataset, test_dataset) = dataset.split(0.8);

    println!("Train Dataset Size: {}", train_dataset.len());
    println!("Valid Dataset Size: {}", valid_dataset.len());

    let batcher_train = RegressionBatcher::<B>::new(device.clone(), &min_list, &max_list);

    let batcher_test =
        RegressionBatcher::<B::InnerBackend>::new(device.clone(), &min_list, &max_list);

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(train_dataset);

    let dataloader_test = DataLoaderBuilder::new(batcher_test)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(valid_dataset);

    // Model
    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .num_epochs(config.num_epochs)
        .summary();

    let model = RegressionModelConfig::new().init(&device, param_num);
    let result = training.launch(Learner::new(model, config.optimizer.init(), 1e-3));

    config
        .save(format!("{artifact_dir}/config.json").as_str())
        .unwrap();

    result
        .model
        .save_file(
            format!("{artifact_dir}/model"),
            &NoStdTrainingRecorder::new(),
        )
        .expect("Failed to save trained model");

    (test_dataset, min_list, max_list)
}

fn count_data_num(path: &str) -> usize {
    let file = File::open(path).unwrap();
    let br = BufReader::new(file);
    br.lines().count() - 1 //minus header line
}
