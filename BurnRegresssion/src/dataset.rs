use burn::{
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    prelude::*,
};
use rand::prelude::{IndexedRandom, SliceRandom};

#[derive(Clone, Debug)]
pub struct PlainDataItem {
    pub(crate) target: f32,
    pub(crate) params: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct PlainDataset {
    pub(crate) vec: Vec<PlainDataItem>,
}
impl Dataset<PlainDataItem> for PlainDataset {
    /// Get an item from the dataset.
    fn get(&self, index: usize) -> Option<PlainDataItem> {
        if index < self.len() {
            Some(self.vec[index].clone())
        } else {
            None
        }
    }

    /// Return the number of rows in the dataset.
    fn len(&self) -> usize {
        self.vec.len()
    }
}
impl PlainDataset {
    pub fn split(&mut self, train_rate: f32) -> (Self, Self, Self) {
        let (test, left) = self.vec.partial_shuffle(&mut rand::rng(), 1000);
        let (train, validation) = left.split_at((left.len() as f32 * train_rate) as usize);
        (
            Self {
                vec: train.to_vec(),
            },
            Self {
                vec: validation.to_vec(),
            },
            Self { vec: test.to_vec() },
        )
    }
}

/// Normalizer for the housing dataset.
#[derive(Clone, Debug)]
pub struct Normalizer<B: Backend> {
    pub min: Tensor<B, 2>,
    pub max: Tensor<B, 2>,
}

impl<B: Backend> Normalizer<B> {
    /// Creates a new normalizer.
    pub fn new(device: &B::Device, min: &[f32], max: &[f32]) -> Self {
        let min = Tensor::<B, 1>::from_floats(min, device).unsqueeze();
        let max = Tensor::<B, 1>::from_floats(max, device).unsqueeze();
        Self { min, max }
    }

    /// Normalizes the input image according to the housing dataset min/max.
    pub fn normalize(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        (input - self.min.clone()) / (self.max.clone() - self.min.clone())
    }

    /// Returns a new normalizer on the given device.
    pub fn to_device(&self, device: &B::Device) -> Self {
        Self {
            min: self.min.clone().to_device(device),
            max: self.max.clone().to_device(device),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RegressionBatcher<B: Backend> {
    normalizer: Normalizer<B>,
}

#[derive(Clone, Debug)]
pub struct RegressionBatch<B: Backend> {
    pub inputs: Tensor<B, 2>,
    pub targets: Tensor<B, 1>,
}

impl<B: Backend> RegressionBatcher<B> {
    pub fn new(device: B::Device, min_list: &Vec<f32>, max_list: &Vec<f32>) -> Self {
        Self {
            normalizer: Normalizer::new(&device, min_list.as_slice(), max_list.as_slice()),
        }
    }
}

impl<B: Backend> Batcher<B, PlainDataItem, RegressionBatch<B>> for RegressionBatcher<B> {
    fn batch(&self, items: Vec<PlainDataItem>, device: &B::Device) -> RegressionBatch<B> {
        let mut inputs: Vec<Tensor<B, 2>> = Vec::new();

        for item in items.iter() {
            let input_tensor = Tensor::<B, 1>::from_floats(item.params.as_slice(), device);

            inputs.push(input_tensor.unsqueeze());
        }

        let inputs = Tensor::cat(inputs, 0);
        let inputs = self.normalizer.to_device(device).normalize(inputs);

        let targets = items
            .iter()
            .map(|item| Tensor::<B, 1>::from_floats([item.target], device))
            .collect();

        let targets = Tensor::cat(targets, 0);

        RegressionBatch { inputs, targets }
    }
}
