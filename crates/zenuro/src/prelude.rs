use zenuro_core::Result as CoreResult;

pub fn tensor(data: &[f64], shape: &[usize]) -> CoreResult<Tensor> {
    Tensor::from_slice(data, shape)
}

#[cfg(feature = "nn")]
pub use zenuro_autograd::{no_grad, Var};
#[cfg(feature = "classic")]
pub use zenuro_classic::{
    k_fold_cv_classifier, k_fold_cv_regressor, Classifier, Clusterer, DecisionTreeClassifier,
    GaussianNB, KMeans, KNNClassifier, KNNRegressor, LinearRegression, LinearSolver,
    LogisticRegression, RandomForestClassifier, Regressor,
};
pub use zenuro_core::{DType, Device, Error, Result, RunConfig, Tolerance};
#[cfg(feature = "data")]
pub use zenuro_data::{
    detect_format, train_test_split, train_val_test_split, DataError, DataFrame, DataLoader,
    DataSource, Dataset, DatasetProvenance, DecodedData, FormatKind, FormatReader, FormatRegistry,
    IterableDataset, JsonlIterableDataset, Limits, ScaleOffset, SplitData, TableDataset,
    TensorDataset, Transform,
};
#[cfg(feature = "extras")]
pub use zenuro_dist::{allreduce_average_grads, DataParallelTrainer};
#[cfg(feature = "gpu")]
pub use zenuro_gpu::{Backend, CpuBackend, GpuBuffer, WgpuBackend};
#[cfg(feature = "io")]
pub use zenuro_infer::{encode_onnx_mlp, OnnxModel, Predictor, SUPPORTED_ONNX_OPS};
#[cfg(feature = "io")]
pub use zenuro_io::{
    load_bundle, load_module_from_checkpoint, save_bundle, save_checkpoint, CheckpointMetadata,
};
#[cfg(feature = "nn")]
pub use zenuro_loss::{
    bce_loss, bce_with_logits_loss, cross_entropy_loss, huber_loss, mae_loss, mse_loss,
};
#[cfg(feature = "classic")]
pub use zenuro_metrics::{
    accuracy, confusion_matrix, f1_score, mae, mse, precision, r2_score, recall, rmse, roc_auc,
};
#[cfg(feature = "prod")]
pub use zenuro_monitor::{FeatureBaseline, MetricsRecorder};
#[cfg(feature = "extras")]
pub use zenuro_nlp::{encode_padded_batch, TextGenerator, TextPipeline};
#[cfg(feature = "nn")]
pub use zenuro_nn::{
    Dropout, Embedding, Linear, Module, ReLU, Sequential, Sigmoid, Softmax, Tanh, GELU,
};
#[cfg(feature = "nn")]
pub use zenuro_optim::{
    clip_grad_norm, clip_grad_value, Adam, AdamW, CosineAnnealingLR, LrScheduler, Optimizer,
    StepLR, WarmupLR, SGD,
};
#[cfg(feature = "extras")]
pub use zenuro_plot::{
    plot_bar_chart, plot_confusion_matrix, plot_dual_histogram, plot_grouped_bar_chart,
    plot_loss_curves, plot_metric_series, plot_roc_curve,
};
#[cfg(feature = "data")]
pub use zenuro_preprocess::{
    ImputeStrategy, LabelEncoder, MinMaxScaler, OneHotEncoder, Pipeline, SimpleImputer,
    StandardScaler, Transformer,
};
#[cfg(feature = "extras")]
pub use zenuro_quant::{
    quantize_int4, quantize_int8, quantize_int8_per_channel, QuantizedInt4Tensor, QuantizedLinear,
    QuantizedPerChannel, QuantizedTensor,
};
#[cfg(feature = "prod")]
pub use zenuro_registry::{ModelLineage, ModelRegistry, ModelStage};
#[cfg(feature = "prod")]
pub use zenuro_serve::{build_router, serve, serve_with_shutdown, AppState, ServeConfig};
pub use zenuro_tensor::{available_devices, cat, stack, Slice, Tensor};
#[cfg(feature = "transformer")]
pub use zenuro_tokenizer::{ByteTokenizer, CharTokenizer, Tokenizer};
#[cfg(feature = "prod")]
pub use zenuro_track::FileTracker;
#[cfg(feature = "nn")]
pub use zenuro_train::{predict, EpochMetrics, Loss, TrainHistory, Trainer};
#[cfg(feature = "transformer")]
pub use zenuro_transformer::{
    causal_mask, sample_next_token, scaled_dot_product_attention, FeedForward, KvCache,
    LayerKvCache, LayerNorm, MultiHeadAttention, PositionalEncoding, SamplingStrategy,
    SmallLanguageModel, TransformerBlock, TransformerConfig,
};
#[cfg(feature = "extras")]
pub use zenuro_vision::{
    image_bytes_to_chw, load_image_chw, AvgPool2d, BatchNorm2d, Conv2d, Flatten, MaxPool2d,
};

#[cfg(all(test, feature = "nn"))]
mod tests {
    use crate::prelude::*;

    #[test]
    fn python_simple_training_workflow() {
        let x = tensor(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]).unwrap();
        let y = tensor(&[0.0, 1.0, 1.0, 0.0], &[4, 1]).unwrap();

        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 8, 101).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(8, 1, 102).unwrap())
            .add(Sigmoid);

        let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
            .epochs(350)
            .seed(42)
            .fit(&x, &y)
            .unwrap();

        assert!(*history.train_losses.last().unwrap() < 1e-3);
        let preds = predict(&mut model, &x).unwrap();
        assert!(preds.get(&[0, 0]).unwrap() < 0.05);
        assert!(preds.get(&[1, 0]).unwrap() > 0.95);
    }
}
