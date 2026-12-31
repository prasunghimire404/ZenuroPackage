use zenuro_classic::{
    k_fold_cv_classifier, Classifier, Clusterer, DecisionTreeClassifier, GaussianNB, KMeans,
    KNNClassifier, LinearRegression, LogisticRegression, RandomForestClassifier, Regressor,
};
use zenuro_core::{Device, Result};
use zenuro_data::{train_test_split, DataFrame};
use zenuro_metrics::{accuracy, confusion_matrix, f1_score, r2_score};
use zenuro_preprocess::{ImputeStrategy, Pipeline, SimpleImputer, StandardScaler, Transformer};

fn main() -> Result<()> {
    let csv = "\
f1,f2,label,target
-2.1,-1.9,0,-4.0
-1.8,-2.2,0,-4.0
-2.4,-1.5,0,-3.9
-1.5,NA,0,-3.3
-2.0,-2.0,0,-4.0
-1.7,-1.6,0,-3.3
2.0,2.1,1,4.1
1.8,1.9,1,3.7
2.3,2.5,1,4.8
1.9,NA,1,3.9
2.2,1.8,1,4.0
2.5,2.4,1,4.9
";

    let df = DataFrame::from_csv_str(csv, "synthetic_csv")?;
    println!(
        "Loaded CSV {:?}, fingerprint={}",
        df.shape(),
        df.provenance().fingerprint
    );

    let (x_raw, y_cls) = df.to_xy(&["f1", "f2"], "label")?;
    let x_raw = x_raw.on(Device::Cpu)?;
    let y_cls = y_cls.on(Device::Cpu)?;
    let (_, y_reg) = df.to_xy(&["f1", "f2"], "target")?;
    let y_reg = y_reg.on(Device::Cpu)?;

    let (x_tr_raw, y_tr, x_te_raw, y_te) = train_test_split(&x_raw, &y_cls, 0.25, Some(42))?;

    let mut pipe = Pipeline::new()
        .add(SimpleImputer::new(ImputeStrategy::Mean))
        .add(StandardScaler::new());
    let x_tr = pipe.fit_transform(&x_tr_raw)?;
    let x_te = pipe.transform(&x_te_raw)?;

    let mut logreg = LogisticRegression::new(0.2, 200);
    logreg.fit(&x_tr, &y_tr)?;
    let preds = logreg.predict(&x_te)?;
    let y_true: Vec<usize> = y_te.as_slice().iter().map(|&v| v as usize).collect();
    println!(
        "LogisticRegression -> acc={:.3}, f1={:.3}, cm={:?}",
        accuracy(&y_true, &preds)?,
        f1_score(&y_true, &preds, 1)?,
        confusion_matrix(&y_true, &preds, 2)?
    );

    let x_clean = pipe.transform(&x_raw)?;
    let cv_scores = k_fold_cv_classifier(&x_clean, &y_cls, 3, Some(42), || {
        RandomForestClassifier::new(10).max_depth(3).seed(42)
    })?;
    println!("RandomForest 3-fold CV scores: {cv_scores:?}");

    let mut knn = KNNClassifier::new(3)?;
    knn.fit(&x_tr, &y_tr)?;
    println!("KNN score: {:.3}", knn.score(&x_te, &y_te)?);

    let mut dt = DecisionTreeClassifier::new().max_depth(3);
    dt.fit(&x_tr, &y_tr)?;
    println!("DecisionTree score: {:.3}", dt.score(&x_te, &y_te)?);

    let mut nb = GaussianNB::new();
    nb.fit(&x_tr, &y_tr)?;
    println!("GaussianNB score: {:.3}", nb.score(&x_te, &y_te)?);

    let mut km = KMeans::new(2)?.seed(42);
    let clusters = km.fit_predict(&x_clean)?;
    println!("KMeans clusters: {clusters:?}, inertia={:.3}", km.inertia);

    let mut lin = LinearRegression::default();
    lin.fit(&x_clean, &y_reg)?;
    let reg_preds = lin.predict(&x_clean)?;
    println!(
        "LinearRegression R2={:.4}",
        r2_score(y_reg.as_slice(), reg_preds.as_slice())?
    );

    Ok(())
}
