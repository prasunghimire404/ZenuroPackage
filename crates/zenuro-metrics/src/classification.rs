use zenuro_core::{Error, Result};

fn check_same_non_empty(y_true: &[usize], y_pred: &[usize]) -> Result<usize> {
    if y_true.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if y_true.len() != y_pred.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![y_true.len()],
            got: vec![y_pred.len()],
        });
    }
    Ok(y_true.len())
}

pub fn accuracy(y_true: &[usize], y_pred: &[usize]) -> Result<f64> {
    let n = check_same_non_empty(y_true, y_pred)?;
    let correct = y_true
        .iter()
        .zip(y_pred.iter())
        .filter(|&(t, p)| t == p)
        .count();
    Ok((correct as f64) / (n as f64))
}

/// Returns a `num_classes x num_classes` matrix where `cm[true_class][pred_class]` is the count.
pub fn confusion_matrix(
    y_true: &[usize],
    y_pred: &[usize],
    num_classes: usize,
) -> Result<Vec<Vec<usize>>> {
    check_same_non_empty(y_true, y_pred)?;
    if num_classes == 0 {
        return Err(Error::InvalidConfig(
            "num_classes must be greater than 0".into(),
        ));
    }

    let mut cm = vec![vec![0usize; num_classes]; num_classes];
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        if t >= num_classes {
            return Err(Error::OutOfBounds {
                index: t,
                len: num_classes,
            });
        }
        if p >= num_classes {
            return Err(Error::OutOfBounds {
                index: p,
                len: num_classes,
            });
        }
        cm[t][p] += 1;
    }
    Ok(cm)
}

pub fn precision(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let mut tp = 0usize;
    let mut fp = 0usize;
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        if p == positive_class {
            if t == positive_class {
                tp += 1;
            } else {
                fp += 1;
            }
        }
    }
    if tp + fp == 0 {
        return Ok(0.0);
    }
    Ok((tp as f64) / ((tp + fp) as f64))
}

pub fn recall(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64> {
    check_same_non_empty(y_true, y_pred)?;
    let mut tp = 0usize;
    let mut fn_ = 0usize;
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        if t == positive_class {
            if p == positive_class {
                tp += 1;
            } else {
                fn_ += 1;
            }
        }
    }
    if tp + fn_ == 0 {
        return Ok(0.0);
    }
    Ok((tp as f64) / ((tp + fn_) as f64))
}

pub fn f1_score(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64> {
    let p = precision(y_true, y_pred, positive_class)?;
    let r = recall(y_true, y_pred, positive_class)?;
    if p + r == 0.0 {
        return Ok(0.0);
    }
    Ok(2.0 * p * r / (p + r))
}

/// Computes binary ROC-AUC using the trapezoidal rule over sorted score thresholds.
pub fn roc_auc(y_true: &[usize], y_scores: &[f64]) -> Result<f64> {
    if y_true.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if y_true.len() != y_scores.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![y_true.len()],
            got: vec![y_scores.len()],
        });
    }

    let mut pairs: Vec<(f64, usize)> = y_scores
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    for &(_, t) in &pairs {
        if t > 1 {
            return Err(Error::InvalidConfig(
                "roc_auc requires binary labels 0 and 1".into(),
            ));
        }
    }

    let pos_total = pairs.iter().filter(|&&(_, y)| y == 1).count();
    let neg_total = pairs.len() - pos_total;
    if pos_total == 0 || neg_total == 0 {
        return Err(Error::NumericalError(
            "roc_auc requires both positive and negative samples".into(),
        ));
    }

    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut prev_tp = 0.0;
    let mut prev_fp = 0.0;
    let mut auc = 0.0;

    let mut i = 0;
    while i < pairs.len() {
        let score = pairs[i].0;
        while i < pairs.len() && pairs[i].0 == score {
            if pairs[i].1 == 1 {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            i += 1;
        }
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5;
        prev_tp = tp;
        prev_fp = fp;
    }

    Ok(auc / ((pos_total * neg_total) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Tolerance;

    #[test]
    fn classification_metrics_match_hand_computed() {
        let y_true = [1, 0, 1, 1, 0, 1, 0, 0];
        let y_pred = [1, 0, 1, 0, 0, 1, 1, 0];
        let tol = Tolerance::F64_DEFAULT;

        // TP=3, TN=3, FP=1, FN=1 => acc=0.75, prec=0.75, rec=0.75, f1=0.75
        assert!(tol.is_close(accuracy(&y_true, &y_pred).unwrap(), 0.75));
        assert!(tol.is_close(precision(&y_true, &y_pred, 1).unwrap(), 0.75));
        assert!(tol.is_close(recall(&y_true, &y_pred, 1).unwrap(), 0.75));
        assert!(tol.is_close(f1_score(&y_true, &y_pred, 1).unwrap(), 0.75));

        let cm = confusion_matrix(&y_true, &y_pred, 2).unwrap();
        assert_eq!(cm, vec![vec![3, 1], vec![1, 3]]);
    }

    #[test]
    fn roc_auc_matches_hand_computed() {
        let y_true = [0, 0, 1, 1];
        let y_scores = [0.1, 0.4, 0.35, 0.8];
        // Ordered by score: (0.8,1), (0.4,0), (0.35,1), (0.1,0) -> AUC = 0.75
        let auc = roc_auc(&y_true, &y_scores).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(auc, 0.75));

        let perfect_auc = roc_auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(perfect_auc, 1.0));
    }
}
