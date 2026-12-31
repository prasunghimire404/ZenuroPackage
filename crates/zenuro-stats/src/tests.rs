use crate::descriptive::{mean, variance};
use zenuro_core::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TestResult {
    pub statistic: f64,
    pub p_value: f64,
    pub df: f64,
}

pub fn t_test_one_sample(x: &[f64], pop_mean: f64) -> Result<TestResult> {
    if x.len() < 2 {
        return Err(Error::InvalidConfig(
            "one-sample t-test requires at least 2 observations".into(),
        ));
    }
    let m = mean(x)?;
    let var = variance(x, 1)?;
    let se = (var / (x.len() as f64)).sqrt();
    if se == 0.0 {
        return Err(Error::NumericalError(
            "zero standard error in one-sample t-test".into(),
        ));
    }
    let t = (m - pop_mean) / se;
    let df = (x.len() - 1) as f64;
    let p_value = two_sided_t_p_value(t, df);
    Ok(TestResult {
        statistic: t,
        p_value,
        df,
    })
}

/// Welch's two-sample t-test for independent samples with potentially unequal variances.
pub fn t_test_two_sample(x: &[f64], y: &[f64]) -> Result<TestResult> {
    if x.len() < 2 || y.len() < 2 {
        return Err(Error::InvalidConfig(
            "two-sample t-test requires at least 2 observations per group".into(),
        ));
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let vx = variance(x, 1)?;
    let vy = variance(y, 1)?;
    let nx = x.len() as f64;
    let ny = y.len() as f64;

    let sx = vx / nx;
    let sy = vy / ny;
    let se_sq = sx + sy;
    if se_sq == 0.0 {
        return Err(Error::NumericalError(
            "zero pooled variance in two-sample t-test".into(),
        ));
    }

    let t = (mx - my) / se_sq.sqrt();
    let df = (se_sq * se_sq) / ((sx * sx) / (nx - 1.0) + (sy * sy) / (ny - 1.0));
    let p_value = two_sided_t_p_value(t, df);
    Ok(TestResult {
        statistic: t,
        p_value,
        df,
    })
}

pub fn chi_square_gof(observed: &[f64], expected: &[f64]) -> Result<TestResult> {
    if observed.len() < 2 {
        return Err(Error::InvalidConfig(
            "chi-square goodness-of-fit requires at least 2 categories".into(),
        ));
    }
    if observed.len() != expected.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![observed.len()],
            got: vec![expected.len()],
        });
    }
    let mut chi2 = 0.0;
    for (&obs, &exp) in observed.iter().zip(expected.iter()) {
        if exp <= 0.0 {
            return Err(Error::NumericalError(
                "expected frequency in chi-square test must be > 0".into(),
            ));
        }
        let d = obs - exp;
        chi2 += (d * d) / exp;
    }
    let df = (observed.len() - 1) as f64;
    let p_value = regularized_gamma_q(df * 0.5, chi2 * 0.5);
    Ok(TestResult {
        statistic: chi2,
        p_value,
        df,
    })
}

fn two_sided_t_p_value(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    regularized_incomplete_beta(df * 0.5, 0.5, x).clamp(0.0, 1.0)
}

fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        return pi.ln() - (pi * z).sin().ln() - lgamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + (i as f64));
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3e-14;
    const FPMIN: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..200 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 3e-14 {
                break;
            }
        }
        1.0 - sum * (-x + a * x.ln() - lgamma(a)).exp()
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=200 {
            let i_f = i as f64;
            let an = -i_f * (i_f - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 3e-14 {
                break;
            }
        }
        ((-x + a * x.ln() - lgamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn t_tests_and_chi_square() {
        let sample = [5.1, 5.3, 4.9, 5.2, 5.0];
        let res = t_test_one_sample(&sample, 5.0).unwrap();
        assert!((res.statistic - 2.0_f64.sqrt()).abs() < 1e-10);
        assert!((res.p_value - 0.2302).abs() < 1e-3);

        let a = [10.0, 10.2, 9.8, 10.1, 9.9];
        let b = [14.0, 14.2, 13.8, 14.1, 13.9];
        let diff = t_test_two_sample(&a, &b).unwrap();
        assert!(diff.statistic < -20.0);
        assert!(diff.p_value < 1e-6);

        let chi = chi_square_gof(&[50.0, 50.0], &[50.0, 50.0]).unwrap();
        assert_eq!(chi.statistic, 0.0);
        assert!((chi.p_value - 1.0).abs() < 1e-12);

        let chi_skew = chi_square_gof(&[90.0, 10.0], &[50.0, 50.0]).unwrap();
        assert!((chi_skew.statistic - 64.0).abs() < 1e-10);
        assert!(chi_skew.p_value < 1e-10);
    }
}
