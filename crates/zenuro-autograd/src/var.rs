use std::cell::Cell;
use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use zenuro_core::{DType, Device, Error, Result};
use zenuro_tensor::Tensor;

static NEXT_VAR_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|c| c.get())
}

/// Runs `f` with gradient graph recording disabled.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|c| c.set(self.0));
        }
    }
    let prev = GRAD_ENABLED.with(|c| {
        let old = c.get();
        c.set(false);
        old
    });
    let _guard = Guard(prev);
    f()
}

pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync>;

pub(crate) struct VarInner {
    pub(crate) id: usize,
    pub(crate) data: Tensor,
    pub(crate) grad: Option<Tensor>,
    pub(crate) requires_grad: bool,
    pub(crate) is_param: bool,
    pub(crate) parents: Vec<Var>,
    pub(crate) backward_fn: Option<BackwardFn>,
}

/// Differentiable node wrapping a `Tensor` in a dynamic computation graph.
#[derive(Clone)]
pub struct Var {
    pub(crate) inner: Arc<Mutex<VarInner>>,
}

impl Var {
    pub fn new(data: Tensor, requires_grad: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VarInner {
                id: NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed),
                data,
                grad: None,
                requires_grad,
                is_param: false,
                parents: Vec::new(),
                backward_fn: None,
            })),
        }
    }

    pub fn from_tensor(data: Tensor) -> Self {
        Self::new(data, false)
    }

    pub fn param(data: Tensor) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VarInner {
                id: NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed),
                data,
                grad: None,
                requires_grad: true,
                is_param: true,
                parents: Vec::new(),
                backward_fn: None,
            })),
        }
    }

    pub fn zeros(shape: &[usize], requires_grad: bool) -> Self {
        Self::new(Tensor::zeros(shape), requires_grad)
    }

    pub fn ones(shape: &[usize], requires_grad: bool) -> Self {
        Self::new(Tensor::ones(shape), requires_grad)
    }

    pub fn randn(shape: &[usize], seed: Option<u64>, requires_grad: bool) -> Self {
        Self::new(Tensor::randn(shape, seed), requires_grad)
    }

    pub fn from_custom_op<F>(data: Tensor, parents: Vec<Var>, backward_fn: F) -> Self
    where
        F: Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        Self::from_op(data, parents, Box::new(backward_fn))
    }

    pub(crate) fn from_op(data: Tensor, parents: Vec<Var>, backward_fn: BackwardFn) -> Self {
        let track = is_grad_enabled() && parents.iter().any(|p| p.requires_grad());
        if !track {
            return Self::new(data, false);
        }
        Self {
            inner: Arc::new(Mutex::new(VarInner {
                id: NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed),
                data,
                grad: None,
                requires_grad: true,
                is_param: false,
                parents,
                backward_fn: Some(backward_fn),
            })),
        }
    }

    pub fn id(&self) -> usize {
        self.inner.lock().unwrap().id
    }

    pub fn data(&self) -> Tensor {
        self.inner.lock().unwrap().data.clone()
    }

    pub fn set_data(&self, new_data: Tensor) -> Result<()> {
        let mut guard = self.inner.lock().unwrap();
        if guard.data.shape() != new_data.shape() {
            return Err(Error::ShapeMismatch {
                expected: guard.data.shape().to_vec(),
                got: new_data.shape().to_vec(),
            });
        }
        guard.data = new_data;
        Ok(())
    }

    pub fn move_to(&self, device: Device) -> Result<()> {
        let mut guard = self.inner.lock().unwrap();
        let moved = guard.data.to_device(device)?;
        guard.data = moved;
        Ok(())
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.inner.lock().unwrap().grad.clone()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.lock().unwrap().requires_grad
    }

    pub fn set_requires_grad(&self, req: bool) {
        self.inner.lock().unwrap().requires_grad = req;
    }

    pub fn is_param(&self) -> bool {
        self.inner.lock().unwrap().is_param
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.lock().unwrap().data.shape().to_vec()
    }

    pub fn ndim(&self) -> usize {
        self.inner.lock().unwrap().data.ndim()
    }

    pub fn numel(&self) -> usize {
        self.inner.lock().unwrap().data.numel()
    }

    pub fn dtype(&self) -> DType {
        self.inner.lock().unwrap().data.dtype()
    }

    pub fn device(&self) -> Device {
        self.inner.lock().unwrap().data.device()
    }

    pub fn item(&self) -> Result<f64> {
        self.inner.lock().unwrap().data.item()
    }

    pub fn zero_grad(&self) {
        self.inner.lock().unwrap().grad = None;
    }

    /// Returns a detached leaf `Var` sharing the current tensor value with `requires_grad = false`.
    pub fn detach(&self) -> Self {
        Self::new(self.data(), false)
    }

    pub(crate) fn accumulate_grad(&self, incoming: Tensor) -> Result<()> {
        let mut guard = self.inner.lock().unwrap();
        if !guard.requires_grad {
            return Ok(());
        }
        match &guard.grad {
            Some(existing) => {
                guard.grad = Some(existing.add(&incoming)?);
            }
            None => {
                guard.grad = Some(incoming);
            }
        }
        Ok(())
    }

    pub fn backward(&self) -> Result<()> {
        let data = self.data();
        if data.numel() != 1 {
            return Err(Error::ShapeMismatch {
                expected: vec![1],
                got: data.shape().to_vec(),
            });
        }
        let seed = Tensor::ones_like(&data);
        self.backward_with_grad(&seed)
    }

    pub fn backward_with_grad(&self, grad: &Tensor) -> Result<()> {
        let mut topo = Vec::new();
        let mut visited = HashSet::new();
        build_topo(self, &mut visited, &mut topo);

        self.accumulate_grad(grad.clone())?;

        for node in topo.into_iter().rev() {
            let (node_grad, parents, backward_fn_opt) = {
                let guard = node.inner.lock().unwrap();
                (
                    guard.grad.clone(),
                    guard.parents.clone(),
                    guard.backward_fn.is_some(),
                )
            };

            let Some(out_grad) = node_grad else {
                continue;
            };
            if !backward_fn_opt {
                continue;
            }

            let input_grads = {
                let guard = node.inner.lock().unwrap();
                let f = guard.backward_fn.as_ref().unwrap();
                f(&out_grad)?
            };

            for (parent, g_opt) in parents.into_iter().zip(input_grads) {
                if let Some(g) = g_opt {
                    if parent.requires_grad() {
                        parent.accumulate_grad(g)?;
                    }
                }
            }
        }

        Ok(())
    }
}

fn build_topo(node: &Var, visited: &mut HashSet<usize>, topo: &mut Vec<Var>) {
    let id = node.id();
    if !visited.insert(id) {
        return;
    }
    let parents = node.inner.lock().unwrap().parents.clone();
    for p in &parents {
        build_topo(p, visited, topo);
    }
    topo.push(node.clone());
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.inner.lock().unwrap();
        f.debug_struct("Var")
            .field("id", &guard.id)
            .field("shape", &guard.data.shape())
            .field("requires_grad", &guard.requires_grad)
            .field("is_param", &guard.is_param)
            .field("has_grad", &guard.grad.is_some())
            .finish()
    }
}
