mod backward;
mod forward;
/// Input and output containers for the RWKV7 pretrain mix6 kernel.
pub mod io;
mod kernel;

use burn::tensor::{Tensor, TensorPrimitive};
use burn_cubecl::{
    CubeBackend,
    CubeElement,
    CubeRuntime,
    FloatElement,
    IntElement,
    element::BoolElement,
};

use crate::kernels::train::{
    layout::assert_linear_readable,
    time_mixer::mix6::io::{
        Mix6ForwardInputs,
        Mix6ForwardOutput,
        Mix6ForwardPrimitiveInputs,
        Mix6ForwardPrimitiveOutput,
    },
};

/// Backend primitive capability for the RWKV7 pretrain mix6 operation.
pub trait Mix6Backend: burn::tensor::backend::Backend {
    /// Runs the six-output time-mix primitive.
    fn fused_mix6(inputs: Mix6ForwardPrimitiveInputs<Self>) -> Mix6ForwardPrimitiveOutput<Self>;
}

/// Autodiff backend marker for the mix6 kernel.
pub trait AutodiffBackend: Mix6Backend + burn::tensor::backend::AutodiffBackend {}

impl<B> AutodiffBackend for B where B: Mix6Backend + burn::tensor::backend::AutodiffBackend {}

impl<R, F, I, BT> Mix6Backend for CubeBackend<R, F, I, BT>
where
    R: CubeRuntime,
    F: FloatElement + CubeElement,
    I: IntElement,
    BT: BoolElement,
{
    fn fused_mix6(inputs: Mix6ForwardPrimitiveInputs<Self>) -> Mix6ForwardPrimitiveOutput<Self> {
        assert_linear_readable("embedded_context", &inputs.embedded_context);
        assert_linear_readable("receptance_scale", &inputs.receptance_scale);
        assert_linear_readable("weight_decay_scale", &inputs.weight_decay_scale);
        assert_linear_readable("key_scale", &inputs.key_scale);
        assert_linear_readable("value_scale", &inputs.value_scale);
        assert_linear_readable("learning_rate_scale", &inputs.learning_rate_scale);
        assert_linear_readable("gate_scale", &inputs.gate_scale);

        forward::fused_mix6::<R, F, I, BT>(inputs)
    }
}

/// Runs the fused RWKV7 pretrain time-mix kernel.
///
/// `embedded_context` must be shaped `[batch_size, context_len, embedded_dim]`.
/// Each scale tensor must be shaped `[1, 1, embedded_dim]`.
///
/// For every token position the operation first computes the pretrain token-shift difference:
/// `previous = 0` for `time_index == 0`, otherwise the previous token from the same batch;
/// `token_shifted_diff = previous - current`. Each branch then computes
/// `current + token_shifted_diff * branch_scale`.
///
/// The custom path fuses the shift difference and six branch add/multiply expressions into one
/// multi-output kernel. It shares the current token, previous token, and difference values across
/// the six branch writes while keeping each scale broadcast as embedded-dimension index math.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu",
    feature = "webgpu"
))]
pub fn mix6_custom<B: Mix6Backend>(inputs: Mix6ForwardInputs<B>) -> Mix6ForwardOutput<B> {
    inputs.check().unwrap();
    let output = B::fused_mix6(inputs.to_primitive());

    Mix6ForwardOutput {
        receptance_input: Tensor::from_primitive(TensorPrimitive::Float(output.receptance_input)),
        weight_decay_input: Tensor::from_primitive(TensorPrimitive::Float(
            output.weight_decay_input,
        )),
        key_input: Tensor::from_primitive(TensorPrimitive::Float(output.key_input)),
        value_input: Tensor::from_primitive(TensorPrimitive::Float(output.value_input)),
        learning_rate_input: Tensor::from_primitive(TensorPrimitive::Float(
            output.learning_rate_input,
        )),
        gate_input: Tensor::from_primitive(TensorPrimitive::Float(output.gate_input)),
    }
}

#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu",
    feature = "webgpu"
)))]
/// CPU-only fallback that keeps unit tests on the Burn reference semantics.
pub fn mix6_custom<B: Mix6Backend>(inputs: Mix6ForwardInputs<B>) -> Mix6ForwardOutput<B> {
    inputs.check().unwrap();
    mix6_reference(inputs)
}

/// Computes RWKV7 pretrain mix6 with regular Burn tensor operations.
///
/// This is the semantic reference for correctness and gradient tests. Burn fusion may simplify
/// parts of the generic graph, while the custom path exposes explicit cross-output sharing.
pub fn mix6_reference<B: Mix6Backend>(inputs: Mix6ForwardInputs<B>) -> Mix6ForwardOutput<B> {
    let [batch_size, context_len, embedded_dim] = inputs.embedded_context.dims();

    if context_len == 0 {
        return Mix6ForwardOutput {
            receptance_input: inputs.embedded_context.clone(),
            weight_decay_input: inputs.embedded_context.clone(),
            key_input: inputs.embedded_context.clone(),
            value_input: inputs.embedded_context.clone(),
            learning_rate_input: inputs.embedded_context.clone(),
            gate_input: inputs.embedded_context,
        };
    }

    let device = inputs.embedded_context.device();
    let zero = Tensor::<B, 3>::zeros([batch_size, 1, embedded_dim], &device);
    let shifted = if context_len == 1 {
        zero
    } else {
        Tensor::cat(
            vec![
                zero,
                inputs.embedded_context.clone().slice([
                    0..batch_size,
                    0..(context_len - 1),
                    0..embedded_dim,
                ]),
            ],
            1,
        )
    };
    let token_shifted_diff = shifted - inputs.embedded_context.clone();

    Mix6ForwardOutput {
        receptance_input: inputs.embedded_context.clone()
            + token_shifted_diff.clone() * inputs.receptance_scale,
        weight_decay_input: inputs.embedded_context.clone()
            + token_shifted_diff.clone() * inputs.weight_decay_scale,
        key_input: inputs.embedded_context.clone() + token_shifted_diff.clone() * inputs.key_scale,
        value_input: inputs.embedded_context.clone()
            + token_shifted_diff.clone() * inputs.value_scale,
        learning_rate_input: inputs.embedded_context.clone()
            + token_shifted_diff.clone() * inputs.learning_rate_scale,
        gate_input: inputs.embedded_context + token_shifted_diff * inputs.gate_scale,
    }
}

/// Convenience wrapper for the fused pretrain mix6 path.
pub fn mix6<B: Mix6Backend>(
    embedded_context: Tensor<B, 3>,
    receptance_scale: Tensor<B, 3>,
    weight_decay_scale: Tensor<B, 3>,
    key_scale: Tensor<B, 3>,
    value_scale: Tensor<B, 3>,
    learning_rate_scale: Tensor<B, 3>,
    gate_scale: Tensor<B, 3>,
) -> Mix6ForwardOutput<B> {
    mix6_custom(Mix6ForwardInputs {
        embedded_context,
        receptance_scale,
        weight_decay_scale,
        key_scale,
        value_scale,
        learning_rate_scale,
        gate_scale,
    })
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Distribution, Tensor};

    use crate::{
        kernels::train::time_mixer::mix6::{
            Mix6Backend,
            io::{Mix6ForwardInputs, Mix6ForwardOutput},
            mix6_custom,
            mix6_reference,
        },
        test_utils::{
            backend::{TestAutodiffBackend, TestAutodiffDevice, TestBackend, TestDevice},
            numeric::{NumericTolerance, assert_tensor_close},
        },
    };

    const TOLERANCE: NumericTolerance = NumericTolerance::new(1.0e-5, 1.0e-5, 0.999999);

    #[test]
    fn forward() {
        let device: TestDevice = Default::default();
        let inputs = Mix6ForwardInputs {
            embedded_context: Tensor::<TestBackend, 3>::random(
                [2, 4, 16],
                Distribution::Default,
                &device,
            ),
            receptance_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
            weight_decay_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
            key_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
            value_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
            learning_rate_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
            gate_scale: Tensor::random([1, 1, 16], Distribution::Default, &device),
        };

        let reference = mix6_reference(inputs.clone());
        let custom = mix6_custom(inputs);

        assert_mix6_output_close("forward", custom, reference);
    }

    #[test]
    fn backward() {
        let device: TestAutodiffDevice = Default::default();
        let embedded_context =
            Tensor::<TestAutodiffBackend, 3>::random([2, 4, 16], Distribution::Default, &device)
                .require_grad();
        let receptance_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();
        let weight_decay_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();
        let key_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();
        let value_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();
        let learning_rate_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();
        let gate_scale =
            Tensor::<TestAutodiffBackend, 3>::random([1, 1, 16], Distribution::Default, &device)
                .require_grad();

        let reference = mix6_loss(mix6_reference(Mix6ForwardInputs {
            embedded_context: embedded_context.clone(),
            receptance_scale: receptance_scale.clone(),
            weight_decay_scale: weight_decay_scale.clone(),
            key_scale: key_scale.clone(),
            value_scale: value_scale.clone(),
            learning_rate_scale: learning_rate_scale.clone(),
            gate_scale: gate_scale.clone(),
        }));
        let mut gradients = reference.backward();
        let embedded_context_grad_ref = embedded_context.grad_remove(&mut gradients).unwrap();
        let receptance_scale_grad_ref = receptance_scale.grad_remove(&mut gradients).unwrap();
        let weight_decay_scale_grad_ref = weight_decay_scale.grad_remove(&mut gradients).unwrap();
        let key_scale_grad_ref = key_scale.grad_remove(&mut gradients).unwrap();
        let value_scale_grad_ref = value_scale.grad_remove(&mut gradients).unwrap();
        let learning_rate_scale_grad_ref = learning_rate_scale.grad_remove(&mut gradients).unwrap();
        let gate_scale_grad_ref = gate_scale.grad_remove(&mut gradients).unwrap();

        let embedded_context_custom = embedded_context.detach().require_grad();
        let receptance_scale_custom = receptance_scale.detach().require_grad();
        let weight_decay_scale_custom = weight_decay_scale.detach().require_grad();
        let key_scale_custom = key_scale.detach().require_grad();
        let value_scale_custom = value_scale.detach().require_grad();
        let learning_rate_scale_custom = learning_rate_scale.detach().require_grad();
        let gate_scale_custom = gate_scale.detach().require_grad();
        let custom = mix6_loss(mix6_custom(Mix6ForwardInputs {
            embedded_context: embedded_context_custom.clone(),
            receptance_scale: receptance_scale_custom.clone(),
            weight_decay_scale: weight_decay_scale_custom.clone(),
            key_scale: key_scale_custom.clone(),
            value_scale: value_scale_custom.clone(),
            learning_rate_scale: learning_rate_scale_custom.clone(),
            gate_scale: gate_scale_custom.clone(),
        }));
        let mut gradients = custom.backward();
        let embedded_context_grad_custom =
            embedded_context_custom.grad_remove(&mut gradients).unwrap();
        let receptance_scale_grad_custom =
            receptance_scale_custom.grad_remove(&mut gradients).unwrap();
        let weight_decay_scale_grad_custom = weight_decay_scale_custom
            .grad_remove(&mut gradients)
            .unwrap();
        let key_scale_grad_custom = key_scale_custom.grad_remove(&mut gradients).unwrap();
        let value_scale_grad_custom = value_scale_custom.grad_remove(&mut gradients).unwrap();
        let learning_rate_scale_grad_custom = learning_rate_scale_custom
            .grad_remove(&mut gradients)
            .unwrap();
        let gate_scale_grad_custom = gate_scale_custom.grad_remove(&mut gradients).unwrap();

        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/embedded_context",
            embedded_context_grad_custom,
            embedded_context_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/receptance_scale",
            receptance_scale_grad_custom,
            receptance_scale_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/weight_decay_scale",
            weight_decay_scale_grad_custom,
            weight_decay_scale_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/key_scale",
            key_scale_grad_custom,
            key_scale_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/value_scale",
            value_scale_grad_custom,
            value_scale_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/learning_rate_scale",
            learning_rate_scale_grad_custom,
            learning_rate_scale_grad_ref,
            TOLERANCE,
        );
        assert_tensor_close(
            "kernels/train/time_mixer/mix6/backward/gate_scale",
            gate_scale_grad_custom,
            gate_scale_grad_ref,
            TOLERANCE,
        );
    }

    fn mix6_loss<B: Mix6Backend>(output: Mix6ForwardOutput<B>) -> Tensor<B, 1> {
        (output.receptance_input * 0.11
            + output.weight_decay_input * -0.23
            + output.key_input * 0.37
            + output.value_input * -0.41
            + output.learning_rate_input * 0.53
            + output.gate_input * -0.67)
            .sum()
    }

    fn assert_mix6_output_close<B: Mix6Backend>(
        label: &str,
        custom: Mix6ForwardOutput<B>,
        reference: Mix6ForwardOutput<B>,
    ) {
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/receptance"),
            custom.receptance_input,
            reference.receptance_input,
            TOLERANCE,
        );
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/weight_decay"),
            custom.weight_decay_input,
            reference.weight_decay_input,
            TOLERANCE,
        );
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/key"),
            custom.key_input,
            reference.key_input,
            TOLERANCE,
        );
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/value"),
            custom.value_input,
            reference.value_input,
            TOLERANCE,
        );
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/learning_rate"),
            custom.learning_rate_input,
            reference.learning_rate_input,
            TOLERANCE,
        );
        assert_tensor_close(
            &format!("kernels/train/time_mixer/mix6/{label}/gate"),
            custom.gate_input,
            reference.gate_input,
            TOLERANCE,
        );
    }
}
