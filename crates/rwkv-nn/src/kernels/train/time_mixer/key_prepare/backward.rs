#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu",
    feature = "webgpu"
)))]
mod fallback {
    use burn::{
        backend::autodiff::{Autodiff, checkpoint::strategy::CheckpointStrategy},
        tensor::{Tensor, TensorPrimitive, ops::FloatTensor},
    };

    use crate::kernels::train::time_mixer::key_prepare::{
        KeyPrepareBackend,
        io::{
            KeyPrepareForwardInputs,
            KeyPrepareForwardPrimitiveInputs,
            KeyPrepareForwardPrimitiveOutput,
        },
        key_prepare_reference,
    };

    impl<B, C> KeyPrepareBackend for Autodiff<B, C>
    where
        B: KeyPrepareBackend,
        C: CheckpointStrategy,
    {
        fn fused_key_prepare(
            inputs: KeyPrepareForwardPrimitiveInputs<Self>,
        ) -> KeyPrepareForwardPrimitiveOutput<Self> {
            let KeyPrepareForwardPrimitiveInputs {
                key,
                key_removal,
                learning_rate,
                key_replacement,
                head_size,
            } = inputs;

            key_prepare_reference(KeyPrepareForwardInputs {
                key: from_float(key),
                key_removal: from_float(key_removal),
                learning_rate: from_float(learning_rate),
                key_replacement: from_float(key_replacement),
                head_size,
            })
            .to_primitive()
        }
    }

    fn from_float<B, const D: usize>(tensor: FloatTensor<B>) -> Tensor<B, D>
    where
        B: burn::tensor::backend::Backend,
    {
        Tensor::from_primitive(TensorPrimitive::Float(tensor))
    }
}

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu",
    feature = "webgpu"
))]
mod cube_impl {
    use burn::{
        backend::autodiff::{
            Autodiff,
            checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        tensor::{Shape, ops::FloatTensor},
    };
    use burn_cubecl::{
        CubeBackend,
        CubeElement,
        CubeRuntime,
        FloatElement,
        IntElement,
        cubecl::{CubeDim, calculate_cube_count_elemwise, prelude::*},
        element::BoolElement,
        ops::numeric::{empty_device, zeros_client},
        tensor::CubeTensor,
    };

    use crate::kernels::train::{
        layout::assert_linear_readable,
        time_mixer::key_prepare::{
            KeyPrepareBackend,
            forward,
            io::{KeyPrepareForwardPrimitiveInputs, KeyPrepareForwardPrimitiveOutput},
            kernel::{
                KeyPrepareBackwardFinalizeInputsLaunch,
                KeyPrepareBackwardFinalizeOutputsLaunch,
                KeyPrepareBranchBackwardInputsLaunch,
                KeyPrepareBranchBackwardOutputsLaunch,
                key_prepare_backward_finalize_kernel,
                key_prepare_branch_backward_kernel,
            },
        },
    };

    impl<R, F, I, BT, C> KeyPrepareBackend for Autodiff<CubeBackend<R, F, I, BT>, C>
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
        C: CheckpointStrategy,
    {
        fn fused_key_prepare(
            inputs: KeyPrepareForwardPrimitiveInputs<Self>,
        ) -> KeyPrepareForwardPrimitiveOutput<Self> {
            let KeyPrepareForwardPrimitiveInputs {
                key,
                key_removal,
                learning_rate,
                key_replacement,
                head_size,
            } = inputs;

            assert_linear_readable("key", &key.primitive);
            assert_linear_readable("key_removal", &key_removal.primitive);
            assert_linear_readable("learning_rate", &learning_rate.primitive);
            assert_linear_readable("key_replacement", &key_replacement.primitive);

            let key_primitive = key.primitive.clone();
            let key_removal_primitive = key_removal.primitive.clone();
            let learning_rate_primitive = learning_rate.primitive.clone();
            let key_replacement_primitive = key_replacement.primitive.clone();
            let output =
                forward::fused_key_prepare::<R, F, I, BT>(KeyPrepareForwardPrimitiveInputs {
                    key: key_primitive.clone(),
                    key_removal: key_removal_primitive.clone(),
                    learning_rate: learning_rate_primitive.clone(),
                    key_replacement: key_replacement_primitive.clone(),
                    head_size,
                });

            KeyPrepareForwardPrimitiveOutput {
                replacement_key: finish_branch::<R, F, I, BT, C>(
                    output.replacement_key,
                    [&key, &key_removal, &learning_rate, &key_replacement],
                    KeyPrepareBackwardState {
                        key: key_primitive.clone(),
                        key_removal: key_removal_primitive.clone(),
                        learning_rate: learning_rate_primitive.clone(),
                        key_replacement: key_replacement_primitive.clone(),
                        head_size,
                        branch_index: 0,
                    },
                ),
                removal_key_normalized: finish_branch::<R, F, I, BT, C>(
                    output.removal_key_normalized,
                    [&key, &key_removal, &learning_rate, &key_replacement],
                    KeyPrepareBackwardState {
                        key: key_primitive.clone(),
                        key_removal: key_removal_primitive.clone(),
                        learning_rate: learning_rate_primitive.clone(),
                        key_replacement: key_replacement_primitive.clone(),
                        head_size,
                        branch_index: 1,
                    },
                ),
                replacement: finish_branch::<R, F, I, BT, C>(
                    output.replacement,
                    [&key, &key_removal, &learning_rate, &key_replacement],
                    KeyPrepareBackwardState {
                        key: key_primitive,
                        key_removal: key_removal_primitive,
                        learning_rate: learning_rate_primitive,
                        key_replacement: key_replacement_primitive,
                        head_size,
                        branch_index: 2,
                    },
                ),
            }
        }
    }

    #[derive(Debug)]
    struct KeyPrepareBackward;

    impl<R, F, I, BT> Backward<CubeBackend<R, F, I, BT>, 4> for KeyPrepareBackward
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
    {
        type State = KeyPrepareBackwardState<CubeBackend<R, F, I, BT>>;

        fn backward(
            self,
            ops: Ops<Self::State, 4>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [
                node_key,
                node_key_removal,
                node_learning_rate,
                node_key_replacement,
            ] = ops.parents;
            let output_grad = grads.consume::<CubeBackend<R, F, I, BT>>(&ops.node);
            let grads_out = key_prepare_backward::<R, F, I, BT>(output_grad, ops.state);

            if let Some(node) = node_key {
                grads.register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.key_grad);
            }
            if let Some(node) = node_key_removal {
                grads.register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.key_removal_grad);
            }
            if let Some(node) = node_learning_rate {
                grads.register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.learning_rate_grad);
            }
            if let Some(node) = node_key_replacement {
                grads.register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.key_replacement_grad);
            }
        }
    }

    #[derive(Debug, Clone)]
    struct KeyPrepareBackwardState<B: burn::tensor::backend::Backend> {
        key: FloatTensor<B>,
        key_removal: FloatTensor<B>,
        learning_rate: FloatTensor<B>,
        key_replacement: FloatTensor<B>,
        head_size: usize,
        branch_index: usize,
    }

    struct KeyPrepareBackwardOutput<B: burn::tensor::backend::Backend> {
        key_grad: FloatTensor<B>,
        key_removal_grad: FloatTensor<B>,
        learning_rate_grad: FloatTensor<B>,
        key_replacement_grad: FloatTensor<B>,
    }

    fn finish_branch<R, F, I, BT, C>(
        output: FloatTensor<CubeBackend<R, F, I, BT>>,
        parents: [&FloatTensor<Autodiff<CubeBackend<R, F, I, BT>, C>>; 4],
        state: KeyPrepareBackwardState<CubeBackend<R, F, I, BT>>,
    ) -> FloatTensor<Autodiff<CubeBackend<R, F, I, BT>, C>>
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
        C: CheckpointStrategy,
    {
        let [key, key_removal, learning_rate, key_replacement] = parents;

        match KeyPrepareBackward
            .prepare::<C>([
                key.node.clone(),
                key_removal.node.clone(),
                learning_rate.node.clone(),
                key_replacement.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => prep.finish(state, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }

    fn key_prepare_backward<R, F, I, BT>(
        output_grad: CubeTensor<R>,
        state: KeyPrepareBackwardState<CubeBackend<R, F, I, BT>>,
    ) -> KeyPrepareBackwardOutput<CubeBackend<R, F, I, BT>>
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
    {
        let KeyPrepareBackwardState {
            key,
            key_removal,
            learning_rate,
            key_replacement,
            head_size,
            branch_index,
        } = state;
        let shape = key.meta.shape().clone();
        let [batch_size, context_len, embedded_dim] = shape.dims();
        let num_elements = shape.num_elements();
        let bt_len = batch_size * context_len;
        let client = key.client.clone();
        let device = key.device.clone();
        let scale_shape = Shape::new([embedded_dim]);
        let key_grad = empty_device::<R, F>(client.clone(), device.clone(), shape.clone());
        let learning_rate_grad =
            empty_device::<R, F>(client.clone(), device.clone(), shape.clone());
        let key_removal_grad = zeros_client::<R>(
            client.clone(),
            device.clone(),
            scale_shape.clone(),
            key_removal.dtype,
        );
        let key_replacement_grad = zeros_client::<R>(
            client.clone(),
            device.clone(),
            scale_shape.clone(),
            key_replacement.dtype,
        );

        if num_elements == 0 {
            return KeyPrepareBackwardOutput {
                key_grad,
                key_removal_grad,
                learning_rate_grad,
                key_replacement_grad,
            };
        }

        let partial_key_removal_grad =
            empty_device::<R, F>(client.clone(), device.clone(), shape.clone());
        let partial_key_replacement_grad =
            empty_device::<R, F>(client.clone(), device.clone(), shape);
        let cube_dim = CubeDim::new(&client, num_elements);
        let cube_count = calculate_cube_count_elemwise(&client, num_elements, cube_dim);
        let partial_address_type = max_address_type(&[
            &output_grad,
            &key,
            &key_removal,
            &learning_rate,
            &key_replacement,
            &key_grad,
            &partial_key_removal_grad,
            &learning_rate_grad,
            &partial_key_replacement_grad,
        ]);
        let head_mask = if head_size > 1 && head_size.is_power_of_two() {
            head_size - 1
        } else {
            0
        };

        // Each launch handles one real output branch. Scale gradients are written as per-token
        // partials and reduced in a separate finalize kernel, avoiding any `[3, B, T, D]` grad
        // packing in the autodiff graph.
        // SAFETY: The public contract checks shape/dtype/device, and the autodiff entrypoint checks
        // contiguity. The branch kernel bounds-checks `num_elements`.
        unsafe {
            key_prepare_branch_backward_kernel::launch_unchecked::<F, R>(
                &client,
                cube_count,
                cube_dim,
                partial_address_type,
                KeyPrepareBranchBackwardInputsLaunch::new(
                    output_grad.into_linear_view(),
                    key.into_linear_view_like(&key_grad),
                    key_removal.into_linear_view(),
                    learning_rate.into_linear_view_like(&learning_rate_grad),
                    key_replacement.into_linear_view(),
                ),
                KeyPrepareBranchBackwardOutputsLaunch::new(
                    key_grad.clone().into_linear_view(),
                    partial_key_removal_grad.clone().into_linear_view(),
                    learning_rate_grad.clone().into_linear_view(),
                    partial_key_replacement_grad.clone().into_linear_view(),
                ),
                embedded_dim,
                head_size,
                head_mask,
                num_elements,
                branch_index,
            );
        }

        let finalize_cube_dim = CubeDim::new(&client, embedded_dim);
        let finalize_cube_count =
            calculate_cube_count_elemwise(&client, embedded_dim, finalize_cube_dim);
        let finalize_address_type = max_address_type(&[
            &partial_key_removal_grad,
            &partial_key_replacement_grad,
            &key_removal_grad,
            &key_replacement_grad,
        ]);

        // SAFETY: Partial buffers are shaped `[batch_size, context_len, embedded_dim]`; the
        // finalize kernel reduces the `batch_size * context_len` rows for each embedded index.
        unsafe {
            key_prepare_backward_finalize_kernel::launch_unchecked::<F, R>(
                &client,
                finalize_cube_count,
                finalize_cube_dim,
                finalize_address_type,
                KeyPrepareBackwardFinalizeInputsLaunch::new(
                    partial_key_removal_grad.into_linear_view(),
                    partial_key_replacement_grad.into_linear_view(),
                ),
                KeyPrepareBackwardFinalizeOutputsLaunch::new(
                    key_removal_grad.clone().into_linear_view(),
                    key_replacement_grad.clone().into_linear_view(),
                ),
                embedded_dim,
                bt_len,
            );
        }

        KeyPrepareBackwardOutput {
            key_grad,
            key_removal_grad,
            learning_rate_grad,
            key_replacement_grad,
        }
    }

    fn max_address_type<R: CubeRuntime>(tensors: &[&CubeTensor<R>]) -> AddressType {
        tensors
            .iter()
            .map(|tensor| tensor.required_address_type())
            .max()
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod structural_tests {
    #[test]
    fn no_graph_live_stacked_output() {
        let source = include_str!("backward.rs");
        let forbidden = [
            concat!("fused_key_prepare_", "stacked"),
            concat!("key_prepare_", "stacked_forward::<"),
            concat!("KeyPrepare", "StackedForwardOutputLaunch"),
        ];

        for pattern in forbidden {
            assert!(
                !source.contains(pattern),
                "key_prepare autodiff backward must not keep graph-live stacked outputs: {pattern}",
            );
        }
    }
}
