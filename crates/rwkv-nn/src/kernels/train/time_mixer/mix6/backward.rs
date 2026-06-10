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

    use crate::kernels::train::time_mixer::mix6::{
        Mix6Backend,
        io::{Mix6ForwardInputs, Mix6ForwardPrimitiveInputs, Mix6ForwardPrimitiveOutput},
        mix6_reference,
    };

    impl<B, C> Mix6Backend for Autodiff<B, C>
    where
        B: Mix6Backend,
        C: CheckpointStrategy,
    {
        fn fused_mix6(
            inputs: Mix6ForwardPrimitiveInputs<Self>,
        ) -> Mix6ForwardPrimitiveOutput<Self> {
            let Mix6ForwardPrimitiveInputs {
                embedded_context,
                receptance_scale,
                weight_decay_scale,
                key_scale,
                value_scale,
                learning_rate_scale,
                gate_scale,
            } = inputs;

            let output = mix6_reference(Mix6ForwardInputs {
                embedded_context: from_float(embedded_context),
                receptance_scale: from_float(receptance_scale),
                weight_decay_scale: from_float(weight_decay_scale),
                key_scale: from_float(key_scale),
                value_scale: from_float(value_scale),
                learning_rate_scale: from_float(learning_rate_scale),
                gate_scale: from_float(gate_scale),
            });

            output.to_primitive()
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
        tensor::{Shape, Tensor, TensorMetadata, TensorPrimitive, ops::FloatTensor},
    };
    use burn_cubecl::{
        CubeBackend,
        CubeElement,
        CubeRuntime,
        CubeTuneId,
        FloatElement,
        IntElement,
        cubecl::{
            CubeCount,
            CubeDim,
            prelude::*,
            tensor_vector_size_parallel,
            tune::{
                AutotuneKey,
                AutotuneOutput,
                LocalTuner,
                Tunable,
                TunableSet,
                TuneGroup,
                anchor,
                local_tuner,
            },
        },
        element::BoolElement,
        ops::numeric::{empty_device, zeros_client},
        tensor::CubeTensor,
    };
    use serde::{Deserialize, Serialize};

    use crate::kernels::train::{
        layout::{CubeHardwareFingerprint, assert_linear_readable},
        time_mixer::mix6::{
            Mix6Backend,
            forward,
            io::{Mix6ForwardInputs, Mix6ForwardPrimitiveInputs, Mix6ForwardPrimitiveOutput},
            kernel::{
                Mix6BranchBackwardFinalizeInputsLaunch,
                Mix6BranchBackwardFinalizeOutputsLaunch,
                Mix6BranchBackwardInputsLaunch,
                Mix6BranchBackwardOutputsLaunch,
                mix6_branch_backward_finalize_kernel,
                mix6_branch_backward_partial_kernel,
            },
            mix6_reference,
        },
    };

    impl<R, F, I, BT, C> Mix6Backend for Autodiff<CubeBackend<R, F, I, BT>, C>
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
        C: CheckpointStrategy,
    {
        fn fused_mix6(
            inputs: Mix6ForwardPrimitiveInputs<Self>,
        ) -> Mix6ForwardPrimitiveOutput<Self> {
            if inputs.embedded_context.shape().num_elements() == 0 {
                let Mix6ForwardPrimitiveInputs {
                    embedded_context,
                    receptance_scale,
                    weight_decay_scale,
                    key_scale,
                    value_scale,
                    learning_rate_scale,
                    gate_scale,
                } = inputs;

                return mix6_reference(Mix6ForwardInputs {
                    embedded_context: from_float(embedded_context),
                    receptance_scale: from_float(receptance_scale),
                    weight_decay_scale: from_float(weight_decay_scale),
                    key_scale: from_float(key_scale),
                    value_scale: from_float(value_scale),
                    learning_rate_scale: from_float(learning_rate_scale),
                    gate_scale: from_float(gate_scale),
                })
                .to_primitive();
            }

            let Mix6ForwardPrimitiveInputs {
                embedded_context,
                receptance_scale,
                weight_decay_scale,
                key_scale,
                value_scale,
                learning_rate_scale,
                gate_scale,
            } = inputs;

            assert_linear_readable("embedded_context", &embedded_context.primitive);
            assert_linear_readable("receptance_scale", &receptance_scale.primitive);
            assert_linear_readable("weight_decay_scale", &weight_decay_scale.primitive);
            assert_linear_readable("key_scale", &key_scale.primitive);
            assert_linear_readable("value_scale", &value_scale.primitive);
            assert_linear_readable("learning_rate_scale", &learning_rate_scale.primitive);
            assert_linear_readable("gate_scale", &gate_scale.primitive);

            let embedded_context_primitive = embedded_context.primitive.clone();
            let receptance_scale_primitive = receptance_scale.primitive.clone();
            let weight_decay_scale_primitive = weight_decay_scale.primitive.clone();
            let key_scale_primitive = key_scale.primitive.clone();
            let value_scale_primitive = value_scale.primitive.clone();
            let learning_rate_scale_primitive = learning_rate_scale.primitive.clone();
            let gate_scale_primitive = gate_scale.primitive.clone();

            let output = forward::fused_mix6::<R, F, I, BT>(Mix6ForwardPrimitiveInputs {
                embedded_context: embedded_context_primitive.clone(),
                receptance_scale: receptance_scale_primitive.clone(),
                weight_decay_scale: weight_decay_scale_primitive.clone(),
                key_scale: key_scale_primitive.clone(),
                value_scale: value_scale_primitive.clone(),
                learning_rate_scale: learning_rate_scale_primitive.clone(),
                gate_scale: gate_scale_primitive.clone(),
            });

            Mix6ForwardPrimitiveOutput {
                receptance_input: finish_branch::<R, F, I, BT, C>(
                    output.receptance_input,
                    &embedded_context,
                    &receptance_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive.clone(),
                        scale: receptance_scale_primitive,
                    },
                ),
                weight_decay_input: finish_branch::<R, F, I, BT, C>(
                    output.weight_decay_input,
                    &embedded_context,
                    &weight_decay_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive.clone(),
                        scale: weight_decay_scale_primitive,
                    },
                ),
                key_input: finish_branch::<R, F, I, BT, C>(
                    output.key_input,
                    &embedded_context,
                    &key_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive.clone(),
                        scale: key_scale_primitive,
                    },
                ),
                value_input: finish_branch::<R, F, I, BT, C>(
                    output.value_input,
                    &embedded_context,
                    &value_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive.clone(),
                        scale: value_scale_primitive,
                    },
                ),
                learning_rate_input: finish_branch::<R, F, I, BT, C>(
                    output.learning_rate_input,
                    &embedded_context,
                    &learning_rate_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive.clone(),
                        scale: learning_rate_scale_primitive,
                    },
                ),
                gate_input: finish_branch::<R, F, I, BT, C>(
                    output.gate_input,
                    &embedded_context,
                    &gate_scale,
                    Mix6BranchBackwardState {
                        embedded_context: embedded_context_primitive,
                        scale: gate_scale_primitive,
                    },
                ),
            }
        }
    }

    #[derive(Debug, Clone)]
    struct Mix6BranchBackwardState<B: burn::tensor::backend::Backend> {
        embedded_context: FloatTensor<B>,
        scale: FloatTensor<B>,
    }

    #[derive(Debug, Clone)]
    struct Mix6BranchBackwardPrimitiveOutput<B: burn::tensor::backend::Backend> {
        embedded_context_grad: FloatTensor<B>,
        scale_grad: FloatTensor<B>,
    }

    impl<R, F, I, BT> AutotuneOutput for Mix6BranchBackwardPrimitiveOutput<CubeBackend<R, F, I, BT>>
    where
        R: CubeRuntime,
        F: FloatElement,
        I: IntElement,
        BT: BoolElement,
    {
        #[cfg(feature = "autotune-checks")]
        fn check_equivalence(&self, other: Self) {
            AutotuneOutput::check_equivalence(
                &self.embedded_context_grad,
                other.embedded_context_grad,
            );
            AutotuneOutput::check_equivalence(&self.scale_grad, other.scale_grad);
        }
    }

    #[derive(Debug)]
    struct FusedMix6BranchBackward;

    impl<R, F, I, BT> Backward<CubeBackend<R, F, I, BT>, 2> for FusedMix6BranchBackward
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
    {
        type State = Mix6BranchBackwardState<CubeBackend<R, F, I, BT>>;

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_embedded_context, node_scale] = ops.parents;
            let output_grad = grads.consume::<CubeBackend<R, F, I, BT>>(&ops.node);
            let grads_out = mix6_branch_backward::<R, F, I, BT>(output_grad, ops.state);

            if let Some(node) = node_embedded_context {
                grads
                    .register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.embedded_context_grad);
            }
            if let Some(node) = node_scale {
                grads.register::<CubeBackend<R, F, I, BT>>(node.id, grads_out.scale_grad);
            }
        }
    }

    fn finish_branch<R, F, I, BT, C>(
        output: FloatTensor<CubeBackend<R, F, I, BT>>,
        embedded_context: &FloatTensor<Autodiff<CubeBackend<R, F, I, BT>, C>>,
        scale: &FloatTensor<Autodiff<CubeBackend<R, F, I, BT>, C>>,
        state: Mix6BranchBackwardState<CubeBackend<R, F, I, BT>>,
    ) -> FloatTensor<Autodiff<CubeBackend<R, F, I, BT>, C>>
    where
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
        C: CheckpointStrategy,
    {
        match FusedMix6BranchBackward
            .prepare::<C>([embedded_context.node.clone(), scale.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => prep.finish(state, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }

    fn mix6_branch_backward<
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
    >(
        output_grad: FloatTensor<CubeBackend<R, F, I, BT>>,
        state: Mix6BranchBackwardState<CubeBackend<R, F, I, BT>>,
    ) -> Mix6BranchBackwardPrimitiveOutput<CubeBackend<R, F, I, BT>> {
        let Mix6BranchBackwardState {
            embedded_context,
            scale,
        } = state;

        assert_linear_readable("output_grad", &output_grad);
        assert_linear_readable("embedded_context", &embedded_context);
        assert_linear_readable("scale", &scale);

        let client = embedded_context.client.clone();
        let key = |(output_grad, embedded_context, scale): &(
            CubeTensor<R>,
            CubeTensor<R>,
            CubeTensor<R>,
        )| mix6_branch_backward_key::<R>(output_grad, embedded_context, scale);

        let direct_key = mix6_branch_backward_key::<R>(&output_grad, &embedded_context, &scale);
        if embedded_context.meta.shape().num_elements() >= LARGE_AUTOTUNE_NUM_ELEMENTS {
            let line_size =
                fixed_large_shape_line_size(direct_key.max_line_size, direct_key.d_model);
            let block_size =
                FIXED_LARGE_SHAPE_BLOCK_SIZE.min(direct_key.hardware.max_units_per_cube);

            return launch_mix6_branch_backward_candidate::<R, F, I, BT>(
                output_grad,
                embedded_context,
                scale,
                line_size,
                block_size,
                FIXED_LARGE_SHAPE_BT_TILE,
            )
            .unwrap_or_else(|err| panic!("large mix6 branch backward launch failed: {err}"));
        }

        let input_gen = |_key: &Mix6BackwardAutotuneKey,
                         (output_grad, embedded_context, scale): &(
            CubeTensor<R>,
            CubeTensor<R>,
            CubeTensor<R>,
        )| { (output_grad.copy(), embedded_context.copy(), scale.copy()) };

        static TUNER: LocalTuner<Mix6BackwardAutotuneKey, CubeTuneId> =
            local_tuner!("rwkv7-time-mixer-mix6-branch-backward");

        let tunables = TUNER.init(move || {
            let launch_group =
                TuneGroup::<Mix6BackwardAutotuneKey>::new("line_size_reduce_tile", |_| 1);
            let mut set = TunableSet::new(key, input_gen);

            for line_size in LINE_SIZE_CANDIDATES {
                for block_size in REDUCE_BLOCK_SIZE_CANDIDATES {
                    for bt_tile in BT_TILE_CANDIDATES {
                        set = set.with(
                            Tunable::new(
                                &format!("line_{line_size}_block_{block_size}_bt_{bt_tile}"),
                                move |(output_grad, embedded_context, scale): (
                                    CubeTensor<R>,
                                    CubeTensor<R>,
                                    CubeTensor<R>,
                                )| {
                                    launch_mix6_branch_backward_candidate::<R, F, I, BT>(
                                        output_grad,
                                        embedded_context,
                                        scale,
                                        line_size,
                                        block_size,
                                        bt_tile,
                                    )
                                },
                            )
                            .group(&launch_group, move |key| {
                                if line_size <= key.max_line_size
                                    && key.d_model.is_multiple_of(line_size)
                                    && block_size <= key.hardware.max_units_per_cube
                                {
                                    1
                                } else {
                                    -1
                                }
                            }),
                        );
                    }
                }
            }

            set
        });

        TUNER.execute(
            &CubeTuneId::new(&embedded_context.client, &embedded_context.device),
            &client,
            tunables,
            (output_grad, embedded_context, scale),
        )
    }

    fn mix6_branch_backward_key<R: CubeRuntime>(
        output_grad: &CubeTensor<R>,
        embedded_context: &CubeTensor<R>,
        scale: &CubeTensor<R>,
    ) -> Mix6BackwardAutotuneKey {
        let shape = embedded_context.meta.shape();
        let hardware =
            CubeHardwareFingerprint::from_hardware(&embedded_context.client.properties().hardware);

        Mix6BackwardAutotuneKey {
            runtime: R::name(&embedded_context.client).to_owned(),
            dtype: embedded_context.dtype,
            num_elements: anchor(shape.num_elements(), None, Some(1), None),
            d_model: shape[2],
            rows: anchor(shape[0] * shape[1], None, Some(1), None),
            hardware,
            max_line_size: max_line_size_many(
                &[output_grad, embedded_context, scale],
                shape.num_dims() - 1,
            ),
            is_in_place: false,
            deterministic: true,
        }
    }

    fn launch_mix6_branch_backward_candidate<
        R: CubeRuntime,
        F: FloatElement + CubeElement,
        I: IntElement,
        BT: BoolElement,
    >(
        output_grad: CubeTensor<R>,
        embedded_context: CubeTensor<R>,
        scale: CubeTensor<R>,
        line_size: usize,
        block_size: u32,
        bt_tile: usize,
    ) -> Result<Mix6BranchBackwardPrimitiveOutput<CubeBackend<R, F, I, BT>>, String> {
        let shape = embedded_context.meta.shape().clone();
        let [batch_size, context_len, embedded_dim] = shape.dims();
        let bt_len = batch_size * context_len;
        let client = embedded_context.client.clone();
        let device = embedded_context.device.clone();
        let scale_shape = Shape::new([1, 1, embedded_dim]);

        if bt_len == 0 {
            return Ok(
                Mix6BranchBackwardPrimitiveOutput::<CubeBackend<R, F, I, BT>> {
                    embedded_context_grad: zeros_client::<R>(
                        client.clone(),
                        device.clone(),
                        shape,
                        embedded_context.dtype,
                    ),
                    scale_grad: zeros_client::<R>(
                        client,
                        device,
                        scale_shape,
                        embedded_context.dtype,
                    ),
                },
            );
        }

        let embedded_context_grad = empty_device::<R, F>(client.clone(), device.clone(), shape);
        let num_bt_tiles = bt_len.div_ceil(bt_tile);
        let partial_shape = Shape::new([num_bt_tiles, embedded_dim]);
        let partial_scale_grad =
            empty_device::<R, F>(client.clone(), device.clone(), partial_shape);
        let scale_grad = empty_device::<R, F>(client.clone(), device.clone(), scale_shape);
        let channel_vecs = embedded_dim / line_size;
        let cubes_x = channel_vecs.div_ceil(block_size as usize) as u32;
        let partial_address_type = max_address_type(&[
            &output_grad,
            &embedded_context,
            &scale,
            &embedded_context_grad,
            &partial_scale_grad,
        ]);

        // One worker streams a `[batch_size, context_len]` tile for one embedded-dimension vector
        // and one branch. The six branch outputs use independent autodiff nodes; Burn accumulates
        // their `embedded_context` grads at the shared parent.
        // SAFETY: The public contract checks input shape/dtype/device, the autodiff entrypoint
        // checks contiguity, and callers only pass vector widths that divide `embedded_dim`.
        unsafe {
            mix6_branch_backward_partial_kernel::launch_unchecked::<F, R>(
                &client,
                CubeCount::Static(cubes_x, num_bt_tiles as u32, 1),
                CubeDim::new_1d(block_size),
                partial_address_type,
                line_size,
                Mix6BranchBackwardInputsLaunch::new(
                    output_grad.into_linear_view(),
                    embedded_context.into_linear_view(),
                    scale.into_linear_view(),
                ),
                Mix6BranchBackwardOutputsLaunch::new(
                    embedded_context_grad.clone().into_linear_view(),
                    partial_scale_grad.clone().into_linear_view(),
                ),
                channel_vecs,
                bt_len,
                context_len,
                bt_tile,
            );
        }

        let finalize_address_type = max_address_type(&[&partial_scale_grad, &scale_grad]);

        // SAFETY: Partial buffers are shaped `[num_bt_tiles, embedded_dim]`, and the finalize
        // kernel bounds-checks the tuned channel-vector grid.
        unsafe {
            mix6_branch_backward_finalize_kernel::launch_unchecked::<F, R>(
                &client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(block_size),
                finalize_address_type,
                line_size,
                Mix6BranchBackwardFinalizeInputsLaunch::new(partial_scale_grad.into_linear_view()),
                Mix6BranchBackwardFinalizeOutputsLaunch::new(scale_grad.clone().into_linear_view()),
                channel_vecs,
                num_bt_tiles,
            );
        }

        Ok(
            Mix6BranchBackwardPrimitiveOutput::<CubeBackend<R, F, I, BT>> {
                embedded_context_grad,
                scale_grad,
            },
        )
    }

    fn fixed_large_shape_line_size(max_line_size: usize, d_model: usize) -> usize {
        for line_size in FIXED_LARGE_SHAPE_LINE_SIZE_PREFERENCE {
            if line_size <= max_line_size && d_model.is_multiple_of(line_size) {
                return line_size;
            }
        }

        1
    }

    const LINE_SIZE_CANDIDATES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    const REDUCE_BLOCK_SIZE_CANDIDATES: [u32; 3] = [64, 128, 256];
    const BT_TILE_CANDIDATES: [usize; 4] = [8, 16, 32, 64];
    const LARGE_AUTOTUNE_NUM_ELEMENTS: usize = 16 * 1024 * 1024;
    const FIXED_LARGE_SHAPE_LINE_SIZE_PREFERENCE: [usize; 4] = [8, 4, 2, 1];
    const FIXED_LARGE_SHAPE_BLOCK_SIZE: u32 = 128;
    const FIXED_LARGE_SHAPE_BT_TILE: usize = 64;

    #[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize)]
    struct Mix6BackwardAutotuneKey {
        runtime: String,
        dtype: burn::tensor::DType,
        num_elements: usize,
        d_model: usize,
        rows: usize,
        hardware: CubeHardwareFingerprint,
        max_line_size: usize,
        is_in_place: bool,
        deterministic: bool,
    }

    impl core::fmt::Display for Mix6BackwardAutotuneKey {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(
                f,
                "{}:{:?}:n{}:d{}:r{}:hw{}:line{}:inplace{}:det{}",
                self.runtime,
                self.dtype,
                self.num_elements,
                self.d_model,
                self.rows,
                self.hardware,
                self.max_line_size,
                self.is_in_place,
                self.deterministic
            )
        }
    }

    impl AutotuneKey for Mix6BackwardAutotuneKey {}

    fn max_line_size_many<R: CubeRuntime>(tensors: &[&CubeTensor<R>], axis: usize) -> usize {
        tensors
            .iter()
            .map(|tensor| {
                let tensor_axis = axis.min(tensor.meta.shape().num_dims().saturating_sub(1));
                tensor_vector_size_parallel(
                    tensor.client.io_optimized_vector_sizes(tensor.dtype.size()),
                    tensor.meta.shape(),
                    tensor.meta.strides(),
                    tensor_axis,
                )
            })
            .min()
            .unwrap_or(1)
            .max(1)
    }

    fn max_address_type<R: CubeRuntime>(tensors: &[&CubeTensor<R>]) -> AddressType {
        tensors
            .iter()
            .map(|tensor| tensor.required_address_type())
            .max()
            .unwrap_or_default()
    }

    fn from_float<B, const D: usize>(tensor: FloatTensor<B>) -> Tensor<B, D>
    where
        B: burn::tensor::backend::Backend,
    {
        Tensor::from_primitive(TensorPrimitive::Float(tensor))
    }
}

#[cfg(test)]
mod structural_tests {
    #[test]
    fn no_graph_live_stacked_output() {
        let source = include_str!("backward.rs");
        let forbidden = [
            concat!("fused_mix6_", "stacked_autodiff"),
            concat!("mix6_", "stacked_forward::<"),
            concat!("Mix6", "StackedForwardOutputLaunch"),
        ];

        for pattern in forbidden {
            assert!(
                !source.contains(pattern),
                "mix6 autodiff backward must not keep graph-live stacked outputs: {pattern}",
            );
        }
    }
}
