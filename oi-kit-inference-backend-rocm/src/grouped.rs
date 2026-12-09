//! Grouped (mixture-of-experts) operators, unavailable on ROCm.
//!
//! Every constructor and grouped projection returns a typed `Unsupported`
//! failure. The operator types have no values, so none of their methods can
//! run; they exist only so the backend satisfies the grouped contracts that
//! dense text models are bound by without calling them.

use std::collections::BTreeMap;

use oi_kit_inference_core::residency::CompactGroupBindings;
use oi_kit_inference_nn::{
    Error, GroupSelection, GroupSelectionOperator, GroupedGatedProductOperator,
    GroupedGatedProductSpec, GroupedLinearOperator, GroupedLinearSpec, GroupedNeuralBackend,
    GroupedRelu2Operator, GroupedRelu2Spec, JointGroupSelection, JointGroupSelectionInput,
    ParameterVisitor, ParameterVisitorMut, Parameterized, ProjectionInputObserver,
    TensorParallelGroupedGatedProductOperator, TensorParallelGroupedOutput,
    TensorParallelGroupedRelu2Operator, TopKGroupSelectorSpec,
};

use crate::{error::unsupported, RocmContext, RocmLinear, RocmNeuralBackend, RocmTensor};

fn unavailable() -> Error {
    unsupported("the ROCm backend does not execute grouped (mixture-of-experts) operators")
}

/// Declares an uninhabited grouped operator type with its parameter and
/// compact-binding contracts.
macro_rules! unavailable_operator {
    ($($(#[$doc:meta])* $name:ident),+ $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub enum $name {}

        impl Parameterized<RocmTensor> for $name {
            fn visit_parameters<'a, V>(&'a self, _: &mut V)
            where
                V: ParameterVisitor<'a, RocmTensor>,
            {
                match *self {}
            }

            fn visit_parameters_mut<'a, V>(&'a mut self, _: &mut V)
            where
                V: ParameterVisitorMut<'a, RocmTensor>,
            {
                match *self {}
            }

            fn set_trainable(&mut self, _: bool) {
                match *self {}
            }
        }

        impl CompactGroupBindings<RocmTensor> for $name {
            fn binding_names(&self) -> Vec<String> {
                match *self {}
            }

            fn bind_compact(&mut self, _: BTreeMap<String, RocmTensor>) -> Result<(), Error> {
                match *self {}
            }
        }
    )+};
}

unavailable_operator!(
    /// A selected projection bank; never constructed on ROCm.
    RocmLinearGroups,
    /// A top-k group selector; never constructed on ROCm.
    RocmSelector,
    /// A grouped gated-product bank; never constructed on ROCm.
    RocmGatedProductGroups,
    /// A grouped ReLU-squared bank; never constructed on ROCm.
    RocmRelu2Groups,
);

impl GroupedLinearOperator<RocmTensor> for RocmLinearGroups {
    fn spec(&self) -> &GroupedLinearSpec {
        match *self {}
    }

    fn forward_grouped(
        &mut self,
        _: &RocmTensor,
        _: &GroupSelection<RocmTensor>,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        match *self {}
    }
}

impl GroupSelectionOperator<RocmTensor> for RocmSelector {
    fn select(
        &mut self,
        _: &RocmTensor,
        _: &RocmContext,
    ) -> Result<GroupSelection<RocmTensor>, Error> {
        match *self {}
    }

    fn select_indices(
        &mut self,
        _: &RocmTensor,
        _: &RocmTensor,
        _: &RocmContext,
    ) -> Result<GroupSelection<RocmTensor>, Error> {
        match *self {}
    }
}

impl GroupedGatedProductOperator<RocmTensor> for RocmGatedProductGroups {
    fn spec(&self) -> &GroupedGatedProductSpec {
        match *self {}
    }

    fn forward_grouped(
        &mut self,
        _: &RocmTensor,
        _: &GroupSelection<RocmTensor>,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        match *self {}
    }
}

impl TensorParallelGroupedGatedProductOperator<RocmTensor> for RocmGatedProductGroups {
    fn forward_grouped_tensor_parallel(
        &mut self,
        _: &RocmTensor,
        _: &GroupSelection<RocmTensor>,
        _: usize,
        _: &RocmContext,
    ) -> Result<TensorParallelGroupedOutput<RocmTensor>, Error> {
        match *self {}
    }
}

impl GroupedRelu2Operator<RocmTensor> for RocmRelu2Groups {
    fn spec(&self) -> &GroupedRelu2Spec {
        match *self {}
    }

    fn forward_grouped(
        &mut self,
        _: &RocmTensor,
        _: &GroupSelection<RocmTensor>,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        match *self {}
    }
}

impl TensorParallelGroupedRelu2Operator<RocmTensor> for RocmRelu2Groups {
    fn forward_grouped_tensor_parallel(
        &mut self,
        _: &RocmTensor,
        _: &GroupSelection<RocmTensor>,
        _: usize,
        _: &RocmContext,
    ) -> Result<TensorParallelGroupedOutput<RocmTensor>, Error> {
        match *self {}
    }
}

impl GroupedNeuralBackend for RocmNeuralBackend {
    type LinearGroups = RocmLinearGroups;
    type Selector = RocmSelector;
    type GatedProductGroups = RocmGatedProductGroups;
    type Relu2Groups = RocmRelu2Groups;

    fn grouped_linear_bank(
        _: GroupedLinearSpec,
        _: &RocmContext,
    ) -> Result<RocmLinearGroups, Error> {
        Err(unavailable())
    }

    fn grouped_linear(
        _: &mut RocmLinear,
        _: &RocmTensor,
        _: i32,
        _: i32,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        Err(unavailable())
    }

    fn grouped_linear_with_input_observer(
        _: &mut RocmLinear,
        _: &RocmTensor,
        _: i32,
        _: i32,
        _: &RocmContext,
        _: Option<&mut dyn ProjectionInputObserver<RocmTensor>>,
    ) -> Result<RocmTensor, Error> {
        Err(unavailable())
    }

    fn top_k_group_selector(
        _: TopKGroupSelectorSpec,
        _: &RocmContext,
    ) -> Result<RocmSelector, Error> {
        Err(unavailable())
    }

    fn grouped_gated_product(
        _: GroupedGatedProductSpec,
        _: &RocmContext,
    ) -> Result<RocmGatedProductGroups, Error> {
        Err(unavailable())
    }

    fn grouped_relu2(_: GroupedRelu2Spec, _: &RocmContext) -> Result<RocmRelu2Groups, Error> {
        Err(unavailable())
    }

    fn joint_group_selection(
        _: JointGroupSelectionInput<'_, RocmTensor>,
        _: &RocmContext,
    ) -> Result<JointGroupSelection<RocmTensor>, Error> {
        Err(unavailable())
    }
}

impl RocmNeuralBackend {
    /// The grouped operations this backend executes: none.
    pub const fn grouped_operations() -> &'static [oi_kit_inference_nn::GroupedOperationRequirement]
    {
        &[]
    }
}
