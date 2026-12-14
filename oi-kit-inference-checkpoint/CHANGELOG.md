# Changelog

## 0.3.0

Supports supplemental SafeTensors members and namespaced sources. Use `oi_kit_inference_gguf::PhysicalTensorSelection` in place of `GgufPhysicalSelection` and supply linear companion constraints when building schemas.

## 0.2.0

SafeTensors stores reuse verified shard metadata and share tensor catalogs. Callers opening prepared sources use the verified store interfaces.

## 0.1.1

Expert projections report the workspace required for individual members.
